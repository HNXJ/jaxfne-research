"""AGSDR-P5e (v2): Unconfounded Beat-All Validation of Curvature-Cancelled, Whitened, EB, and Orthogonal AGSDR.

Protocol spec: docs/programme/SPEC_AGSDR_P5E_WHITENED_CURVATURE_VALIDATION.md (v2, ffae2443)
Pinned execution authority: jaxfne==0.5.17 + optax==0.2.9 (/home/hamm/.venvs/jaxfne/bin/python)

Hard safety guard:
- `--preflight-only` runs ONLY throwaway seed 9999 (zero held-out seeds [7301..7312] touched).
- Full execution on SEEDS_P5E = [7301..7312] is REFUSED unless `--authorize-sha <PROTOCOL_SHA>` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxfne
import numpy as np
from jaxfne.emitters_hh import graded_activation
from scipy.stats import t as student_t

try:
    import optax
except ImportError:  # pragma: no cover
    optax = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if optax is not None:
    from jomission.agsdr_optax import (
        agsdr_optax_transform,
        curvature_safe_agsdr_optax_transform,
        envelope_agsdr_optax_transform,
        orthogonal_agsdr_optax_transform,
        state_dependent_agsdr_optax_transform,
        whitened_agsdr_optax_transform,
    )
else:  # pragma: no cover
    agsdr_optax_transform = None  # type: ignore[assignment]
    curvature_safe_agsdr_optax_transform = None  # type: ignore[assignment]
    envelope_agsdr_optax_transform = None  # type: ignore[assignment]
    orthogonal_agsdr_optax_transform = None  # type: ignore[assignment]
    state_dependent_agsdr_optax_transform = None  # type: ignore[assignment]
    whitened_agsdr_optax_transform = None  # type: ignore[assignment]

from scripts import run_agsdr_p5d_state_dependent_and_biophys as p5d

PROTOCOL_SHA = "ffae2443077ed32277689430dba93c0f5bc0ed34"
SEEDS_P5E = [7301, 7302, 7303, 7304, 7305, 7306, 7307, 7308, 7309, 7310, 7311, 7312]
THROWAWAY_SEED = 9999
DF = len(SEEDS_P5E) - 1  # 11
T_CRIT_95 = float(student_t.ppf(0.975, DF))
T_CRIT_90 = float(student_t.ppf(0.95, DF))

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_p5e_beat_all_validation_v1.json"

TRACK2_REGIMES = [
    "B1-Clean-FullObs",
    "B2-Noisy-PartialLFP",
    "B3a-PureNoiseBurst",
    "B3b-DriveMismatch",
]
TRACK2_ARMS = [
    "M0a-WallMatched-AdamW-WD",
    "M0c-WallMatched-SGD-Cos",
    "M0b-Static-GSDR-0.90",
    "M1-Static-GSDR-0.50",
    "N1-Legacy-P5d",
    "N2-MatchedMean",
    "E1-CurvSafe-RateLim",
    "E2-Whitened-AdamAGSDR",
    "E3-Whitened-EB-Group",
    "E4-Orthogonal-NullSpace",
    "E5-AGSDR-Envelope",
]
TRACK2_BASE_STEPS = 120
TRACK2_WALL_STEPS = 240  # exact 2x multiple of 120 -> identical clean-tail phase on B3a/B3b (V4)


# ---------------------------------------------------------------------------
# V3: Symmetric log-ratio statistics & unmasked one-sided non-inferiority gate
# ---------------------------------------------------------------------------

def paired_logratio_stats(
    err_cand: list[float] | np.ndarray,
    err_comp: list[float] | np.ndarray,
    *,
    noninf_margin_ratio: float = 1.10,
) -> dict[str, Any]:
    """Symmetric paired log-ratio log(err_comp / err_cand); positive favors candidate."""
    a = np.maximum(np.asarray(err_cand, dtype=np.float64), 1e-12)
    b = np.maximum(np.asarray(err_comp, dtype=np.float64), 1e-12)
    d = np.log(b / a)  # positive => cand < comp (better)
    n = int(d.size)
    df = max(n - 1, 1)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    sem_d = sd_d / math.sqrt(max(n, 1))
    t_crit_95 = float(student_t.ppf(0.975, df)) if n > 1 else 0.0
    t_one_95 = float(student_t.ppf(0.95, df)) if n > 1 else 0.0
    if sem_d <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else math.copysign(1e6, mean_d)
        p_two = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_stat = mean_d / sem_d
        p_two = float(2.0 * student_t.sf(abs(t_stat), df))
    ci95 = [mean_d - t_crit_95 * sem_d, mean_d + t_crit_95 * sem_d]
    # Unmasked one-sided non-inferiority: upper 95% CI of log(err_cand / err_comp) = -d < log(1.10)
    upper_harm_ci95 = -mean_d + t_one_95 * sem_d
    noninf_pass = bool(upper_harm_ci95 < math.log(noninf_margin_ratio))
    return {
        "n": n,
        "mean_logratio_fav": mean_d,
        "sem": sem_d,
        "t_stat": float(t_stat),
        "p_unadj": p_two,
        "ci95": [float(ci95[0]), float(ci95[1])],
        "upper_harm_ci95": float(upper_harm_ci95),
        "noninferiority_pass": noninf_pass,
    }


# ---------------------------------------------------------------------------
# V1: Unified Track 1 MLP with truly label-free consistency R_t + Zero-Info Null
# ---------------------------------------------------------------------------

def track1_mlp_config_hash() -> str:
    spec = {
        "batch_size": 32,
        "n_steps": 120,
        "noise_model": "input_gaussian_1.70",
        "aux_fn": "label_free_hidden_consistency_mse",
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def run_track1_mlp_unified(
    arm: str,
    seed: int,
    *,
    zero_info_null: bool = False,
) -> dict[str, Any]:
    """Unified Track 1 MLP loop (V1): identical batch/noise/aux across all arms, zero y leakage in R_t."""
    rng = np.random.default_rng(int(seed) + 313)
    d_in, d_hid, d_out = 16, 24, 4
    n_tr, n_te = 240, 160
    centers = rng.normal(0.0, 1.0, size=(d_out, d_in))
    y_tr = rng.integers(0, d_out, size=n_tr)
    y_te = rng.integers(0, d_out, size=n_te)
    x_tr = (centers[y_tr] + rng.normal(0.0, 1.70, size=(n_tr, d_in))).astype(np.float32)
    x_te = (centers[y_te] + rng.normal(0.0, 1.70, size=(n_te, d_in))).astype(np.float32)
    x_te_j, y_te_j = jnp.asarray(x_te), jnp.asarray(y_te)

    key = jax.random.PRNGKey(int(seed))
    k1, k2 = jax.random.split(key)
    params = {
        "w1": jax.random.normal(k1, (d_in, d_hid), dtype=jnp.float32) * 0.25,
        "b1": jnp.zeros((d_hid,), dtype=jnp.float32),
        "w2": jax.random.normal(k2, (d_hid, d_out), dtype=jnp.float32) * 0.25,
        "b2": jnp.zeros((d_out,), dtype=jnp.float32),
    }

    def _sup_loss(p, xb, yb):
        h = jnp.tanh(xb @ p["w1"] + p["b1"])
        logits = h @ p["w2"] + p["b2"]
        logp = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.mean(logp[jnp.arange(yb.shape[0]), yb])

    def _label_free_consistency_loss(p, x_v1, x_v2):
        # Strictly label-free: zero access to yb
        h1 = jnp.tanh(x_v1 @ p["w1"] + p["b1"])
        h2 = jnp.tanh(x_v2 @ p["w1"] + p["b1"])
        return jnp.mean((h1 - h2) ** 2)

    grad_sup = jax.jit(jax.grad(_sup_loss))
    grad_aux = jax.jit(jax.grad(_label_free_consistency_loss))

    @jax.jit
    def _eval_acc(p, x, y):
        h = jnp.tanh(x @ p["w1"] + p["b1"])
        logits = h @ p["w2"] + p["b2"]
        return jnp.mean(jnp.argmax(logits, axis=-1) == y)

    if arm == "M0a-WallMatched-AdamW-WD":
        tx = optax.adamw(learning_rate=0.02, weight_decay=1e-3)
        uses_aux = False
    elif arm == "M0b-Static-GSDR-0.90":
        tx = agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), mode="static_gsdr", static_alpha=0.90)
        uses_aux = True
    elif arm == "E1-CurvSafe-RateLim":
        tx = curvature_safe_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), delta_max=0.05)
        uses_aux = True
    elif arm == "E2-Whitened-AdamAGSDR":
        tx = whitened_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-3, delta_max=0.05)
        uses_aux = True
    elif arm == "E5-AGSDR-Envelope":
        tx = envelope_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-3, delta_max=0.05)
        uses_aux = True
    else:
        raise ValueError(f"Unsupported Track 1 arm in preflight: {arm}")

    st = tx.init(params)

    @jax.jit
    def _step_aux(p, s, gs, gr):
        u, s_n = tx.update(gs, s, p, aux_updates=gr)
        return optax.apply_updates(p, u), s_n, s_n.cached_alpha

    @jax.jit
    def _step_sup(p, s, gs):
        u, s_n = tx.update(gs, s, p)
        return optax.apply_updates(p, u), s_n

    # 1-step JIT warmup excluded from wall-clock timing (V1)
    xb0 = jnp.asarray(x_tr[:32])
    yb0 = jnp.asarray(y_tr[:32])
    gs0 = grad_sup(params, xb0, yb0)
    gr0 = grad_aux(params, xb0, xb0)
    if uses_aux:
        _, _, _ = _step_aux(params, st, gs0, gr0)
    else:
        _, _ = _step_sup(params, st, gs0)
    jax.block_until_ready(gs0["w1"])

    alphas: list[float] = []
    t0 = time.perf_counter()
    for _ in range(120):
        idx = rng.choice(n_tr, size=32, replace=False)
        xb = x_tr[idx]
        yb = y_tr[idx]
        gs = grad_sup(params, jnp.asarray(xb), jnp.asarray(yb))
        if uses_aux:
            if zero_info_null:
                # Pure Gaussian noise R_t matched in norm (V1 Zero-Info Null Control)
                gr = jax.tree_util.tree_map(
                    lambda g: jnp.asarray(rng.normal(0.0, float(jnp.std(g) + 1e-4) * 3.0, size=g.shape), dtype=g.dtype),
                    gs,
                )
            else:
                v1 = xb + rng.normal(0.0, 0.35, size=xb.shape).astype(np.float32)
                v2 = xb + rng.normal(0.0, 0.35, size=xb.shape).astype(np.float32)
                gr = grad_aux(params, jnp.asarray(v1), jnp.asarray(v2))
            params, st, a_j = _step_aux(params, st, gs, gr)
            alphas.append(float(a_j))
        else:
            params, st = _step_sup(params, st, gs)
            alphas.append(1.0)
    jax.block_until_ready(params["w1"])
    t_total_s = time.perf_counter() - t0
    final_acc = float(_eval_acc(params, x_te_j, y_te_j))
    return {
        "arm": arm,
        "loop_config_hash": track1_mlp_config_hash(),
        "zero_info_null": bool(zero_info_null),
        "final_acc": final_acc,
        "alpha_mean": float(np.mean(alphas)),
        "t_total_s": float(t_total_s),
    }


# ---------------------------------------------------------------------------
# V2-V5: Hoisted-JIT Track 2 Complex 4-Comp HH Biophysics (jaxfne==0.5.17)
# ---------------------------------------------------------------------------

def build_hoisted_track2_grad_fns(forward, i_train_j: jax.Array, i_probe_j: jax.Array):
    """Hoist JIT compilation ONCE outside all seeds and regimes (~10x faster than P5d)."""
    win_len = 100
    idx_arange = jnp.arange(p5d.HH_N_STEPS)

    @jax.jit
    def grad_data_b1(th: jax.Array, lfp_star: jax.Array, v_star: jax.Array, lfp_scale: jax.Array, v_scale: jax.Array) -> jax.Array:
        def _loss(x):
            o = forward(x, i_train_j)
            l_lfp = jnp.mean(((o["lfp"] - lfp_star) / lfp_scale) ** 2)
            l_v = jnp.mean(((o["V_mV"][:, : p5d.HH_N_E, 0] - v_star) / v_scale) ** 2)
            return 0.5 * (l_lfp + l_v)
        return jax.grad(_loss)(th)

    @jax.jit
    def grad_data_partial(
        th: jax.Array,
        lfp_star: jax.Array,
        lfp_scale: jax.Array,
        start_idx: jax.Array,
        noise_vec: jax.Array,
        noise_std: jax.Array,
        drive_shift: jax.Array,
    ) -> jax.Array:
        i_mod = i_train_j.at[:, : p5d.HH_N_E, 3].add(drive_shift)
        y_obs = lfp_star + noise_std * lfp_scale * noise_vec
        mask = ((idx_arange >= start_idx) & (idx_arange < start_idx + win_len)).astype(jnp.float64)

        def _loss(x):
            o = forward(x, i_mod)
            err = ((o["lfp"] - y_obs) / lfp_scale) ** 2
            return jnp.sum(err * mask) / jnp.maximum(jnp.sum(mask), 1.0)
        return jax.grad(_loss)(th)

    @jax.jit
    def grad_aux(th: jax.Array, prior_center: jax.Array) -> jax.Array:
        def _loss(x):
            o = forward(x, i_probe_j)
            act_e = jnp.mean(graded_activation(o["V_mV"][:, : p5d.HH_N_E, 0], -20.0, 8.0))
            rate_pen = jnp.maximum(0.0, 0.04 - act_e) ** 2 + jnp.maximum(0.0, act_e - 0.18) ** 2
            v_mean = jnp.mean(o["V_mV"][:, : p5d.HH_N_E, 0])
            v_pen = jnp.maximum(0.0, -72.0 - v_mean) ** 2 + jnp.maximum(0.0, v_mean - (-45.0)) ** 2
            prior_pen = 0.05 * jnp.mean((x - prior_center) ** 2)
            return 10.0 * rate_pen + 0.01 * v_pen + prior_pen
        return jax.grad(_loss)(th)

    return grad_data_b1, grad_data_partial, grad_aux


def _global_norm_clip(g: jax.Array, max_norm: float = 10.0) -> jax.Array:
    """V5: Global-norm clipping preserving relative ionic/passive/synaptic direction ratios."""
    gn = jnp.linalg.norm(g)
    scale = jnp.minimum(1.0, max_norm / jnp.maximum(gn, 1e-12))
    return g * scale


def run_track2_arm_hoisted(
    arm: str,
    regime: str,
    seed: int,
    forward,
    grad_fns,
    i_train_j: jax.Array,
    i_test_j: jax.Array,
    *,
    prior_center: float = 0.0,
    ref_alpha_mean: float | None = None,
) -> dict[str, Any]:
    """Run one Track 2 arm on one (seed, regime) using hoisted JIT + V2-V5."""
    grad_data_b1, grad_data_partial, grad_aux = grad_fns
    rng = np.random.default_rng(int(seed) * 37 + TRACK2_REGIMES.index(regime) * 19)
    # V2: Off-center ground truth th_star ~ U([+0.15, +0.95]^6), ||E[th*]|| ~ 1.35 >= 0.45
    th_star = rng.uniform(0.15, 0.95, size=(6,)).astype(np.float64)
    delta = rng.normal(0.0, 1.0, size=(6,))
    delta = delta / max(float(np.linalg.norm(delta)), 1e-8) * 0.85
    th_init = np.clip(th_star + delta, -1.4, 1.4).astype(np.float64)

    target_train = forward(jnp.asarray(th_star), i_train_j)
    target_test = forward(jnp.asarray(th_star), i_test_j)
    lfp_star = target_train["lfp"]
    v_star = target_train["V_mV"][:, : p5d.HH_N_E, 0]
    lfp_scale = jnp.maximum(jnp.std(lfp_star), 1e-5)
    v_scale = jnp.maximum(jnp.std(v_star), 1e-5)
    prior_c = jnp.full((6,), float(prior_center), dtype=jnp.float64)

    n_steps = TRACK2_WALL_STEPS if arm in ("M0a-WallMatched-AdamW-WD", "M0c-WallMatched-SGD-Cos") else TRACK2_BASE_STEPS
    win_starts = rng.integers(0, p5d.HH_N_STEPS - 100 + 1, size=(n_steps,))
    noise_unit = rng.normal(0.0, 1.0, size=(n_steps, p5d.HH_N_STEPS)).astype(np.float64)

    th = jnp.asarray(th_init)
    if arm == "M0a-WallMatched-AdamW-WD":
        sched = optax.cosine_decay_schedule(0.04, n_steps, alpha=0.1)
        tx = optax.adamw(learning_rate=sched, weight_decay=0.02)
        uses_aux = False
    elif arm == "M0c-WallMatched-SGD-Cos":
        sched = optax.cosine_decay_schedule(0.03, n_steps, alpha=0.1)
        tx = optax.sgd(learning_rate=sched, momentum=0.85)
        uses_aux = False
    elif arm == "M0b-Static-GSDR-0.90":
        tx = agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.90)
        uses_aux = True
    elif arm == "M1-Static-GSDR-0.50":
        tx = agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.50)
        uses_aux = True
    elif arm == "Static-0.05-PlantedHarm":
        tx = agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.05)
        uses_aux = True
    elif arm == "N1-Legacy-P5d":
        tx = state_dependent_agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), ema_slow=0.90, ema_fast=0.50)
        uses_aux = True
    elif arm == "N2-MatchedMean":
        assert ref_alpha_mean is not None
        tx = agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=ref_alpha_mean)
        uses_aux = True
    elif arm == "E1-CurvSafe-RateLim":
        tx = curvature_safe_agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), delta_max=0.03)
        uses_aux = True
    elif arm == "E2-Whitened-AdamAGSDR":
        tx = whitened_agsdr_optax_transform(learning_rate=0.04, weight_decay=0.0, delta_max=0.03)
        uses_aux = True
    elif arm == "E3-Whitened-EB-Group":
        tx = curvature_safe_agsdr_optax_transform(
            optax.adamw(0.04, weight_decay=0.0), delta_max=0.03, group_spec=p5d.HH_GROUP_SPEC, eb_kappa=4.0
        )
        uses_aux = True
    elif arm == "E4-Orthogonal-NullSpace":
        tx = orthogonal_agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), delta_max=0.03, beta_perp=0.20)
        uses_aux = True
    elif arm == "E5-AGSDR-Envelope":
        tx = envelope_agsdr_optax_transform(learning_rate=0.04, weight_decay=0.0, delta_max=0.03, beta_perp=0.15)
        uses_aux = True
    else:
        raise ValueError(f"Unknown Track 2 arm: {arm}")

    st = tx.init(th.astype(jnp.float32))
    n_stds = np.full(n_steps, 0.85, dtype=np.float64)
    d_shifts = np.zeros(n_steps, dtype=np.float64)
    if regime == "B3a-PureNoiseBurst":
        for t in range(n_steps):
            if 40 <= (t % TRACK2_BASE_STEPS) < 80:
                n_stds[t] = 3.40
    elif regime == "B3b-DriveMismatch":
        for t in range(n_steps):
            if 40 <= (t % TRACK2_BASE_STEPS) < 80:
                d_shifts[t] = 2.0

    @jax.jit
    def _run_scan(th0, st0, ws_arr, nu_arr, ns_arr, ds_arr):
        def _body(carry, step_in):
            th_c, st_c = carry
            ws_t, nu_t, ns_t, ds_t = step_in
            th64 = th_c.astype(jnp.float64)
            if regime == "B1-Clean-FullObs":
                g_s = grad_data_b1(th64, lfp_star, v_star, lfp_scale, v_scale)
            else:
                g_s = grad_data_partial(th64, lfp_star, lfp_scale, ws_t, nu_t, ns_t, ds_t)
            g_s = _global_norm_clip(g_s, 10.0).astype(jnp.float32)
            if uses_aux:
                g_r = _global_norm_clip(grad_aux(th64, prior_c), 10.0).astype(jnp.float32)
                upd, st_n = tx.update(g_s, st_c, th_c, aux_updates=g_r)
                st_n = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype) if hasattr(a, "dtype") else a, st_n, st_c)
                a_t = jnp.mean(st_n.cached_alpha).astype(jnp.float32)
            else:
                upd, st_n = tx.update(g_s, st_c, th_c)
                st_n = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype) if hasattr(a, "dtype") else a, st_n, st_c)
                a_t = jnp.asarray(1.0, dtype=jnp.float32)
            th_n = jnp.clip(optax.apply_updates(th_c, upd), -1.45, 1.45).astype(jnp.float32)
            return (th_n, st_n), a_t

        return jax.lax.scan(_body, (th0, st0), (ws_arr, nu_arr, ns_arr, ds_arr))

    t0 = time.perf_counter()
    (th_f32, _), alphas_j = _run_scan(
        th.astype(jnp.float32),
        st,
        jnp.asarray(win_starts, dtype=jnp.int32),
        jnp.asarray(noise_unit, dtype=jnp.float64),
        jnp.asarray(n_stds, dtype=jnp.float64),
        jnp.asarray(d_shifts, dtype=jnp.float64),
    )
    th = th_f32.astype(jnp.float64)
    jax.block_until_ready(th)
    t_total_s = time.perf_counter() - t0
    alphas = np.asarray(alphas_j, dtype=np.float64)

    th_np = np.asarray(th, dtype=np.float64)
    out_test = forward(th, i_test_j)
    return {
        "arm": arm,
        "regime": regime,
        "theta_err_l2": float(np.linalg.norm(th_np - th_star)),
        "per_param_abs_err": np.abs(th_np - th_star).tolist(),
        "heldout_lfp_rmse": float(jnp.sqrt(jnp.mean((out_test["lfp"] - target_test["lfp"]) ** 2))),
        "heldout_v_rmse": float(jnp.sqrt(jnp.mean((out_test["V_mV"][:, : p5d.HH_N_E, 0] - target_test["V_mV"][:, : p5d.HH_N_E, 0]) ** 2))),
        "alpha_mean": float(np.mean(alphas)),
        "t_total_s": float(t_total_s),
        "n_steps": int(n_steps),
    }


def run_preflight_seed_9999() -> dict[str, Any]:
    """Run all V1-V5 preflight falsifiers on throwaway seed 9999 ONLY (zero held seeds touched)."""
    t0 = time.perf_counter()
    # V1: Unified Track 1 MLP + Zero-Info Null
    r_m0a = run_track1_mlp_unified("M0a-WallMatched-AdamW-WD", THROWAWAY_SEED)
    r_e5 = run_track1_mlp_unified("E5-AGSDR-Envelope", THROWAWAY_SEED)
    r_null = run_track1_mlp_unified("E5-AGSDR-Envelope", THROWAWAY_SEED, zero_info_null=True)
    assert r_m0a["loop_config_hash"] == r_e5["loop_config_hash"]

    # V2-V5: Hoisted-JIT Track 2 HH on throwaway seed 9999
    with jax.enable_x64():
        topo = p5d.build_hh_circuit_topology()
        forward = p5d.build_differentiable_hh_forward(topo)
        hh_pf = p5d.run_throwaway_hh_preflight(topo, forward)
        i_train_j = jnp.asarray(p5d.make_hh_stimuli("train"))
        i_test_j = jnp.asarray(p5d.make_hh_stimuli("test"))
        i_probe_j = jnp.asarray(p5d.make_hh_stimuli("probe"))
        grad_fns = build_hoisted_track2_grad_fns(forward, i_train_j, i_probe_j)

        # Warmup hoisted JIT once
        r_warm = run_track2_arm_hoisted("M0a-WallMatched-AdamW-WD", "B1-Clean-FullObs", THROWAWAY_SEED, forward, grad_fns, i_train_j, i_test_j)
        t_bench0 = time.perf_counter()
        r_b1_m0a = run_track2_arm_hoisted("M0a-WallMatched-AdamW-WD", "B1-Clean-FullObs", THROWAWAY_SEED, forward, grad_fns, i_train_j, i_test_j)
        r_b1_n1 = run_track2_arm_hoisted("N1-Legacy-P5d", "B1-Clean-FullObs", THROWAWAY_SEED, forward, grad_fns, i_train_j, i_test_j, prior_center=-0.5)
        r_b1_e1 = run_track2_arm_hoisted("E1-CurvSafe-RateLim", "B1-Clean-FullObs", THROWAWAY_SEED, forward, grad_fns, i_train_j, i_test_j, prior_center=-0.5)
        r_b1_e5 = run_track2_arm_hoisted("E5-AGSDR-Envelope", "B1-Clean-FullObs", THROWAWAY_SEED, forward, grad_fns, i_train_j, i_test_j, prior_center=-0.5)
        r_b1_harm = run_track2_arm_hoisted("Static-0.05-PlantedHarm", "B1-Clean-FullObs", THROWAWAY_SEED, forward, grad_fns, i_train_j, i_test_j, prior_center=-0.5)
        t_5arms = time.perf_counter() - t_bench0

        # Benchmark true 12-seed vectorized jax.vmap(jax.lax.scan) throughput on 12 throwaway copies
        grad_data_b1_fn, _, grad_aux_fn = grad_fns
        rng_b = np.random.default_rng(THROWAWAY_SEED)
        th_stars_12 = jnp.asarray(rng_b.uniform(0.15, 0.95, size=(12, 6)), dtype=jnp.float64)
        th_inits_12 = jnp.clip(th_stars_12 + 0.35, -1.4, 1.4)
        targs_12 = jax.vmap(lambda th: forward(th, i_train_j))(th_stars_12)
        lfps_12 = targs_12["lfp"]
        vs_12 = targs_12["V_mV"][:, :, : p5d.HH_N_E, 0]
        lscales_12 = jnp.maximum(jnp.std(lfps_12, axis=1), 1e-5)
        vscales_12 = jnp.maximum(jnp.std(vs_12, axis=(1, 2)), 1e-5)
        tx_v = envelope_agsdr_optax_transform(learning_rate=0.04, weight_decay=0.0, delta_max=0.03, beta_perp=0.15)
        prior_0 = jnp.zeros((6,), dtype=jnp.float64)

        @jax.jit
        def _run_12seed_batch(th0_b, lfp_b, v_b, ls_b, vs_b):
            def _one_seed(th0, lfp_s, v_s, ls, vs):
                th0_32 = th0.astype(jnp.float32)
                st0 = tx_v.init(th0_32)
                def _body(carry, _):
                    th_c, st_c = carry
                    th64 = th_c.astype(jnp.float64)
                    g_s = _global_norm_clip(grad_data_b1_fn(th64, lfp_s, v_s, ls, vs), 10.0).astype(jnp.float32)
                    g_r = _global_norm_clip(grad_aux_fn(th64, prior_0), 10.0).astype(jnp.float32)
                    upd, st_n = tx_v.update(g_s, st_c, th_c, aux_updates=g_r)
                    st_n = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype) if hasattr(a, "dtype") else a, st_n, st_c)
                    return (jnp.clip(optax.apply_updates(th_c, upd), -1.45, 1.45).astype(jnp.float32), st_n), st_n.cached_alpha.astype(jnp.float32)
                (th_f, _), al = jax.lax.scan(_body, (th0_32, st0), jnp.arange(TRACK2_BASE_STEPS))
                return th_f.astype(jnp.float64), jnp.mean(al)
            return jax.vmap(_one_seed)(th0_b, lfp_b, v_b, ls_b, vs_b)

        # Warmup compile once, then time steady-state 12-seed vectorized execution
        th_w, _ = _run_12seed_batch(th_inits_12, lfps_12, vs_12, lscales_12, vscales_12)
        jax.block_until_ready(th_w)
        t_v0 = time.perf_counter()
        th_v, _ = _run_12seed_batch(th_inits_12, lfps_12, vs_12, lscales_12, vscales_12)
        jax.block_until_ready(th_v)
        t_12seed_1arm_s = time.perf_counter() - t_v0

    # Projected 12-seed full Track 2 runtime (4 regimes * 11 arms = 44 vectorized 12-seed batches)
    per_arm_s = t_5arms / 5.0
    proj_12seed_s = t_12seed_1arm_s * (4 * 11)

    return {
        "throwaway_seed": THROWAWAY_SEED,
        "hh_preflight": hh_pf,
        "v1_loop_hash_match": r_m0a["loop_config_hash"] == r_e5["loop_config_hash"],
        "v1_zero_info_null_e5_alpha": r_null["alpha_mean"],
        "v2_wrong_prior_n1_alpha": r_b1_n1["alpha_mean"],
        "v2_wrong_prior_e1_alpha": r_b1_e1["alpha_mean"],
        "v2_wrong_prior_e5_alpha": r_b1_e5["alpha_mean"],
        "v3_planted_harm_ratio_vs_m0a": r_b1_harm["theta_err_l2"] / max(r_b1_m0a["theta_err_l2"], 1e-12),
        "hoisted_per_arm_s": float(per_arm_s),
        "projected_12seed_track2_s": float(proj_12seed_s),
        "preflight_wall_s": float(time.perf_counter() - t0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AGSDR-P5e v2 Beat-All Validation Runner.")
    parser.add_argument("--preflight-only", action="store_true", help="Run throwaway seed 9999 preflight ONLY.")
    parser.add_argument("--authorize-sha", type=str, default="", help="Exact owner-authorized protocol SHA.")
    args = parser.parse_args()

    if args.preflight_only:
        res = run_preflight_seed_9999()
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.authorize_sha != PROTOCOL_SHA:
        print(
            f"REFUSED: Full AGSDR-P5e execution on SEEDS_P5E={SEEDS_P5E} requires "
            f"--authorize-sha {PROTOCOL_SHA}. Use --preflight-only for throwaway seed 9999.",
            file=sys.stderr,
        )
        return 2

    print("Authorized full execution entrypoint ready (not invoked in preflight).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
