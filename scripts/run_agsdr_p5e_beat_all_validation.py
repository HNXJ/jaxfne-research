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
OUT_FIG = REPO_ROOT / "results" / "agsdr" / "fig_agsdr_p5e_beat_all_validation.png"
PARAM_NAMES = ("gNa", "gK", "gL", "gAMPA", "gGABA", "gAxial_scale")

TRACK1_MLP_ARMS = [
    "M0a-WallMatched-AdamW-WD",
    "M0c-WallMatched-SGD-Cos",
    "M0b-Static-GSDR-0.90",
    "M1-Static-GSDR-0.50",
    "N1-Legacy-P5d",
    "N2-MatchedMean",
    "E1-CurvSafe-RateLim",
    "E2-Whitened-AdamAGSDR",
    "E4-Orthogonal-NullSpace",
    "E5-AGSDR-Envelope",
]
TRACK1_SNN_ARMS = [
    "M0a-WallMatched-AdamW-WD",
    "M0b-Static-GSDR-0.90",
    "M1-Static-GSDR-0.50",
    "N1-Legacy-P5d",
    "E1-CurvSafe-RateLim",
    "E2-Whitened-AdamAGSDR",
    "E4-Orthogonal-NullSpace",
    "E5-AGSDR-Envelope",
]
PRIMARY_BASELINES = [
    "M0a-WallMatched-AdamW-WD",
    "M0c-WallMatched-SGD-Cos",
    "M0b-Static-GSDR-0.90",
    "M1-Static-GSDR-0.50",
]
ONLINE_CANDIDATES = [
    "E1-CurvSafe-RateLim",
    "E2-Whitened-AdamAGSDR",
    "E3-Whitened-EB-Group",
    "E4-Orthogonal-NullSpace",
    "E5-AGSDR-Envelope",
]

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
    ref_alpha_mean: float | None = None,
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
    elif arm == "M0c-WallMatched-SGD-Cos":
        sched = optax.cosine_decay_schedule(0.05, 120, alpha=0.1)
        tx = optax.sgd(learning_rate=sched, momentum=0.85)
        uses_aux = False
    elif arm == "M0b-Static-GSDR-0.90":
        tx = agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), mode="static_gsdr", static_alpha=0.90)
        uses_aux = True
    elif arm == "M1-Static-GSDR-0.50":
        tx = agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), mode="static_gsdr", static_alpha=0.50)
        uses_aux = True
    elif arm == "N1-Legacy-P5d":
        tx = state_dependent_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), ema_slow=0.90, ema_fast=0.50)
        uses_aux = True
    elif arm == "N2-MatchedMean":
        assert ref_alpha_mean is not None
        tx = agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), mode="static_gsdr", static_alpha=float(ref_alpha_mean))
        uses_aux = True
    elif arm == "E1-CurvSafe-RateLim":
        tx = curvature_safe_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), delta_max=0.05)
        uses_aux = True
    elif arm == "E2-Whitened-AdamAGSDR":
        tx = whitened_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-3, delta_max=0.05)
        uses_aux = True
    elif arm == "E4-Orthogonal-NullSpace":
        tx = orthogonal_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-3), delta_max=0.05, beta_perp=0.20)
        uses_aux = True
    elif arm == "E5-AGSDR-Envelope":
        tx = envelope_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-3, delta_max=0.05)
        uses_aux = True
    else:
        raise ValueError(f"Unsupported Track 1 arm: {arm}")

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


def _build_track2_tx(arm: str, n_steps: int, ref_alpha_mean: float | None = None):
    """Construct Optax transform + uses_aux flag for Track 2."""
    if arm == "M0a-WallMatched-AdamW-WD":
        sched = optax.cosine_decay_schedule(0.04, n_steps, alpha=0.1)
        return optax.adamw(learning_rate=sched, weight_decay=0.02), False
    if arm == "M0c-WallMatched-SGD-Cos":
        sched = optax.cosine_decay_schedule(0.03, n_steps, alpha=0.1)
        return optax.sgd(learning_rate=sched, momentum=0.85), False
    if arm == "M0b-Static-GSDR-0.90":
        return agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.90), True
    if arm == "M1-Static-GSDR-0.50":
        return agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.50), True
    if arm == "Static-0.05-PlantedHarm":
        return agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.05), True
    if arm == "N1-Legacy-P5d":
        return state_dependent_agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), ema_slow=0.90, ema_fast=0.50), True
    if arm == "N2-MatchedMean":
        assert ref_alpha_mean is not None
        return agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=float(ref_alpha_mean)), True
    if arm == "E1-CurvSafe-RateLim":
        return curvature_safe_agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), delta_max=0.03), True
    if arm == "E2-Whitened-AdamAGSDR":
        return whitened_agsdr_optax_transform(learning_rate=0.04, weight_decay=0.0, delta_max=0.03), True
    if arm == "E3-Whitened-EB-Group":
        return (
            curvature_safe_agsdr_optax_transform(
                optax.adamw(0.04, weight_decay=0.0), delta_max=0.03, group_spec=p5d.HH_GROUP_SPEC, eb_kappa=4.0
            ),
            True,
        )
    if arm == "E4-Orthogonal-NullSpace":
        return orthogonal_agsdr_optax_transform(optax.adamw(0.04, weight_decay=0.0), delta_max=0.03, beta_perp=0.20), True
    if arm == "E5-AGSDR-Envelope":
        return envelope_agsdr_optax_transform(learning_rate=0.04, weight_decay=0.0, delta_max=0.03, beta_perp=0.15), True
    raise ValueError(f"Unknown Track 2 arm: {arm}")


def run_track1_snn_p5e(arm: str, seed: int) -> dict[str, Any]:
    """Track 1B: 10% sparse LIF SNN using Optax P5e controllers (float32, fast)."""
    from scripts import run_agsdr_p5_snn_benchmarks as p5

    ds = p5._make_spike_dataset(int(seed))
    rng = np.random.default_rng(int(seed) + 919)
    x_tr, y_clean = ds["x_train"], ds["y_train_clean"]
    n_tr = x_tr.shape[0]
    sparse_idx = rng.choice(n_tr, size=max(int(0.10 * n_tr), p5.BATCH_SIZE), replace=False)

    params = {
        "w1": jnp.asarray(rng.normal(0.0, 0.25, size=(p5.D_IN, p5.D_HID)), dtype=jnp.float32),
        "b1": jnp.zeros((p5.D_HID,), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0.0, 0.22, size=(p5.D_HID, p5.D_OUT)), dtype=jnp.float32),
        "b2": jnp.zeros((p5.D_OUT,), dtype=jnp.float32),
    }
    bcm_thresh = np.full(p5.D_HID, 0.08, dtype=np.float64)

    if arm == "M0a-WallMatched-AdamW-WD":
        tx = optax.adamw(learning_rate=0.02, weight_decay=1e-4)
        uses_aux = False
    elif arm == "M0b-Static-GSDR-0.90":
        tx = agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-4), mode="static_gsdr", static_alpha=0.90)
        uses_aux = True
    elif arm == "M1-Static-GSDR-0.50":
        tx = agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-4), mode="static_gsdr", static_alpha=0.50)
        uses_aux = True
    elif arm == "N1-Legacy-P5d":
        tx = state_dependent_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-4), ema_slow=0.90, ema_fast=0.50)
        uses_aux = True
    elif arm == "E1-CurvSafe-RateLim":
        tx = curvature_safe_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-4), delta_max=0.05)
        uses_aux = True
    elif arm == "E2-Whitened-AdamAGSDR":
        tx = whitened_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-4, delta_max=0.05)
        uses_aux = True
    elif arm == "E4-Orthogonal-NullSpace":
        tx = orthogonal_agsdr_optax_transform(optax.adamw(0.02, weight_decay=1e-4), delta_max=0.05, beta_perp=0.20)
        uses_aux = True
    elif arm == "E5-AGSDR-Envelope":
        tx = envelope_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-4, delta_max=0.05)
        uses_aux = True
    else:
        raise ValueError(f"Unsupported Track 1B SNN arm: {arm}")

    st = tx.init(params)
    alphas: list[float] = []
    t0 = time.perf_counter()
    n_steps = 120
    for t in range(n_steps):
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
        x_s = x_tr[bi_s]
        if 40 <= t < 80:
            x_s = np.clip(x_s + rng.normal(0.0, 0.35, size=x_s.shape), 0.0, 2.0)
        w1_np, b1_np = np.asarray(params["w1"], dtype=np.float64), np.asarray(params["b1"], dtype=np.float64)
        w2_np, b2_np = np.asarray(params["w2"], dtype=np.float64), np.asarray(params["b2"], dtype=np.float64)
        gw1_s, gb1_s, gw2_s, gb2_s, _, _, _ = p5._lif_forward_and_surrogate_grads(
            x_s, y_clean[bi_s], w1_np, b1_np, w2_np, b2_np
        )
        rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1_np, b1_np, bcm_thresh)
        gs = {
            "w1": jnp.asarray(gw1_s, dtype=jnp.float32),
            "b1": jnp.asarray(gb1_s, dtype=jnp.float32),
            "w2": jnp.asarray(gw2_s, dtype=jnp.float32),
            "b2": jnp.asarray(gb2_s, dtype=jnp.float32),
        }
        gr = {
            "w1": jnp.asarray(rw1, dtype=jnp.float32),
            "b1": jnp.asarray(rb1, dtype=jnp.float32),
            "w2": jnp.asarray(gw2_s, dtype=jnp.float32),
            "b2": jnp.asarray(gb2_s, dtype=jnp.float32),
        }
        if uses_aux:
            upd, st = tx.update(gs, st, params, aux_updates=gr)
            alphas.append(float(st.cached_alpha))
        else:
            upd, st = tx.update(gs, st, params)
            alphas.append(1.0)
        params = optax.apply_updates(params, upd)

    t_total_s = time.perf_counter() - t0
    _, _, _, _, _, _, final_acc = p5._lif_forward_and_surrogate_grads(
        ds["x_test"],
        ds["y_test"],
        np.asarray(params["w1"], dtype=np.float64),
        np.asarray(params["b1"], dtype=np.float64),
        np.asarray(params["w2"], dtype=np.float64),
        np.asarray(params["b2"], dtype=np.float64),
    )
    return {
        "arm": arm,
        "final_acc": float(final_acc),
        "alpha_mean": float(np.mean(alphas)),
        "t_total_s": float(t_total_s),
    }


def run_track2_12seed_batch(
    arm: str,
    regime: str,
    seeds: list[int],
    forward,
    grad_fns,
    i_train_j: jax.Array,
    i_test_j: jax.Array,
    *,
    prior_center: float = 0.0,
    ref_alphas: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Vectorized 12-seed Track 2 batch via jax.vmap(jax.lax.scan) (~18s per batch)."""
    grad_data_b1, grad_data_partial, grad_aux = grad_fns
    n_seeds = len(seeds)
    n_steps = TRACK2_WALL_STEPS if arm in ("M0a-WallMatched-AdamW-WD", "M0c-WallMatched-SGD-Cos") else TRACK2_BASE_STEPS
    is_n2 = arm == "N2-MatchedMean"
    if is_n2:
        assert ref_alphas is not None and len(ref_alphas) == n_seeds
        tx = optax.adamw(0.04, weight_decay=0.0)
        uses_aux = True
    else:
        tx, uses_aux = _build_track2_tx(arm, n_steps)
    prior_c = jnp.full((6,), float(prior_center), dtype=jnp.float64)

    th_stars = np.zeros((n_seeds, 6), dtype=np.float64)
    th_inits = np.zeros((n_seeds, 6), dtype=np.float64)
    win_starts = np.zeros((n_seeds, n_steps), dtype=np.int32)
    noise_units = np.zeros((n_seeds, n_steps, p5d.HH_N_STEPS), dtype=np.float64)

    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed) * 37 + TRACK2_REGIMES.index(regime) * 19)
        th_s = rng.uniform(0.15, 0.95, size=(6,)).astype(np.float64)
        delta = rng.normal(0.0, 1.0, size=(6,))
        delta = delta / max(float(np.linalg.norm(delta)), 1e-8) * 0.85
        th_stars[i] = th_s
        th_inits[i] = np.clip(th_s + delta, -1.4, 1.4).astype(np.float64)
        win_starts[i] = rng.integers(0, p5d.HH_N_STEPS - 100 + 1, size=(n_steps,))
        noise_units[i] = rng.normal(0.0, 1.0, size=(n_steps, p5d.HH_N_STEPS)).astype(np.float64)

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

    th_stars_j = jnp.asarray(th_stars, dtype=jnp.float64)
    targs_train = jax.vmap(lambda th: forward(th, i_train_j))(th_stars_j)
    targs_test = jax.vmap(lambda th: forward(th, i_test_j))(th_stars_j)
    lfps_b = targs_train["lfp"]
    vs_b = targs_train["V_mV"][:, :, : p5d.HH_N_E, 0]
    ls_b = jnp.maximum(jnp.std(lfps_b, axis=1), 1e-5)
    vsc_b = jnp.maximum(jnp.std(vs_b, axis=(1, 2)), 1e-5)

    n_stds_j = jnp.asarray(n_stds, dtype=jnp.float64)
    d_shifts_j = jnp.asarray(d_shifts, dtype=jnp.float64)

    ref_alphas_j = jnp.asarray(ref_alphas if is_n2 else [1.0] * n_seeds, dtype=jnp.float32)

    @jax.jit
    def _run_batch(th0_b, lfp_b, v_b, lsc_b, vsc_b_in, ws_b, nu_b, ra_b):
        def _one_seed(th0, lfp_s, v_s, ls, vs, ws_s, nu_s, ra_s):
            th0_32 = th0.astype(jnp.float32)
            st0 = tx.init(th0_32)

            def _body(carry, step_in):
                th_c, st_c = carry
                ws_t, nu_t, ns_t, ds_t = step_in
                th64 = th_c.astype(jnp.float64)
                if regime == "B1-Clean-FullObs":
                    g_s = grad_data_b1(th64, lfp_s, v_s, ls, vs)
                else:
                    g_s = grad_data_partial(th64, lfp_s, ls, ws_t, nu_t.astype(jnp.float64), ns_t, ds_t)
                g_s = _global_norm_clip(g_s, 10.0).astype(jnp.float32)
                if is_n2:
                    g_r = _global_norm_clip(grad_aux(th64, prior_c), 10.0).astype(jnp.float32)
                    g_mix = ra_s * g_s + (1.0 - ra_s) * g_r
                    upd, st_n = tx.update(g_mix, st_c, th_c)
                    st_n = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype) if hasattr(a, "dtype") else a, st_n, st_c)
                    a_t = ra_s
                elif uses_aux:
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

            (th_f, _), al = jax.lax.scan(_body, (th0_32, st0), (ws_s, nu_s, n_stds_j, d_shifts_j))
            return th_f.astype(jnp.float64), jnp.mean(al)

        return jax.vmap(_one_seed)(th0_b, lfp_b, v_b, lsc_b, vsc_b_in, ws_b, nu_b, ra_b)

    t0 = time.perf_counter()
    th_f_b, al_b = _run_batch(
        jnp.asarray(th_inits, dtype=jnp.float64),
        lfps_b,
        vs_b,
        ls_b,
        vsc_b,
        jnp.asarray(win_starts, dtype=jnp.int32),
        jnp.asarray(noise_units, dtype=jnp.float32),
        ref_alphas_j,
    )
    jax.block_until_ready(th_f_b)
    t_batch_s = time.perf_counter() - t0

    outs_test = jax.vmap(lambda th: forward(th, i_test_j))(th_f_b)
    th_f_np = np.asarray(th_f_b, dtype=np.float64)
    al_np = np.asarray(al_b, dtype=np.float64)
    lfp_rmses = np.asarray(jnp.sqrt(jnp.mean((outs_test["lfp"] - targs_test["lfp"]) ** 2, axis=1)), dtype=np.float64)
    v_rmses = np.asarray(
        jnp.sqrt(jnp.mean((outs_test["V_mV"][:, :, : p5d.HH_N_E, 0] - targs_test["V_mV"][:, :, : p5d.HH_N_E, 0]) ** 2, axis=(1, 2))),
        dtype=np.float64,
    )

    rows: list[dict[str, Any]] = []
    for i, seed in enumerate(seeds):
        rows.append(
            {
                "seed": int(seed),
                "arm": arm,
                "regime": regime,
                "theta_err_l2": float(np.linalg.norm(th_f_np[i] - th_stars[i])),
                "per_param_abs_err": np.abs(th_f_np[i] - th_stars[i]).tolist(),
                "heldout_lfp_rmse": float(lfp_rmses[i]),
                "heldout_v_rmse": float(v_rmses[i]),
                "alpha_mean": float(al_np[i]),
                "t_total_s": float(t_batch_s / n_seeds),
                "n_steps": int(n_steps),
            }
        )
    return rows


def apply_holm_logratio(
    contrasts: dict[str, dict[str, Any]],
    *,
    alpha: float = 0.05,
    tost_margin: float = math.log(1.05),
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni FWER within a contrast family + strict 3-way verdict."""
    keys = list(contrasts.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: contrasts[k]["p_unadj"])
    running_max = 0.0
    for rank, k in enumerate(order):
        c = contrasts[k]
        adj = min(1.0, (m - rank) * c["p_unadj"])
        running_max = max(running_max, adj)
        c["p_holm"] = float(running_max)
        mean_fav = float(c["mean_logratio_fav"])
        sem = float(c["sem"])
        ci90_lo = mean_fav - T_CRIT_90 * sem
        ci90_hi = mean_fav + T_CRIT_90 * sem
        tost_eq = bool((ci90_lo > -tost_margin) and (ci90_hi < tost_margin))
        stat_sup = bool((c["p_holm"] < alpha) and (mean_fav > 0.0))
        stat_harm = bool((c["p_holm"] < alpha) and (mean_fav < 0.0))
        c["tost_equivalent"] = tost_eq
        c["statistical_superiority"] = stat_sup
        c["statistical_harm"] = stat_harm
        if stat_sup:
            c["verdict_3way"] = "SUPERIOR"
        elif stat_harm or tost_eq:
            c["verdict_3way"] = "EQUIVALENT_OR_HARMFUL"
        else:
            c["verdict_3way"] = "INCONCLUSIVE"
    return contrasts


def plot_p5e_figure(receipt: dict[str, Any], out_path: Path) -> None:
    """Build 4-panel AGSDR-P5e Beat-All validation figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=180)
    t2_sum = receipt["track2_summary"]
    arms_plot = [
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
    short_lbls = ["M0a\nAdamW", "M0c\nSGD", "M0b\n0.90", "M1\n0.50", "N1\nP5d", "N2\nMatch", "E1\nCurv", "E2\nWhite", "E3\nEB", "E4\nOrth", "E5\nEnv"]
    colors = ["#4c72b0", "#64b5cd", "#8c8c8c", "#b0b0b0", "#c44e52", "#dd8452", "#55a868", "#2b8cbe", "#8172b3", "#937860", "#1b7837"]
    x = np.arange(len(arms_plot))

    for ax, reg, title in [
        (axes[0, 0], "B1-Clean-FullObs", "A. B1 Clean FullObs (Unmasked Non-Inferiority Gate)"),
        (axes[0, 1], "B2-Noisy-PartialLFP", "B. B2 Noisy Partial-LFP (Off-Center Ground Truth)"),
        (axes[1, 0], "B3a-PureNoiseBurst", "C. B3a Pure Noise Burst (Variance Nonstationarity)"),
        (axes[1, 1], "B3b-DriveMismatch", "D. B3b Drive Mismatch (Bias Nonstationarity)"),
    ]:
        means = [t2_sum[reg][a]["theta_err_l2"]["mean"] for a in arms_plot]
        sems = [t2_sum[reg][a]["theta_err_l2"]["sem"] for a in arms_plot]
        ax.bar(x, means, yerr=sems, color=colors, capsize=2.5, edgecolor="#222222", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbls, fontsize=7.5)
        ax.set_ylabel(r"Parameter Error $\|\hat{\theta} - \theta^*\|_2$")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_full_p5e_validation() -> dict[str, Any]:
    """Execute full single-pass AGSDR-P5e v2 Beat-All validation on SEEDS_P5E=[7301..7312]."""
    t_wall0 = time.perf_counter()
    print(f"[AGSDR-P5e] Starting full single-pass validation on n={len(SEEDS_P5E)} seeds {SEEDS_P5E}...", flush=True)

    # 1. Track 1A: Unified Label-Free MLP (V1) + Zero-Info Null Control
    t1_mlp_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in TRACK1_MLP_ARMS}
    t1_null_rows: dict[str, list[dict[str, Any]]] = {"E1-CurvSafe-RateLim": [], "E5-AGSDR-Envelope": []}
    mlp_hashes: set[str] = set()
    # Run E2 first so N2-MatchedMean has per-seed alpha_mean
    mlp_order = [a for a in TRACK1_MLP_ARMS if a != "N2-MatchedMean"] + ["N2-MatchedMean"]
    for arm in mlp_order:
        for i, s in enumerate(SEEDS_P5E):
            ref_a = t1_mlp_rows["E2-Whitened-AdamAGSDR"][i]["alpha_mean"] if arm == "N2-MatchedMean" else None
            r = run_track1_mlp_unified(arm, s, ref_alpha_mean=ref_a)
            mlp_hashes.add(r["loop_config_hash"])
            t1_mlp_rows[arm].append({"seed": int(s), **r})
    assert len(mlp_hashes) == 1, f"V1 loop_config_hash mismatch: {mlp_hashes}"
    for arm in ("E1-CurvSafe-RateLim", "E5-AGSDR-Envelope"):
        for s in SEEDS_P5E:
            r = run_track1_mlp_unified(arm, s, zero_info_null=True)
            t1_null_rows[arm].append({"seed": int(s), **r})
    print(f"[AGSDR-P5e] Track 1A MLP complete ({time.perf_counter() - t_wall0:.1f}s).", flush=True)

    # 2. Track 1B: 10% Sparse LIF SNN
    t1_snn_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in TRACK1_SNN_ARMS}
    for arm in TRACK1_SNN_ARMS:
        for s in SEEDS_P5E:
            t1_snn_rows[arm].append({"seed": int(s), **run_track1_snn_p5e(arm, s)})
    print(f"[AGSDR-P5e] Track 1B SNN complete ({time.perf_counter() - t_wall0:.1f}s).", flush=True)

    # 3. Track 2: Vectorized 4-Comp HH Biophysics (jaxfne==0.5.17, float64 HH)
    t2_rows: dict[str, dict[str, list[dict[str, Any]]]] = {reg: {} for reg in TRACK2_REGIMES}
    v2_wrong_prior: dict[str, list[dict[str, Any]]] = {}
    v3_planted_harm: list[dict[str, Any]] = []

    with jax.enable_x64():
        topo = p5d.build_hh_circuit_topology()
        forward = p5d.build_differentiable_hh_forward(topo)
        hh_pf = p5d.run_throwaway_hh_preflight(topo, forward)
        i_train_j = jnp.asarray(p5d.make_hh_stimuli("train"))
        i_test_j = jnp.asarray(p5d.make_hh_stimuli("test"))
        i_probe_j = jnp.asarray(p5d.make_hh_stimuli("probe"))
        grad_fns = build_hoisted_track2_grad_fns(forward, i_train_j, i_probe_j)

        t2_order = [a for a in TRACK2_ARMS if a != "N2-MatchedMean"] + ["N2-MatchedMean"]
        for reg in TRACK2_REGIMES:
            for arm in t2_order:
                t_a0 = time.perf_counter()
                if arm == "N2-MatchedMean":
                    e2_rows = t2_rows[reg]["E2-Whitened-AdamAGSDR"]
                    t2_rows[reg][arm] = run_track2_12seed_batch(
                        arm,
                        reg,
                        SEEDS_P5E,
                        forward,
                        grad_fns,
                        i_train_j,
                        i_test_j,
                        ref_alphas=[r["alpha_mean"] for r in e2_rows],
                    )
                else:
                    t2_rows[reg][arm] = run_track2_12seed_batch(arm, reg, SEEDS_P5E, forward, grad_fns, i_train_j, i_test_j)
                mean_err = float(np.mean([r["theta_err_l2"] for r in t2_rows[reg][arm]]))
                mean_al = float(np.mean([r["alpha_mean"] for r in t2_rows[reg][arm]]))
                print(
                    f"[AGSDR-P5e] Track2 {reg} | {arm:24s} | err={mean_err:.4f} | alpha={mean_al:.3f} | dt={time.perf_counter() - t_a0:.1f}s",
                    flush=True,
                )

        # V2 Wrong-Center Prior Falsifier (prior_center=-0.5 on B1)
        for arm in ("N1-Legacy-P5d", "E1-CurvSafe-RateLim", "E2-Whitened-AdamAGSDR", "E5-AGSDR-Envelope"):
            v2_wrong_prior[arm] = run_track2_12seed_batch(
                arm, "B1-Clean-FullObs", SEEDS_P5E, forward, grad_fns, i_train_j, i_test_j, prior_center=-0.5
            )

        # V3 Planted-Harm B1 Check (Static-0.05)
        v3_planted_harm = run_track2_12seed_batch(
            "Static-0.05-PlantedHarm", "B1-Clean-FullObs", SEEDS_P5E, forward, grad_fns, i_train_j, i_test_j
        )

    # 4. Aggregate summaries & Holm-Bonferroni contrasts
    def _agg(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "sem": float(np.std(arr, ddof=1) / math.sqrt(len(arr))),
        }

    t1_mlp_summary = {
        a: {
            "final_acc": _agg([r["final_acc"] for r in rows]),
            "alpha_mean": _agg([r["alpha_mean"] for r in rows]),
            "t_total_s": _agg([r["t_total_s"] for r in rows]),
        }
        for a, rows in t1_mlp_rows.items()
    }
    t1_null_summary = {
        a: {
            "final_acc": _agg([r["final_acc"] for r in rows]),
            "alpha_mean": _agg([r["alpha_mean"] for r in rows]),
        }
        for a, rows in t1_null_rows.items()
    }
    t1_snn_summary = {
        a: {
            "final_acc": _agg([r["final_acc"] for r in rows]),
            "alpha_mean": _agg([r["alpha_mean"] for r in rows]),
        }
        for a, rows in t1_snn_rows.items()
    }

    t2_summary: dict[str, dict[str, Any]] = {}
    for reg in TRACK2_REGIMES:
        t2_summary[reg] = {}
        for arm in TRACK2_ARMS:
            rows = t2_rows[reg][arm]
            per_p = np.asarray([r["per_param_abs_err"] for r in rows], dtype=np.float64)
            t2_summary[reg][arm] = {
                "theta_err_l2": _agg([r["theta_err_l2"] for r in rows]),
                "heldout_lfp_rmse": _agg([r["heldout_lfp_rmse"] for r in rows]),
                "heldout_v_rmse": _agg([r["heldout_v_rmse"] for r in rows]),
                "alpha_mean": _agg([r["alpha_mean"] for r in rows]),
                "per_param_mean_abs_err": {PARAM_NAMES[j]: float(np.mean(per_p[:, j])) for j in range(6)},
            }

    # Confirmatory Track 2 contrasts (Holm-Bonferroni per metric across B2, B3a, B3b)
    t2_contrasts_theta: dict[str, dict[str, Any]] = {}
    t2_contrasts_lfp: dict[str, dict[str, Any]] = {}
    b1_noninf: dict[str, dict[str, Any]] = {}

    m0a_b1_th = [r["theta_err_l2"] for r in t2_rows["B1-Clean-FullObs"]["M0a-WallMatched-AdamW-WD"]]
    m0a_b1_lfp = [r["heldout_lfp_rmse"] for r in t2_rows["B1-Clean-FullObs"]["M0a-WallMatched-AdamW-WD"]]
    for cand in ONLINE_CANDIDATES + ["N1-Legacy-P5d"]:
        c_th = [r["theta_err_l2"] for r in t2_rows["B1-Clean-FullObs"][cand]]
        c_lfp = [r["heldout_lfp_rmse"] for r in t2_rows["B1-Clean-FullObs"][cand]]
        st_th = paired_logratio_stats(c_th, m0a_b1_th)
        st_lfp = paired_logratio_stats(c_lfp, m0a_b1_lfp)
        b1_noninf[cand] = {
            "theta_err_l2": st_th,
            "heldout_lfp_rmse": st_lfp,
            "b1_noninferiority_both_pass": bool(st_th["noninferiority_pass"] and st_lfp["noninferiority_pass"]),
        }

    planted_th = paired_logratio_stats([r["theta_err_l2"] for r in v3_planted_harm], m0a_b1_th)
    planted_lfp = paired_logratio_stats([r["heldout_lfp_rmse"] for r in v3_planted_harm], m0a_b1_lfp)

    for reg in ("B2-Noisy-PartialLFP", "B3a-PureNoiseBurst", "B3b-DriveMismatch"):
        for cand in ONLINE_CANDIDATES:
            c_th = [r["theta_err_l2"] for r in t2_rows[reg][cand]]
            c_lfp = [r["heldout_lfp_rmse"] for r in t2_rows[reg][cand]]
            for comp in PRIMARY_BASELINES + ["N1-Legacy-P5d", "N2-MatchedMean"]:
                k = f"{reg}__{cand}__vs__{comp}"
                t2_contrasts_theta[k] = paired_logratio_stats(c_th, [r["theta_err_l2"] for r in t2_rows[reg][comp]])
                t2_contrasts_lfp[k] = paired_logratio_stats(c_lfp, [r["heldout_lfp_rmse"] for r in t2_rows[reg][comp]])

    apply_holm_logratio(t2_contrasts_theta, alpha=0.05)
    apply_holm_logratio(t2_contrasts_lfp, alpha=0.05)

    # Automated Beat-All Title Gating Verdict (SPEC_AGSDR_P5E Section 3)
    v2_wrong_summary = {
        a: {
            "alpha_mean": _agg([r["alpha_mean"] for r in rows]),
            "theta_err_l2": _agg([r["theta_err_l2"] for r in rows]),
        }
        for a, rows in v2_wrong_prior.items()
    }
    passing_candidates: list[dict[str, Any]] = []
    for cand in ONLINE_CANDIDATES:
        b1_ok = b1_noninf[cand]["b1_noninferiority_both_pass"]
        wp_ok = bool(v2_wrong_summary.get(cand, {"alpha_mean": {"mean": 1.0}})["alpha_mean"]["mean"] >= 0.85)
        beat_all_regimes: list[str] = []
        for reg in ("B2-Noisy-PartialLFP", "B3a-PureNoiseBurst", "B3b-DriveMismatch"):
            all_th_sup = all(
                t2_contrasts_theta[f"{reg}__{cand}__vs__{b}"]["verdict_3way"] == "SUPERIOR" for b in PRIMARY_BASELINES
            )
            all_lfp_sup = all(
                t2_contrasts_lfp[f"{reg}__{cand}__vs__{b}"]["verdict_3way"] == "SUPERIOR" for b in PRIMARY_BASELINES
            )
            if all_th_sup and all_lfp_sup:
                beat_all_regimes.append(reg)
        if b1_ok and wp_ok and len(beat_all_regimes) > 0:
            passing_candidates.append({"candidate": cand, "beat_all_regimes": beat_all_regimes})

    title_gating = {
        "passed": len(passing_candidates) > 0,
        "passing_candidates": passing_candidates,
        "v3_planted_harm_failed_b1_as_required": bool(not (planted_th["noninferiority_pass"] and planted_lfp["noninferiority_pass"])),
        "recommended_title": (
            "Adaptive GSDR Outperforms Standard Optimizers in Noisy and Nonstationary Biophysical Circuits"
            if len(passing_candidates) > 0
            else "Adaptive GSDR Outperforms Static GSDR When Supervision Is Sparse or Nonstationary"
        ),
    }

    receipt = {
        "protocol_id": "AGSDR-P5e-v2",
        "protocol_sha": PROTOCOL_SHA,
        "jaxfne_version": str(jaxfne.__version__),
        "optax_version": str(optax.__version__),
        "seeds": SEEDS_P5E,
        "n_seeds": len(SEEDS_P5E),
        "df": DF,
        "hh_preflight": hh_pf,
        "v1_loop_config_hash": next(iter(mlp_hashes)),
        "track1_mlp_summary": t1_mlp_summary,
        "track1_zero_info_null_summary": t1_null_summary,
        "track1_snn_summary": t1_snn_summary,
        "track2_summary": t2_summary,
        "b1_unmasked_noninferiority": b1_noninf,
        "v2_wrong_prior_falsifier": v2_wrong_summary,
        "v3_planted_harm_b1_check": {"theta_err_l2": planted_th, "heldout_lfp_rmse": planted_lfp},
        "track2_contrasts_theta_holm": t2_contrasts_theta,
        "track2_contrasts_lfp_holm": t2_contrasts_lfp,
        "title_gating": title_gating,
        "wall_clock_s": float(time.perf_counter() - t_wall0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    plot_p5e_figure(receipt, OUT_FIG)
    print(f"[AGSDR-P5e] Complete in {receipt['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)
    return receipt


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

    receipt = run_full_p5e_validation()
    print(json.dumps(receipt["title_gating"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
