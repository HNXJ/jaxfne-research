"""AGSDR-P5c (v2): Mechanistic Identification of Endogenous Oscillatory Mixing.

Authorized at protocol revision: 493aaf765909fdea213223ff06bd2d5dc122aeda
Pinned execution authority: jaxfne==0.5.17 + optax==0.2.9 (/home/hamm/.venvs/jaxfne/bin/python)

Frozen design:
- 9 arms (all is_oracle=false): M0a, M0b, M1, M2, M3, M4, M5, M6, M7
- n=12 paired seeds: SEEDS_P5C = [7101..7112] (df=11; disjoint from [7001..7008] & locked 2026)
- Tasks: 10% sparse LIF SNN (24->48->6) & non-saturated Optax JIT MLP (16->24->4)
- Perturbations: Nominal, P1 (+pi/2 phase jump at t=90), P2 (2.5x noise burst t in [60, 120])
- Single-pass execution; zero post-outcome retuning or seed extension.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxfne
import matplotlib
import numpy as np
from jaxfne.emitters_adex import AdExParams, adex_step, make_adex_params, simulate_adex
from scipy.stats import t as student_t

try:
    import optax
except ImportError:  # pragma: no cover
    optax = None  # type: ignore[assignment]

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if optax is not None:
    from jomission.agsdr_optax import oscillatory_agsdr_optax_transform
else:  # pragma: no cover
    oscillatory_agsdr_optax_transform = None  # type: ignore[assignment]

from jomission.agsdr_theory import AdaptiveOscillatoryController, NestedOptimizer
from scripts import run_agsdr_p5_snn_benchmarks as p5
from scripts.run_agsdr_p5b_endogenous_ei import compute_plv_from_phase

PROTOCOL_SHA = "493aaf765909fdea213223ff06bd2d5dc122aeda"
SEEDS_P5C = [7101, 7102, 7103, 7104, 7105, 7106, 7107, 7108, 7109, 7110, 7111, 7112]
DF = len(SEEDS_P5C) - 1  # 11
T_CRIT_95 = float(student_t.ppf(0.975, DF))
T_CRIT_90 = float(student_t.ppf(0.95, DF))

N_STEPS = 180
CIRC_SHIFT_LAG = 90  # frozen T/2 in [T/4, 3T/4]
MLP_NOISE_STD = 1.70  # calibrated on throwaway seed 9999 so M0a sits in 75-88%
FB_GAIN_PA = 20.0  # bounded live closed-loop feedback gain inside T27b margin

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_p5c_mechanistic_identification_v1.json"
OUT_FIG = REPO_ROOT / "results" / "agsdr" / "fig_agsdr_p5c_mechanistic_identification.png"

ARM_META: dict[str, dict[str, Any]] = {
    "M0a-Supervised-AdamW": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M0b-Static-GSDR-0.90": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M1-Constant-Nominal": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M2-Constant-RealizedMean": {"is_oracle": False, "causal_class": "EX_POST_MECHANISTIC_CONTROL", "causally_deployable": False},
    "M3-Shuffled-Endog": {"is_oracle": False, "causal_class": "EX_POST_MECHANISTIC_CONTROL", "causally_deployable": False},
    "M4-CircularShift-Endog": {"is_oracle": False, "causal_class": "EX_POST_MECHANISTIC_CONTROL", "causally_deployable": False},
    "M5-Endog-OpenLoop": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M6-Endog-ClosedLoop": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M7-ClosedLoop-Replay": {"is_oracle": False, "causal_class": "EX_POST_MECHANISTIC_CONTROL", "causally_deployable": False},
}


class CausalEIPhaseTracker:
    """Strictly causal step-by-step endogenous phase tracker (zero future leakage)."""

    def __init__(self, dt_bin_ms: float = 5.0, tau_fast_ms: float = 5.0, tau_slow_ms: float = 120.0) -> None:
        self.a_f = 1.0 - math.exp(-dt_bin_ms / tau_fast_ms)
        self.a_s = 1.0 - math.exp(-dt_bin_ms / tau_slow_ms)
        self.initialized = False
        self.ef = 0.0
        self.es = 0.0
        self.if_ = 0.0
        self.is_ = 0.0
        self.ve = 1e-4
        self.vi = 1e-4

    def step(self, r_e: float, r_i: float) -> tuple[float, float, float]:
        re = float(r_e)
        ri = float(r_i)
        if not self.initialized:
            self.ef = self.es = re
            self.if_ = self.is_ = ri
            self.initialized = True
        self.ef = (1.0 - self.a_f) * self.ef + self.a_f * re
        self.es = (1.0 - self.a_s) * self.es + self.a_s * re
        self.if_ = (1.0 - self.a_f) * self.if_ + self.a_f * ri
        self.is_ = (1.0 - self.a_s) * self.is_ + self.a_s * ri
        de = self.ef - self.es
        di = self.if_ - self.is_
        self.ve = (1.0 - self.a_s) * self.ve + self.a_s * (de * de)
        self.vi = (1.0 - self.a_s) * self.vi + self.a_s * (di * di)
        xe = de / math.sqrt(max(self.ve, 1e-8))
        xi = di / math.sqrt(max(self.vi, 1e-8))
        return xe, xi, math.atan2(xi, xe)


def build_ping_network_spec(seed: int, n_e: int = 80, n_i: int = 20, dt_ms: float = 0.2, t_total_ms: float = 2500.0) -> dict[str, Any]:
    """Deterministic E-I PING network specification matching P5b (`jaxfne==0.5.17`)."""
    n_tot = n_e + n_i
    n_steps = int(round(t_total_ms / dt_ms))
    rng = np.random.default_rng(int(seed))
    params = make_adex_params(["E"] * n_e + ["PV"] * n_i)

    pre_list: list[int] = []
    post_list: list[int] = []
    w_list: list[float] = []
    rec_list: list[int] = []
    del_list: list[int] = []

    for i in range(n_e):
        for j in rng.choice(np.arange(n_e, n_tot), size=max(1, int(0.60 * n_i)), replace=False):
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(2.8)
            rec_list.append(0)
            del_list.append(6)
    for i in range(n_e, n_tot):
        for j in rng.choice(np.arange(0, n_e), size=max(1, int(0.60 * n_e)), replace=False):
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(3.8)
            rec_list.append(1)
            del_list.append(8)
    for i in range(n_e, n_tot):
        pool = [j for j in range(n_e, n_tot) if j != i]
        for j in rng.choice(pool, size=max(1, int(0.30 * len(pool))), replace=False):
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(1.2)
            rec_list.append(1)
            del_list.append(6)
    for i in range(n_e):
        pool = [j for j in range(n_e) if j != i]
        for j in rng.choice(pool, size=max(1, int(0.10 * len(pool))), replace=False):
            pre_list.append(i)
            post_list.append(int(j))
            w_list.append(0.35)
            rec_list.append(0)
            del_list.append(6)

    i_ext = np.zeros((n_steps, n_tot), dtype=np.float32)
    i_ext[:, :n_e] = (510.0 + rng.normal(0.0, 30.0, size=(n_steps, n_e))).astype(np.float32)
    i_ext[:, n_e:] = (90.0 + rng.normal(0.0, 30.0, size=(n_steps, n_i))).astype(np.float32)

    return {
        "n_e": n_e,
        "n_i": n_i,
        "n_tot": n_tot,
        "dt_ms": dt_ms,
        "n_steps": n_steps,
        "params": params,
        "edge_pre": np.asarray(pre_list, dtype=np.int32),
        "edge_post": np.asarray(post_list, dtype=np.int32),
        "edge_weight_nS": np.asarray(w_list, dtype=np.float32),
        "edge_receptor": np.asarray(rec_list, dtype=np.int32),
        "edge_delay_steps": np.asarray(del_list, dtype=np.int32),
        "i_ext_pA": i_ext,
    }


def make_stepped_adex_stepper(spec: dict[str, Any]):
    """Build a JIT-compiled `jaxfne.emitters_adex.adex_step` bin stepper for live M6 coupling."""
    n_tot = int(spec["n_tot"])
    dt_ms = float(spec["dt_ms"])
    params: AdExParams = spec["params"]
    pre = jnp.asarray(spec["edge_pre"], dtype=jnp.int32)
    post = jnp.asarray(spec["edge_post"], dtype=jnp.int32)
    w_ns = jnp.asarray(spec["edge_weight_nS"], dtype=jnp.float32)
    rec = jnp.asarray(spec["edge_receptor"], dtype=jnp.int32)
    dly = jnp.asarray(spec["edge_delay_steps"], dtype=jnp.int32)
    max_d = int(np.max(spec["edge_delay_steps"]))
    ring_len = max_d + 1
    e_rev = jnp.asarray([0.0, -80.0], dtype=jnp.float32)
    decay = jnp.asarray([math.exp(-dt_ms / 2.0), math.exp(-dt_ms / 8.0)], dtype=jnp.float32)

    def init_state():
        v0 = jnp.asarray(params.EL_mV, dtype=jnp.float32)
        w0 = jnp.zeros((n_tot,), dtype=jnp.float32)
        ref0 = jnp.zeros((n_tot,), dtype=jnp.int32)
        g0 = jnp.zeros((2, n_tot), dtype=jnp.float32)
        ring0 = jnp.zeros((ring_len, n_tot), dtype=jnp.bool_)
        ptr0 = jnp.asarray(0, dtype=jnp.int32)
        return (v0, w0, ref0, g0, ring0, ptr0)

    @jax.jit
    def advance_steps(state, i_ext_chunk: jax.Array, fb_pA: jax.Array):
        def _body(carry, i_t):
            v, w, ref, g, ring, ptr = carry
            # Deliver delayed spikes into conductance g (matches jaxfne simulate_adex decay="exp")
            src_slot = (ptr - dly) % ring_len
            arrived = ring[src_slot, pre].astype(jnp.float32) * w_ns
            g_add0 = jnp.zeros((n_tot,), dtype=jnp.float32).at[post].add(jnp.where(rec == 0, arrived, 0.0))
            g_add1 = jnp.zeros((n_tot,), dtype=jnp.float32).at[post].add(jnp.where(rec == 1, arrived, 0.0))
            g_dec = g * decay[:, None] + jnp.stack([g_add0, g_add1], axis=0)
            i_syn = jnp.sum(g_dec * (e_rev[:, None] - v[None, :]), axis=0)
            (v_n, w_n, ref_n), spk = adex_step((v, w, ref), i_t + fb_pA + i_syn, params, dt_ms)
            ring_n = ring.at[ptr].set(spk)
            ptr_n = (ptr + 1) % ring_len
            return (v_n, w_n, ref_n, g_dec, ring_n, ptr_n), spk

        return jax.lax.scan(_body, state, i_ext_chunk)

    return init_state, advance_steps


def run_openloop_adex_trace(spec: dict[str, Any], burn_steps: int = 2500, bin_steps: int = 25) -> dict[str, Any]:
    """Run full 2.5 s open-loop PING trace via `jaxfne==0.5.17` `simulate_adex` and time it."""
    t0 = time.perf_counter()
    out = simulate_adex(
        params=spec["params"],
        I_ext_pA=jnp.asarray(spec["i_ext_pA"]),
        dt_ms=spec["dt_ms"],
        n_steps=spec["n_steps"],
        decay="exp",
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=spec["edge_weight_nS"],
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=spec["edge_delay_steps"],
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 8.0),
        record_v=False,
    )
    spikes = np.asarray(out["spikes"], dtype=np.float64)[burn_steps:]
    t_adex_s = time.perf_counter() - t0
    n_e, n_i = int(spec["n_e"]), int(spec["n_i"])
    bin_s = bin_steps * spec["dt_ms"] * 1e-3
    n_bins = spikes.shape[0] // bin_steps
    sp_b = spikes[: n_bins * bin_steps].reshape(n_bins, bin_steps, n_e + n_i)
    r_e = np.sum(sp_b[:, :, :n_e], axis=(1, 2)) / (n_e * bin_s)
    r_i = np.sum(sp_b[:, :, n_e:], axis=(1, 2)) / (n_i * bin_s)
    tracker = CausalEIPhaseTracker(dt_bin_ms=bin_steps * spec["dt_ms"])
    xe = np.zeros(n_bins, dtype=np.float64)
    xi = np.zeros(n_bins, dtype=np.float64)
    th = np.zeros(n_bins, dtype=np.float64)
    for k in range(n_bins):
        xe[k], xi[k], th[k] = tracker.step(r_e[k], r_i[k])
    plv, dom_f = compute_plv_from_phase(th, dt_bin_s=bin_s)
    return {
        "r_e": r_e,
        "r_i": r_i,
        "x_e": xe,
        "x_i": xi,
        "theta": th,
        "plv_r": plv,
        "dom_freq_hz": dom_f,
        "t_adex_s": float(t_adex_s),
    }


def _perturbation_state(pert: str, t: int, xe_val: float) -> tuple[float, float]:
    """Return (mod_signal, noise_mult) for frozen perturbations Nominal / P1 / P2."""
    mod = float(np.clip(xe_val, -2.0, 2.0) / 2.0)
    noise_mult = 1.0
    if pert == "P1" and t >= 90:
        # Sudden +pi/2 phase shift in sensory excitability
        mod = -mod
    elif pert == "P2" and 60 <= t < 120:
        # Transient 2.5x sensory gradient noise burst
        noise_mult = 2.5
    return mod, noise_mult


def _compute_moments(alphas: np.ndarray) -> dict[str, float]:
    a = np.asarray(alphas, dtype=np.float64)
    mean = float(np.mean(a))
    std = float(np.std(a))
    if std > 1e-12:
        skew = float(np.mean(((a - mean) / std) ** 3))
        lag1 = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if len(a) > 2 else 0.0
    else:
        skew = 0.0
        lag1 = 0.0
    return {"alpha_mean": mean, "alpha_std": std, "alpha_skew": skew, "alpha_lag1_autocorr": lag1}


def _run_mlp_arm(
    arm: str,
    pert: str,
    seed: int,
    spec: dict[str, Any],
    ol_trace: dict[str, Any],
    *,
    ref_alphas: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one arm on the non-saturated Optax JIT MLP task."""
    rng = np.random.default_rng(int(seed) + 313)
    d_in, d_hid, d_out = 16, 24, 4
    n_tr, n_te = 240, 160
    centers = rng.normal(0.0, 1.0, size=(d_out, d_in))
    y_tr = rng.integers(0, d_out, size=n_tr)
    y_te = rng.integers(0, d_out, size=n_te)
    x_tr = (centers[y_tr] + rng.normal(0.0, MLP_NOISE_STD, size=(n_tr, d_in))).astype(np.float32)
    x_te = (centers[y_te] + rng.normal(0.0, MLP_NOISE_STD, size=(n_te, d_in))).astype(np.float32)

    key = jax.random.PRNGKey(int(seed))
    k1, k2 = jax.random.split(key)
    params = {
        "w1": jax.random.normal(k1, (d_in, d_hid), dtype=jnp.float32) * 0.25,
        "b1": jnp.zeros((d_hid,), dtype=jnp.float32),
        "w2": jax.random.normal(k2, (d_hid, d_out), dtype=jnp.float32) * 0.25,
        "b2": jnp.zeros((d_out,), dtype=jnp.float32),
    }

    alpha_0, amp = 0.65, 0.25
    tx = oscillatory_agsdr_optax_transform(
        optax.adamw(0.02, weight_decay=1e-4), alpha_0=alpha_0, max_amp=amp, ema_decay=0.85
    )
    opt_state = tx.init(params)

    def _loss_fn(p, xb, yb):
        h = jnp.tanh(xb @ p["w1"] + p["b1"])
        logits = h @ p["w2"] + p["b2"]
        logp = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.mean(logp[jnp.arange(yb.shape[0]), yb])

    grad_fn = jax.jit(jax.grad(_loss_fn))

    @jax.jit
    def _eval_acc(p, x, y):
        h = jnp.tanh(x @ p["w1"] + p["b1"])
        logits = h @ p["w2"] + p["b2"]
        return jnp.mean(jnp.argmax(logits, axis=-1) == y)

    @jax.jit
    def _opt_step_osc(p, st, g_s, g_r, osc_phase):
        upd, st_n = tx.update(g_s, st, p, aux_updates=g_r, osc_phase=osc_phase)
        return optax.apply_updates(p, upd), st_n

    @jax.jit
    def _opt_step_ov(p, st, g_s, g_r, alpha_ov):
        upd, st_n = tx.update(g_s, st, p, aux_updates=g_r, alpha_override=alpha_ov)
        return optax.apply_updates(p, upd), st_n

    # Precompute ex-post alpha sequence for M2/M3/M4/M7
    if arm == "M2-Constant-RealizedMean":
        assert ref_alphas is not None
        alpha_seq = np.full(N_STEPS, float(np.mean(ref_alphas)), dtype=np.float64)
    elif arm == "M3-Shuffled-Endog":
        assert ref_alphas is not None
        shuf_rng = np.random.default_rng(int(seed) + 9001)
        alpha_seq = shuf_rng.permutation(ref_alphas).astype(np.float64)
    elif arm == "M4-CircularShift-Endog":
        assert ref_alphas is not None
        alpha_seq = np.roll(ref_alphas, CIRC_SHIFT_LAG).astype(np.float64)
    elif arm == "M7-ClosedLoop-Replay":
        assert ref_alphas is not None
        alpha_seq = np.asarray(ref_alphas, dtype=np.float64)
    else:
        alpha_seq = None

    # Live coupled AdEx setup for M6
    t_adex_live = 0.0
    if arm == "M6-Endog-ClosedLoop":
        init_adex, adv_adex = make_stepped_adex_stepper(spec)
        t_a0 = time.perf_counter()
        adex_state = init_adex()
        zero_fb = jnp.zeros((spec["n_tot"],), dtype=jnp.float32)
        adex_state, _ = adv_adex(adex_state, jnp.asarray(spec["i_ext_pA"][:2500]), zero_fb)
        jax.block_until_ready(adex_state[0])
        t_adex_live += time.perf_counter() - t_a0
        tracker = CausalEIPhaseTracker(dt_bin_ms=5.0)
        fb_ema = 1.0
        fb_cur = 0.0

    x_te_j = jnp.asarray(x_te)
    y_te_j = jnp.asarray(y_te)
    alphas_rec = np.zeros(N_STEPS, dtype=np.float64)
    thetas_rec = np.zeros(N_STEPS, dtype=np.float64)
    acc_curve = []
    # Empirical Lean T26b-T27b / adaptive-alpha trackers
    s_d_dots, a_s_dots, g_norms_sq, diff_norms_sq, phase_sens_list = [], [], [], [], []
    prev_theta = None

    t_opt_start = time.perf_counter()
    for t in range(N_STEPS):
        bi = rng.choice(n_tr, size=24, replace=False)
        xb = jnp.asarray(x_tr[bi])
        yb = jnp.asarray(y_tr[bi])

        if arm == "M6-Endog-ClosedLoop":
            t_a0 = time.perf_counter()
            fb_vec = jnp.zeros((spec["n_tot"],), dtype=jnp.float32).at[: spec["n_e"]].set(float(fb_cur))
            chunk = jnp.asarray(spec["i_ext_pA"][2500 + t * 25 : 2500 + (t + 1) * 25])
            adex_state, spk_chunk = adv_adex(adex_state, chunk, fb_vec)
            spk_np = np.asarray(spk_chunk, dtype=np.float64)
            t_adex_live += time.perf_counter() - t_a0
            r_e_t = float(np.sum(spk_np[:, : spec["n_e"]]) / (spec["n_e"] * 0.005))
            r_i_t = float(np.sum(spk_np[:, spec["n_e"] :]) / (spec["n_i"] * 0.005))
            xe_t, _, theta_t = tracker.step(r_e_t, r_i_t)
        else:
            xe_t = float(ol_trace["x_e"][t])
            theta_t = float(ol_trace["theta"][t])

        thetas_rec[t] = theta_t
        mod, noise_mult = _perturbation_state(pert, t, xe_t)
        noise_scale = float(max(0.05, 0.90 * (1.0 - mod) * noise_mult))
        g_s_clean = grad_fn(params, xb, yb)
        g_s = jax.tree_util.tree_map(
            lambda g: g + jnp.asarray(rng.normal(0.0, noise_scale, size=g.shape), dtype=jnp.float32),
            g_s_clean,
        )
        g_r = jax.tree_util.tree_map(lambda g, w: 0.35 * g + 0.04 * w, g_s_clean, params)

        if arm == "M0a-Supervised-AdamW":
            params, opt_state = _opt_step_ov(params, opt_state, g_s, g_r, jnp.asarray(1.0, dtype=jnp.float32))
        elif arm == "M0b-Static-GSDR-0.90":
            params, opt_state = _opt_step_ov(params, opt_state, g_s, g_r, jnp.asarray(0.90, dtype=jnp.float32))
        elif arm == "M1-Constant-Nominal":
            params, opt_state = _opt_step_ov(params, opt_state, g_s, g_r, jnp.asarray(alpha_0, dtype=jnp.float32))
        elif arm in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
            params, opt_state = _opt_step_osc(params, opt_state, g_s, g_r, jnp.asarray(theta_t, dtype=jnp.float32))
        else:
            params, opt_state = _opt_step_ov(params, opt_state, g_s, g_r, jnp.asarray(alpha_seq[t], dtype=jnp.float32))

        a_t = float(opt_state.last_alpha)
        alphas_rec[t] = a_t

        # Empirical adaptive-alpha & T26b/T27b diagnostics on M5/M6
        if arm in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
            gs_flat = np.concatenate([np.asarray(v).ravel() for v in jax.tree_util.tree_leaves(g_s)])
            gr_flat = np.concatenate([np.asarray(v).ravel() for v in jax.tree_util.tree_leaves(g_r)])
            diff_flat = gs_flat - gr_flat
            g_mix = a_t * gs_flat + (1.0 - a_t) * gr_flat
            g_norm = float(np.linalg.norm(g_mix))
            g_norms_sq.append(g_norm * g_norm)
            diff_norms_sq.append(float(np.dot(diff_flat, diff_flat)))
            s_d_dots.append(float(np.dot(gs_flat, diff_flat)))
            a_s_dots.append(a_t * float(np.dot(gs_flat, diff_flat)))
            if arm == "M6-Endog-ClosedLoop":
                fb_ema = 0.90 * fb_ema + 0.10 * max(g_norm, 1e-6)
                fb_cur = FB_GAIN_PA * float(np.clip((g_norm - fb_ema) / max(fb_ema, 1e-6), -1.0, 1.0))
                if prev_theta is not None:
                    dphi = abs(float(np.angle(np.exp(1j * (theta_t - prev_theta)))))
                    phase_sens_list.append(dphi / max(0.02 * g_norm, 1e-6))
            prev_theta = theta_t

        if (t + 1) % 18 == 0:
            acc_curve.append(float(_eval_acc(params, x_te_j, y_te_j)))

    t_opt_s = (time.perf_counter() - t_opt_start) - t_adex_live
    final_acc = float(_eval_acc(params, x_te_j, y_te_j))
    auac = float(np.mean(acc_curve))
    t_adex_s = t_adex_live if arm == "M6-Endog-ClosedLoop" else (ol_trace["t_adex_s"] if arm == "M5-Endog-OpenLoop" else 0.0)
    t_total_s = t_opt_s + t_adex_s

    diag: dict[str, float] = {}
    if arm in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
        plv_r, _ = compute_plv_from_phase(thetas_rec, dt_bin_s=0.005)
        cov_a_d = float(np.cov(alphas_rec, s_d_dots)[0, 1]) if len(s_d_dots) > 1 else 0.0
        cov_a2_d2 = float(np.cov(alphas_rec ** 2, diff_norms_sq)[0, 1]) if len(diff_norms_sq) > 1 else 0.0
        diag = {
            "cov_alpha_diff": cov_a_d,
            "cov_alpha2_diff2": cov_a2_d2,
            "e_g_norm_sq": float(np.mean(g_norms_sq)),
            "plv_r": plv_r,
            "live_phase_sensitivity_mean": float(np.mean(phase_sens_list)) if phase_sens_list else 0.0,
        }

    return {
        "final_acc": final_acc,
        "auac": auac,
        "t_opt_s": float(t_opt_s),
        "t_adex_s": float(t_adex_s),
        "t_total_s": float(t_total_s),
        "moments": _compute_moments(alphas_rec),
        "alphas": alphas_rec,
        "diagnostics": diag,
    }


def _run_snn_arm(
    arm: str,
    pert: str,
    seed: int,
    spec: dict[str, Any],
    ol_trace: dict[str, Any],
    *,
    ref_alphas: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one arm on the 10% sparse LIF SNN task."""
    ds = p5._make_spike_dataset(seed)
    rng = np.random.default_rng(int(seed) + 919)
    x_tr, y_clean = ds["x_train"], ds["y_train_clean"]
    n_tr = x_tr.shape[0]
    sparse_idx = rng.choice(n_tr, size=max(int(0.10 * n_tr), p5.BATCH_SIZE), replace=False)

    w1 = rng.normal(0.0, 0.25, size=(p5.D_IN, p5.D_HID))
    b1 = np.zeros(p5.D_HID, dtype=np.float64)
    w2 = rng.normal(0.0, 0.22, size=(p5.D_HID, p5.D_OUT))
    b2 = np.zeros(p5.D_OUT, dtype=np.float64)
    bcm_thresh = np.full(p5.D_HID, 0.08, dtype=np.float64)
    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.02, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.02, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=0.02, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=0.02, weight_decay=0.0)

    alpha_0, amp = 0.65, 0.25
    osc_ctrl = AdaptiveOscillatoryController(alpha_0=alpha_0, max_amp=amp, ema_decay=0.88)

    if arm == "M2-Constant-RealizedMean":
        assert ref_alphas is not None
        alpha_seq = np.full(N_STEPS, float(np.mean(ref_alphas)), dtype=np.float64)
    elif arm == "M3-Shuffled-Endog":
        assert ref_alphas is not None
        shuf_rng = np.random.default_rng(int(seed) + 9001)
        alpha_seq = shuf_rng.permutation(ref_alphas).astype(np.float64)
    elif arm == "M4-CircularShift-Endog":
        assert ref_alphas is not None
        alpha_seq = np.roll(ref_alphas, CIRC_SHIFT_LAG).astype(np.float64)
    elif arm == "M7-ClosedLoop-Replay":
        assert ref_alphas is not None
        alpha_seq = np.asarray(ref_alphas, dtype=np.float64)
    else:
        alpha_seq = None

    t_adex_live = 0.0
    if arm == "M6-Endog-ClosedLoop":
        init_adex, adv_adex = make_stepped_adex_stepper(spec)
        t_a0 = time.perf_counter()
        adex_state = init_adex()
        zero_fb = jnp.zeros((spec["n_tot"],), dtype=jnp.float32)
        adex_state, _ = adv_adex(adex_state, jnp.asarray(spec["i_ext_pA"][:2500]), zero_fb)
        jax.block_until_ready(adex_state[0])
        t_adex_live += time.perf_counter() - t_a0
        tracker = CausalEIPhaseTracker(dt_bin_ms=5.0)
        fb_ema = 1.0
        fb_cur = 0.0

    alphas_rec = np.zeros(N_STEPS, dtype=np.float64)
    thetas_rec = np.zeros(N_STEPS, dtype=np.float64)
    acc_curve = []
    s_d_dots, g_norms_sq, diff_norms_sq, phase_sens_list = [], [], [], []
    prev_theta = None

    t_opt_start = time.perf_counter()
    for t in range(N_STEPS):
        if arm == "M6-Endog-ClosedLoop":
            t_a0 = time.perf_counter()
            fb_vec = jnp.zeros((spec["n_tot"],), dtype=jnp.float32).at[: spec["n_e"]].set(float(fb_cur))
            chunk = jnp.asarray(spec["i_ext_pA"][2500 + t * 25 : 2500 + (t + 1) * 25])
            adex_state, spk_chunk = adv_adex(adex_state, chunk, fb_vec)
            spk_np = np.asarray(spk_chunk, dtype=np.float64)
            t_adex_live += time.perf_counter() - t_a0
            r_e_t = float(np.sum(spk_np[:, : spec["n_e"]]) / (spec["n_e"] * 0.005))
            r_i_t = float(np.sum(spk_np[:, spec["n_e"] :]) / (spec["n_i"] * 0.005))
            xe_t, _, theta_t = tracker.step(r_e_t, r_i_t)
        else:
            xe_t = float(ol_trace["x_e"][t])
            theta_t = float(ol_trace["theta"][t])

        thetas_rec[t] = theta_t
        mod, noise_mult = _perturbation_state(pert, t, xe_t)
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
        x_s_mod = x_tr[bi_s] * (1.0 + 0.30 * mod)
        if noise_mult > 1.0:
            x_s_mod = np.clip(x_s_mod + rng.normal(0.0, 0.15 * (noise_mult - 1.0), size=x_s_mod.shape), 0.0, 2.0)

        gw1_s, gb1_s, gw2_s, gb2_s, _, _, _ = p5._lif_forward_and_surrogate_grads(
            x_s_mod, y_clean[bi_s], w1, b1, w2, b2
        )
        if arm == "M0a-Supervised-AdamW":
            rw1, rb1 = gw1_s, gb1_s
            alpha_t = 1.0
        else:
            rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
            if arm == "M0b-Static-GSDR-0.90":
                alpha_t = 0.90
            elif arm == "M1-Constant-Nominal":
                alpha_t = alpha_0
            elif arm in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
                alpha_t = osc_ctrl.step(
                    np.concatenate([gw1_s.ravel(), gb1_s.ravel()]),
                    np.concatenate([rw1.ravel(), rb1.ravel()]),
                    theta_t,
                )
            else:
                alpha_t = float(alpha_seq[t])

        alphas_rec[t] = alpha_t
        w1 = opt_w1.step(w1, gw1_s, rw1, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

        if arm in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
            gs_flat = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])
            gr_flat = np.concatenate([rw1.ravel(), rb1.ravel()])
            diff_flat = gs_flat - gr_flat
            g_mix = alpha_t * gs_flat + (1.0 - alpha_t) * gr_flat
            g_norm = float(np.linalg.norm(g_mix))
            g_norms_sq.append(g_norm * g_norm)
            diff_norms_sq.append(float(np.dot(diff_flat, diff_flat)))
            s_d_dots.append(float(np.dot(gs_flat, diff_flat)))
            if arm == "M6-Endog-ClosedLoop":
                fb_ema = 0.90 * fb_ema + 0.10 * max(g_norm, 1e-6)
                fb_cur = FB_GAIN_PA * float(np.clip((g_norm - fb_ema) / max(fb_ema, 1e-6), -1.0, 1.0))
                if prev_theta is not None:
                    dphi = abs(float(np.angle(np.exp(1j * (theta_t - prev_theta)))))
                    phase_sens_list.append(dphi / max(0.02 * g_norm, 1e-6))
            prev_theta = theta_t

        if (t + 1) % 18 == 0:
            _, _, _, _, _, _, acc_k = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
            acc_curve.append(float(acc_k))

    t_opt_s = (time.perf_counter() - t_opt_start) - t_adex_live
    _, _, _, _, _, _, final_acc = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    auac = float(np.mean(acc_curve))
    t_adex_s = t_adex_live if arm == "M6-Endog-ClosedLoop" else (ol_trace["t_adex_s"] if arm == "M5-Endog-OpenLoop" else 0.0)
    t_total_s = t_opt_s + t_adex_s

    diag: dict[str, float] = {}
    if arm in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
        plv_r, _ = compute_plv_from_phase(thetas_rec, dt_bin_s=0.005)
        cov_a_d = float(np.cov(alphas_rec, s_d_dots)[0, 1]) if len(s_d_dots) > 1 else 0.0
        cov_a2_d2 = float(np.cov(alphas_rec ** 2, diff_norms_sq)[0, 1]) if len(diff_norms_sq) > 1 else 0.0
        diag = {
            "cov_alpha_diff": cov_a_d,
            "cov_alpha2_diff2": cov_a2_d2,
            "e_g_norm_sq": float(np.mean(g_norms_sq)),
            "plv_r": plv_r,
            "live_phase_sensitivity_mean": float(np.mean(phase_sens_list)) if phase_sens_list else 0.0,
        }

    return {
        "final_acc": float(final_acc),
        "auac": auac,
        "t_opt_s": float(t_opt_s),
        "t_adex_s": float(t_adex_s),
        "t_total_s": float(t_total_s),
        "moments": _compute_moments(alphas_rec),
        "alphas": alphas_rec,
        "diagnostics": diag,
    }


def _paired_stats(a: list[float], b: list[float], delta_min: float, delta_eq: float) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    df = n - 1
    mean = float(np.mean(diff))
    sem = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    t95 = float(student_t.ppf(0.975, df))
    t90 = float(student_t.ppf(0.95, df))
    ci95_low, ci95_high = mean - t95 * sem, mean + t95 * sem
    ci90_low, ci90_high = mean - t90 * sem, mean + t90 * sem
    if sem > 1e-12:
        t_stat = mean / sem
        p_two = float(2.0 * student_t.sf(abs(t_stat), df))
        p_tost_lo = float(student_t.sf((mean + delta_eq) / sem, df))
        p_tost_hi = float(student_t.cdf((mean - delta_eq) / sem, df))
        p_tost = max(p_tost_lo, p_tost_hi)
    else:
        p_two = 0.0 if abs(mean) > 1e-12 else 1.0
        p_tost = 0.0 if abs(mean) < delta_eq else 1.0
    return {
        "mean_diff": mean,
        "sem_diff": sem,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "ci90_low": ci90_low,
        "ci90_high": ci90_high,
        "p_two_sided": p_two,
        "p_tost_eq": p_tost,
        "statistical_superiority": bool(ci95_low > 0.0),
        "estimated_meaningful_improvement": bool(ci95_low > 0.0 and mean >= delta_min),
        "confidence_bounded_meaningful_superiority": bool(ci95_low > delta_min),
        "tost_equivalent": bool(ci90_low >= -delta_eq and ci90_high <= delta_eq),
        "statistically_harmful": bool(ci95_high < 0.0),
    }


def _holm_adjust(contrasts: dict[str, dict[str, Any]]) -> None:
    keys = list(contrasts.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: contrasts[k]["p_two_sided"])
    running_max = 0.0
    for idx, k in enumerate(order):
        adj = min(1.0, (m - idx) * contrasts[k]["p_two_sided"])
        running_max = max(running_max, adj)
        contrasts[k]["p_holm"] = float(running_max)
        contrasts[k]["holm_significant_05"] = bool(running_max < 0.05)


def _three_outcome_verdict(c_dc: dict[str, Any], c_align: dict[str, Any]) -> str:
    if c_dc["estimated_meaningful_improvement"] and c_align["estimated_meaningful_improvement"]:
        return "MECHANISTIC_SUPERIORITY"
    if (
        c_dc["tost_equivalent"]
        or c_align["tost_equivalent"]
        or c_dc["statistically_harmful"]
        or c_align["statistically_harmful"]
    ):
        return "MECHANISTIC_EQUIVALENCE_OR_FALSIFIED"
    return "INCONCLUSIVE"


def _evaluate_task(
    task_name: str,
    runner,
    seeds: list[int],
    specs: dict[int, dict[str, Any]],
    ol_traces: dict[int, dict[str, Any]],
    delta_min: float,
    delta_eq: float,
) -> dict[str, Any]:
    arms_order = [
        "M0a-Supervised-AdamW",
        "M0b-Static-GSDR-0.90",
        "M1-Constant-Nominal",
        "M5-Endog-OpenLoop",
        "M2-Constant-RealizedMean",
        "M3-Shuffled-Endog",
        "M4-CircularShift-Endog",
        "M6-Endog-ClosedLoop",
        "M7-ClosedLoop-Replay",
    ]
    nom_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_order}
    pert_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        "P1": {"M6-Endog-ClosedLoop": [], "M7-ClosedLoop-Replay": []},
        "P2": {"M6-Endog-ClosedLoop": [], "M7-ClosedLoop-Replay": []},
    }

    for s in seeds:
        m5_res = runner("M5-Endog-OpenLoop", "Nominal", s, specs[s], ol_traces[s])
        m6_nom = runner("M6-Endog-ClosedLoop", "Nominal", s, specs[s], ol_traces[s])
        for a in arms_order:
            if a == "M5-Endog-OpenLoop":
                nom_runs[a].append(m5_res)
            elif a == "M6-Endog-ClosedLoop":
                nom_runs[a].append(m6_nom)
            elif a in ("M2-Constant-RealizedMean", "M3-Shuffled-Endog", "M4-CircularShift-Endog"):
                nom_runs[a].append(runner(a, "Nominal", s, specs[s], ol_traces[s], ref_alphas=m5_res["alphas"]))
            elif a == "M7-ClosedLoop-Replay":
                nom_runs[a].append(runner(a, "Nominal", s, specs[s], ol_traces[s], ref_alphas=m6_nom["alphas"]))
            else:
                nom_runs[a].append(runner(a, "Nominal", s, specs[s], ol_traces[s]))
        for pt in ("P1", "P2"):
            pert_runs[pt]["M6-Endog-ClosedLoop"].append(runner("M6-Endog-ClosedLoop", pt, s, specs[s], ol_traces[s]))
            pert_runs[pt]["M7-ClosedLoop-Replay"].append(
                runner("M7-ClosedLoop-Replay", pt, s, specs[s], ol_traces[s], ref_alphas=m6_nom["alphas"])
            )

    m0a_t_total = float(np.mean([r["t_total_s"] for r in nom_runs["M0a-Supervised-AdamW"]]))
    arms_summary: dict[str, Any] = {}
    for a in arms_order:
        accs = [r["final_acc"] for r in nom_runs[a]]
        auacs = [r["auac"] for r in nom_runs[a]]
        t_opt = float(np.mean([r["t_opt_s"] for r in nom_runs[a]]))
        t_adex = float(np.mean([r["t_adex_s"] for r in nom_runs[a]]))
        t_tot = float(np.mean([r["t_total_s"] for r in nom_runs[a]]))
        arms_summary[a] = {
            **ARM_META[a],
            "acc_mean": float(np.mean(accs)),
            "acc_sem": float(np.std(accs, ddof=1) / np.sqrt(len(accs))),
            "auac_mean": float(np.mean(auacs)),
            "auac_sem": float(np.std(auacs, ddof=1) / np.sqrt(len(auacs))),
            "alpha_mean": float(np.mean([r["moments"]["alpha_mean"] for r in nom_runs[a]])),
            "alpha_std": float(np.mean([r["moments"]["alpha_std"] for r in nom_runs[a]])),
            "alpha_skew": float(np.mean([r["moments"]["alpha_skew"] for r in nom_runs[a]])),
            "alpha_lag1_autocorr": float(np.mean([r["moments"]["alpha_lag1_autocorr"] for r in nom_runs[a]])),
            "efficiency": {
                "t_opt_s": t_opt,
                "t_adex_s": t_adex,
                "t_total_s": t_tot,
                "adex_overhead_fraction": float(t_adex / max(t_tot, 1e-12)),
                "overhead_vs_m0a_pct": float(100.0 * (t_tot - m0a_t_total) / max(m0a_t_total, 1e-12)),
                "acc_per_s": float(np.mean(accs) / max(t_tot, 1e-12)),
                "auac_per_s": float(np.mean(auacs) / max(t_tot, 1e-12)),
            },
        }
        if a in ("M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
            arms_summary[a]["empirical_assumption_audit"] = {
                k: float(np.mean([r["diagnostics"][k] for r in nom_runs[a]]))
                for k in nom_runs[a][0]["diagnostics"]
            }

    fam_a = {
        "M5_minus_M2_DC": _paired_stats(
            [r["final_acc"] for r in nom_runs["M5-Endog-OpenLoop"]],
            [r["final_acc"] for r in nom_runs["M2-Constant-RealizedMean"]],
            delta_min,
            delta_eq,
        ),
        "M5_minus_M4_Align": _paired_stats(
            [r["final_acc"] for r in nom_runs["M5-Endog-OpenLoop"]],
            [r["final_acc"] for r in nom_runs["M4-CircularShift-Endog"]],
            delta_min,
            delta_eq,
        ),
    }
    _holm_adjust(fam_a)

    fam_b = {
        "M6_minus_M7_P1": _paired_stats(
            [r["final_acc"] for r in pert_runs["P1"]["M6-Endog-ClosedLoop"]],
            [r["final_acc"] for r in pert_runs["P1"]["M7-ClosedLoop-Replay"]],
            delta_min,
            delta_eq,
        ),
        "M6_minus_M7_P2": _paired_stats(
            [r["final_acc"] for r in pert_runs["P2"]["M6-Endog-ClosedLoop"]],
            [r["final_acc"] for r in pert_runs["P2"]["M7-ClosedLoop-Replay"]],
            delta_min,
            delta_eq,
        ),
        "M6_minus_M5_Nominal": _paired_stats(
            [r["final_acc"] for r in nom_runs["M6-Endog-ClosedLoop"]],
            [r["final_acc"] for r in nom_runs["M5-Endog-OpenLoop"]],
            delta_min,
            delta_eq,
        ),
        "M5_minus_M0a": _paired_stats(
            [r["final_acc"] for r in nom_runs["M5-Endog-OpenLoop"]],
            [r["final_acc"] for r in nom_runs["M0a-Supervised-AdamW"]],
            delta_min,
            delta_eq,
        ),
        "M5_minus_M0b": _paired_stats(
            [r["final_acc"] for r in nom_runs["M5-Endog-OpenLoop"]],
            [r["final_acc"] for r in nom_runs["M0b-Static-GSDR-0.90"]],
            delta_min,
            delta_eq,
        ),
    }
    _holm_adjust(fam_b)

    return {
        "task": task_name,
        "margins": {"delta_min": delta_min, "delta_eq": delta_eq},
        "arms": arms_summary,
        "family_a_mechanistic_iut": fam_a,
        "mechanistic_verdict": _three_outcome_verdict(fam_a["M5_minus_M2_DC"], fam_a["M5_minus_M4_Align"]),
        "family_b_reciprocal_and_utility_holm": fam_b,
        "perturbed_means": {
            pt: {
                a: {
                    "acc_mean": float(np.mean([r["final_acc"] for r in pert_runs[pt][a]])),
                    "acc_sem": float(np.std([r["final_acc"] for r in pert_runs[pt][a]], ddof=1) / np.sqrt(len(seeds))),
                }
                for a in ("M6-Endog-ClosedLoop", "M7-ClosedLoop-Replay")
            }
            for pt in ("P1", "P2")
        },
    }


def _plot_p5c(receipt: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=180)
    arms = [
        "M0a-Supervised-AdamW",
        "M0b-Static-GSDR-0.90",
        "M1-Constant-Nominal",
        "M2-Constant-RealizedMean",
        "M3-Shuffled-Endog",
        "M4-CircularShift-Endog",
        "M5-Endog-OpenLoop",
        "M6-Endog-ClosedLoop",
        "M7-ClosedLoop-Replay",
    ]
    short = ["M0a\nAdamW", "M0b\nGS90", "M1\nNom", "M2*\nMean", "M3*\nShuf", "M4*\nShift", "M5\nOpen", "M6\nClosed", "M7*\nRepl"]
    x = np.arange(len(arms))

    # Panel A: 9-arm Accuracy (SNN & MLP)
    ax = axes[0, 0]
    w = 0.38
    snn_m = [receipt["tasks"]["lif_snn"]["arms"][a]["acc_mean"] for a in arms]
    snn_s = [receipt["tasks"]["lif_snn"]["arms"][a]["acc_sem"] for a in arms]
    mlp_m = [receipt["tasks"]["optax_mlp"]["arms"][a]["acc_mean"] for a in arms]
    mlp_s = [receipt["tasks"]["optax_mlp"]["arms"][a]["acc_sem"] for a in arms]
    ax.bar(x - w / 2, snn_m, width=w, yerr=snn_s, capsize=2, color="#ff7f0e", alpha=0.85, label="LIF SNN (10% sparse)")
    ax.bar(x + w / 2, mlp_m, width=w, yerr=mlp_s, capsize=2, color="#2ca02c", alpha=0.85, label="Optax MLP (non-sat)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Held-Out Test Accuracy")
    ax.set_title("(A) 9-Arm Competitive & Mechanistic Accuracy (n=12; * ex-post)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Co-primary Family A paired 95% & 90% CIs vs +/- delta_eq
    ax = axes[0, 1]
    labels = ["SNN\nM5-M2", "SNN\nM5-M4", "MLP\nM5-M2", "MLP\nM5-M4"]
    rows = [
        receipt["tasks"]["lif_snn"]["family_a_mechanistic_iut"]["M5_minus_M2_DC"],
        receipt["tasks"]["lif_snn"]["family_a_mechanistic_iut"]["M5_minus_M4_Align"],
        receipt["tasks"]["optax_mlp"]["family_a_mechanistic_iut"]["M5_minus_M2_DC"],
        receipt["tasks"]["optax_mlp"]["family_a_mechanistic_iut"]["M5_minus_M4_Align"],
    ]
    ys = np.arange(len(labels))
    for i, r in enumerate(rows):
        ax.plot([r["ci95_low"], r["ci95_high"]], [i, i], color="#1f77b4", lw=2.2)
        ax.plot([r["ci90_low"], r["ci90_high"]], [i, i], color="#d62728", lw=4.2, alpha=0.6)
        ax.plot(r["mean_diff"], i, "ko", ms=5)
    ax.axvline(0.0, color="black", ls="--", lw=1.0)
    ax.axvspan(-0.015, 0.015, color="#ff7f0e", alpha=0.08, label="SNN $\\pm\\Delta_{eq}$ (1.5 pp)")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Paired Accuracy Difference (95% blue, 90% TOST red)")
    ax.set_title("(B) Family A Co-Primary Contrasts (IUT + TOST)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Reciprocal Adaptation M6 - M7 under P1 & P2
    ax = axes[1, 0]
    r_labels = ["SNN P1\nM6-M7", "SNN P2\nM6-M7", "MLP P1\nM6-M7", "MLP P2\nM6-M7"]
    r_rows = [
        receipt["tasks"]["lif_snn"]["family_b_reciprocal_and_utility_holm"]["M6_minus_M7_P1"],
        receipt["tasks"]["lif_snn"]["family_b_reciprocal_and_utility_holm"]["M6_minus_M7_P2"],
        receipt["tasks"]["optax_mlp"]["family_b_reciprocal_and_utility_holm"]["M6_minus_M7_P1"],
        receipt["tasks"]["optax_mlp"]["family_b_reciprocal_and_utility_holm"]["M6_minus_M7_P2"],
    ]
    for i, r in enumerate(r_rows):
        ax.plot([r["ci95_low"], r["ci95_high"]], [i, i], color="#9467bd", lw=2.4)
        ax.plot(r["mean_diff"], i, "ko", ms=5)
    ax.axvline(0.0, color="black", ls="--", lw=1.0)
    ax.set_yticks(np.arange(len(r_labels)))
    ax.set_yticklabels(r_labels, fontsize=8.5)
    ax.set_xlabel("Paired Accuracy Difference (M6 Live - M7 Replay)")
    ax.set_title("(C) Reciprocal Adaptation Under Perturbations P1/P2")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: End-to-end Total Wall Time (Optimizer vs AdEx Overhead)
    ax = axes[1, 1]
    eff_arms = ["M0a-Supervised-AdamW", "M0b-Static-GSDR-0.90", "M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"]
    eff_lbl = ["M0a\nAdamW", "M0b\nGS90", "M5\nOpenLoop", "M6\nClosedLoop"]
    ex = np.arange(len(eff_arms))
    t_opt = [receipt["tasks"]["lif_snn"]["arms"][a]["efficiency"]["t_opt_s"] for a in eff_arms]
    t_adex = [receipt["tasks"]["lif_snn"]["arms"][a]["efficiency"]["t_adex_s"] for a in eff_arms]
    ax.bar(ex, t_opt, width=0.5, color="#17becf", label="Optimizer + Task Time (s)")
    ax.bar(ex, t_adex, width=0.5, bottom=t_opt, color="#d62728", alpha=0.8, label="JaxFNE 0.5.17 AdEx Overhead (s)")
    ax.set_xticks(ex)
    ax.set_xticklabels(eff_lbl, fontsize=8.5)
    ax.set_ylabel("Mean Wall Time per Run (s)")
    ax.set_title("(D) Total-Cost Efficiency (SNN Task: Optimizer + AdEx)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute AGSDR-P5c v2 mechanistic identification.")
    parser.add_argument("--smoke", action="store_true", help="Run throwaway seed 9999 parity & calibration smoke only.")
    args = parser.parse_args()

    t0 = time.time()
    if args.smoke:
        spec = build_ping_network_spec(9999)
        ol = run_openloop_adex_trace(spec)
        init_adex, adv_adex = make_stepped_adex_stepper(spec)
        st = init_adex()
        zfb = jnp.zeros((spec["n_tot"],), dtype=jnp.float32)
        st, spk_burn = adv_adex(st, jnp.asarray(spec["i_ext_pA"][:2500]), zfb)
        st, spk_act = adv_adex(st, jnp.asarray(spec["i_ext_pA"][2500:3500]), zfb)
        ref_out = simulate_adex(
            params=spec["params"], I_ext_pA=jnp.asarray(spec["i_ext_pA"][:3500]), dt_ms=spec["dt_ms"],
            n_steps=3500, decay="exp", edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
            edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"],
            edge_delay_steps=spec["edge_delay_steps"], receptor_reversal_mV=(0.0, -80.0),
            receptor_tau_ms=(2.0, 8.0), record_v=False,
        )
        ref_act = np.asarray(ref_out["spikes"][2500:3500], dtype=bool)
        step_act = np.asarray(spk_act, dtype=bool)
        spike_mismatch = int(np.sum(ref_act != step_act))
        m0a_mlp = _run_mlp_arm("M0a-Supervised-AdamW", "Nominal", 9999, spec, ol)
        m6_mlp = _run_mlp_arm("M6-Endog-ClosedLoop", "Nominal", 9999, spec, ol)
        print(json.dumps({
            "smoke_seed": 9999,
            "jaxfne_version": jaxfne.__version__,
            "optax_version": optax.__version__,
            "step_vs_simulate_adex_spike_mismatches": spike_mismatch,
            "ol_plv_r": ol["plv_r"],
            "m0a_mlp_acc": m0a_mlp["final_acc"],
            "m6_mlp_acc": m6_mlp["final_acc"],
            "m6_t_adex_s": m6_mlp["t_adex_s"],
            "elapsed_s": round(time.time() - t0, 2),
        }, indent=2))
        return

    specs = {s: build_ping_network_spec(s) for s in SEEDS_P5C}
    ol_traces = {s: run_openloop_adex_trace(specs[s]) for s in SEEDS_P5C}

    snn_res = _evaluate_task("lif_snn", _run_snn_arm, SEEDS_P5C, specs, ol_traces, delta_min=0.020, delta_eq=0.015)
    mlp_res = _evaluate_task("optax_mlp", _run_mlp_arm, SEEDS_P5C, specs, ol_traces, delta_min=0.015, delta_eq=0.010)

    receipt = {
        "schema_version": "agsdr.p5c_mechanistic_identification.v2",
        "protocol_sha": PROTOCOL_SHA,
        "jaxfne_version": jaxfne.__version__,
        "optax_version": optax.__version__,
        "seeds": SEEDS_P5C,
        "n_seeds": len(SEEDS_P5C),
        "df": DF,
        "multiplicity_scope": {
            "family_a": "Per-task Intersection-Union Test (IUT) on {M5-M2, M5-M4} at alpha=0.05 (Holm-Bonferroni also reported).",
            "family_b": "Per-task Holm-Bonferroni FWER alpha=0.05 across m=5 contrasts {M6-M7(P1), M6-M7(P2), M6-M5(Nom), M5-M0a, M5-M0b}.",
            "outside_fwer_scope": "Cross-task multiplicity (SNN vs MLP) and descriptive secondary comparisons.",
        },
        "perturbations": {
            "Nominal": "Unperturbed baseline",
            "P1": "+pi/2 sensory excitability phase jump at step t=90",
            "P2": "2.5x transient sensory noise burst on steps t in [60, 120]",
        },
        "tasks": {
            "lif_snn": snn_res,
            "optax_mlp": mlp_res,
        },
        "runtime_s": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _plot_p5c(receipt)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {receipt['runtime_s']}s")


if __name__ == "__main__":
    main()
