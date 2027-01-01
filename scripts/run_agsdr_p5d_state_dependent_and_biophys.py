"""AGSDR-P5d (v2): State-Dependent Nonoscillatory Reference & Complex Biophysical Circuit Optimization.

Authorized at protocol revision: 890a455af2b784654b859094a5c70c466c071a07
Pinned execution authority: jaxfne==0.5.17 + optax==0.2.9 (/home/hamm/.venvs/jaxfne/bin/python)

Frozen design:
- Single-pass n=12 paired seeds: SEEDS_P5D = [7201..7212] (df=11; disjoint from [7001..7008], [7101..7112], & locked 2026)
- Track 1: 7 arms (M0a, M0b, M1, N1, N2, M5, M6) on 10% sparse LIF SNN & non-saturated Optax JIT MLP (Nominal, P1, P2)
- Track 2: 8 arms (M0a, M0a-WallMatched, M0c-WallMatched-SGD, M0b, M1, N1, N2, N3-AGSDR-B-Layer) on 6-cell 4-comp HH E-I
  circuit in jaxfne==0.5.17 with Kirchhoff-conserving extracellular LFP dipole readout (B1, B2, B3)
- Zero post-outcome retuning, seed expansion, or comparator substitution.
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
from jaxfne.emitters_hh import (
    HH_V_REST_MV,
    _exp_euler_gate,
    _hh_rate_coeffs,
    graded_activation,
    make_hh_params,
    reference_4comp_morphology,
    simulate_hh,
)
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
    from jomission.agsdr_optax import (
        agsdr_optax_transform,
        oscillatory_agsdr_optax_transform,
        state_dependent_agsdr_optax_transform,
    )
else:  # pragma: no cover
    agsdr_optax_transform = None  # type: ignore[assignment]
    oscillatory_agsdr_optax_transform = None  # type: ignore[assignment]
    state_dependent_agsdr_optax_transform = None  # type: ignore[assignment]

from jomission.agsdr_theory import NestedOptimizer
from scripts import run_agsdr_p5_snn_benchmarks as p5
from scripts import run_agsdr_p5c_mechanistic_identification as p5c

PROTOCOL_SHA = "890a455af2b784654b859094a5c70c466c071a07"
SEEDS_P5D = [7201, 7202, 7203, 7204, 7205, 7206, 7207, 7208, 7209, 7210, 7211, 7212]
THROWAWAY_SEED = 9999
DF = len(SEEDS_P5D) - 1  # 11
T_CRIT_95 = float(student_t.ppf(0.975, DF))
T_CRIT_90 = float(student_t.ppf(0.95, DF))

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_p5d_state_dependent_and_biophys_v1.json"
OUT_FIG = REPO_ROOT / "results" / "agsdr" / "fig_agsdr_p5d_state_dependent_and_biophys.png"

TRACK1_ARMS = [
    "M0a-Supervised-AdamW",
    "M0b-Static-GSDR-0.90",
    "M1-Constant-Nominal",
    "N1-StateDependent-MSE-Safe",
    "N2-StateDependent-MatchedMean",
    "M5-Endog-OpenLoop",
    "M6-Endog-ClosedLoop",
]
TRACK1_PERTS = ["Nominal", "P1", "P2"]

TRACK2_ARMS = [
    "M0a-Supervised-AdamW",
    "M0a-WallMatched-AdamW",
    "M0c-WallMatched-SGD",
    "M0b-Static-GSDR-0.90",
    "M1-Static-GSDR-0.50",
    "N1-StateDependent-MSE-Safe",
    "N2-StateDependent-MatchedMean",
    "N3-AGSDR-B-Layer",
]
TRACK2_REGIMES = ["B1-Clean-FullObs", "B2-Noisy-PartialLFP", "B3-Nonstat-BiophysShift"]

ARM_META: dict[str, dict[str, Any]] = {
    "M0a-Supervised-AdamW": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M0a-WallMatched-AdamW": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M0c-WallMatched-SGD": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M0b-Static-GSDR-0.90": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M1-Constant-Nominal": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M1-Static-GSDR-0.50": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "N1-StateDependent-MSE-Safe": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "N2-StateDependent-MatchedMean": {"is_oracle": False, "causal_class": "EX_POST_MECHANISTIC_CONTROL", "causally_deployable": False},
    "N3-AGSDR-B-Layer": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M5-Endog-OpenLoop": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
    "M6-Endog-ClosedLoop": {"is_oracle": False, "causal_class": "ONLINE_CAUSAL", "causally_deployable": True},
}


# ---------------------------------------------------------------------------
# NumPy mirror of state_dependent_agsdr_optax_transform for Track 1 LIF SNN
# ---------------------------------------------------------------------------

class StateDependentReferenceController:
    """Strictly causal NumPy mirror of N1-StateDependent-MSE-Safe (P5d)."""

    def __init__(self, ema_slow: float = 0.90, ema_fast: float = 0.50) -> None:
        self.d_slow = float(ema_slow)
        self.d_fast = float(ema_fast)
        self.step_count = 0
        self.mu_s: np.ndarray | None = None
        self.mu_r: np.ndarray | None = None
        self.v_s_slow_raw = 0.0
        self.v_s_fast_raw = 0.0
        self.v_r_raw = 0.0
        self.c_sr_raw = 0.0

    def step(self, s_vec: np.ndarray, r_vec: np.ndarray) -> float:
        s = np.asarray(s_vec, dtype=np.float64).ravel()
        r = np.asarray(r_vec, dtype=np.float64).ravel()
        if self.step_count == 0 or self.mu_s is None or self.mu_r is None:
            self.mu_s = s.copy()
            self.mu_r = r.copy()
            self.step_count = 1
            return 1.0

        ds = s - self.mu_s
        dr = r - self.mu_r
        self.mu_s = self.d_slow * self.mu_s + (1.0 - self.d_slow) * s
        self.mu_r = self.d_slow * self.mu_r + (1.0 - self.d_slow) * r

        ds_sq = float(np.dot(ds, ds))
        dr_sq = float(np.dot(dr, dr))
        ds_dr = float(np.dot(ds, dr))

        self.v_s_slow_raw = self.d_slow * self.v_s_slow_raw + (1.0 - self.d_slow) * ds_sq
        self.v_s_fast_raw = self.d_fast * self.v_s_fast_raw + (1.0 - self.d_fast) * ds_sq
        self.v_r_raw = self.d_slow * self.v_r_raw + (1.0 - self.d_slow) * dr_sq
        self.c_sr_raw = self.d_slow * self.c_sr_raw + (1.0 - self.d_slow) * ds_dr

        deb_s = max(1.0 - self.d_slow ** self.step_count, 1e-12)
        deb_f = max(1.0 - self.d_fast ** self.step_count, 1e-12)
        v_s_eff = max(self.v_s_slow_raw / deb_s, self.v_s_fast_raw / deb_f)
        v_r = self.v_r_raw / deb_s
        c_sr = self.c_sr_raw / deb_s

        diff = self.mu_r - self.mu_s
        bias_sq = float(np.dot(diff, diff))
        denom = v_s_eff + v_r + bias_sq - 2.0 * c_sr
        if denom <= 1e-12:
            a_mse = 1.0 if v_s_eff <= (v_r + bias_sq) else 0.0
        else:
            a_mse = float(np.clip((v_r + bias_sq - c_sr) / denom, 0.0, 1.0))

        norm_prod = max(float(np.linalg.norm(self.mu_s) * np.linalg.norm(self.mu_r)), 1e-12)
        cos_align = float(np.dot(self.mu_s, self.mu_r) / norm_prod)
        neg_cos = max(-cos_align, 0.0)
        alpha_t = float(np.clip(a_mse + (1.0 - a_mse) * neg_cos, 0.0, 1.0))
        self.step_count += 1
        return alpha_t


# ---------------------------------------------------------------------------
# Statistical helpers (paired t-test, Holm-Bonferroni, TOST, 3-outcome rule)
# ---------------------------------------------------------------------------

def paired_contrast_stats(
    vals_a: list[float] | np.ndarray,
    vals_b: list[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    eq_margin: float,
    meaningful_margin: float,
    scale_pct: bool = False,
) -> dict[str, Any]:
    """Compute paired contrast (A vs B) where positive delta_fav favors A."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    raw_diff = (a - b) if higher_is_better else (b - a)
    if scale_pct:
        # Relative reduction (%) for Track 2: (B - A) / mean(B) * 100
        denom = max(float(np.mean(b)), 1e-12)
        d = (raw_diff / denom) * 100.0
    else:
        d = raw_diff
    n = int(d.size)
    df = n - 1
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    sem_d = sd_d / math.sqrt(max(n, 1))
    if sem_d <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else math.copysign(1e6, mean_d)
        p_two = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_stat = mean_d / sem_d
        p_two = float(2.0 * student_t.sf(abs(t_stat), df))
    ci95 = [mean_d - T_CRIT_95 * sem_d, mean_d + T_CRIT_95 * sem_d]
    ci90 = [mean_d - T_CRIT_90 * sem_d, mean_d + T_CRIT_90 * sem_d]
    tost_equiv = bool((ci90[0] >= -eq_margin) and (ci90[1] <= eq_margin))
    return {
        "n": n,
        "df": df,
        "mean_fav": mean_d,
        "sem": sem_d,
        "t_stat": float(t_stat),
        "p_unadj": p_two,
        "ci95": [float(ci95[0]), float(ci95[1])],
        "ci90": [float(ci90[0]), float(ci90[1])],
        "eq_margin": float(eq_margin),
        "meaningful_margin": float(meaningful_margin),
        "tost_equivalent": tost_equiv,
        "estimated_meaningful_improvement": bool(mean_d >= meaningful_margin),
        "confidence_bounded_meaningful_superiority": bool(ci95[0] >= meaningful_margin),
    }


def apply_holm_and_classify(contrasts: dict[str, dict[str, Any]], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni within a family and assign strict 3-outcome verdicts."""
    keys = list(contrasts.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: contrasts[k]["p_unadj"])
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, (m - rank) * contrasts[k]["p_unadj"])
        running_max = max(running_max, adj)
        c = contrasts[k]
        c["p_holm"] = float(running_max)
        stat_sup = bool((c["p_holm"] < alpha) and (c["mean_fav"] > 0.0))
        stat_harm = bool((c["p_holm"] < alpha) and (c["mean_fav"] < 0.0))
        c["statistical_superiority"] = stat_sup
        c["statistical_harm"] = stat_harm
        if stat_sup:
            verdict = "SUPERIOR"
        elif stat_harm or c["tost_equivalent"]:
            verdict = "EQUIVALENT_OR_HARMFUL"
        else:
            verdict = "INCONCLUSIVE"
        c["verdict_3way"] = verdict
    return contrasts


# ---------------------------------------------------------------------------
# Track 1: Matched Nonoscillatory Reference vs Closed P5c Oscillatory Arms
# ---------------------------------------------------------------------------

def _run_track1_mlp_arm(
    arm: str,
    pert: str,
    seed: int,
    spec: dict[str, Any],
    ol_trace: dict[str, Any],
    *,
    ref_alphas: np.ndarray | None = None,
) -> dict[str, Any]:
    if arm not in ("N1-StateDependent-MSE-Safe", "N2-StateDependent-MatchedMean"):
        return p5c._run_mlp_arm(arm, pert, seed, spec, ol_trace, ref_alphas=ref_alphas)

    rng = np.random.default_rng(int(seed) + 313)
    d_in, d_hid, d_out = 16, 24, 4
    n_tr, n_te = 240, 160
    centers = rng.normal(0.0, 1.0, size=(d_out, d_in))
    y_tr = rng.integers(0, d_out, size=n_tr)
    y_te = rng.integers(0, d_out, size=n_te)
    x_tr = (centers[y_tr] + rng.normal(0.0, p5c.MLP_NOISE_STD, size=(n_tr, d_in))).astype(np.float32)
    x_te = (centers[y_te] + rng.normal(0.0, p5c.MLP_NOISE_STD, size=(n_te, d_in))).astype(np.float32)
    x_te_j, y_te_j = jnp.asarray(x_te), jnp.asarray(y_te)

    key = jax.random.PRNGKey(int(seed))
    k1, k2 = jax.random.split(key)
    params = {
        "w1": jax.random.normal(k1, (d_in, d_hid), dtype=jnp.float32) * 0.25,
        "b1": jnp.zeros((d_hid,), dtype=jnp.float32),
        "w2": jax.random.normal(k2, (d_hid, d_out), dtype=jnp.float32) * 0.25,
        "b2": jnp.zeros((d_out,), dtype=jnp.float32),
    }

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

    if arm == "N1-StateDependent-MSE-Safe":
        tx = state_dependent_agsdr_optax_transform(
            optax.adamw(learning_rate=0.02, weight_decay=1e-4),
            ema_slow=0.90,
            ema_fast=0.50,
        )
        opt_state = tx.init(params)
        alpha_fixed = None
    else:
        assert ref_alphas is not None
        alpha_fixed = float(np.mean(ref_alphas))
        tx = agsdr_optax_transform(
            optax.adamw(learning_rate=0.02, weight_decay=1e-4),
            mode="static_gsdr",
            static_alpha=alpha_fixed,
        )
        opt_state = tx.init(params)

    @jax.jit
    def _step(p, st, gs, gr):
        upd, st_n = tx.update(gs, st, p, aux_updates=gr)
        p_n = optax.apply_updates(p, upd)
        return p_n, st_n, st_n.cached_alpha

    alphas_rec = np.zeros(p5c.N_STEPS, dtype=np.float64)
    acc_curve: list[float] = []
    t_opt_start = time.perf_counter()
    for t in range(p5c.N_STEPS):
        xe_t = float(ol_trace["x_e"][t])
        mod, noise_mult = p5c._perturbation_state(pert, t, xe_t)
        idx = rng.integers(0, x_tr.shape[0], size=64)
        xb = x_tr[idx]
        yb = y_tr[idx]
        noise_scale = p5c.MLP_NOISE_STD * (1.0 - 0.55 * mod) * noise_mult
        xb_noisy = xb + rng.normal(0.0, max(noise_scale, 0.05), size=xb.shape).astype(np.float32)
        g_s = grad_fn(params, jnp.asarray(xb_noisy), jnp.asarray(yb))
        g_r = grad_fn(params, jnp.asarray(xb), jnp.asarray(yb))
        params, opt_state, a_j = _step(params, opt_state, g_s, g_r)
        alphas_rec[t] = float(a_j)
        if (t + 1) % 18 == 0:
            acc_curve.append(float(_eval_acc(params, x_te_j, y_te_j)))

    t_opt_s = time.perf_counter() - t_opt_start
    final_acc = float(_eval_acc(params, x_te_j, y_te_j))
    return {
        "final_acc": final_acc,
        "auac": float(np.mean(acc_curve)),
        "t_opt_s": float(t_opt_s),
        "t_adex_s": 0.0,
        "t_total_s": float(t_opt_s),
        "moments": p5c._compute_moments(alphas_rec),
        "alphas": alphas_rec,
    }


def _run_track1_snn_arm(
    arm: str,
    pert: str,
    seed: int,
    spec: dict[str, Any],
    ol_trace: dict[str, Any],
    *,
    ref_alphas: np.ndarray | None = None,
) -> dict[str, Any]:
    if arm not in ("N1-StateDependent-MSE-Safe", "N2-StateDependent-MatchedMean"):
        return p5c._run_snn_arm(arm, pert, seed, spec, ol_trace, ref_alphas=ref_alphas)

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

    ctrl = StateDependentReferenceController(ema_slow=0.90, ema_fast=0.50)
    alpha_fixed = None if arm == "N1-StateDependent-MSE-Safe" else float(np.mean(ref_alphas))

    alphas_rec = np.zeros(p5c.N_STEPS, dtype=np.float64)
    acc_curve: list[float] = []
    t_opt_start = time.perf_counter()
    for t in range(p5c.N_STEPS):
        xe_t = float(ol_trace["x_e"][t])
        mod, noise_mult = p5c._perturbation_state(pert, t, xe_t)
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
        x_s_mod = x_tr[bi_s] * (1.0 + 0.30 * mod)
        if noise_mult > 1.0:
            x_s_mod = np.clip(x_s_mod + rng.normal(0.0, 0.15 * (noise_mult - 1.0), size=x_s_mod.shape), 0.0, 2.0)
        gw1_s, gb1_s, gw2_s, gb2_s, _, _, _ = p5._lif_forward_and_surrogate_grads(
            x_s_mod, y_clean[bi_s], w1, b1, w2, b2
        )
        rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
        if arm == "N1-StateDependent-MSE-Safe":
            alpha_t = ctrl.step(
                np.concatenate([gw1_s.ravel(), gb1_s.ravel()]),
                np.concatenate([rw1.ravel(), rb1.ravel()]),
            )
        else:
            assert alpha_fixed is not None
            alpha_t = alpha_fixed

        alphas_rec[t] = alpha_t
        w1 = opt_w1.step(w1, gw1_s, rw1, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)
        if (t + 1) % 18 == 0:
            _, _, _, _, _, _, acc_k = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
            acc_curve.append(float(acc_k))

    t_opt_s = time.perf_counter() - t_opt_start
    _, _, _, _, _, _, final_acc = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {
        "final_acc": float(final_acc),
        "auac": float(np.mean(acc_curve)),
        "t_opt_s": float(t_opt_s),
        "t_adex_s": 0.0,
        "t_total_s": float(t_opt_s),
        "moments": p5c._compute_moments(alphas_rec),
        "alphas": alphas_rec,
    }


# ---------------------------------------------------------------------------
# Track 2: Complex Conductance-Based 4-Compartment HH E-I Circuit (jaxfne 0.5.17)
# ---------------------------------------------------------------------------

HH_N_E = 4
HH_N_I = 2
HH_N_CELLS = HH_N_E + HH_N_I  # 6 cells x 4 compartments = 24 compartments
HH_N_COMP = 4
HH_DT_MS = 0.1
HH_N_STEPS = 250  # 25.0 ms
HH_BASE_G = {
    "gNa": 120.0,
    "gK": 36.0,
    "gL": 0.3,
    "gAMPA": 0.35,
    "gGABA": 0.60,
    "gAxial_scale": 1.0,
}
HH_GROUP_SPEC = ((0, 1), (2, 5), (3, 4))  # ionic [gNa, gK], passive/axial [gL, gAxial], synaptic [gAMPA, gGABA]
HH_GROUP_NAMES = ("ionic", "passive_axial", "synaptic")
TRACK2_BASE_STEPS = 120


def build_hh_circuit_topology() -> dict[str, Any]:
    """Build deterministic 6-cell (4E+2I) 4-compartment HH E-I topology using jaxfne.emitters_hh."""
    morph = reference_4comp_morphology()  # parents=(-1, 0, 1, 2), L=10um, r=1um, ra=5000 ohm-cm
    area = np.asarray(morph.area_um2, dtype=np.float64)
    # Exact axial base conductance matching jaxfne.emitters_hh._check_morphology
    length = np.asarray(morph.length_um, dtype=np.float64)
    radius = np.asarray(morph.radius_um, dtype=np.float64)
    load = (length / 2.0) / (radius ** 2) / math.pi
    link_child = np.asarray([1, 2, 3], dtype=np.int32)
    link_parent = np.asarray([0, 1, 2], dtype=np.int32)
    rsum = (load[link_child] + load[link_parent]) * float(morph.ra_ohmcm)
    axial_base = np.zeros((3, 2), dtype=np.float64)
    axial_base[:, 0] = 1.0 / rsum / area[link_child] * 1e7  # 10.0 mS/cm2
    axial_base[:, 1] = 1.0 / rsum / area[link_parent] * 1e7

    pre_l, post_l, prec_l, postc_l, rec_l = [], [], [], [], []
    # E -> I (AMPA, rec=0): soma (0) -> soma (0)
    for e in range(HH_N_E):
        for i in range(HH_N_E, HH_N_CELLS):
            pre_l.append(e)
            post_l.append(i)
            prec_l.append(0)
            postc_l.append(0)
            rec_l.append(0)
    # I -> E (GABA, rec=1): soma (0) -> proximal apical (1)
    for i in range(HH_N_E, HH_N_CELLS):
        for e in range(HH_N_E):
            pre_l.append(i)
            post_l.append(e)
            prec_l.append(0)
            postc_l.append(1)
            rec_l.append(1)
    # E -> E recurrent (AMPA, rec=0): soma (0) -> distal apical (3)
    for e1 in range(HH_N_E):
        e2 = (e1 + 1) % HH_N_E
        pre_l.append(e1)
        post_l.append(e2)
        prec_l.append(0)
        postc_l.append(3)
        rec_l.append(0)

    # Extracellular electrode lead-field weights (1 / (4*pi*sigma*r)) for pyramidal compartments z=[0, 10, 20, 30] um
    # Electrode placed near distal apical tuft (z_e = 45 um, radial offset 25 um, sigma = 0.3 S/m)
    z_comp_um = np.asarray([0.0, 10.0, 20.0, 30.0], dtype=np.float64)
    r_dist_m = np.sqrt((45.0 - z_comp_um) ** 2 + 25.0 ** 2) * 1e-6
    lead_field = 1.0 / (4.0 * math.pi * 0.3 * r_dist_m)
    # Normalize to physical mV scale for unit current (keep exact 1/r ratios)
    lead_field_norm = lead_field / np.max(lead_field)

    return {
        "morph": morph,
        "area_um2": area,
        "link_child": link_child,
        "link_parent": link_parent,
        "axial_base": axial_base,
        "edge_pre": np.asarray(pre_l, dtype=np.int32),
        "edge_post": np.asarray(post_l, dtype=np.int32),
        "edge_pre_comp": np.asarray(prec_l, dtype=np.int32),
        "edge_post_comp": np.asarray(postc_l, dtype=np.int32),
        "edge_receptor": np.asarray(rec_l, dtype=np.int32),
        "lead_field": lead_field_norm,
    }


def make_hh_stimuli(protocol: str = "train") -> np.ndarray:
    """Deterministic multi-compartment somatic/dendritic stimulus [T, N, C] in uA/cm2."""
    t_ms = np.arange(HH_N_STEPS, dtype=np.float64) * HH_DT_MS
    i_ext = np.zeros((HH_N_STEPS, HH_N_CELLS, HH_N_COMP), dtype=np.float64)
    if protocol == "train":
        # Dual-pulse somatic drive to E cells + gentle oscillatory distal apical drive
        for e in range(HH_N_E):
            phase = 0.4 * e
            pulse1 = ((t_ms >= 2.0 + 0.5 * e) & (t_ms < 8.0 + 0.5 * e)).astype(np.float64) * 16.0
            pulse2 = ((t_ms >= 14.0 + 0.4 * e) & (t_ms < 21.0 + 0.4 * e)).astype(np.float64) * 14.0
            i_ext[:, e, 0] = pulse1 + pulse2 + 2.5 * np.sin(2.0 * math.pi * 0.08 * t_ms + phase)
            i_ext[:, e, 3] = 4.0 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.12 * t_ms + phase))
        for i in range(HH_N_E, HH_N_CELLS):
            i_ext[:, i, 0] = 5.0 * ((t_ms >= 3.0) & (t_ms < 22.0)).astype(np.float64)
    elif protocol == "test":
        # Held-out stimulation protocol: shifted timing, different frequency & amplitude
        for e in range(HH_N_E):
            phase = 0.7 * e + 0.5
            pulse = ((t_ms >= 4.0 + 0.3 * e) & (t_ms < 18.0 + 0.3 * e)).astype(np.float64) * 13.0
            i_ext[:, e, 0] = pulse + 3.0 * np.cos(2.0 * math.pi * 0.10 * t_ms + phase)
            i_ext[:, e, 2] = 3.5 * (0.5 + 0.5 * np.cos(2.0 * math.pi * 0.09 * t_ms + phase))
        for i in range(HH_N_E, HH_N_CELLS):
            i_ext[:, i, 0] = 6.0 * ((t_ms >= 5.0) & (t_ms < 20.0)).astype(np.float64)
    else:  # "probe" for label-free auxiliary homeostasis
        for e in range(HH_N_E):
            i_ext[:, e, 0] = 12.0 * ((t_ms >= 2.0) & (t_ms < 20.0)).astype(np.float64)
        for i in range(HH_N_E, HH_N_CELLS):
            i_ext[:, i, 0] = 4.0 * ((t_ms >= 2.0) & (t_ms < 20.0)).astype(np.float64)
    return i_ext


def build_differentiable_hh_forward(topo: dict[str, Any]):
    """Build exact JIT-compiled, 6-parameter differentiable 4-comp HH circuit matching jaxfne.emitters_hh."""
    base_params = make_hh_params(["E"] * HH_N_CELLS)
    cm_j = jnp.asarray(base_params.Cm_uF_cm2, dtype=jnp.float64)
    ena_j = jnp.asarray(base_params.ENa_mV, dtype=jnp.float64)
    ek_j = jnp.asarray(base_params.EK_mV, dtype=jnp.float64)
    el_j = jnp.asarray(base_params.EL_mV, dtype=jnp.float64)

    pre_j = jnp.asarray(topo["edge_pre"], dtype=jnp.int32)
    post_j = jnp.asarray(topo["edge_post"], dtype=jnp.int32)
    prec_j = jnp.asarray(topo["edge_pre_comp"], dtype=jnp.int32)
    postc_j = jnp.asarray(topo["edge_post_comp"], dtype=jnp.int32)
    rec_j = jnp.asarray(topo["edge_receptor"], dtype=jnp.int32)
    n_edges = int(topo["edge_pre"].shape[0])

    erev_j = jnp.asarray([0.0, -80.0], dtype=jnp.float64)
    taur_j = jnp.asarray([0.5, 1.0], dtype=jnp.float64)
    taud_j = jnp.asarray([2.5, 8.0], dtype=jnp.float64)
    vth_j = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    slope_j = jnp.asarray([5.0, 5.0], dtype=jnp.float64)

    la = jnp.asarray(topo["link_child"], dtype=jnp.int32)
    lb = jnp.asarray(topo["link_parent"], dtype=jnp.int32)
    ax0_base = jnp.asarray(topo["axial_base"][:, 0], dtype=jnp.float64)
    ax1_base = jnp.asarray(topo["axial_base"][:, 1], dtype=jnp.float64)
    area_j = jnp.asarray(topo["area_um2"], dtype=jnp.float64)
    lead_j = jnp.asarray(topo["lead_field"], dtype=jnp.float64)
    eye_c = jnp.eye(HH_N_COMP, dtype=jnp.float64)

    @jax.jit
    def forward(theta: jax.Array, i_ext_tnc: jax.Array) -> dict[str, jax.Array]:
        th = jnp.clip(theta, -1.5, 1.5)
        g_na_val = HH_BASE_G["gNa"] * jnp.exp(th[0])
        g_k_val = HH_BASE_G["gK"] * jnp.exp(th[1])
        g_l_val = HH_BASE_G["gL"] * jnp.exp(th[2])
        g_ampa_val = HH_BASE_G["gAMPA"] * jnp.exp(th[3])
        g_gaba_val = HH_BASE_G["gGABA"] * jnp.exp(th[4])
        g_ax_scale = HH_BASE_G["gAxial_scale"] * jnp.exp(th[5])

        w_j = jnp.where(rec_j == 0, g_ampa_val, g_gaba_val)
        ax0 = (g_ax_scale * ax0_base)[None, :] / cm_j[:, None]
        ax1 = (g_ax_scale * ax1_base)[None, :] / cm_j[:, None]
        dt_ax0 = HH_DT_MS * ax0
        dt_ax1 = HH_DT_MS * ax1

        v0 = jnp.full((HH_N_CELLS, HH_N_COMP), HH_V_REST_MV, dtype=jnp.float64)
        m0 = jnp.full((HH_N_CELLS, HH_N_COMP), 0.2, dtype=jnp.float64)
        h0 = jnp.full((HH_N_CELLS, HH_N_COMP), 0.2, dtype=jnp.float64)
        n0 = jnp.full((HH_N_CELLS, HH_N_COMP), 0.2, dtype=jnp.float64)
        s0 = jnp.zeros((n_edges,), dtype=jnp.float64)

        def _body(carry, i_t):
            v, m, h, n, s = carry
            v_pre = v[pre_j, prec_j]
            act = graded_activation(v_pre, vth_j[rec_j], slope_j[rec_j])
            s_new = s + ((-s / taud_j[rec_j]) + act * (1.0 - s) / taur_j[rec_j]) * HH_DT_MS
            gs = w_j * s_new
            flat = (post_j * HH_N_COMP + postc_j).astype(jnp.int32)
            g_syn = jax.ops.segment_sum(gs, flat, num_segments=HH_N_CELLS * HH_N_COMP).reshape(HH_N_CELLS, HH_N_COMP)
            c_syn = jax.ops.segment_sum(gs * erev_j[rec_j], flat, num_segments=HH_N_CELLS * HH_N_COMP).reshape(HH_N_CELLS, HH_N_COMP)

            am, bm, ah, bh, an, bn = _hh_rate_coeffs(v)
            m_n = _exp_euler_gate(m, HH_DT_MS, am, bm)
            h_n = _exp_euler_gate(h, HH_DT_MS, ah, bh)
            n_n = _exp_euler_gate(n, HH_DT_MS, an, bn)

            g_na = g_na_val * (m_n ** 3) * h_n
            g_k = g_k_val * (n_n ** 4)
            g_tot = g_na + g_k + g_l_val + g_syn
            cm_c = cm_j[:, None]
            c_tot = g_na * ena_j[:, None] + g_k * ek_j[:, None] + g_l_val * el_j[:, None] + c_syn + i_t

            diag = 1.0 + HH_DT_MS * g_tot / cm_c
            diag = diag.at[:, la].add(dt_ax0).at[:, lb].add(dt_ax1)
            rhs = v + HH_DT_MS * c_tot / cm_c

            mat = diag[:, :, None] * eye_c[None, :, :]
            mat = mat.at[:, la, lb].add(-dt_ax0)
            mat = mat.at[:, lb, la].add(-dt_ax1)
            v_new = jnp.linalg.solve(mat, rhs[:, :, None])[..., 0]

            # Exact Kirchhoff-conserving axial current entering each compartment (uA/cm2)
            i_ax = jnp.zeros_like(v_new)
            g_ax0 = g_ax_scale * ax0_base  # [3]
            g_ax1 = g_ax_scale * ax1_base  # [3]
            i_ax = i_ax.at[:, la].add(g_ax0[None, :] * (v_new[:, lb] - v_new[:, la]))
            i_ax = i_ax.at[:, lb].add(g_ax1[None, :] * (v_new[:, la] - v_new[:, lb]))
            # Monopole sum_c (A_c * i_ax_c) == 0 identically
            monopole = jnp.sum(i_ax * area_j[None, :], axis=1)
            # Extracellular LFP from pyramidal cells (0..HH_N_E-1)
            lfp_t = jnp.sum(i_ax[:HH_N_E, :] * (area_j * lead_j)[None, :]) * 1e-3
            return (v_new, m_n, h_n, n_n, s_new), (v_new, lfp_t, monopole)

        _, (v_traj, lfp_traj, mono_traj) = jax.lax.scan(_body, (v0, m0, h0, n0, s0), i_ext_tnc)
        return {"V_mV": v_traj, "lfp": lfp_traj, "monopole": mono_traj}

    return forward


def run_throwaway_hh_preflight(topo: dict[str, Any], forward) -> dict[str, Any]:
    """Pre-run verification on throwaway seed 9999 (disjoint from SEEDS_P5D)."""
    with jax.enable_x64():
        return _run_throwaway_hh_preflight_x64(topo, forward)


def _run_throwaway_hh_preflight_x64(topo: dict[str, Any], forward) -> dict[str, Any]:
    i_train = make_hh_stimuli("train")
    th0 = jnp.zeros((6,), dtype=jnp.float64)
    out_diff = forward(th0, jnp.asarray(i_train))

    # 1. Exact Kirchhoff monopole conservation
    max_monopole = float(jnp.max(jnp.abs(out_diff["monopole"])))

    # 2. Exact parity with jaxfne.emitters_hh.simulate_hh at g_axial_scale=1.0
    # Note: simulate_hh takes I_ext [T, N] onto stim_comp=0, so test parity on somatic-only drive
    i_soma_only = np.zeros_like(i_train)
    i_soma_only[:, :, 0] = i_train[:, :, 0]
    out_diff_soma = forward(th0, jnp.asarray(i_soma_only))
    w_ref = np.where(topo["edge_receptor"] == 0, HH_BASE_G["gAMPA"], HH_BASE_G["gGABA"])
    out_ref = simulate_hh(
        make_hh_params(["E"] * HH_N_CELLS),
        n_steps=HH_N_STEPS,
        dt_ms=HH_DT_MS,
        edge_pre=topo["edge_pre"],
        edge_post=topo["edge_post"],
        edge_weight=w_ref,
        edge_receptor=topo["edge_receptor"],
        edge_pre_comp=topo["edge_pre_comp"],
        edge_post_comp=topo["edge_post_comp"],
        receptor_e_rev=(0.0, -80.0),
        receptor_tau_r=(0.5, 1.0),
        receptor_tau_d=(2.5, 8.0),
        receptor_slope=(5.0, 5.0),
        receptor_vth=(0.0, 0.0),
        receptor_s0=0.0,
        I_ext=i_soma_only[:, :, 0],
        morphology=topo["morph"],
        stim_comp=0,
        record_comp=0,
        record_v=True,
    )
    max_parity_diff_mv = float(np.max(np.abs(np.asarray(out_diff_soma["V_mV"]) - np.asarray(out_ref["V_mV"]))))

    # 3. Finite nonzero 6-parameter gradients & biophysical stiffness ratio
    rng = np.random.default_rng(THROWAWAY_SEED)
    th_star = jnp.asarray(rng.uniform(-0.4, 0.4, size=(6,)), dtype=jnp.float64)
    target = forward(th_star, jnp.asarray(i_train))
    lfp_scale = float(jnp.std(target["lfp"]) + 1e-6)

    def _data_loss(th):
        o = forward(th, jnp.asarray(i_train))
        return jnp.mean(((o["lfp"] - target["lfp"]) / lfp_scale) ** 2)

    i_probe = jnp.asarray(make_hh_stimuli("probe"))

    def _aux_loss(th):
        o = forward(th, i_probe)
        act_e = jnp.mean(graded_activation(o["V_mV"][:, :HH_N_E, 0], -20.0, 8.0))
        rate_pen = jnp.maximum(0.0, 0.04 - act_e) ** 2 + jnp.maximum(0.0, act_e - 0.18) ** 2
        v_mean = jnp.mean(o["V_mV"][:, :HH_N_E, 0])
        v_pen = jnp.maximum(0.0, -72.0 - v_mean) ** 2 + jnp.maximum(0.0, v_mean - (-45.0)) ** 2
        prior_pen = 0.05 * jnp.mean(th ** 2)
        return 10.0 * rate_pen + 0.01 * v_pen + prior_pen

    g_data = np.asarray(jax.grad(_data_loss)(th0), dtype=np.float64)
    g_aux = np.asarray(jax.grad(_aux_loss)(th_star), dtype=np.float64)
    group_norms = {
        name: float(np.linalg.norm(g_data[list(idx)]))
        for name, idx in zip(HH_GROUP_NAMES, HH_GROUP_SPEC)
    }
    stiffness_ratio = max(group_norms.values()) / max(min(group_norms.values()), 1e-12)

    assert max_monopole < 1e-11, f"Kirchhoff monopole violation: {max_monopole}"
    assert max_parity_diff_mv < 1e-3, f"simulate_hh parity violation: {max_parity_diff_mv} mV"
    assert np.all(np.isfinite(g_data)) and np.all(np.abs(g_data) > 0.0), f"Bad data grads: {g_data}"
    assert np.all(np.isfinite(g_aux)) and np.all(np.abs(g_aux) > 0.0), f"Bad aux grads: {g_aux}"

    return {
        "throwaway_seed": THROWAWAY_SEED,
        "max_abs_monopole": max_monopole,
        "simulate_hh_parity_max_abs_diff_mV": max_parity_diff_mv,
        "data_grad_all_finite_nonzero": True,
        "aux_grad_all_finite_nonzero": True,
        "group_grad_norms": group_norms,
        "group_stiffness_ratio": float(stiffness_ratio),
    }


def _run_track2_seed_regime(
    seed: int,
    regime: str,
    forward,
    i_train_j: jax.Array,
    i_test_j: jax.Array,
    i_probe_j: jax.Array,
) -> dict[str, dict[str, Any]]:
    """Run all 8 Track 2 arms on one (seed, regime) with exact paired initialization & noise."""
    rng = np.random.default_rng(int(seed) * 31 + TRACK2_REGIMES.index(regime) * 17)
    th_star = rng.uniform(-0.55, 0.55, size=(6,)).astype(np.float64)
    delta = rng.normal(0.0, 1.0, size=(6,))
    delta = delta / max(float(np.linalg.norm(delta)), 1e-8) * 0.90
    th_init = np.clip(th_star + delta, -1.4, 1.4).astype(np.float64)

    target_train = forward(jnp.asarray(th_star), i_train_j)
    target_test = forward(jnp.asarray(th_star), i_test_j)
    lfp_star = target_train["lfp"]
    v_star = target_train["V_mV"][:, :HH_N_E, 0]
    lfp_scale = jnp.maximum(jnp.std(lfp_star), 1e-5)
    v_scale = jnp.maximum(jnp.std(v_star), 1e-5)

    # Pre-generate deterministic per-step sub-window masks & sensor noise (up to 3x base steps for wall-matched arms)
    max_steps = TRACK2_BASE_STEPS * 3
    win_len = 100  # 10.0 ms sub-window out of 25.0 ms
    win_starts = rng.integers(0, HH_N_STEPS - win_len + 1, size=(max_steps,))
    noise_unit = rng.normal(0.0, 1.0, size=(max_steps, HH_N_STEPS)).astype(np.float64)

    @jax.jit
    def _grad_data_b1(th: jax.Array) -> jax.Array:
        def _loss(x):
            o = forward(x, i_train_j)
            l_lfp = jnp.mean(((o["lfp"] - lfp_star) / lfp_scale) ** 2)
            l_v = jnp.mean(((o["V_mV"][:, :HH_N_E, 0] - v_star) / v_scale) ** 2)
            return 0.5 * (l_lfp + l_v)
        return jax.grad(_loss)(th)

    @jax.jit
    def _grad_data_partial(th: jax.Array, start_idx: jax.Array, noise_vec: jax.Array, noise_std: jax.Array, drive_shift: jax.Array) -> jax.Array:
        i_mod = i_train_j.at[:, :HH_N_E, 3].add(drive_shift)
        y_obs = lfp_star + noise_std * lfp_scale * noise_vec
        idx = jnp.arange(HH_N_STEPS)
        mask = ((idx >= start_idx) & (idx < start_idx + win_len)).astype(jnp.float64)

        def _loss(x):
            o = forward(x, i_mod)
            err = ((o["lfp"] - y_obs) / lfp_scale) ** 2
            return jnp.sum(err * mask) / jnp.maximum(jnp.sum(mask), 1.0)
        return jax.grad(_loss)(th)

    @jax.jit
    def _grad_aux(th: jax.Array) -> jax.Array:
        def _loss(x):
            o = forward(x, i_probe_j)
            act_e = jnp.mean(graded_activation(o["V_mV"][:, :HH_N_E, 0], -20.0, 8.0))
            rate_pen = jnp.maximum(0.0, 0.04 - act_e) ** 2 + jnp.maximum(0.0, act_e - 0.18) ** 2
            v_mean = jnp.mean(o["V_mV"][:, :HH_N_E, 0])
            v_pen = jnp.maximum(0.0, -72.0 - v_mean) ** 2 + jnp.maximum(0.0, v_mean - (-45.0)) ** 2
            prior_pen = 0.05 * jnp.mean(x ** 2)
            return 10.0 * rate_pen + 0.01 * v_pen + prior_pen
        return jax.grad(_loss)(th)

    # Warm-up JIT compilation outside wall-clock timing
    _ = _grad_data_b1(jnp.asarray(th_init)).block_until_ready()
    _ = _grad_data_partial(jnp.asarray(th_init), jnp.asarray(0), jnp.asarray(noise_unit[0]), jnp.asarray(0.5), jnp.asarray(0.0)).block_until_ready()
    _ = _grad_aux(jnp.asarray(th_init)).block_until_ready()

    def _run_one(arm: str, n_steps: int, ref_alpha_mean: float | None = None) -> dict[str, Any]:
        th = jnp.asarray(th_init)
        if arm in ("M0a-Supervised-AdamW", "M0a-WallMatched-AdamW"):
            tx = optax.adamw(learning_rate=0.04, weight_decay=0.0)
            st = tx.init(th)
            uses_aux = False
        elif arm == "M0c-WallMatched-SGD":
            tx = optax.sgd(learning_rate=0.03, momentum=0.85)
            st = tx.init(th)
            uses_aux = False
        elif arm == "M0b-Static-GSDR-0.90":
            tx = agsdr_optax_transform(optax.adamw(learning_rate=0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.90)
            st = tx.init(th)
            uses_aux = True
        elif arm == "M1-Static-GSDR-0.50":
            tx = agsdr_optax_transform(optax.adamw(learning_rate=0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=0.50)
            st = tx.init(th)
            uses_aux = True
        elif arm == "N1-StateDependent-MSE-Safe":
            tx = state_dependent_agsdr_optax_transform(optax.adamw(learning_rate=0.04, weight_decay=0.0), ema_slow=0.90, ema_fast=0.50)
            st = tx.init(th)
            uses_aux = True
        elif arm == "N2-StateDependent-MatchedMean":
            assert ref_alpha_mean is not None
            tx = agsdr_optax_transform(optax.adamw(learning_rate=0.04, weight_decay=0.0), mode="static_gsdr", static_alpha=ref_alpha_mean)
            st = tx.init(th)
            uses_aux = True
        elif arm == "N3-AGSDR-B-Layer":
            tx = state_dependent_agsdr_optax_transform(
                optax.adamw(learning_rate=0.04, weight_decay=0.0),
                ema_slow=0.90,
                ema_fast=0.50,
                group_spec=HH_GROUP_SPEC,
            )
            st = tx.init(th)
            uses_aux = True
        else:
            raise ValueError(f"Unknown Track 2 arm: {arm}")

        alphas_rec: list[Any] = []
        err_curve: list[float] = []
        init_err = float(np.linalg.norm(th_init - th_star))

        t0 = time.perf_counter()
        for t in range(n_steps):
            if regime == "B1-Clean-FullObs":
                g_s = _grad_data_b1(th)
            elif regime == "B2-Noisy-PartialLFP":
                g_s = _grad_data_partial(th, jnp.asarray(win_starts[t]), jnp.asarray(noise_unit[t]), jnp.asarray(0.85), jnp.asarray(0.0))
            else:  # B3-Nonstat-BiophysShift
                in_burst = 40 <= (t % TRACK2_BASE_STEPS) < 80
                n_std = 3.40 if in_burst else 0.85
                d_shift = 2.0 if in_burst else 0.0
                g_s = _grad_data_partial(th, jnp.asarray(win_starts[t]), jnp.asarray(noise_unit[t]), jnp.asarray(n_std), jnp.asarray(d_shift))

            g_s = jnp.clip(g_s, -10.0, 10.0)
            if uses_aux:
                g_r = jnp.clip(_grad_aux(th), -10.0, 10.0)
                upd, st = tx.update(g_s, st, th, aux_updates=g_r)
                alphas_rec.append(np.asarray(st.cached_alpha, dtype=np.float64).tolist())
            else:
                upd, st = tx.update(g_s, st, th)
                alphas_rec.append(1.0)
            th = jnp.clip(optax.apply_updates(th, upd), -1.45, 1.45)

            if (t + 1) % max(1, n_steps // 10) == 0:
                err_curve.append(float(np.linalg.norm(np.asarray(th) - th_star)))
        jax.block_until_ready(th)
        t_total_s = time.perf_counter() - t0

        th_np = np.asarray(th, dtype=np.float64)
        theta_err = float(np.linalg.norm(th_np - th_star))
        out_test = forward(th, i_test_j)
        heldout_lfp_rmse = float(jnp.sqrt(jnp.mean((out_test["lfp"] - target_test["lfp"]) ** 2)))
        heldout_v_rmse = float(jnp.sqrt(jnp.mean((out_test["V_mV"][:, :HH_N_E, 0] - target_test["V_mV"][:, :HH_N_E, 0]) ** 2)))
        auac = float(np.mean([-math.log(max(e, 1e-6)) for e in err_curve])) if err_curve else -math.log(max(theta_err, 1e-6))
        err_red_per_s = (init_err - theta_err) / max(t_total_s, 1e-6)

        if arm == "N3-AGSDR-B-Layer":
            a_arr = np.asarray(alphas_rec, dtype=np.float64)  # [T, 3]
            alpha_summary = {
                "mean": float(np.mean(a_arr)),
                "group_means": {name: float(np.mean(a_arr[:, i])) for i, name in enumerate(HH_GROUP_NAMES)},
            }
        else:
            a_arr = np.asarray(alphas_rec, dtype=np.float64)
            alpha_summary = {"mean": float(np.mean(a_arr)), "std": float(np.std(a_arr))}

        return {
            "theta_err_l2": theta_err,
            "heldout_lfp_rmse": heldout_lfp_rmse,
            "heldout_v_rmse": heldout_v_rmse,
            "auac": auac,
            "t_total_s": float(t_total_s),
            "n_steps": int(n_steps),
            "err_red_per_s": float(err_red_per_s),
            "alpha_summary": alpha_summary,
        }

    res: dict[str, dict[str, Any]] = {}
    # Run N1 first to get exact realized alpha mean (for N2) and wall-clock time (for WallMatched baselines)
    res["N1-StateDependent-MSE-Safe"] = _run_one("N1-StateDependent-MSE-Safe", TRACK2_BASE_STEPS)
    n1_alpha_mean = float(res["N1-StateDependent-MSE-Safe"]["alpha_summary"]["mean"])
    n1_wall_s = float(res["N1-StateDependent-MSE-Safe"]["t_total_s"])

    res["M0a-Supervised-AdamW"] = _run_one("M0a-Supervised-AdamW", TRACK2_BASE_STEPS)
    m0a_per_step = max(res["M0a-Supervised-AdamW"]["t_total_s"] / TRACK2_BASE_STEPS, 1e-6)
    wall_steps = int(np.clip(round(n1_wall_s / m0a_per_step), TRACK2_BASE_STEPS, TRACK2_BASE_STEPS * 3))

    res["M0a-WallMatched-AdamW"] = _run_one("M0a-WallMatched-AdamW", wall_steps)
    res["M0c-WallMatched-SGD"] = _run_one("M0c-WallMatched-SGD", wall_steps)
    res["M0b-Static-GSDR-0.90"] = _run_one("M0b-Static-GSDR-0.90", TRACK2_BASE_STEPS)
    res["M1-Static-GSDR-0.50"] = _run_one("M1-Static-GSDR-0.50", TRACK2_BASE_STEPS)
    res["N2-StateDependent-MatchedMean"] = _run_one("N2-StateDependent-MatchedMean", TRACK2_BASE_STEPS, ref_alpha_mean=n1_alpha_mean)
    res["N3-AGSDR-B-Layer"] = _run_one("N3-AGSDR-B-Layer", TRACK2_BASE_STEPS)
    return res


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_p5d_figure(receipt: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=180)

    # Row 0: Track 1 (SNN Nominal, MLP Nominal, Wall-clock efficiency)
    t1_arms = ["M0a-Supervised-AdamW", "M0b-Static-GSDR-0.90", "N1-StateDependent-MSE-Safe", "N2-StateDependent-MatchedMean", "M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"]
    t1_labels = ["M0a", "M0b", "N1", "N2", "M5", "M6"]
    colors = ["#4c72b0", "#55a868", "#dd8452", "#c44e52", "#8172b3", "#937860"]

    for col, (task, title) in enumerate([("snn", "Track 1: 10% Sparse LIF SNN (Nominal)"), ("mlp", "Track 1: Optax JIT MLP (Nominal)")]):
        ax = axes[0, col]
        means = [receipt["track1"]["summary"][task]["Nominal"][a]["final_acc_mean"] * 100.0 for a in t1_arms]
        sems = [receipt["track1"]["summary"][task]["Nominal"][a]["final_acc_sem"] * 100.0 for a in t1_arms]
        ax.bar(t1_labels, means, yerr=sems, capsize=3, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 2]
    eff_snn = [receipt["track1"]["summary"]["snn"]["Nominal"][a]["acc_per_s_mean"] for a in t1_arms]
    ax.bar(t1_labels, eff_snn, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Accuracy / s (SNN)")
    ax.set_title("Track 1: End-to-End Efficiency (incl. AdEx)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Row 1: Track 2 (B1, B2, B3 parameter recovery error)
    t2_arms = ["M0a-WallMatched-AdamW", "M0c-WallMatched-SGD", "M0b-Static-GSDR-0.90", "M1-Static-GSDR-0.50", "N1-StateDependent-MSE-Safe", "N3-AGSDR-B-Layer"]
    t2_labels = ["AdamW*", "SGD*", "GSDR.9", "GSDR.5", "N1", "N3"]
    t2_colors = ["#4c72b0", "#64b5cd", "#55a868", "#ccb974", "#dd8452", "#c44e52"]

    for col, reg in enumerate(TRACK2_REGIMES):
        ax = axes[1, col]
        means = [receipt["track2"]["summary"][reg][a]["theta_err_l2_mean"] for a in t2_arms]
        sems = [receipt["track2"]["summary"][reg][a]["theta_err_l2_sem"] for a in t2_arms]
        ax.bar(t2_labels, means, yerr=sems, capsize=3, color=t2_colors, edgecolor="black", linewidth=0.6)
        ax.set_ylabel(r"$\|\hat{\theta}-\theta^*\|_2$ (lower is better)")
        ax.set_title(f"Track 2 HH: {reg}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("AGSDR-P5d (n=12): Nonoscillatory Reference & Complex 4-Comp HH Biophysics", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main single-pass runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Execute AGSDR-P5d v2 single-pass.")
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-fig", type=Path, default=OUT_FIG)
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    print(f"[AGSDR-P5d v2] jaxfne=={jaxfne.__version__}, optax=={optax.__version__}, seeds={SEEDS_P5D}", flush=True)

    # 1. Track 2 pre-flight throwaway verification (seed 9999, x64)
    with jax.enable_x64():
        topo = build_hh_circuit_topology()
        forward = build_differentiable_hh_forward(topo)
        preflight = run_throwaway_hh_preflight(topo, forward)
    print(
        f"[Preflight seed 9999] max_monopole={preflight['max_abs_monopole']:.2e}, "
        f"simulate_hh_parity={preflight['simulate_hh_parity_max_abs_diff_mV']:.2e} mV, "
        f"stiffness_ratio={preflight['group_stiffness_ratio']:.2f}x",
        flush=True,
    )

    # 2. Track 1 execution (n=12 seeds)
    t1_raw: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        task: {pert: {arm: [] for arm in TRACK1_ARMS} for pert in TRACK1_PERTS}
        for task in ("snn", "mlp")
    }
    for s_idx, seed in enumerate(SEEDS_P5D):
        spec = p5c.build_ping_network_spec(seed)
        ol_trace = p5c.run_openloop_adex_trace(spec)
        for pert in TRACK1_PERTS:
            for task, fn in (("snn", _run_track1_snn_arm), ("mlp", _run_track1_mlp_arm)):
                r_n1 = fn("N1-StateDependent-MSE-Safe", pert, seed, spec, ol_trace)
                t1_raw[task][pert]["N1-StateDependent-MSE-Safe"].append({k: v for k, v in r_n1.items() if k != "alphas"})
                for arm in TRACK1_ARMS:
                    if arm == "N1-StateDependent-MSE-Safe":
                        continue
                    ref_a = r_n1["alphas"] if arm == "N2-StateDependent-MatchedMean" else None
                    r = fn(arm, pert, seed, spec, ol_trace, ref_alphas=ref_a)
                    t1_raw[task][pert][arm].append({k: v for k, v in r.items() if k != "alphas"})
        print(f"[Track 1] completed seed {seed} ({s_idx + 1}/{len(SEEDS_P5D)})", flush=True)

    # Track 1 summary & confirmatory contrasts
    t1_summary: dict[str, Any] = {"snn": {}, "mlp": {}}
    t1_contrasts: dict[str, Any] = {}
    for task, eq_m, mean_m in (("snn", 1.5, 2.0), ("mlp", 1.0, 1.5)):
        for pert in TRACK1_PERTS:
            t1_summary[task][pert] = {}
            for arm in TRACK1_ARMS:
                rows = t1_raw[task][pert][arm]
                accs = [r["final_acc"] for r in rows]
                ts = [r["t_total_s"] for r in rows]
                eff = [r["final_acc"] / max(r["t_total_s"], 1e-6) for r in rows]
                t1_summary[task][pert][arm] = {
                    "final_acc_mean": float(np.mean(accs)),
                    "final_acc_sem": float(np.std(accs, ddof=1) / math.sqrt(len(accs))),
                    "t_total_s_mean": float(np.mean(ts)),
                    "acc_per_s_mean": float(np.mean(eff)),
                    "alpha_mean": float(np.mean([r["moments"]["alpha_mean"] for r in rows])),
                }
            # Confirmatory family: N1 vs M0a, M0b, N2, M5, M6 (in percentage points)
            n1_pp = [r["final_acc"] * 100.0 for r in t1_raw[task][pert]["N1-StateDependent-MSE-Safe"]]
            for comp in ("M0a-Supervised-AdamW", "M0b-Static-GSDR-0.90", "N2-StateDependent-MatchedMean", "M5-Endog-OpenLoop", "M6-Endog-ClosedLoop"):
                c_pp = [r["final_acc"] * 100.0 for r in t1_raw[task][pert][comp]]
                t1_contrasts[f"{task}:{pert}:N1_vs_{comp}"] = paired_contrast_stats(
                    n1_pp, c_pp, higher_is_better=True, eq_margin=eq_m, meaningful_margin=mean_m, scale_pct=False
                )
    apply_holm_and_classify(t1_contrasts, alpha=0.05)

    # 3. Track 2 execution (n=12 seeds x 3 regimes x 8 arms, x64)
    with jax.enable_x64():
        i_train_j = jnp.asarray(make_hh_stimuli("train"))
        i_test_j = jnp.asarray(make_hh_stimuli("test"))
        i_probe_j = jnp.asarray(make_hh_stimuli("probe"))

        t2_raw: dict[str, dict[str, list[dict[str, Any]]]] = {
            reg: {arm: [] for arm in TRACK2_ARMS} for reg in TRACK2_REGIMES
        }
        for s_idx, seed in enumerate(SEEDS_P5D):
            for reg in TRACK2_REGIMES:
                res_sr = _run_track2_seed_regime(seed, reg, forward, i_train_j, i_test_j, i_probe_j)
                for arm in TRACK2_ARMS:
                    t2_raw[reg][arm].append(res_sr[arm])
            print(f"[Track 2] completed seed {seed} ({s_idx + 1}/{len(SEEDS_P5D)})", flush=True)

    t2_summary: dict[str, Any] = {}
    t2_contrasts: dict[str, Any] = {}
    comparators = ("M0a-WallMatched-AdamW", "M0c-WallMatched-SGD", "M0b-Static-GSDR-0.90", "M1-Static-GSDR-0.50")
    for reg in TRACK2_REGIMES:
        t2_summary[reg] = {}
        for arm in TRACK2_ARMS:
            rows = t2_raw[reg][arm]
            errs = [r["theta_err_l2"] for r in rows]
            lfps = [r["heldout_lfp_rmse"] for r in rows]
            vs = [r["heldout_v_rmse"] for r in rows]
            ts = [r["t_total_s"] for r in rows]
            t2_summary[reg][arm] = {
                "theta_err_l2_mean": float(np.mean(errs)),
                "theta_err_l2_sem": float(np.std(errs, ddof=1) / math.sqrt(len(errs))),
                "heldout_lfp_rmse_mean": float(np.mean(lfps)),
                "heldout_lfp_rmse_sem": float(np.std(lfps, ddof=1) / math.sqrt(len(lfps))),
                "heldout_v_rmse_mean": float(np.mean(vs)),
                "t_total_s_mean": float(np.mean(ts)),
                "n_steps_mean": float(np.mean([r["n_steps"] for r in rows])),
                "alpha_mean": float(np.mean([r["alpha_summary"]["mean"] for r in rows])),
            }
            if arm == "N3-AGSDR-B-Layer":
                t2_summary[reg][arm]["group_alpha_means"] = {
                    g: float(np.mean([r["alpha_summary"]["group_means"][g] for r in rows]))
                    for g in HH_GROUP_NAMES
                }

        for cand in ("N1-StateDependent-MSE-Safe", "N3-AGSDR-B-Layer"):
            for comp in comparators:
                for metric in ("theta_err_l2", "heldout_lfp_rmse"):
                    va = [r[metric] for r in t2_raw[reg][cand]]
                    vb = [r[metric] for r in t2_raw[reg][comp]]
                    t2_contrasts[f"{reg}:{cand}_vs_{comp}:{metric}"] = paired_contrast_stats(
                        va, vb, higher_is_better=False, eq_margin=5.0, meaningful_margin=10.0, scale_pct=True
                    )
    apply_holm_and_classify(t2_contrasts, alpha=0.05)

    # 4. Automated Title Gating Check (SPEC_AGSDR_P5D_STATE_DEPENDENT_REFERENCE.md §5)
    title_gate_details: dict[str, Any] = {}
    any_passed = False
    for cand in ("N1-StateDependent-MSE-Safe", "N3-AGSDR-B-Layer"):
        b1_no_harm = (
            not t2_contrasts[f"B1-Clean-FullObs:{cand}_vs_M0a-WallMatched-AdamW:theta_err_l2"]["statistical_harm"]
            and not t2_contrasts[f"B1-Clean-FullObs:{cand}_vs_M0a-WallMatched-AdamW:heldout_lfp_rmse"]["statistical_harm"]
        )
        reg_pass = {}
        for reg in ("B2-Noisy-PartialLFP", "B3-Nonstat-BiophysShift"):
            all_sup = all(
                t2_contrasts[f"{reg}:{cand}_vs_{comp}:{metric}"]["verdict_3way"] == "SUPERIOR"
                for comp in comparators
                for metric in ("theta_err_l2", "heldout_lfp_rmse")
            )
            reg_pass[reg] = bool(all_sup)
        cand_pass = bool(b1_no_harm and (reg_pass["B2-Noisy-PartialLFP"] or reg_pass["B3-Nonstat-BiophysShift"]))
        title_gate_details[cand] = {"b1_no_harm": b1_no_harm, "regimes_all_superior": reg_pass, "passed": cand_pass}
        any_passed = any_passed or cand_pass

    receipt = {
        "schema": "agsdr.p5d.v1",
        "protocol_sha": PROTOCOL_SHA,
        "jaxfne_version": jaxfne.__version__,
        "optax_version": optax.__version__,
        "seeds": SEEDS_P5D,
        "df": DF,
        "arm_meta": ARM_META,
        "preflight_seed_9999": preflight,
        "track1": {
            "arms": TRACK1_ARMS,
            "perturbations": TRACK1_PERTS,
            "summary": t1_summary,
            "contrasts": t1_contrasts,
            "raw": t1_raw,
        },
        "track2": {
            "arms": TRACK2_ARMS,
            "regimes": TRACK2_REGIMES,
            "summary": t2_summary,
            "contrasts": t2_contrasts,
            "raw": t2_raw,
        },
        "title_gating": {
            "passed": bool(any_passed),
            "details": title_gate_details,
        },
        "wall_time_s": float(time.perf_counter() - t_wall0),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    plot_p5d_figure(receipt, args.out_fig)
    print(
        f"[AGSDR-P5d v2 DONE] wall_time={receipt['wall_time_s']:.1f}s, "
        f"title_gating_passed={receipt['title_gating']['passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
