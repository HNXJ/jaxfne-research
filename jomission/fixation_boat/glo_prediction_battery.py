"""Shared prediction-battery utilities for Fixation-GLO (Blocks 10–12 & confirmation).

Provides:
  - Frozen condition tables distinguishing fresh-network replication (9 Block 10B
    conditions, containing locally D-optimal 4-condition D3) from generalization
    to 3 strictly unseen experimental perturbations.
  - Exact stratified, counterbalanced sequence generation (80/20 main, 50/50 ctrl;
    zero omissions, no empty GO blocks).
  - Frozen B8_A perturbation spiking runner returning per-seed (n=8) LO/GO Hz,
    P3/P4 decomposition, PFC_tgt dP4, per-seed cos(h_pen, h_fin), and P4 rates.
  - Multiplicity adjustment (within-family Holm-Bonferroni, global BH FDR).
  - Seed-aware contextual-state similarity law (U-1) with LOCO sensitivity.
  - Out-of-sample generalization evaluator (U-2) for unseen perturbations.
  - Physiological admissibility checker across Nominal and perturbation conditions.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import stats

from jomission.fixation_boat.glo_cascade import (
    C3_ALPHA,
    C3_BETA,
    C3_GATE,
    C3_SIGMA,
    C3_TAU1_NP,
    C3_TAU2_NP,
    C3_THETA_NP,
)
from jomission.fixation_boat.glo_full288 import (
    HALF_L,
    N_E,
    N_L,
    N_PV,
    N_TOT,
    N_TRACE,
)
from jomission.fixation_boat.glo_replication_eval import AREAS, area_group_indices
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference

# Exact 9 Block 10B replication conditions (tested on DEV_SEEDS_8).
REPLICATION_CONDITIONS_9: list[tuple[str, dict[str, Any]]] = [
    ("Nominal",      {"slot_dur_s": 0.50,  "iti_s": 2.0, "n_rep": 4, "tau_std_s": 0.65}),
    ("P_A_FastSOA",  {"slot_dur_s": 0.25,  "iti_s": 2.0, "n_rep": 4, "tau_std_s": 0.65}),
    ("P_A_SlowSOA",  {"slot_dur_s": 1.00,  "iti_s": 2.0, "n_rep": 4, "tau_std_s": 0.65}),
    ("P_B_Rep3",     {"slot_dur_s": 0.50,  "iti_s": 2.0, "n_rep": 3, "tau_std_s": 0.65}),
    ("P_B_Rep6",     {"slot_dur_s": 0.50,  "iti_s": 2.0, "n_rep": 6, "tau_std_s": 0.65}),
    ("P_C_ShortITI", {"slot_dur_s": 0.50,  "iti_s": 0.5, "n_rep": 4, "tau_std_s": 0.65}),
    ("P_C_LongITI",  {"slot_dur_s": 0.50,  "iti_s": 6.0, "n_rep": 4, "tau_std_s": 0.65}),
    ("P_D_FastSTD",  {"slot_dur_s": 0.50,  "iti_s": 2.0, "n_rep": 4, "tau_std_s": 0.25}),
    ("P_D_SlowSTD",  {"slot_dur_s": 0.50,  "iti_s": 2.0, "n_rep": 4, "tau_std_s": 1.50}),
]

D3_SUBSET_NAMES: tuple[str, ...] = ("Nominal", "P_A_FastSOA", "P_B_Rep3", "P_D_FastSTD")

# 3 strictly held-out unseen perturbations (NEVER simulated on DEV_SEEDS_8).
UNSEEN_GENERALIZATION_CONDITIONS_3: list[tuple[str, dict[str, Any]]] = [
    ("U_MidSOA_0p75s",       {"slot_dur_s": 0.375, "iti_s": 2.0, "n_rep": 4, "tau_std_s": 0.65}),
    ("U_Rep5_MidITI",        {"slot_dur_s": 0.50,  "iti_s": 1.0, "n_rep": 5, "tau_std_s": 0.65}),
    ("U_Joint_Rep3_FastSTD", {"slot_dur_s": 0.50,  "iti_s": 2.0, "n_rep": 3, "tau_std_s": 0.35}),
]


def generate_stratified_nrep_seqs(
    seeds: list[int],
    block_type: str,
    n_tr: int,
    n_rep: int,
    offset: int,
    lo_prob: float = 0.80,
) -> np.ndarray:
    """Return int32 token indices ``(n_tr, S, n_rep)``, counterbalanced by ``si % 2 == 0``.

    Uses exact stratified counts (zero empty-GO-trial risk, zero omission tokens):
      - ``habituation``: 100% local-oddball (standard) sequences.
      - ``main``: exactly ``round(n_tr * lo_prob)`` LO and ``n_tr - n_lo`` GO, shuffled.
      - ``ctrl``: exactly ``n_tr // 2`` of each uniform token sequence, shuffled.
    """
    S = len(seeds)
    arr = np.zeros((n_tr, S, n_rep), dtype=np.int32)
    for si, sv in enumerate(seeds):
        rng = np.random.default_rng(int(sv) + int(offset))
        std_tok = 0 if si % 2 == 0 else 1
        dev_tok = 1 - std_tok
        if block_type == "habituation":
            arr[:, si, :] = std_tok
            arr[:, si, -1] = dev_tok
        elif block_type == "main":
            n_lo = int(round(n_tr * lo_prob))
            is_lo = np.zeros(n_tr, dtype=bool)
            is_lo[:n_lo] = True
            rng.shuffle(is_lo)
            arr[:, si, :] = std_tok
            arr[is_lo, si, -1] = dev_tok
        elif block_type == "ctrl":
            n_a = n_tr // 2
            is_std = np.zeros(n_tr, dtype=bool)
            is_std[:n_a] = True
            rng.shuffle(is_std)
            arr[is_std, si, :] = std_tok
            arr[~is_std, si, :] = dev_tok
        else:
            raise ValueError(f"Unknown block_type: {block_type}")
    return arr


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving key order."""
    keys = list(p_values.keys())
    m = len(keys)
    if m == 0:
        return {}
    order = sorted(range(m), key=lambda i: float(p_values[keys[i]]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[keys[idx]]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return {keys[i]: float(adj[i]) for i in range(m)}


def benjamini_hochberg_fdr(p_values: dict[str, float]) -> dict[str, float]:
    """Exact step-up Benjamini-Hochberg FDR q-values preserving key order."""
    keys = list(p_values.keys())
    m = len(keys)
    if m == 0:
        return {}
    order = sorted(range(m), key=lambda i: float(p_values[keys[i]]))
    qvals = [0.0] * m
    running_min = 1.0
    for rev_pos in range(m - 1, -1, -1):
        idx = order[rev_pos]
        rank_1 = rev_pos + 1
        val = min(1.0, (m / rank_1) * float(p_values[keys[idx]]))
        running_min = min(running_min, val)
        qvals[idx] = running_min
    return {keys[i]: float(qvals[i]) for i in range(m)}


def apply_family_and_global_multiplicity(
    contrasts_by_family: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Apply within-family Holm (exact p_sf & paired_t_p) and global BH FDR (exact p_sf)."""
    global_psf: dict[str, float] = {}
    fam_holm_psf: dict[str, dict[str, float]] = {}
    fam_holm_pt: dict[str, dict[str, float]] = {}

    for fam, cdict in contrasts_by_family.items():
        raw_psf = {k: float(v["exact_sign_flip_p_two_sided"]) for k, v in cdict.items()}
        raw_pt = {
            k: float(v["paired_t_p"]) if v.get("paired_t_p") is not None else 1.0
            for k, v in cdict.items()
        }
        fam_holm_psf[fam] = holm_bonferroni_adjust(raw_psf)
        fam_holm_pt[fam] = holm_bonferroni_adjust(raw_pt)
        for k, pv in raw_psf.items():
            global_psf[f"{fam}::{k}"] = pv

    global_bh = benjamini_hochberg_fdr(global_psf)
    return {
        "n_primary_contrasts": len(global_psf),
        "within_family_holm_p_sf": fam_holm_psf,
        "within_family_holm_paired_t_p": fam_holm_pt,
        "global_bh_q_p_sf": global_bh,
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    return float(stats.pearsonr(x, y).statistic)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    return float(stats.spearmanr(x, y).statistic)


def seed_aware_overlap_law(
    cond_results: dict[str, dict[str, Any]],
    cond_names: list[str],
) -> dict[str, Any]:
    """Evaluate contextual-state similarity law U-1 with independent seed-level inference and LOCO."""
    n_c = len(cond_names)
    n_s = len(cond_results[cond_names[0]]["GO_hz"]["PFC"]["per_seed"])
    cos_mat = np.zeros((n_s, n_c), dtype=np.float64)
    go_mat = np.zeros((n_s, n_c), dtype=np.float64)
    for ci, nm in enumerate(cond_names):
        cos_mat[:, ci] = np.asarray(cond_results[nm]["cos_h_pen_fin"]["per_seed"], dtype=np.float64)
        go_mat[:, ci] = np.asarray(cond_results[nm]["GO_hz"]["PFC"]["per_seed"], dtype=np.float64)

    r_per_seed = []
    rho_per_seed = []
    slope_per_seed = []
    intercept_per_seed = []
    for si in range(n_s):
        x, y = cos_mat[si], go_mat[si]
        r_per_seed.append(_safe_pearson(x, y))
        rho_per_seed.append(_safe_spearman(x, y))
        if np.std(x) > 1e-12:
            slope, intercept = np.polyfit(x, y, 1)
            slope_per_seed.append(float(slope))
            intercept_per_seed.append(float(intercept))
        else:
            slope_per_seed.append(0.0)
            intercept_per_seed.append(float(np.mean(y)))

    # Condition-mean pooled correlation (reported strictly as secondary/descriptive)
    cos_mean = np.mean(cos_mat, axis=0)
    go_mean = np.mean(go_mat, axis=0)
    pr_res = stats.pearsonr(cos_mean, go_mean)
    sp_res = stats.spearmanr(cos_mean, go_mean)

    # Leave-one-condition-out (LOCO) sensitivity across both seed-level and mean-level
    loco_rows: list[dict[str, Any]] = []
    oos_preds = np.zeros(n_c, dtype=np.float64)
    for drop_i, drop_nm in enumerate(cond_names):
        keep = [j for j in range(n_c) if j != drop_i]
        x_tr, y_tr = cos_mean[keep], go_mean[keep]
        b_tr, a_tr = np.polyfit(x_tr, y_tr, 1)
        oos_preds[drop_i] = float(b_tr * cos_mean[drop_i] + a_tr)
        seed_r_k = [_safe_pearson(cos_mat[si, keep], go_mat[si, keep]) for si in range(n_s)]
        seed_rho_k = [_safe_spearman(cos_mat[si, keep], go_mat[si, keep]) for si in range(n_s)]
        loco_rows.append({
            "dropped_condition": drop_nm,
            "mean_pearson_r": _safe_pearson(x_tr, y_tr),
            "mean_spearman_rho": _safe_spearman(x_tr, y_tr),
            "seed_pearson_r_mean": float(np.mean(seed_r_k)),
            "seed_spearman_rho_mean": float(np.mean(seed_rho_k)),
            "seed_spearman_p_sf": seed_inference(seed_rho_k, null_value=0.0, metric_kind="correlation")["exact_sign_flip_p_two_sided"],
            "oos_pred_hz": float(oos_preds[drop_i]),
            "obs_hz": float(go_mean[drop_i]),
            "residual_hz": float(go_mean[drop_i] - oos_preds[drop_i]),
        })

    ss_res = float(np.sum((go_mean - oos_preds) ** 2))
    ss_tot = float(np.sum((go_mean - np.mean(go_mean)) ** 2))
    loco_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    loco_rmse = float(np.sqrt(np.mean((go_mean - oos_preds) ** 2)))

    return {
        "conditions": list(cond_names),
        "n_conditions": n_c,
        "n_seeds": n_s,
        "seed_level_pearson_r": seed_inference(r_per_seed, null_value=0.0, metric_kind="correlation"),
        "seed_level_spearman_rho": seed_inference(rho_per_seed, null_value=0.0, metric_kind="correlation"),
        "seed_level_ols_slope_hz_per_cos": seed_inference(slope_per_seed, null_value=0.0, metric_kind="contrast"),
        "seed_level_ols_intercept_hz": seed_inference(intercept_per_seed, null_value=0.0, metric_kind="descriptive"),
        "pooled_condition_mean": {
            "pearson_r": float(pr_res.statistic),
            "pearson_p": float(pr_res.pvalue),
            "spearman_rho": float(sp_res.statistic),
            "spearman_p": float(sp_res.pvalue),
        },
        "loco_sensitivity": {
            "loco_r2": float(loco_r2),
            "loco_rmse_hz": loco_rmse,
            "worst_mean_pearson_r": float(max(r["mean_pearson_r"] for r in loco_rows)),
            "worst_mean_spearman_rho": float(max(r["mean_spearman_rho"] for r in loco_rows)),
            "worst_seed_spearman_rho_mean": float(max(r["seed_spearman_rho_mean"] for r in loco_rows)),
            "rows": loco_rows,
        },
    }


def evaluate_unseen_generalization(
    cond_results: dict[str, dict[str, Any]],
    rep_names: list[str],
    unseen_names: list[str],
) -> dict[str, Any]:
    """Fit PFC_GO ~ cos(h_pen, h_fin) strictly on rep_names and evaluate OOS on unseen_names."""
    n_s = len(cond_results[rep_names[0]]["GO_hz"]["PFC"]["per_seed"])
    x_tr = np.array([float(cond_results[c]["cos_h_pen_fin"]["mean"]) for c in rep_names], dtype=np.float64)
    y_tr = np.array([float(cond_results[c]["GO_hz"]["PFC"]["mean"]) for c in rep_names], dtype=np.float64)
    slope_m, intercept_m = np.polyfit(x_tr, y_tr, 1)

    rows = []
    errs = []
    per_seed_abs_err = np.zeros((n_s, len(unseen_names)), dtype=np.float64)
    per_seed_signed_err = np.zeros((n_s, len(unseen_names)), dtype=np.float64)

    for ui, nm in enumerate(unseen_names):
        x_u_s = np.asarray(cond_results[nm]["cos_h_pen_fin"]["per_seed"], dtype=np.float64)
        y_u_s = np.asarray(cond_results[nm]["GO_hz"]["PFC"]["per_seed"], dtype=np.float64)
        x_u = float(np.mean(x_u_s))
        y_u = float(np.mean(y_u_s))
        y_hat = float(slope_m * x_u + intercept_m)
        err = y_u - y_hat
        errs.append(err)

        for si in range(n_s):
            x_si = np.array([float(cond_results[c]["cos_h_pen_fin"]["per_seed"][si]) for c in rep_names])
            y_si = np.array([float(cond_results[c]["GO_hz"]["PFC"]["per_seed"][si]) for c in rep_names])
            b_s, a_s = np.polyfit(x_si, y_si, 1)
            e_s = float(y_u_s[si] - (b_s * x_u_s[si] + a_s))
            per_seed_signed_err[si, ui] = e_s
            per_seed_abs_err[si, ui] = abs(e_s)

        rows.append({
            "condition": nm,
            "cos_mean": x_u,
            "obs_pfc_go_hz": y_u,
            "pred_pfc_go_hz": y_hat,
            "signed_error_hz": float(err),
            "abs_error_hz": float(abs(err)),
            "v1_lo_hz": float(cond_results[nm]["LO_hz"]["V1"]["mean"]),
            "pfc_go_p_sf": float(cond_results[nm]["GO_hz"]["PFC"]["exact_sign_flip_p_two_sided"]),
        })

    rmse_oos = float(np.sqrt(np.mean(np.square(errs))))
    y_train_hat = slope_m * x_tr + intercept_m
    rmse_train = float(np.sqrt(np.mean(np.square(y_tr - y_train_hat))))
    seed_rmse_oos = np.sqrt(np.mean(per_seed_signed_err ** 2, axis=1))

    return {
        "train_conditions": list(rep_names),
        "unseen_conditions": list(unseen_names),
        "train_ols_slope": float(slope_m),
        "train_ols_intercept": float(intercept_m),
        "train_rmse_hz": rmse_train,
        "oos_rmse_hz": rmse_oos,
        "seed_level_oos_rmse_hz": seed_inference(seed_rmse_oos, null_value=0.0, metric_kind="descriptive"),
        "predictions": rows,
    }


def check_perturbation_admissibility(cond_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Check physiological admissibility across Nominal and all perturbation conditions."""
    checks: dict[str, dict[str, bool]] = {}
    all_ok = True
    for nm, res in cond_results.items():
        rates = res["mean_rates_p4_hz"]
        e_rates = [float(rates[a]["E"]) for a in AREAS]
        finite_ok = all(np.isfinite(v) for v in e_rates) and all(
            np.all(np.isfinite(res["GO_hz"][a]["per_seed"])) for a in AREAS
        )
        if nm == "Nominal":
            v1_go = abs(float(res["GO_hz"]["V1"]["mean"]))
            pfc_go = max(abs(float(res["GO_hz"]["PFC"]["mean"])), 1e-9)
            cdict = {
                "finite_all_seeds": bool(finite_ok),
                "rates_E_in_2_20_hz": all(2.0 <= r <= 20.0 for r in e_rates),
                "abs_V1_over_PFC_GO_lt_0p15": bool((v1_go / pfc_go) < 0.15),
                "PFC_allE_dP4_gt_dP3": bool(res["GO_dP4_hz"]["PFC"] > res["GO_dP3_hz"]["PFC"]),
                "PFC_allE_dP4_gt_0": bool(res["GO_dP4_hz"]["PFC"] > 0.0),
                "PFC_tgt_dP4_lt_30_hz": bool(res["PFC_tgt_dP4_hz"]["mean"] < 30.0),
            }
        else:
            cdict = {
                "finite_all_seeds": bool(finite_ok),
                "rates_E_in_1_25_hz": all(1.0 <= r <= 25.0 for r in e_rates),
            }
        checks[nm] = cdict
        if not all(cdict.values()):
            all_ok = False
    return {"all_pass": bool(all_ok), "by_condition": checks}


def run_b8a_perturbation_condition(
    name: str,
    seeds: list[int],
    w_dict: dict[str, Any],
    *,
    slot_dur_s: float = 0.50,
    iti_s: float = 2.0,
    n_rep: int = 4,
    tau_std_s: float = 0.65,
    n_hab: int = 120,
    n_main: int = 100,
    n_ctrl: int = 80,
) -> dict[str, Any]:
    """Run one condition on frozen B8_A_GainMatched_DualSign with per-seed metrics."""
    import jax
    import jax.numpy as jnp

    from run_fixation_glo_block5_screen import make_b5_init_state
    from run_fixation_glo_block8_screen import B8_A_R
    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_R

    t0 = time.perf_counter()
    S = len(seeds)
    dt_ms_val = 2.0
    t_p = int(round(slot_dur_s * 1000.0 / dt_ms_val))
    dt_ms = jnp.float32(dt_ms_val)
    dt_s = jnp.float32(dt_ms_val * 1e-3)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-dt_ms_val / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-dt_ms_val / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-dt_ms_val * 0.06))
    t_skip = min(30, max(5, t_p // 8))
    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_g = jnp.float32(B8_A_R["err_pfc_gain"])  # 0.70
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    inv_tau_std = jnp.float32(1.0 / float(tau_std_s))
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / float(tau_std_s)))

    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1, c3_a2 = jnp.float32(1.0) / c3_t1, jnp.float32(1.0) / c3_t2
    c3_alpha, c3_beta = jnp.float32(C3_ALPHA), jnp.float32(C3_BETA)
    c3_theta = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :]
    c3_sigma, c3_gate = jnp.float32(C3_SIGMA), jnp.float32(C3_GATE)

    def _phi(delta):
        small = jnp.abs(delta) < jnp.float32(1e-6)
        safe = jnp.where(small, jnp.float32(1.0), delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    c3_e1_dt, c3_e2_dt = jnp.exp(-c3_a1 * dt_s), jnp.exp(-c3_a2 * dt_s)
    c3_coef_dt = c3_beta * dt_s * c3_e1_dt * _phi((c3_a2 - c3_a1) * dt_s)
    iti_j = jnp.float32(iti_s)
    c3_e1_iti, c3_e2_iti = jnp.exp(-c3_a1 * iti_j), jnp.exp(-c3_a2 * iti_j)
    c3_coef_iti = c3_beta * iti_j * c3_e1_iti * _phi((c3_a2 - c3_a1) * iti_j)

    n_slots = 2 * n_rep + 1
    slot_is_stim = jnp.array([1.0 if i % 2 == 1 else 0.0 for i in range(n_slots)], dtype=jnp.float32)
    slot_stim_pos = jnp.array([i // 2 if i % 2 == 1 else 0 for i in range(n_slots)], dtype=jnp.int32)
    pen_slot = 2 * (n_rep - 1) - 1
    fin_slot = 2 * n_rep - 1

    def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale, ms_scale_ab=None):
        bg = (jax.random.uniform(k_bg, shape=(S, N_TOT)) < p_bg).astype(jnp.float32)
        ga = ga * dec_ampa + bg_j * bg
        ga = ga.at[:, :N_L].add(ext_m)
        ga = ga.at[:, N_L:N_E].add(ext_sd)
        gn = gn * dec_nmda
        gn = gn.at[:, N_L:N_E].add(nmda_sd)
        gpv = gpv * dec_pv
        gsst = gsst * dec_sst
        act = ref == 0
        g_nmda_full = jnp.zeros_like(v).at[:, :N_E].set(gn)
        g_inh = jnp.zeros_like(v).at[:, :N_E].set(gpv + gsst)
        g_tot = jnp.float32(1.0) + ga + g_nmda_full + g_inh
        v_inf = (jnp.float32(-70.0) + ton_j + g_inh * jnp.float32(-80.0)) / g_tot
        v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)
        v = jnp.where(act, v_next, jnp.float32(-65.0))
        sp = act & (v >= jnp.float32(-50.0))
        v = jnp.where(sp, jnp.float32(-65.0), v)
        ref = jnp.where(sp, 1, jnp.maximum(0, ref - 1))
        sp_e = sp[:, :N_E].astype(jnp.float32)
        sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
        sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
        if ms_scale_ab is not None:
            sp_e_ms = jnp.concatenate([sp_e[:, :HALF_L] * ms_scale_ab[:, 0:1], sp_e[:, HALF_L:N_L] * ms_scale_ab[:, 1:2]], axis=1)
            ga = ga.at[:, :N_L].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, :N_L]))
            ga = ga.at[:, N_L : 2 * N_L].add(
                jnp.einsum("si,sij->sj", sp_e_ms, W_ee[:, :N_L, N_L : 2 * N_L])
                + jnp.einsum("si,sij->sj", sp_e[:, N_L:], W_ee[:, N_L:, N_L : 2 * N_L])
            )
            ga = ga.at[:, 2 * N_L : N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, 2 * N_L :]))
        else:
            ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
        ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
        ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
        gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
        gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
        return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst, sp.astype(jnp.float32)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (t_p, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (t_p, 2))],
        dtype=jnp.float32,
    )
    drv_d_b = jnp.zeros((t_p, S, 2), dtype=jnp.float32)

    @jax.jit
    def _run_blk(init_state, W_p_init, seq_idx, key_base):
        def _run_slot(state, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                 x_std, x_ms, z1, z2, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                x_std = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)
                fb41 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], w_dict["W_fb_v4_v1"])
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb41, jnp.zeros((S, 2 * N_L), jnp.float32),
                    w_dict["W_ee_all"][0], w_dict["W_epv_all"][0], w_dict["W_esst_all"][0], w_dict["W_pve_all"][0], w_dict["W_sste_all"][0],
                    k1, jnp.float32(1.0), ms_scale_ab=x_ms,
                )
                m_rate_ab = jnp.stack([jnp.mean(sp1_e[:, :HALF_L], axis=1), jnp.mean(sp1_e[:, HALF_L:N_L], axis=1)], axis=1)
                x_ms = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s * inv_tau_std) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                ff14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], w_dict["W_ff_v1_v4"])
                fbp4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], w_dict["W_fb_pfc_v4"])
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ff14, fbp4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    w_dict["W_ee_all"][1], w_dict["W_epv_all"][1], w_dict["W_esst_all"][1], w_dict["W_pve_all"][1], w_dict["W_sste_all"][1],
                    k4, jnp.float32(1.0),
                )
                v4_sd = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([v4_sd[:, :HALF_L].sum(axis=1), v4_sd[:, HALF_L:].sum(axis=1)], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                rv4_n = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))
                gate = ((v4_ev[:, 0:1] + v4_ev[:, 1:2]) > gate_th).astype(jnp.float32)
                drv_sl = jnp.einsum("si,sij->sj", rv4_n * gate, w_dict["W_v1_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)
                err_ab = gate * (jnp.maximum(jnp.float32(0.0), rv4_n - pred_ab) + jnp.maximum(jnp.float32(0.0), pred_ab - rv4_n))
                ff4p = jnp.einsum("si,sij->sj", v4_sd, w_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_pfc"])
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", rv4_n, w_dict["W_v1_pfc_nmda"])
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff4p, err_pfc, nmda_pfc,
                    w_dict["W_ee_all"][2], w_dict["W_epv_all"][2], w_dict["W_esst_all"][2], w_dict["W_pve_all"][2], w_dict["W_sste_all"][2],
                    kp, pfc_inh_j,
                )
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                return (v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                        x_std, x_ms, z1_n, z2_n, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab), (jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1), rv4_n, gate[:, 0])
            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))

        def _trial(tcarry, xs):
            st_i, W_i = tcarry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), n_slots)
            def _slot(scarry, sxs):
                st, W_p = scarry
                is_sf, spos, sk = sxs
                u_s = drv_lut[seq_s[:, spos]].transpose(1, 0, 2)
                u_sl = jnp.where(is_sf > 0.5, u_s, drv_d_b)
                h = jnp.exp(-0.5 * ((st[21] - c3_theta) / c3_sigma) ** 2) * (st[21] > c3_gate)
                pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h), 0.0, 1.5)
                st_o, (sp_t, rv4_h, g_h) = _run_slot(st, u_sl, pred, sk)
                r_sl = jnp.mean(rv4_h[t_skip:], axis=0)
                do_u = jnp.mean(g_h[t_skip:]) > 0.25
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h) - jnp.float32(0.01) * (W_p * h[:, None, :])
                W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)
                return (st_o, W_n), (r_mean, h)
            (st, W_p), (rm_s, h_s) = jax.lax.scan(_slot, (st_i, W_i), (slot_is_stim, slot_stim_pos, ks))
            x_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            xm_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            z1_n = st[20] * c3_e1_iti
            z2_n = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            st = (*st[:18], x_n, xm_n, z1_n, z2_n, *st[22:])
            return (st, W_p), (rm_s[pen_slot], rm_s[fin_slot], h_s[pen_slot], h_s[fin_slot])

        (st_e, W_e), (r_pen, r_fin, h_pen, h_fin) = jax.lax.scan(_trial, (init_state, W_p_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)))
        return st_e, W_e, r_pen, r_fin, h_pen, h_fin

    hab = generate_stratified_nrep_seqs(seeds, "habituation", n_hab, n_rep, 51000)
    main = generate_stratified_nrep_seqs(seeds, "main", n_main, n_rep, 52000, lo_prob=0.80)
    cw = generate_stratified_nrep_seqs(seeds, "ctrl", n_hab, n_rep, 53100)
    ctrl = generate_stratified_nrep_seqs(seeds, "ctrl", n_ctrl, n_rep, 53200)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    st1, W1, *_ = _run_blk(st0, W0, jnp.asarray(hab), jax.random.PRNGKey(101))
    _, _, mp3, mp4, mh3, mh4 = _run_blk(st1, W1, jnp.asarray(main), jax.random.PRNGKey(202))
    stc1, Wc1, *_ = _run_blk(st0, W0, jnp.asarray(cw), jax.random.PRNGKey(301))
    _, _, cp3, cp4, *_ = _run_blk(stc1, Wc1, jnp.asarray(ctrl), jax.random.PRNGKey(302))

    mp3n, mp4n = np.asarray(mp3).transpose(1, 0, 2), np.asarray(mp4).transpose(1, 0, 2)
    cp3n, cp4n = np.asarray(cp3).transpose(1, 0, 2), np.asarray(cp4).transpose(1, 0, 2)
    mh3n, mh4n = np.asarray(mh3).transpose(1, 0, 2), np.asarray(mh4).transpose(1, 0, 2)

    m_is_lo = np.zeros((S, n_main), dtype=bool)
    c_is_loc = np.zeros((S, n_ctrl), dtype=bool)
    for si in range(S):
        dev_tok = 1 if si % 2 == 0 else 0
        m_is_lo[si] = (main[:, si, -1] == dev_tok)
        c_is_loc[si] = (ctrl[:, si, -1] == dev_tok)

    # Identify targeted PFC extragranular neurons (nonzero W_err_pfc)
    w_err_np = np.asarray(w_dict["W_err_pfc"])  # (S, 2, 2*N_L)
    tgt_masks = [np.sum(np.abs(w_err_np[si]), axis=0) > 1e-6 for si in range(S)]

    lo_s, go_s, dp3_s, dp4_s, rates_p4 = {}, {}, {}, {}, {}
    md, cd = mp4n - mp3n, cp4n - cp3n
    for a in AREAS:
        idx = area_group_indices(a, "E")
        rates_p4[a] = {
            g: float(np.mean(mp4n[:, :, area_group_indices(a, g)]))
            for g in ("E", "PV", "SST")
        }
        lo_s[a] = seed_inference([float(np.mean(md[si, m_is_lo[si]][:, idx]) - np.mean(cd[si, c_is_loc[si]][:, idx])) for si in range(S)], null_value=0.0)
        go_s[a] = seed_inference([float(np.mean(md[si, ~m_is_lo[si]][:, idx]) - np.mean(cd[si, ~c_is_loc[si]][:, idx])) for si in range(S)], null_value=0.0)
        dp3_s[a] = float(np.mean([np.mean(mp3n[si, ~m_is_lo[si]][:, idx]) - np.mean(cp3n[si, ~c_is_loc[si]][:, idx]) for si in range(S)]))
        dp4_s[a] = float(np.mean([np.mean(mp4n[si, ~m_is_lo[si]][:, idx]) - np.mean(cp4n[si, ~c_is_loc[si]][:, idx]) for si in range(S)]))

    # Targeted PFC dP4 per seed (admissibility cap < 30 Hz)
    pfc_sd_start = 2 * 96 + N_L
    tgt_dp4_per_seed = []
    for si in range(S):
        t_idx = pfc_sd_start + np.where(tgt_masks[si])[0]
        if t_idx.size > 0:
            val = float(np.mean(mp4n[si, ~m_is_lo[si]][:, t_idx]) - np.mean(cp4n[si, ~c_is_loc[si]][:, t_idx]))
        else:
            val = 0.0
        tgt_dp4_per_seed.append(val)

    # Per-seed cos(h_pen, h_fin) on GO trials (CRITICAL for independent seed-aware U-1)
    cos_per_seed = []
    for si in range(S):
        vals = []
        for ti in np.where(~m_is_lo[si])[0]:
            na, nb = np.linalg.norm(mh3n[si, ti]), np.linalg.norm(mh4n[si, ti])
            if na > 0 and nb > 0:
                vals.append(float(np.dot(mh3n[si, ti], mh4n[si, ti]) / (na * nb)))
        cos_per_seed.append(float(np.mean(vals)) if vals else 0.0)

    wall = float(time.perf_counter() - t0)
    cos_inf = seed_inference(cos_per_seed, null_value=0.0, metric_kind="descriptive")
    tgt_inf = seed_inference(tgt_dp4_per_seed, null_value=0.0, metric_kind="contrast")
    print(f"[{name:20s}] {wall:.1f}s | cos={cos_inf['mean']:.3f} | E={rates_p4['V1']['E']:.1f}/{rates_p4['V4']['E']:.1f}/{rates_p4['PFC']['E']:.1f} | "
          f"LO V1={lo_s['V1']['mean']:+.2f} | GO PFC={go_s['PFC']['mean']:+.2f} (p={go_s['PFC']['exact_sign_flip_p_two_sided']:.4f})", flush=True)
    return {
        "name": name,
        "params": {"slot_dur_s": slot_dur_s, "soa_s": 2.0 * slot_dur_s, "iti_s": iti_s, "n_rep": n_rep, "tau_std_s": tau_std_s},
        "wall_clock_s": wall,
        "mean_rates_p4_hz": rates_p4,
        "cos_h_pen_fin": cos_inf,
        "LO_hz": lo_s,
        "GO_hz": go_s,
        "GO_dP3_hz": dp3_s,
        "GO_dP4_hz": dp4_s,
        "PFC_tgt_dP4_hz": tgt_inf,
    }


def compute_prediction_contrasts(cond_results: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Build primary paired contrasts grouped by hypothesis family for Holm/BH multiplicity."""
    def _pc(a_nm: str, b_nm: str, area: str, kind: str) -> dict[str, Any]:
        return paired_contrast(
            cond_results[a_nm][kind][area]["per_seed"],
            cond_results[b_nm][kind][area]["per_seed"],
            label=f"{a_nm}_minus_{b_nm}_{area}_{kind}",
        )

    out: dict[str, dict[str, dict[str, Any]]] = {
        "P_A": {
            "FastSOA_minus_Nom_V1_LO": _pc("P_A_FastSOA", "Nominal", "V1", "LO_hz"),
            "SlowSOA_minus_Nom_V1_LO": _pc("P_A_SlowSOA", "Nominal", "V1", "LO_hz"),
            "Nom_minus_SlowSOA_PFC_GO": _pc("Nominal", "P_A_SlowSOA", "PFC", "GO_hz"),
            "Nom_minus_FastSOA_PFC_GO": _pc("Nominal", "P_A_FastSOA", "PFC", "GO_hz"),
        },
        "P_B": {
            "Rep3_minus_Nom_PFC_GO": _pc("P_B_Rep3", "Nominal", "PFC", "GO_hz"),
            "Nom_minus_Rep6_PFC_GO": _pc("Nominal", "P_B_Rep6", "PFC", "GO_hz"),
        },
        "P_C": {
            "Nom_minus_ShortITI_PFC_GO": _pc("Nominal", "P_C_ShortITI", "PFC", "GO_hz"),
        },
        "P_D": {
            "FastSTD_minus_Nom_V1_LO": _pc("P_D_FastSTD", "Nominal", "V1", "LO_hz"),
            "SlowSTD_minus_Nom_V1_LO": _pc("P_D_SlowSTD", "Nominal", "V1", "LO_hz"),
            "FastSTD_minus_Nom_PFC_GO": _pc("P_D_FastSTD", "Nominal", "PFC", "GO_hz"),
            "SlowSTD_minus_Nom_PFC_GO": _pc("P_D_SlowSTD", "Nominal", "PFC", "GO_hz"),
        },
    }
    if all(nm in cond_results for nm in ("U_MidSOA_0p75s", "U_Rep5_MidITI", "U_Joint_Rep3_FastSTD")):
        out["P_UNSEEN"] = {
            "MidSOA_minus_Nom_V1_LO": _pc("U_MidSOA_0p75s", "Nominal", "V1", "LO_hz"),
            "Joint_minus_Nom_PFC_GO": _pc("U_Joint_Rep3_FastSTD", "Nominal", "PFC", "GO_hz"),
        }
    return out
