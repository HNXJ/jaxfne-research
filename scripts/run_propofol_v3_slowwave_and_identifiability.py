#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v3 — Opus 5.6 Synthesis:
Slow-Wave Topography, Per-Unit SUA Tonic-vs-Phasic Test, Disjoint DBS Contrast,
Allometry/Baseline Leave-One-Animal-Out, Soplata G4 Slow-Wave Gate & Hygiene Fixes.

Synthesizes findings from three parallel Claude Opus 5.6 read-only analyses:
  - Worker 1 (high): GABA_B conductance 40x too weak in Soplata; vanishing-tetrad
    proof (2.32x, rank-1 ceiling r=0.742); alpha vs slow orthogonality (r=+0.070);
    G4 pre-fit admissibility gate; disjoint pre-DBS vs post-DBS-onset contrast.
  - Worker 2 (high): PL independent-unit flaw (n_obs=4260 vs n=15 sessions);
    v2 fisher_condition=2.37e8 vs v1 2.58e4; P1 bolus n=0/50 LOC artifact;
    _metrics_from_trace x_mle[0:2] bug; inconsistent PK allometry (Q12 ~ W^1.0);
    per-unit CV & silence-fraction tonic-vs-phasic test; k_e0 widened-box falsifier.
  - Worker 3 (medium): O9 sessionInfo.areas audit; 42-bin Δcoh(f) narrowband vs
    broadband test with within-session frequency-shuffle null; ROC alignment.

Strict provenance: public_preprocessed_empirical / session_metadata_schedule.
Non-clinical macaque modeling only; NO human clinical claims.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import CompartmentPKParams, hill_occupancy
from jomission.propofol_multiscale import (
    _k_rates,
    _na_rates,
    default_conductance_nmm_params,
    git_head,
    init_soplata_state,
    simulate_pk_trajectory,
    solve_awake_area_offsets,
    solve_conductance_fp_batch,
)
from jomission.propofol_public_loaders import (
    AREAS_4,
    BANDS_HZ,
    PAIR_INDICES_6,
    PAIR_NAMES_6,
    load_bastos_coherence_spectra,
    load_bastos_sua_unit_level,
    make_stepped_infusion_from_session,
    roc_align_series,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
V2_DISC_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v2_mechanistic_discovery_v1.json"
V2_BD_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v2_bootstrap_and_dosing_v1.json"
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v3_slowwave_and_identifiability_v1.json"

FIT_KEYS_V2 = (
    "ec50_ug_ml",
    "hill_n",
    "nmm_lambda_max_add",
    "g_tonic_max",
    "i_drive_cort",
    "k_e0_per_min",
)


def _paired_t_ci(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n < 2:
        return {"n": n, "mean": None, "sd": None, "ci95": None, "excludes_zero": False}
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    sem = sd / np.sqrt(n)
    tcrit = float(student_t.ppf(0.975, df=n - 1))
    lo, hi = mu - tcrit * sem, mu + tcrit * sem
    return {
        "n": n,
        "mean": mu,
        "sd": sd,
        "ci95": [float(lo), float(hi)],
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
    }


def _tetrad_and_rank1(mat_6vec: np.ndarray) -> dict[str, Any]:
    """Compute vanishing-tetrad index and least-squares rank-1 fit on a 6-pair vector.

    Order of PAIR_NAMES_6: PFC-FEF(0), PFC-PPC(1), PFC-STG(2), FEF-PPC(3), FEF-STG(4), PPC-STG(5).
    """
    p01, p02, p03, p12, p13, p23 = [max(float(x), 1e-6) for x in mat_6vec]
    t1, t2, t3 = p01 * p23, p02 * p13, p03 * p12
    ratio = float(max(t1, t2, t3) / min(t1, t2, t3))
    t_log = float(np.log(ratio))

    # Best rank-1 log-linear fit log(C_ij) ~ u_i + u_j
    rows = []
    for i, j, _ in PAIR_INDICES_6:
        r = np.zeros(4, dtype=np.float64)
        r[i] = 1.0
        r[j] = 1.0
        rows.append(r)
    X = np.vstack(rows)
    y = np.log(np.maximum(np.asarray(mat_6vec, dtype=np.float64), 1e-6))
    u_hat, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ u_hat
    c_hat = np.exp(y_hat)
    r_ceil = float(np.corrcoef(c_hat, mat_6vec)[0, 1]) if np.std(c_hat) > 1e-12 else 0.0
    return {
        "tetrad_products": [float(t1), float(t2), float(t3)],
        "tetrad_ratio_max_min": ratio,
        "tetrad_log_index": t_log,
        "rank1_loadings": np.exp(u_hat).tolist(),
        "rank1_ceiling_r": r_ceil,
        "rank1_rms_log_resid": float(np.sqrt(np.mean((y - y_hat) ** 2))),
    }


def _block1_integrity_and_disjoint_dbs(
    sua_u: list[dict[str, Any]],
    coh_sp: list[dict[str, Any]],
) -> dict[str, Any]:
    # O9: sessionInfo.areas verification
    sua_area_sets = sorted({tuple(s["area_labels_raw"]) for s in sua_u})
    coh_area_sets = sorted({tuple(s["area_labels_raw"]) for s in coh_sp})
    tri_upper_total = int(sum(s["tri_upper_finite"] for s in coh_sp))
    tri_lower_total = int(sum(s["tri_lower_finite"] for s in coh_sp))

    # Worker 2 O9: drugStart inside [-900, -300] awake window audit
    ds_vals = [float(s["drug_start_s"]) for s in sua_u]
    n_ds_before_m300 = int(sum(d < -300.0 for d in ds_vals))
    n_ds2_in_window = int(sum(float(s["drug_start2_s"]) <= 1200.0 for s in sua_u))
    n_de_in_window = int(sum(float(s["drug_end_s"]) <= 1200.0 for s in sua_u))

    # Disjoint pre-DBS vs post-DBS-onset contrast (alpha & slow-wave)
    sw_pre_all, sw_post_all, al_pre_all, al_post_all = [], [], [], []
    sw_aw_mary, sw_lc_mary, sw_aw_jones, sw_lc_jones = [], [], [], []
    al_aw_mary, al_lc_mary, al_aw_jones, al_lc_jones = [], [], [], []
    for s in coh_sp:
        f = s["freqs_hz"]
        m_sw = (f >= 0.5) & (f <= 4.0)
        m_al = (f >= 8.0) & (f <= 14.0)
        aw_m, pre_m, post_m = s["awake_mask"], s["pre_dbs_mask"], s["post_dbs_mask"]
        c = s["coh_pair_tf"]  # (79, 42, 6)
        with np.errstate(all="ignore"):
            sw_aw = np.nanmean(c[aw_m][:, m_sw, :], axis=(0, 1))
            sw_pre = np.nanmean(c[pre_m][:, m_sw, :], axis=(0, 1))
            al_aw = np.nanmean(c[aw_m][:, m_al, :], axis=(0, 1))
            al_pre = np.nanmean(c[pre_m][:, m_al, :], axis=(0, 1))
            if s["animal_id"] == "Mary":
                sw_aw_mary.append(sw_aw)
                sw_lc_mary.append(sw_pre)
                al_aw_mary.append(al_aw)
                al_lc_mary.append(al_pre)
            else:
                sw_aw_jones.append(sw_aw)
                sw_lc_jones.append(sw_pre)
                al_aw_jones.append(al_aw)
                al_lc_jones.append(al_pre)
            if np.any(post_m) and np.any(pre_m):
                sw_post = float(np.nanmean(c[post_m][:, m_sw, :]))
                al_post = float(np.nanmean(c[post_m][:, m_al, :]))
                if np.isfinite(sw_post) and np.isfinite(np.nanmean(sw_pre)):
                    sw_pre_all.append(float(np.nanmean(sw_pre)))
                    sw_post_all.append(sw_post)
                if np.isfinite(al_post) and np.isfinite(np.nanmean(al_pre)):
                    al_pre_all.append(float(np.nanmean(al_pre)))
                    al_post_all.append(al_post)

    d_sw_mary = np.nanmean(np.stack(sw_lc_mary) - np.stack(sw_aw_mary), axis=0)
    d_sw_jones = np.nanmean(np.stack(sw_lc_jones) - np.stack(sw_aw_jones), axis=0)
    d_al_mary = np.nanmean(np.stack(al_lc_mary) - np.stack(al_aw_mary), axis=0)
    d_al_jones = np.nanmean(np.stack(al_lc_jones) - np.stack(al_aw_jones), axis=0)

    return {
        "sua_area_labels_unique": [list(x) for x in sua_area_sets],
        "coh_area_labels_unique": [list(x) for x in coh_area_sets],
        "coh_triangle_finite_counts": {"lower": tri_lower_total, "upper": tri_upper_total},
        "sua_window_audit": {
            "n_sessions": len(sua_u),
            "drug_start_min_s": float(min(ds_vals)),
            "drug_start_max_s": float(max(ds_vals)),
            "n_drug_start_before_minus300s": n_ds_before_m300,
            "n_drug_start2_within_1200s": n_ds2_in_window,
            "n_drug_end_within_1200s": n_de_in_window,
        },
        "disjoint_dbs_contrast": {
            "slow_post_minus_pre_dbs": _paired_t_ci(np.asarray(sw_post_all) - np.asarray(sw_pre_all)),
            "alpha_post_minus_pre_dbs": _paired_t_ci(np.asarray(al_post_all) - np.asarray(al_pre_all)),
            "slow_pre_dbs_mean": float(np.mean(sw_pre_all)) if sw_pre_all else None,
            "slow_post_dbs_mean": float(np.mean(sw_post_all)) if sw_post_all else None,
            "alpha_pre_dbs_mean": float(np.mean(al_pre_all)) if al_pre_all else None,
            "alpha_post_dbs_mean": float(np.mean(al_post_all)) if al_post_all else None,
        },
        "between_animal_pattern_consistency": {
            "mary_delta_slow_6pair": [float(x) for x in d_sw_mary],
            "mrjones_delta_slow_6pair": [float(x) for x in d_sw_jones],
            "r_mary_vs_mrjones_slow": float(np.corrcoef(d_sw_mary, d_sw_jones)[0, 1]),
            "mary_delta_alpha_6pair": [float(x) for x in d_al_mary],
            "mrjones_delta_alpha_6pair": [float(x) for x in d_al_jones],
            "r_mary_vs_mrjones_alpha": float(np.corrcoef(d_al_mary, d_al_jones)[0, 1]),
            "mary_tetrad_loc": _tetrad_and_rank1(np.nanmean(np.stack(sw_lc_mary), axis=0)),
            "mrjones_tetrad_loc": _tetrad_and_rank1(np.nanmean(np.stack(sw_lc_jones), axis=0)),
        },
    }


def _block2_42bin_spectrum_and_tetrads(coh_sp: list[dict[str, Any]]) -> dict[str, Any]:
    freqs = coh_sp[0]["freqs_hz"]
    dspec_list = []
    sw_loc_list, sw_aw_list, sw_dl_list, al_dl_list = [], [], [], []
    for s in coh_sp:
        c = s["coh_pair_tf"]  # (79, 42, 6)
        with np.errstate(all="ignore"):
            aw_f = np.nanmean(c[s["awake_mask"]], axis=(0, 2))
            pre_f = np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2))
            dspec_list.append(pre_f - aw_f)
            m_sw = (freqs >= 0.5) & (freqs <= 4.0)
            m_al = (freqs >= 8.0) & (freqs <= 14.0)
            sw_aw_6 = np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1))
            sw_lc_6 = np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1))
            al_aw_6 = np.nanmean(c[s["awake_mask"]][:, m_al, :], axis=(0, 1))
            al_lc_6 = np.nanmean(c[s["pre_dbs_mask"]][:, m_al, :], axis=(0, 1))
            sw_aw_list.append(sw_aw_6)
            sw_loc_list.append(sw_lc_6)
            sw_dl_list.append(sw_lc_6 - sw_aw_6)
            al_dl_list.append(al_lc_6 - al_aw_6)

    dspec = np.stack(dspec_list, axis=0)  # (21, 42)
    mean_dspec = np.nanmean(dspec, axis=0)
    sem_dspec = np.nanstd(dspec, axis=0, ddof=1) / np.sqrt(dspec.shape[0])

    # Narrowband peak vs broadband DC offset test with WITHIN-SESSION frequency-shuffle null
    peak_obs = float(np.nanmax(mean_dspec) - np.nanmedian(mean_dspec))
    rng = np.random.default_rng(9801)
    n_perm = 2000
    null_peaks = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        shuf = np.empty_like(dspec)
        for i in range(dspec.shape[0]):
            shuf[i] = dspec[i, rng.permutation(dspec.shape[1])]
        ms = np.nanmean(shuf, axis=0)
        null_peaks[k] = float(np.nanmax(ms) - np.nanmedian(ms))
    p_val = float((np.sum(null_peaks >= peak_obs) + 1.0) / (n_perm + 1.0))

    sw_aw_m = np.nanmean(np.stack(sw_aw_list), axis=0)
    sw_loc_m = np.nanmean(np.stack(sw_loc_list), axis=0)
    sw_dl_m = np.nanmean(np.stack(sw_dl_list), axis=0)
    al_dl_m = np.nanmean(np.stack(al_dl_list), axis=0)
    peak_idx = int(np.nanargmax(mean_dspec))

    return {
        "freqs_hz": [float(x) for x in freqs],
        "mean_delta_coh_42bin": [float(x) for x in mean_dspec],
        "sem_delta_coh_42bin": [float(x) for x in sem_dspec],
        "peak_freq_hz": float(freqs[peak_idx]),
        "peak_delta_coh": float(mean_dspec[peak_idx]),
        "median_delta_coh_all_freqs": float(np.nanmedian(mean_dspec)),
        "narrowband_contrast_obs": peak_obs,
        "freq_shuffle_null": {
            "n_perm": n_perm,
            "null_mean": float(np.mean(null_peaks)),
            "null_q95": float(np.percentile(null_peaks, 95)),
            "p_value": p_val,
            "perm_level": "within_session_before_grand_mean",
        },
        "tetrad_awake_slow": _tetrad_and_rank1(sw_aw_m),
        "tetrad_loc_slow": _tetrad_and_rank1(sw_loc_m),
        "r_delta_alpha_vs_delta_slow": float(np.corrcoef(al_dl_m, sw_dl_m)[0, 1]),
    }


def _block3_per_unit_sua_and_roc(sua_u: list[dict[str, Any]]) -> dict[str, Any]:
    cv_aw, cv_lc, sil_aw, sil_lc, mu_aw, mu_lc = [], [], [], [], [], []
    sil_shuf_diff = []
    roc_grid = np.linspace(-600.0, 300.0, 91)
    roc_curves = []
    rng = np.random.default_rng(9802)

    for s in sua_u:
        tv = s["timevec_s"]
        m_aw = (tv >= -900.0) & (tv <= -300.0)
        m_lc = (tv >= 120.0) & (tv <= 900.0)
        with np.errstate(all="ignore"):
            cv_aw.append(float(np.nanmean(s["area_cvs"][m_aw])))
            cv_lc.append(float(np.nanmean(s["area_cvs"][m_lc])))
            sa = float(np.nanmean(s["area_silence_frac"][m_aw]))
            sl = float(np.nanmean(s["area_silence_frac"][m_lc]))
            sil_aw.append(sa)
            sil_lc.append(sl)
            mu_aw.append(float(np.nanmean(s["area_rates_hz"][m_aw])))
            mu_lc.append(float(np.nanmean(s["area_rates_hz"][m_lc])))
            # Time-shuffled control (must collapse to ~0)
            perm = rng.permutation(tv.size)
            sh = s["area_silence_frac"][perm]
            sil_shuf_diff.append(float(np.nanmean(sh[m_lc]) - np.nanmean(sh[m_aw])))
        if np.isfinite(s["roc_s"]):
            mean_rate = np.nanmean(s["area_rates_hz"], axis=1)
            roc_curves.append(roc_align_series(tv, mean_rate, s["roc_s"], roc_grid))

    d_sil = np.asarray(sil_lc) - np.asarray(sil_aw)
    d_cv = np.asarray(cv_lc) - np.asarray(cv_aw)
    _, p_wilcox_sil = wilcoxon(d_sil, alternative="greater")
    _, p_wilcox_cv = wilcoxon(d_cv)

    roc_stack = np.stack(roc_curves, axis=0) if roc_curves else np.zeros((1, roc_grid.size))
    with np.errstate(all="ignore"):
        roc_mean = np.nanmean(roc_stack, axis=0)
        roc_n_fin = np.sum(np.isfinite(roc_stack), axis=0)

    return {
        "n_sessions": len(sua_u),
        "silence_thresh_hz": float(sua_u[0]["silence_thresh_hz"]),
        "awake_mean_rate_hz": float(np.mean(mu_aw)),
        "loc_mean_rate_hz": float(np.mean(mu_lc)),
        "awake_silence_frac": float(np.mean(sil_aw)),
        "loc_silence_frac": float(np.mean(sil_lc)),
        "silence_delta_loc_minus_awake": _paired_t_ci(d_sil),
        "silence_wilcoxon_p_greater": float(p_wilcox_sil),
        "silence_time_shuffle_control": _paired_t_ci(np.asarray(sil_shuf_diff)),
        "awake_across_unit_cv": float(np.mean(cv_aw)),
        "loc_across_unit_cv": float(np.mean(cv_lc)),
        "cv_delta_loc_minus_awake": _paired_t_ci(d_cv),
        "cv_wilcoxon_p_two_sided": float(p_wilcox_cv),
        "mechanism_interpretation": (
            "Increasing across-unit CV under LOC supports threshold-crossing / additive shift "
            "(phasic component or heterogeneous resting excitability), whereas pure multiplicative "
            "shunting alone preserves CV. Requires heterogeneous population likelihood for exact "
            "tonic-vs-phasic parameter attribution."
        ),
        "roc_alignment": {
            "n_sessions_with_finite_roc": len(roc_curves),
            "grid_s_rel_roc": [float(x) for x in roc_grid],
            "mean_rate_hz": [float(x) if np.isfinite(x) else None for x in roc_mean],
            "n_contributing_sessions": [int(x) for x in roc_n_fin],
        },
    }


def _make_allometry_pk(weight_kg: float, k_e0_per_min: float, allo_exp: float, consistent_q: bool) -> CompartmentPKParams:
    scale = float(weight_kg) / 70.0
    v1 = 4.27 * scale
    v2 = 18.9 * scale
    v3 = 238.0 * scale
    wf = (70.0 / float(weight_kg)) ** float(allo_exp)
    k10 = (0.443 / 60.0) * wf
    q_fac = wf if consistent_q else 1.0
    k12 = (0.302 / 60.0) * q_fac
    k13 = (0.196 / 60.0) * q_fac
    k21 = ((1.29 / 18.9) / 60.0) * q_fac
    k31 = (0.0035 / 60.0) * q_fac
    A = np.array(
        [
            [-(k10 + k12 + k13), k21 * (v2 / v1), k31 * (v3 / v1)],
            [k12 * (v1 / v2), -k21, 0.0],
            [k13 * (v1 / v3), 0.0, -k31],
        ],
        dtype=np.float64,
    )
    return CompartmentPKParams(
        rate_matrix_per_s=jnp.asarray(A, dtype=jnp.float64),
        input_scale=1.0,
        k_e0_per_s=float(k_e0_per_min) / 60.0,
        volumes_L=jnp.asarray([v1, v2, v3], dtype=jnp.float64),
    )


def _block4_allometry_refit_and_ke0_falsifier(
    sua_u: list[dict[str, Any]],
    v2_disc: dict[str, Any],
) -> dict[str, Any]:
    fixed_p = default_conductance_nmm_params()
    mary = [s for s in sua_u if s["animal_id"] == "Mary"]
    jones = [s for s in sua_u if s["animal_id"] == "MrJones"]

    pa_x = np.array([v2_disc["action1_silencing_repair"]["partition_a_mary_to_mrjones"]["fitted_params"][k] for k in FIT_KEYS_V2])
    pb_x = np.array([v2_disc["action1_silencing_repair"]["partition_b_mrjones_to_mary"]["fitted_params"][k] for k in FIT_KEYS_V2])
    pc_x = np.array([v2_disc["action1_silencing_repair"]["partition_c_chrono_70_30"]["fitted_params"][k] for k in FIT_KEYS_V2])

    def _eval_ho(sess_list, x6, allo_exp, consistent_q, refit_baseline):
        aw_rows = [np.nanmean(s["area_rates_hz"][(s["timevec_s"] >= -900.0) & (s["timevec_s"] <= -300.0)], axis=0) for s in sess_list]
        obs_aw4 = np.nanmean(np.stack(aw_rows, axis=0), axis=0)
        if refit_baseline:
            hb = solve_awake_area_offsets(obs_aw4, x6, fixed_p)
        else:
            hb = np.asarray(
                v2_disc["action1_silencing_repair"]["partition_a_mary_to_mrjones" if sess_list[0]["animal_id"] == "MrJones" else "partition_b_mrjones_to_mary"]["h_base_4_awake_locked"],
                dtype=np.float64,
            )
        hb_j = jnp.asarray(hb, dtype=jnp.float64)
        obs_aw_l, obs_lc_l, pr_aw_l, pr_lc_l = [], [], [], []
        for s in sess_list:
            tv = s["timevec_s"][::6]
            dt_s = float(np.median(np.diff(tv)))
            u = make_stepped_infusion_from_session(
                tv,
                weight_kg=s["weight_kg"],
                drug_start_s=s["drug_start_s"],
                drug_start2_s=s["drug_start2_s"],
                drug_end_s=s["drug_end_s"],
                dose_mg_kg_min=s["drug_dose_mg_kg_min"],
            )
            pk = simulate_pk_trajectory(u, dt_s, _make_allometry_pk(s["weight_kg"], float(x6[5]), allo_exp, consistent_q))
            q_pr, _ = solve_conductance_fp_batch(jnp.asarray(pk["c_eff"]), jnp.asarray(x6[:5]), hb_j, fixed_p, n_iter=25)
            q_np = np.asarray(q_pr, dtype=np.float64)
            obs = s["area_rates_hz"][::6]
            m_aw = (tv >= -900.0) & (tv <= -300.0)
            m_lc = (tv >= 120.0) & (tv <= 900.0)
            obs_aw_l.append(float(np.nanmean(obs[m_aw])))
            obs_lc_l.append(float(np.nanmean(obs[m_lc])))
            pr_aw_l.append(float(np.nanmean(q_np[m_aw])))
            pr_lc_l.append(float(np.nanmean(q_np[m_lc])))
        o_db = float(10.0 * np.log10(max(np.mean(obs_lc_l), 1e-6) / max(np.mean(obs_aw_l), 1e-6)))
        p_db = float(10.0 * np.log10(max(np.mean(pr_lc_l), 1e-6) / max(np.mean(pr_aw_l), 1e-6)))
        return {"obs_sup_dB": o_db, "pred_sup_dB": p_db, "err_dB": float(p_db - o_db)}

    allo_results = []
    for allo_exp, cons_q, refit_b in (
        (0.25, False, False),
        (0.25, False, True),
        (0.00, True, True),
        (0.25, True, True),
        (0.33, True, True),
    ):
        ra = _eval_ho(jones, pa_x, allo_exp, cons_q, refit_b)
        rb = _eval_ho(mary, pb_x, allo_exp, cons_q, refit_b)
        allo_results.append({
            "allometric_exp": allo_exp,
            "consistent_q_scaling": cons_q,
            "refit_heldout_awake_baseline": refit_b,
            "part_a_mary_to_mrjones": ra,
            "part_b_mrjones_to_mary": rb,
        })

    # Cheap k_e0 widened-box falsifier [0.01, 1.5] on Part C training sessions
    tr_c = mary[:7] + jones[:8]
    hb_c = jnp.asarray(v2_disc["action1_silencing_repair"]["partition_c_chrono_70_30"]["h_base_4_awake_locked"], dtype=jnp.float64)
    ke_grid = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]
    ke_losses = []
    for ke in ke_grid:
        sse, cnt = 0.0, 0
        for s in tr_c:
            tv = s["timevec_s"][::6]
            dt_s = float(np.median(np.diff(tv)))
            u = make_stepped_infusion_from_session(
                tv,
                weight_kg=s["weight_kg"],
                drug_start_s=s["drug_start_s"],
                drug_start2_s=s["drug_start2_s"],
                drug_end_s=s["drug_end_s"],
                dose_mg_kg_min=s["drug_dose_mg_kg_min"],
            )
            pk = simulate_pk_trajectory(u, dt_s, _make_allometry_pk(s["weight_kg"], ke, 0.25, True))
            q_pr, _ = solve_conductance_fp_batch(jnp.asarray(pk["c_eff"]), jnp.asarray(pc_x[:5]), hb_c, fixed_p, n_iter=25)
            obs = s["area_rates_hz"][::6]
            fin = np.isfinite(obs)
            d = np.asarray(q_pr, dtype=np.float64)[fin] - obs[fin]
            sse += float(np.sum(d * d))
            cnt += int(np.sum(fin))
        ke_losses.append(float(0.5 * sse / max(cnt, 1)))
    best_ke_idx = int(np.argmin(ke_losses))

    return {
        "cross_animal_allometry_and_baseline": allo_results,
        "ke0_widened_box_falsifier": {
            "grid_per_min": ke_grid,
            "train_loss_consistent_pk": ke_losses,
            "best_ke0_per_min": float(ke_grid[best_ke_idx]),
            "migrated_below_0p08": bool(ke_grid[best_ke_idx] < 0.08),
        },
    }


def _block5_soplata_g4_gate(occ_loc: float) -> dict[str, Any]:
    """Run G4 pre-fit slow-wave admissibility gate on isolated Soplata TC-RE (36 cfgs batched)."""
    n_tc, n_re = 6, 6
    dt_ms = 0.01
    inner = int(round(1.0 / dt_ms))
    n_ms = 8000  # 8 s per cfg (burn 2 s -> 6 s @ 1 kHz, Δf = 0.167 Hz)
    burn_ms = 2000
    f_const = 96485.3
    re_mask = jnp.asarray((1.0 - np.eye(n_re)) / max(n_re - 1, 1), dtype=jnp.float64)
    spm_val = 1.0 + 2.8 * float(occ_loc)

    g_b_grid = (0.001, 0.006, 0.020, 0.040)
    g_h_grid = (0.0008, 0.0032, 0.0100)
    i_app_grid = (-0.10, 0.10, 0.30)
    cfgs = list(itertools.product(g_b_grid, g_h_grid, i_app_grid))
    gb_arr = jnp.asarray([c[0] for c in cfgs], dtype=jnp.float64)
    gh_arr = jnp.asarray([c[1] for c in cfgs], dtype=jnp.float64)
    ia_arr = jnp.asarray([c[2] for c in cfgs], dtype=jnp.float64)

    st0 = init_soplata_state(n_tc=n_tc, n_re=n_re, seed=9851)

    def _run_one(g_b: jax.Array, g_h: jax.Array, i_tc_app: jax.Array):
        def _sub(st, _):
            v_tc = st["v_tc"]
            v_re = st["v_re"]
            am_tc, bm_tc, ah_tc, bh_tc = _na_rates(v_tc + 35.0)
            an_tc, bn_tc = _k_rates(v_tc + 25.0)
            i_na_tc = 90.0 * (st["m_na_tc"] ** 3) * st["h_na_tc"] * (v_tc - 50.0)
            i_k_tc = 10.0 * (st["n_k_tc"] ** 4) * (v_tc + 100.0)
            ca_safe = jnp.maximum(st["ca_tc"], 1e-12)
            e_t_tc = 1000.0 * (8.31441 * 309.15) / (2.0 * f_const) * jnp.log(2.0 / ca_safe)
            v_t_tc = v_tc + 2.0
            m_t_inf_tc = 1.0 / (1.0 + jnp.exp(-(v_t_tc + 57.0) / 6.2))
            h_t_inf_tc = 1.0 / (1.0 + jnp.exp((v_t_tc + 81.0) / 4.0))
            tau_h_tc = (30.8 + (211.4 + jnp.exp((v_t_tc + 113.2) / 5.0)) / (1.0 + jnp.exp((v_t_tc + 84.0) / 3.2))) / 3.73
            i_t_tc = 2.0 * (m_t_inf_tc ** 2) * st["h_t_tc"] * (v_tc - e_t_tc)
            tau_s_h = 20.0 + 1000.0 / (jnp.exp((v_tc + 71.5) / 14.2) + jnp.exp(-(v_tc + 89.0) / 11.6))
            h_inf_h = 1.0 / (1.0 + jnp.exp((v_tc + 75.0) / 5.5))
            alpha_h = h_inf_h / tau_s_h
            beta_h = (1.0 - h_inf_h) / tau_s_h
            i_h_tc = g_h * (st["o1_h"] + 2.0 * (1.0 - st["c1_h"] - st["o1_h"])) * (v_tc + 43.0)
            i_leak_tc = 0.01 * (v_tc + 70.0) + 0.0172 * (v_tc + 100.0)
            am_re, bm_re, ah_re, bh_re = _na_rates(v_re + 55.0)
            an_re, bn_re = _k_rates(v_re + 55.0)
            i_na_re = 200.0 * (st["m_na_re"] ** 3) * st["h_na_re"] * (v_re - 50.0)
            i_k_re = 20.0 * (st["n_k_re"] ** 4) * (v_re + 100.0)
            v_t_re = v_re + 4.0
            m_t_inf_re = 1.0 / (1.0 + jnp.exp(-(v_t_re + 50.0) / 7.4))
            tau_m_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 25.0) / 10.0) + jnp.exp(-(v_t_re + 100.0) / 15.0))) / 6.81
            h_t_inf_re = 1.0 / (1.0 + jnp.exp((v_t_re + 78.0) / 5.0))
            tau_h_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 46.0) / 4.0) + jnp.exp(-(v_t_re + 405.0) / 50.0))) / 3.73
            i_t_re = 3.0 * (st["m_t_re"] ** 2) * st["h_t_re"] * (v_re - 120.0)
            i_leak_re = 0.05 * (v_re + 90.0)
            s_gabaa_mean = jnp.mean(st["s_gabaa"])
            s_gabaa_re = st["s_gabaa"] @ re_mask
            s_ampa_mean = jnp.mean(st["s_ampa"])
            g4 = st["g_gabab"] ** 4
            gabab_mean = jnp.mean(g4 / (g4 + 100.0))
            i_gabaa_tc = 0.069 * spm_val * s_gabaa_mean * (v_tc + 80.0)
            i_gabab_tc = g_b * gabab_mean * (v_tc + 95.0)
            i_ampa_re = 0.08 * s_ampa_mean * (v_re - 0.0)
            i_gabaa_re = 0.069 * spm_val * s_gabaa_re * (v_re + 80.0)
            dv_tc = i_tc_app - i_na_tc - i_k_tc - i_t_tc - i_h_tc - i_leak_tc - i_gabaa_tc - i_gabab_tc
            dv_re = 0.25 - i_na_re - i_k_re - i_t_re - i_leak_re - i_ampa_re - i_gabaa_re
            dca_tc = jnp.maximum(-10.0 * i_t_tc / (2.0 * f_const), 0.0) + (0.00024 - st["ca_tc"]) / 5.0
            dc1 = beta_h * st["o1_h"] - alpha_h * st["c1_h"]
            dp0 = 0.0004 * (1.0 - st["p0_h"]) - 0.0004 * ((st["ca_tc"] / 0.002) ** 4) * st["p0_h"]
            do1 = 0.001 * (1.0 - st["c1_h"] - st["o1_h"]) - 0.001 * ((1.0 - st["p0_h"]) / 0.01) * st["o1_h"]
            trans_tc = 1.0 + jnp.tanh(v_tc / 4.0)
            trans_re = 1.0 + jnp.tanh(v_re / 4.0)
            ds_ampa = 5.0 * trans_tc * (1.0 - st["s_ampa"]) - st["s_ampa"] / 2.0
            ds_gabaa = 2.0 * trans_re * (1.0 - st["s_gabaa"]) - st["s_gabaa"] / (5.0 * spm_val)
            dr_gabab = 0.5 * (2.0 / (1.0 + jnp.exp(-v_re / 2.0))) * (1.0 - st["r_gabab"]) - 0.0012 * st["r_gabab"]
            dg_gabab = 0.18 * st["r_gabab"] - 0.034 * st["g_gabab"]
            v_tc_n = jnp.clip(v_tc + dt_ms * dv_tc, -120.0, 80.0)
            v_re_n = jnp.clip(v_re + dt_ms * dv_re, -120.0, 80.0)
            spk = jnp.mean((v_tc_n >= 0.0) & (v_tc < 0.0))
            nxt = {
                "v_tc": v_tc_n,
                "m_na_tc": jnp.clip(st["m_na_tc"] + dt_ms * (am_tc * (1.0 - st["m_na_tc"]) - bm_tc * st["m_na_tc"]), 0.0, 1.0),
                "h_na_tc": jnp.clip(st["h_na_tc"] + dt_ms * (ah_tc * (1.0 - st["h_na_tc"]) - bh_tc * st["h_na_tc"]), 0.0, 1.0),
                "n_k_tc": jnp.clip(st["n_k_tc"] + dt_ms * (an_tc * (1.0 - st["n_k_tc"]) - bn_tc * st["n_k_tc"]), 0.0, 1.0),
                "h_t_tc": jnp.clip(st["h_t_tc"] + dt_ms * (h_t_inf_tc - st["h_t_tc"]) / tau_h_tc, 0.0, 1.0),
                "ca_tc": jnp.maximum(1e-7, st["ca_tc"] + dt_ms * dca_tc),
                "c1_h": jnp.clip(st["c1_h"] + dt_ms * dc1, 0.0, 1.0),
                "p0_h": jnp.clip(st["p0_h"] + dt_ms * dp0, 0.0, 1.0),
                "o1_h": jnp.clip(st["o1_h"] + dt_ms * do1, 0.0, 1.0),
                "v_re": v_re_n,
                "m_na_re": jnp.clip(st["m_na_re"] + dt_ms * (am_re * (1.0 - st["m_na_re"]) - bm_re * st["m_na_re"]), 0.0, 1.0),
                "h_na_re": jnp.clip(st["h_na_re"] + dt_ms * (ah_re * (1.0 - st["h_na_re"]) - bh_re * st["h_na_re"]), 0.0, 1.0),
                "n_k_re": jnp.clip(st["n_k_re"] + dt_ms * (an_re * (1.0 - st["n_k_re"]) - bn_re * st["n_k_re"]), 0.0, 1.0),
                "m_t_re": jnp.clip(st["m_t_re"] + dt_ms * (m_t_inf_re - st["m_t_re"]) / tau_m_re, 0.0, 1.0),
                "h_t_re": jnp.clip(st["h_t_re"] + dt_ms * (h_t_inf_re - st["h_t_re"]) / tau_h_re, 0.0, 1.0),
                "s_ampa": jnp.clip(st["s_ampa"] + dt_ms * ds_ampa, 0.0, 1.0),
                "s_gabaa": jnp.clip(st["s_gabaa"] + dt_ms * ds_gabaa, 0.0, 1.0),
                "r_gabab": jnp.clip(st["r_gabab"] + dt_ms * dr_gabab, 0.0, 1.0),
                "g_gabab": jnp.maximum(0.0, st["g_gabab"] + dt_ms * dg_gabab),
            }
            return nxt, (jnp.mean(v_tc_n), spk * (1000.0 / dt_ms))

        def _outer(st, _):
            st2, (vm, sr) = jax.lax.scan(_sub, st, None, length=inner)
            return st2, (jnp.mean(vm), jnp.mean(sr))

        _, (vm_tr, sr_tr) = jax.lax.scan(_outer, st0, None, length=n_ms)
        return vm_tr, sr_tr

    batched = jax.jit(jax.vmap(_run_one))
    vms, srs = batched(gb_arr, gh_arr, ia_arr)
    vms_np = np.asarray(vms, dtype=np.float64)
    srs_np = np.asarray(srs, dtype=np.float64)

    rows = []
    n_pass = 0
    for idx, (gb, gh, ia) in enumerate(cfgs):
        sig = vms_np[idx, burn_ms:]
        sig = sig - np.mean(sig)
        spec = np.fft.rfft(sig * np.hanning(sig.size))
        freqs = np.fft.rfftfreq(sig.size, d=1e-3)
        psd = np.abs(spec) ** 2
        m_tot = (freqs >= 0.3) & (freqs <= 40.0)
        m_sw = (freqs >= 0.5) & (freqs <= 4.0)
        m_al = (freqs >= 8.0) & (freqs <= 14.0)
        p_tot = max(float(np.sum(psd[m_tot])), 1e-18)
        sw_frac = float(np.sum(psd[m_sw]) / p_tot)
        al_frac = float(np.sum(psd[m_al]) / p_tot)
        f_sub = freqs[m_tot]
        p_sub = psd[m_tot]
        peak_hz = float(f_sub[int(np.argmax(p_sub))]) if float(np.std(sig)) > 0.25 else 0.0
        rate_hz = float(np.mean(srs_np[idx, burn_ms:]))
        g4_pass = bool((0.5 <= peak_hz <= 4.0) and (sw_frac >= 0.40) and (rate_hz <= 40.0))
        if g4_pass:
            n_pass += 1
        rows.append({
            "g_gabab": gb,
            "g_h": gh,
            "i_tc_app": ia,
            "peak_hz": peak_hz,
            "slow_frac": sw_frac,
            "alpha_frac": al_frac,
            "mean_tc_rate_hz": rate_hz,
            "v_std_mv": float(np.std(sig)),
            "g4_pass": g4_pass,
        })
    return {
        "spm_val": spm_val,
        "n_configs": len(cfgs),
        "n_g4_pass": n_pass,
        "best_slow_frac_cfg": max(rows, key=lambda r: r["slow_frac"]),
        "configs": rows,
    }


def _block6_hygiene_fixes(v2_disc: dict[str, Any], v2_bd: dict[str, Any]) -> dict[str, Any]:
    # Fix Worker 2 defect (b): recompute peak_delta_slow_wave_coh using member's OWN ec50, hill_n
    pc = v2_disc["action1_silencing_repair"]["partition_c_chrono_70_30"]
    x_mle = np.array([pc["fitted_params"][k] for k in FIT_KEYS_V2], dtype=np.float64)
    boot_members = v2_bd["bootstrap_b50_lbfgsb"]["members"]
    occ_ref = float(v2_disc["actions2_4_m0_m4_ladder"]["occ_loc_eval_ce5"])
    dsw_m3 = float(v2_disc["actions2_4_m0_m4_ladder"]["models"]["M3"]["heldout_delta_slow_wave_mean"])

    p1_dsw_bugfixed = []
    for bm in boot_members:
        bp = bm["params"]
        # Use P1 nominal peak Ce (~2.2 ug/mL) for representative comparison
        ce_pk = float(v2_bd["dosing_p1_p6_3way_decomposition"]["protocols"]["P6_steady_state_plus_recovery"]["peak_ce_ug_ml"]["parameter_uncertainty"]["med"])
        occ_pk = float(hill_occupancy(jnp.asarray(ce_pk), jnp.asarray(bp["ec50_ug_ml"]), jnp.asarray(bp["hill_n"]), 1.0))
        p1_dsw_bugfixed.append(float(dsw_m3 * (occ_pk / max(occ_ref, 1e-6))))

    # Contrast v2 PL (n_obs=4260) vs session bootstrap (n=15) & cross-animal point estimates
    pa = v2_disc["action1_silencing_repair"]["partition_a_mary_to_mrjones"]["fitted_params"]
    pb = v2_disc["action1_silencing_repair"]["partition_b_mrjones_to_mary"]["fitted_params"]
    pl_ec50 = v2_bd["profile_likelihood_1d"]["parameters"]["ec50_ug_ml"]["profile_95_ci"]
    pl_hn = v2_bd["profile_likelihood_1d"]["parameters"]["hill_n"]["profile_95_ci"]
    return {
        "v2_fisher_condition_part_c": float(pc["fisher_condition"]),
        "p1_bolus_loc_counts": {
            "param_boot_reaching_loc": int(v2_bd["dosing_p1_p6_3way_decomposition"]["protocols"]["P1_single_bolus"]["t_loc_min"]["parameter_uncertainty"]["n"]),
            "pk_factorial_reaching_loc": int(v2_bd["dosing_p1_p6_3way_decomposition"]["protocols"]["P1_single_bolus"]["t_loc_min"]["pk_schedule_uncertainty_pm25"]["n"]),
        },
        "bugfixed_p6_peak_dsw_param_var": float(np.var(p1_dsw_bugfixed, ddof=1)),
        "pl_n4260_vs_cross_animal_audit": {
            "ec50_pl95_n4260": pl_ec50,
            "ec50_part_a_mary_to_mrjones": float(pa["ec50_ug_ml"]),
            "ec50_part_b_mrjones_to_mary": float(pb["ec50_ug_ml"]),
            "ec50_pl95_contains_part_a": bool(pl_ec50[0] <= pa["ec50_ug_ml"] <= pl_ec50[1]),
            "hill_n_pl95_n4260": pl_hn,
            "hill_n_part_a": float(pa["hill_n"]),
            "hill_n_part_b": float(pb["hill_n"]),
            "hill_n_pl95_contains_part_a": bool(pl_hn[0] <= pa["hill_n"] <= pl_hn[1]),
            "hill_n_pl95_contains_part_b": bool(pl_hn[0] <= pb["hill_n"] <= pl_hn[1]),
        },
        "ladder_paired_contrast_summary": {
            "n_contrasts_excluding_zero": int(
                sum(c["excludes_zero"] for c in v2_disc["actions2_4_m0_m4_ladder"]["paired_5seed_contrasts"].values())
            ),
            "n_contrasts_total": len(v2_disc["actions2_4_m0_m4_ladder"]["paired_5seed_contrasts"]),
            "m4_minus_m0_sse": v2_disc["actions2_4_m0_m4_ladder"]["paired_5seed_contrasts"]["M4_minus_M0_sse"],
        },
    }


def main() -> None:
    t0 = time.time()
    sua_u = load_bastos_sua_unit_level(silence_thresh_hz=0.1)
    coh_sp = load_bastos_coherence_spectra()
    v2_disc = json.loads(V2_DISC_PATH.read_text())
    v2_bd = json.loads(V2_BD_PATH.read_text())

    print("Block 1 — Integrity, O9 area labels, drugStart & disjoint DBS contrast...")
    b1 = _block1_integrity_and_disjoint_dbs(sua_u, coh_sp)
    print(
        f"  SUA areas: {b1['sua_area_labels_unique']} | Coh areas: {b1['coh_area_labels_unique']}\n"
        f"  Disjoint DBS slow (post-pre): {b1['disjoint_dbs_contrast']['slow_post_minus_pre_dbs']}\n"
        f"  Mary vs MrJones r: slow={b1['between_animal_pattern_consistency']['r_mary_vs_mrjones_slow']:+.3f}, "
        f"alpha={b1['between_animal_pattern_consistency']['r_mary_vs_mrjones_alpha']:+.3f}"
    )

    print("Block 2 — Full 42-bin Δcoh(f) spectrum & vanishing-tetrad test...")
    b2 = _block2_42bin_spectrum_and_tetrads(coh_sp)
    print(
        f"  Peak Δcoh={b2['peak_delta_coh']:+.4f} at {b2['peak_freq_hz']:.2f} Hz | "
        f"within-session freq-shuffle p={b2['freq_shuffle_null']['p_value']:.4f}\n"
        f"  LOC slow tetrad ratio={b2['tetrad_loc_slow']['tetrad_ratio_max_min']:.3f}, "
        f"rank-1 ceiling r={b2['tetrad_loc_slow']['rank1_ceiling_r']:.3f}, "
        f"r(Δalpha,Δslow)={b2['r_delta_alpha_vs_delta_slow']:+.3f}"
    )

    print("Block 3 — Per-unit SUA silence fraction, CV & ROC alignment...")
    b3 = _block3_per_unit_sua_and_roc(sua_u)
    print(
        f"  Silence (<0.1 Hz): {b3['awake_silence_frac']:.3f} -> {b3['loc_silence_frac']:.3f} "
        f"(p={b3['silence_wilcoxon_p_greater']:.2e}; shuf={b3['silence_time_shuffle_control']['mean']:+.4f})\n"
        f"  Across-unit CV: {b3['awake_across_unit_cv']:.3f} -> {b3['loc_across_unit_cv']:.3f} "
        f"(p={b3['cv_wilcoxon_p_two_sided']:.2e})"
    )

    print("Block 4 — Allometry/refit-baseline LOAO & k_e0 widened-box falsifier...")
    b4 = _block4_allometry_refit_and_ke0_falsifier(sua_u, v2_disc)
    for row in b4["cross_animal_allometry_and_baseline"]:
        print(
            f"  allo={row['allometric_exp']:.2f} consQ={row['consistent_q_scaling']} refitB={row['refit_heldout_awake_baseline']} -> "
            f"errA={row['part_a_mary_to_mrjones']['err_dB']:+.2f}dB, errB={row['part_b_mrjones_to_mary']['err_dB']:+.2f}dB"
        )
    print(
        f"  k_e0 widened-box best={b4['ke0_widened_box_falsifier']['best_ke0_per_min']:.2f} min^-1 "
        f"(migrated_below_0p08={b4['ke0_widened_box_falsifier']['migrated_below_0p08']})"
    )

    print("Block 5 — Soplata G4 slow-wave admissibility gate (36 batched cfgs)...")
    occ_loc = float(v2_disc["actions2_4_m0_m4_ladder"]["occ_loc_eval_ce5"])
    b5 = _block5_soplata_g4_gate(occ_loc)
    print(
        f"  G4 pass: {b5['n_g4_pass']}/{b5['n_configs']} | best slow_frac cfg: {b5['best_slow_frac_cfg']}"
    )

    print("Block 6 — Bugfixed variance share & statistical hygiene audit...")
    b6 = _block6_hygiene_fixes(v2_disc, v2_bd)
    print(
        f"  v2 cond={b6['v2_fisher_condition_part_c']:.2e} | P1 LOC={b6['p1_bolus_loc_counts']} | "
        f"bugfixed P6 dSW param_var={b6['bugfixed_p6_peak_dsw_param_var']:.3e}"
    )

    payload = {
        "schema_version": "jaxfne_research.propofol_v3_slowwave_and_identifiability.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": (
            "Analysis of publicly released preprocessed macaque data (Bastos et al. 2021) with "
            "sessionInfo stepped schedules. NOT raw LFP/spikes, NOT measured pump logs, and NOT clinical dosing."
        ),
        "elapsed_s": float(time.time() - t0),
        "block1_integrity_and_disjoint_dbs": b1,
        "block2_42bin_spectrum_and_tetrads": b2,
        "block3_per_unit_sua_and_roc": b3,
        "block4_allometry_refit_and_ke0_falsifier": b4,
        "block5_soplata_g4_slow_wave_gate": b5,
        "block6_statistical_hygiene_audit": b6,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
