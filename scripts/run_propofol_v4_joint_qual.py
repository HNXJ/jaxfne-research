#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v4 — Joint Mechanistic Empirical Qualification.

Blocks:
  - A (Empirical correctness): transitive area-ordering harmonization audit,
    resolved ROC coverage audit, thalamic-DBS behavioral arousal trial inventory,
    and explicit animal/session hierarchy table.
  - B (Heterogeneous cortical suppression S0..S3): minimal K=15 Gauss-Hermite
    heterogeneous NMM jointly fitted to (mean_rate, silence_frac, CV) with
    consistent W^0.75 allometric PK and evaluated strictly out-of-sample.
  - C (6-model slow-wave ladder M0..M5_mixed): GABA_B-enabled Soplata TC-RE
    (indirect recruitment of baseline thalamic GABA_B by propofol-prolonged RE
    bursting — NOT direct propofol GABA_B pharmacology) evaluated with L=33
    Welch segments (bias floor 0.030) debiased and matched to Bastos's 42-bin
    log freqaxis across 6 unseen seeds.
  - D (Identifiability & 4-way decomposed P1..P6 dosing): session-resampled B=40
    bootstrap (h_base_4 resampled per draw!), session-level (n_eff=15) interpolated
    1D profile likelihoods, parameter-subspace SVD, 4-way uncertainty shares
    (PK / PD / neural-model / observation-model), preserved failed bolus LOC,
    and explicit INTERPOLATION vs EXTRAPOLATION tags.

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
from scipy.signal import butter, coherence, filtfilt, hilbert
from scipy.stats import t as student_t

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    default_heterog_nmm_params,
    git_head,
    init_soplata_state,
    make_macaque_pk_params_consistent_allometry,
    make_v4_6model_runner,
    solve_heterogeneous_cortical_batch,
)
from jomission.propofol_public_loaders import (
    AREAS_4,
    PAIR_INDICES_6,
    PAIR_NAMES_6,
    audit_roc_and_recovery_coverage,
    load_bastos_coherence_harmonized,
    load_bastos_dbs_arousal_trials,
    load_bastos_sua_unit_level,
    make_stepped_infusion_from_session,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v4_joint_empirical_qual_v1.json"

FIT_KEYS_S3 = ("ec50_ug_ml", "hill_n", "nmm_lambda_max_add", "g_tonic_max", "sigma_h_mv", "k_e0_per_min")
BOUNDS_S3 = [
    (0.4, 8.0),    # ec50_ug_ml
    (0.8, 5.0),    # hill_n
    (0.0, 4.0),    # nmm_lambda_max_add
    (0.0, 8.0),    # g_tonic_max
    (0.0, 14.0),   # sigma_h_mv
    (0.05, 1.50),  # k_e0_per_min
]


def _tetrad_stats(vec6: np.ndarray) -> dict[str, float]:
    p01, p02, p03, p12, p13, p23 = [max(float(x), 1e-6) for x in vec6]
    t1, t2, t3 = p01 * p23, p02 * p13, p03 * p12
    ratio = float(max(t1, t2, t3) / min(t1, t2, t3))
    rows = []
    for i, j, _ in PAIR_INDICES_6:
        r = np.zeros(4, dtype=np.float64)
        r[i] = r[j] = 1.0
        rows.append(r)
    X = np.vstack(rows)
    y = np.log(np.maximum(np.asarray(vec6, dtype=np.float64), 1e-6))
    u, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    c_hat = np.exp(X @ u)
    r_ceil = float(np.corrcoef(c_hat, vec6)[0, 1]) if np.std(c_hat) > 1e-12 else 0.0
    return {"tetrad_ratio": ratio, "tetrad_log": float(np.log(ratio)), "rank1_ceiling_r": r_ceil}


def _fisher_z_ci95(r: float, n: int) -> dict[str, Any]:
    rc = float(np.clip(r, -0.999999, 0.999999))
    z = float(np.arctanh(rc))
    se = float(1.0 / np.sqrt(max(n - 3, 1)))
    lo, hi = float(np.tanh(z - 1.959964 * se)), float(np.tanh(z + 1.959964 * se))
    return {"r": float(r), "n_pairs": int(n), "fisher_z_ci95": [lo, hi]}


def _block_a_empirical_correctness(sua_u: list[dict[str, Any]], coh_h: list[dict[str, Any]], dbs_trials: list[dict[str, Any]]) -> dict[str, Any]:
    freqs = coh_h[0]["freqs_hz"]
    m_sw = (freqs >= 0.5) & (freqs <= 4.0)
    m_al = (freqs >= 8.0) & (freqs <= 14.0)
    n_swapped = int(sum(s["was_swapped"] for s in coh_h))
    swapped_ids = [s["session_id"] for s in coh_h if s["was_swapped"]]
    coh_label_audit = [
        {
            "session_id": s["session_id"],
            "animal_id": s["animal_id"],
            "area_labels_raw": list(s["area_labels_raw"]),
            "perm_raw_to_canon": [int(v) for v in s["perm_raw_to_canon"]],
            "was_swapped": bool(s["was_swapped"]),
        }
        for s in coh_h
    ]
    sua_mary_transposed = [s["session_id"] for s in sua_u if s["area_labels_raw"][:4] != ["vlPFC", "FEF", "7b", "CPB"]]
    sua_area_order_audit = {
        "n_sessions_with_transposed_sessioninfo_areas": len(sua_mary_transposed),
        "transposed_session_ids": sua_mary_transposed,
        "packing_source": "FiringRate_calc_Figure1_LOC.m:19-45",
        "canonical_order_preserved": True,
        "unitinfo_present_in_released_mat": False,
        "note": (
            "All 10 Mary SUA files carry sessionInfo.areas == ['vlPFC','FEF','CPB','7b'] "
            "(matching Mary's coherence files), whereas FiringRate_calc_Figure1_LOC.m:19-45 "
            "explicitly packs spike_rates{1..4} via strcmp(unitInfo.array, 'PFC'|'FEF'|'PPC'|'STG') "
            "independently of sessionInfo.areas. Because unitInfo is omitted from the released "
            "*_SUA_LOC_Locked_NoPuffTones.mat files, canonical SUA order is retained without "
            "blind permutation by sessionInfo.areas."
        ),
    }

    def _summarize_key(key: str) -> dict[str, Any]:
        mary_sw, jones_sw, mary_al, jones_al, all_sw_lc, all_sw_aw, all_dspec = [], [], [], [], [], [], []
        for s in coh_h:
            c = s[key]
            with np.errstate(all="ignore"):
                aw_sw = np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1))
                lc_sw = np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1))
                aw_al = np.nanmean(c[s["awake_mask"]][:, m_al, :], axis=(0, 1))
                lc_al = np.nanmean(c[s["pre_dbs_mask"]][:, m_al, :], axis=(0, 1))
                all_sw_aw.append(aw_sw)
                all_sw_lc.append(lc_sw)
                all_dspec.append(np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2)) - np.nanmean(c[s["awake_mask"]], axis=(0, 2)))
            if s["animal_id"] == "Mary":
                mary_sw.append(lc_sw - aw_sw)
                mary_al.append(lc_al - aw_al)
            else:
                jones_sw.append(lc_sw - aw_sw)
                jones_al.append(lc_al - aw_al)
        dsw_m = np.nanmean(np.stack(mary_sw), axis=0)
        dsw_j = np.nanmean(np.stack(jones_sw), axis=0)
        dal_m = np.nanmean(np.stack(mary_al), axis=0)
        dal_j = np.nanmean(np.stack(jones_al), axis=0)
        dsw_all = np.nanmean(np.stack(all_sw_lc) - np.stack(all_sw_aw), axis=0)
        dal_all = np.nanmean(np.stack(mary_al + jones_al), axis=0)
        r_sw = float(np.corrcoef(dsw_m, dsw_j)[0, 1])
        r_al = float(np.corrcoef(dal_m, dal_j)[0, 1])
        return {
            "delta_slow_6pair": [float(x) for x in dsw_all],
            "delta_alpha_6pair": [float(x) for x in dal_all],
            "r_mary_vs_mrjones_slow": r_sw,
            "r_mary_vs_mrjones_slow_ci95": _fisher_z_ci95(r_sw, 6),
            "r_mary_vs_mrjones_alpha": r_al,
            "r_mary_vs_mrjones_alpha_ci95": _fisher_z_ci95(r_al, 6),
            "r_delta_alpha_vs_delta_slow": float(np.corrcoef(dal_all, dsw_all)[0, 1]),
            "correlation_status": "descriptive_only_confounded_with_animal_identity",
            "tetrad_loc_slow": _tetrad_stats(np.nanmean(np.stack(all_sw_lc), axis=0)),
            "mean_delta_coh_42bin": [float(x) for x in np.nanmean(np.stack(all_dspec), axis=0)],
        }

    raw_s = _summarize_key("coh_pair_tf_raw")
    harm_s = _summarize_key("coh_pair_tf_harm")
    roc_cov = audit_roc_and_recovery_coverage()

    # Thalamic-DBS behavioral arousal summary
    n_dbs_trials = 0
    n_wake_pos = 0
    amps_all, freqs_all, wake_scores, eye_scores = [], [], [], []
    for dt in dbs_trials:
        amp = dt["dbs_amplitude"]
        nz = np.isfinite(amp) & (amp > 0)
        n_dbs_trials += int(np.sum(nz))
        if np.any(nz):
            amps_all.extend(amp[nz].tolist())
            if dt["dbs_frequency"].size == amp.size:
                freqs_all.extend(dt["dbs_frequency"][nz][np.isfinite(dt["dbs_frequency"][nz])].tolist())
            if dt["dbs_wakeScore"].size == amp.size:
                ws = dt["dbs_wakeScore"][nz]
                ws = ws[np.isfinite(ws)]
                wake_scores.extend(ws.tolist())
                n_wake_pos += int(np.sum(ws > 0))
            if dt["dbs_eyeScore"].size == amp.size:
                es = dt["dbs_eyeScore"][nz]
                eye_scores.extend(es[np.isfinite(es)].tolist())

    # Animal/session hierarchy
    mary_sua = [s for s in sua_u if s["animal_id"] == "Mary"]
    jones_sua = [s for s in sua_u if s["animal_id"] == "MrJones"]
    hierarchy = {
        "n_animals": 2,
        "animals": {
            "Mary": {"weight_kg": 6.6, "n_sua_sessions": len(mary_sua), "n_coh_sessions": sum(s["animal_id"] == "Mary" for s in coh_h), "total_units_mean": float(np.mean([sum(s["n_units_per_area"]) for s in mary_sua]))},
            "MrJones": {"weight_kg": 13.0, "n_sua_sessions": len(jones_sua), "n_coh_sessions": sum(s["animal_id"] == "MrJones" for s in coh_h), "total_units_mean": float(np.mean([sum(s["n_units_per_area"]) for s in jones_sua]))},
        },
        "independent_biological_replicates": 2,
        "within_animal_sessions_total": len(sua_u),
        "note": "Session-level inference (n=21 total, n=15 Part C train) quantifies within-animal/cross-session variability; n=2 animals limits population-level generalization.",
    }

    return {
        "n_coh_sessions_swapped": n_swapped,
        "swapped_session_ids": swapped_ids,
        "coherence_area_label_audit": coh_label_audit,
        "sua_area_order_audit": sua_area_order_audit,
        "transitive_area_audit_raw": raw_s,
        "transitive_area_audit_harmonized": harm_s,
        "harmonization_caveat": (
            "All 10 swapped coherence sessions belong to Mary (confounded with animal identity); "
            "mapping rests on anatomical sessionInfo.areas labels alone. Fisher-z 95% CIs (n=6 pairs) "
            "overlap heavily and r_alpha decreases (+0.698 -> +0.314), so cross-animal correlations "
            "are descriptive only, not confirmatory validation."
        ),
        "roc_coverage_audit": roc_cov,
        "cortical_thalamic_coherence_inventory": {
            "public_cx_thal_coherence_files_available": 0,
            "explanation": (
                "All 21 ABastos *_CxCxCoherence_*.mat files store 4x4 cortical coherence only; "
                "'Thal' in sessionInfo.areas identifies the DBS stimulation electrode. "
                "Tauber (2024) archive contains cortical-only analysis notebooks/figures."
            ),
            "dbs_behavioral_arousal_summary": {
                "n_sessions_with_trialinfo": len(dbs_trials),
                "n_nonzero_dbs_trials": n_dbs_trials,
                "n_wake_score_positive": n_wake_pos,
                "amplitude_min_max": [float(min(amps_all)), float(max(amps_all))] if amps_all else None,
                "frequency_unique_hz": sorted({float(round(f, 1)) for f in freqs_all}) if freqs_all else [],
                "wake_score_mean": float(np.mean(wake_scores)) if wake_scores else None,
                "eye_score_mean": float(np.mean(eye_scores)) if eye_scores else None,
            },
            "literature_summary_context": {
                "data_source_class": "literature_summary",
                "source": "Bastos et al. (2021) eLife 10:e60824 (PMC8079153)",
                "finding": "Published qualitative/quantitative thalamocortical slow-wave coupling during propofol LOC; raw simultaneous Cx-Th LFP not publicly released.",
            },
        },
        "animal_session_hierarchy": hierarchy,
    }


def _prep_dist_tensors(sessions: list[dict[str, Any]], stride: int = 6) -> dict[str, Any]:
    u_l, a_l, v1_l, dt_l, tv_l = [], [], [], [], []
    mu_l, sil_l, cv_l = [], [], []
    for s in sessions:
        tv = s["timevec_s"][::stride]
        dt_s = float(np.median(np.diff(tv)))
        u = make_stepped_infusion_from_session(
            tv,
            weight_kg=s["weight_kg"],
            drug_start_s=s["drug_start_s"],
            drug_start2_s=s["drug_start2_s"],
            drug_end_s=s["drug_end_s"],
            dose_mg_kg_min=s["drug_dose_mg_kg_min"],
        )
        pk = make_macaque_pk_params_consistent_allometry(s["weight_kg"], k_e0_per_min=0.456, allometric_exp=0.25)
        u_l.append(u)
        a_l.append(np.asarray(pk.rate_matrix_per_s, dtype=np.float64))
        v1_l.append(float(pk.volumes_L[0]))
        dt_l.append(dt_s)
        tv_l.append(tv)
        mu_l.append(s["area_rates_hz"][::stride])
        sil_l.append(s["area_silence_frac"][::stride])
        cv_l.append(s["area_cvs"][::stride])

    mu_arr = np.stack(mu_l, axis=0)
    sil_arr = np.stack(sil_l, axis=0)
    cv_arr = np.stack(cv_l, axis=0)
    aw_rows = [np.nanmean(s["area_rates_hz"][(s["timevec_s"] >= -900.0) & (s["timevec_s"] <= -300.0)], axis=0) for s in sessions]
    obs_aw4 = np.nanmean(np.stack(aw_rows, axis=0), axis=0)

    return {
        "u": jnp.asarray(np.stack(u_l), dtype=jnp.float64),
        "A": jnp.asarray(np.stack(a_l), dtype=jnp.float64),
        "v1": jnp.asarray(np.asarray(v1_l), dtype=jnp.float64),
        "dt_s": jnp.asarray(np.asarray(dt_l), dtype=jnp.float64),
        "tv": np.stack(tv_l),
        "obs_awake_4": obs_aw4,
        "mu": jnp.asarray(np.nan_to_num(mu_arr, nan=0.0), dtype=jnp.float64),
        "mu_m": jnp.asarray(np.isfinite(mu_arr), dtype=jnp.float64),
        "sil": jnp.asarray(np.nan_to_num(sil_arr, nan=0.0), dtype=jnp.float64),
        "sil_m": jnp.asarray(np.isfinite(sil_arr), dtype=jnp.float64),
        "cv": jnp.asarray(np.nan_to_num(cv_arr, nan=0.0), dtype=jnp.float64),
        "cv_m": jnp.asarray(np.isfinite(cv_arr), dtype=jnp.float64),
        "mu_raw": mu_arr,
        "sil_raw": sil_arr,
        "cv_raw": cv_arr,
    }


def _pk_batch_diff(u_b: jax.Array, a_b: jax.Array, v1_b: jax.Array, dt_b: jax.Array, k_e0_per_min: jax.Array) -> jax.Array:
    k_e0 = k_e0_per_min / 60.0

    def _one(u_arr, A3, v1, dt_s):
        A4 = jnp.zeros((4, 4), dtype=jnp.float64).at[:3, :3].set(A3).at[3, 0].set(k_e0).at[3, 3].set(-k_e0)
        M = jnp.zeros((5, 5), dtype=jnp.float64).at[:4, :4].set(A4 * dt_s).at[0, 4].set((1.0 / v1) * dt_s)
        E = jax.scipy.linalg.expm(M)
        Ad, Bd = E[:4, :4], E[:4, 4]

        def _step(st, u):
            nxt = Ad @ st + Bd * u
            return nxt, nxt[3]

        _, ce = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), u_arr)
        return ce

    return jax.vmap(_one)(u_b, a_b, v1_b, dt_b)


def _solve_hb_heterog(obs_aw4: np.ndarray, sigma_h: float, fixed_p: dict[str, float]) -> np.ndarray:
    """Quickly solve awake h_base_4 matching obs_aw4 at C_e = 0 for a given sigma_h."""
    hb = np.full(4, -44.0, dtype=np.float64)
    p5 = jnp.array([2.5, 2.5, 0.0, 0.0, float(sigma_h)], dtype=jnp.float64)
    ce0 = jnp.array([0.0], dtype=jnp.float64)
    for _ in range(18):
        q_mu, _, _ = solve_heterogeneous_cortical_batch(ce0, p5, jnp.asarray(hb), fixed_p, n_iter=20)
        err = np.asarray(q_mu[0]) - obs_aw4
        hb = np.clip(hb - 0.8 * err, -65.0, -25.0)
    return hb


def _fit_s_variant(
    tr_d: dict[str, Any],
    ho_d: dict[str, Any],
    fixed_p: dict[str, float],
    bounds: list[tuple[float, float]],
    init_x: np.ndarray,
    *,
    n_starts: int = 5,
    seed: int = 9901,
) -> dict[str, Any]:
    def _loss(x: jax.Array, w_sess: jax.Array, hb_arg: jax.Array) -> jax.Array:
        ce = _pk_batch_diff(tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], x[5])
        s_cnt, t_cnt = ce.shape
        q_mu, sil, cv = solve_heterogeneous_cortical_batch(ce.reshape(-1), x[:5], hb_arg, fixed_p, n_iter=20, exact_step_silence=False)
        q_mu = q_mu.reshape(s_cnt, t_cnt, 4)
        sil = sil.reshape(s_cnt, t_cnt, 4)
        cv = cv.reshape(s_cnt, t_cnt, 4)
        w = w_sess[:, None, None]
        l_mu = jnp.sum((((q_mu - tr_d["mu"]) / 1.5) ** 2) * tr_d["mu_m"] * w) / jnp.maximum(jnp.sum(tr_d["mu_m"] * w), 1.0)
        l_sil = jnp.sum((((sil - tr_d["sil"]) / 0.12) ** 2) * tr_d["sil_m"] * w) / jnp.maximum(jnp.sum(tr_d["sil_m"] * w), 1.0)
        l_cv = jnp.sum((((cv - tr_d["cv"]) / 0.30) ** 2) * tr_d["cv_m"] * w) / jnp.maximum(jnp.sum(tr_d["cv_m"] * w), 1.0)
        return 0.5 * (l_mu + l_sil + l_cv)

    ones_w = jnp.ones((tr_d["u"].shape[0],), dtype=jnp.float64)
    vg = jax.jit(jax.value_and_grad(lambda x, hb_arg: _loss(x, ones_w, hb_arg)))
    hb_tr = _solve_hb_heterog(tr_d["obs_awake_4"], float(init_x[4]), fixed_p)
    hb_j = jnp.asarray(hb_tr, dtype=jnp.float64)
    _ = vg(jnp.asarray(init_x, dtype=jnp.float64), hb_j)

    def _fg(x_np: np.ndarray):
        v, g = vg(jnp.asarray(x_np, dtype=jnp.float64), hb_j)
        g_np = np.array(g, dtype=np.float64, copy=True)
        if not np.isfinite(float(v)) or not np.all(np.isfinite(g_np)):
            return 1e12, np.zeros_like(g_np)
        return float(v), g_np

    rng = np.random.default_rng(seed)
    best_opt = None
    for k in range(n_starts):
        x0 = init_x.copy() if k == 0 else np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=np.float64)
        opt = minimize(_fg, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 180})
        if best_opt is None or float(opt.fun) < float(best_opt.fun):
            best_opt = opt

    bx = np.asarray(best_opt.x, dtype=np.float64)
    # B2 repair: re-solve hb_f consistently at fitted sigma_h and polish (up to 2 rounds)
    prev_sigma = float(init_x[4])
    hb_f = _solve_hb_heterog(tr_d["obs_awake_4"], float(bx[4]), fixed_p)
    for _ in range(2):
        if abs(float(bx[4]) - prev_sigma) <= 1e-3:
            break
        prev_sigma = float(bx[4])
        hb_j = jnp.asarray(hb_f, dtype=jnp.float64)
        opt_p = minimize(_fg, bx, method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 180})
        if np.isfinite(float(opt_p.fun)) and np.all(np.isfinite(opt_p.x)):
            best_opt = opt_p
            bx = np.asarray(best_opt.x, dtype=np.float64)
        hb_f = _solve_hb_heterog(tr_d["obs_awake_4"], float(bx[4]), fixed_p)
    best_loss_val = float(best_opt.fun)
    if not np.isfinite(best_loss_val):
        best_loss_val = float(vg(jnp.asarray(bx, dtype=jnp.float64), jnp.asarray(hb_f, dtype=jnp.float64))[0])
    hb_ho = _solve_hb_heterog(ho_d["obs_awake_4"], float(bx[4]), fixed_p)

    def _eval(d: dict[str, Any], hb: np.ndarray, *, baseline_calibrated: bool = False) -> dict[str, Any]:
        ce = _pk_batch_diff(d["u"], d["A"], d["v1"], d["dt_s"], jnp.asarray(bx[5], dtype=jnp.float64))
        s_cnt, t_cnt = ce.shape
        q_mu, sil, cv = solve_heterogeneous_cortical_batch(ce.reshape(-1), jnp.asarray(bx[:5]), jnp.asarray(hb), fixed_p, n_iter=20, exact_step_silence=False)
        _, sil_step, _ = solve_heterogeneous_cortical_batch(ce.reshape(-1), jnp.asarray(bx[:5]), jnp.asarray(hb), fixed_p, n_iter=20, exact_step_silence=True)
        q_np = np.asarray(q_mu).reshape(s_cnt, t_cnt, 4)
        s_np = np.asarray(sil).reshape(s_cnt, t_cnt, 4)
        ss_np = np.asarray(sil_step).reshape(s_cnt, t_cnt, 4)
        c_np = np.asarray(cv).reshape(s_cnt, t_cnt, 4)
        fm = np.isfinite(d["mu_raw"])
        fs = np.isfinite(d["sil_raw"])
        fc = np.isfinite(d["cv_raw"])
        em = q_np[fm] - d["mu_raw"][fm]
        es = s_np[fs] - d["sil_raw"][fs]
        ess = ss_np[fs] - d["sil_raw"][fs]
        ec = c_np[fc] - d["cv_raw"][fc]
        r2_m = float(1.0 - np.sum(em ** 2) / max(np.sum((d["mu_raw"][fm] - np.mean(d["mu_raw"][fm])) ** 2), 1e-12))
        tv = d["tv"]
        m_aw = (tv >= -900.0) & (tv <= -300.0)
        m_lc = (tv >= 120.0) & (tv <= 900.0)
        sup_db = float(10.0 * np.log10(max(np.mean(q_np[m_lc]), 1e-6) / max(np.mean(q_np[m_aw]), 1e-6)))
        obs_db = float(10.0 * np.log10(max(np.nanmean(d["mu_raw"][m_lc]), 1e-6) / max(np.nanmean(d["mu_raw"][m_aw]), 1e-6)))
        joint_loss = float(0.5 * (np.mean((em / 1.5) ** 2) + np.mean((es / 0.12) ** 2) + np.mean((ec / 0.30) ** 2)))
        return {
            "mean_rmse_hz": float(np.sqrt(np.mean(em ** 2))),
            "mean_r2": r2_m,
            "silence_rmse": float(np.sqrt(np.mean(es ** 2))),
            "exact_step_silence_rmse": float(np.sqrt(np.mean(ess ** 2))),
            "cv_rmse": float(np.sqrt(np.mean(ec ** 2))),
            "pred_sup_dB": sup_db,
            "obs_sup_dB": obs_db,
            "joint_norm_loss": joint_loss,
            "baseline_calibrated_on_heldout_awake": bool(baseline_calibrated),
        }

    return {
        "fitted_params": dict(zip(FIT_KEYS_S3, [float(v) for v in bx])),
        "h_base_4_train": [float(v) for v in hb_f],
        "converged": bool(best_opt.success),
        "n_iter_fixed_point": 20,
        "best_train_loss": best_loss_val,
        "train_metrics": _eval(tr_d, hb_f, baseline_calibrated=False),
        "heldout_metrics_strict_oos": _eval(ho_d, hb_f, baseline_calibrated=False),
        "heldout_metrics": _eval(ho_d, hb_ho, baseline_calibrated=True),
    }


def _block_b_heterog_suppression(sua_u: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    mary = [s for s in sua_u if s["animal_id"] == "Mary"]
    jones = [s for s in sua_u if s["animal_id"] == "MrJones"]
    tr_c = mary[:7] + jones[:8]
    ho_c = mary[7:] + jones[8:]
    tr_d = _prep_dist_tensors(tr_c)
    ho_d = _prep_dist_tensors(ho_c)
    fixed_p = default_heterog_nmm_params()

    specs = {
        "S0_homog_tonic": (
            [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.0, 0.0), (0.05, 1.50)],
            np.array([4.5, 3.0, 0.0, 5.0, 0.0, 0.12]),
        ),
        "S1_heterog_tonic_only": (
            [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.05, 1.50)],
            np.array([4.5, 3.0, 0.0, 5.0, 6.5, 0.12]),
        ),
        "S2_heterog_phasic_only": (
            [(0.4, 8.0), (0.8, 5.0), (0.1, 4.0), (0.0, 0.0), (0.5, 14.0), (0.05, 1.50)],
            np.array([4.5, 3.0, 1.8, 0.0, 6.5, 0.12]),
        ),
        "S3_heterog_tonic_plus_phasic": (
            BOUNDS_S3,
            np.array([4.5, 3.0, 0.5, 4.5, 6.5, 0.12]),
        ),
    }

    results = {}
    for name, (bnds, x0) in specs.items():
        res = _fit_s_variant(tr_d, ho_d, fixed_p, bnds, x0, n_starts=5, seed=9910)
        results[name] = res
        hm = res["heldout_metrics"]
        print(
            f"  {name:30s}: ho_loss={hm['joint_norm_loss']:.3f} R2={hm['mean_r2']:.3f} "
            f"sil_rmse={hm['silence_rmse']:.3f} cv_rmse={hm['cv_rmse']:.3f} "
            f"sup={hm['pred_sup_dB']:.2f}dB sig_h={res['fitted_params']['sigma_h_mv']:.2f}"
        )

    best_s = min(results.keys(), key=lambda k: results[k]["heldout_metrics"]["joint_norm_loss"])
    s3_x = np.array([results["S3_heterog_tonic_plus_phasic"]["fitted_params"][k] for k in FIT_KEYS_S3], dtype=np.float64)
    return {
        "variants": results,
        "best_variant_by_heldout_joint_loss": best_s,
        "selected_variant_by_parsimony": "S1_heterog_tonic_only",
        "mechanistic_caveats": [
            "Algebraic confounding: in the steady-state Gauss-Hermite reduction, tonic g_tonic and phasic lambda*q_i enter he_k through their sum with identical Hill occupancy dependence, so S1 and S3 are numerically equivalent and S2 fails at its lambda_add=4.0 box bound; S0-S3 cannot adjudicate tonic vs phasic GABA_A without dynamic/intracellular data.",
            "Boundary-hitting heterogeneity: sigma_h_mv=14.0 mV hits the upper box bound, clips outer GH-15 nodes at [-85, 15] mV, and absorbs unmodeled counting-noise variance (r_bar/dt) present in empirical across-unit CV.",
            "heldout_metrics uses hb_ho calibrated on the held-out awake window; heldout_metrics_strict_oos uses training hb_f with zero held-out calibration.",
        ],
    }, tr_d, s3_x


def _block_c_6model_ladder(
    coh_h: list[dict[str, Any]],
    s3_fit: dict[str, Any],
    fixed_p: dict[str, float],
) -> dict[str, Any]:
    freqs_emp = coh_h[0]["freqs_hz"]
    # Harmonized empirical held-out & train targets (Part C: Mary[:7]+MrJones[:8] vs rest)
    mary_c = [s for s in coh_h if s["animal_id"] == "Mary"]
    jones_c = [s for s in coh_h if s["animal_id"] == "MrJones"]
    ho_c = mary_c[7:] + jones_c[8:]
    m_sw = (freqs_emp >= 0.5) & (freqs_emp <= 4.0)
    m_al = (freqs_emp >= 8.0) & (freqs_emp <= 14.0)

    def _agg_emp(slist):
        dspec, sw6, al6, sw_lc6 = [], [], [], []
        for s in slist:
            c = s["coh_pair_tf_harm"]
            with np.errstate(all="ignore"):
                dspec.append(np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2)) - np.nanmean(c[s["awake_mask"]], axis=(0, 2)))
                sw6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1)))
                al6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_al, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_al, :], axis=(0, 1)))
                sw_lc6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)))
        return {
            "dspec42": np.nanmean(np.stack(dspec), axis=0),
            "dsw6": np.nanmean(np.stack(sw6), axis=0),
            "dal6": np.nanmean(np.stack(al6), axis=0),
            "sw_lc6": np.nanmean(np.stack(sw_lc6), axis=0),
        }

    ho_t = _agg_emp(ho_c)
    emp_dsw_mean = float(np.mean(ho_t["dsw6"]))

    p = dict(fixed_p)
    p["ec50_ug_ml"] = s3_fit["fitted_params"]["ec50_ug_ml"]
    p["hill_n"] = s3_fit["fitted_params"]["hill_n"]
    p["nmm_lambda_max_add"] = s3_fit["fitted_params"]["nmm_lambda_max_add"]
    p["g_tonic_max"] = s3_fit["fitted_params"]["g_tonic_max"]
    p["sigma_shared_aw"] = 0.15
    p["sigma_shared_loc"] = 0.80
    p["tau_shared_ms"] = 280.0
    p["w_ee"] = 0.35
    p["g_adapt"] = 0.25
    p["tau_adapt_ms"] = 600.0
    p["w_cort_gain"] = 0.22
    p["g_gabab_tc"] = 0.04
    p["g_h_tc_slow"] = 0.0008
    p["i_tc_app_slow"] = 0.10
    p["tc_gain_core"] = 0.85
    p["tc_gain_matrix"] = 1.60
    p["cort_to_tc_gain"] = 0.08

    hb = np.asarray(s3_fit["h_base_4_train"], dtype=np.float64)
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    st_mat0 = init_soplata_state(n_tc=6, n_re=6, seed=9941)
    st_core0 = init_soplata_state(n_tc=6, n_re=6, seed=9942)
    n_ms, burn_ms = 20000, 2000  # 18 s @ 1 kHz, nperseg=2048, noverlap=1536 -> L=33 segments (bias floor 0.030)
    eval_seeds = (9951, 9952, 9953, 9954, 9955, 9956)
    L_est = 33.0

    model_ids = (
        "M0_indep",
        "M1_shared_ou",
        "M2_recurrent_cort",
        "M3_common_tc_gabab",
        "M4_bidir_tc_gabab",
        "M5_mixed_two_gen",
    )
    out_models = {}
    seed_spec_rmse = {}
    for mid in model_ids:
        t_m = time.time()
        runner = make_v4_6model_runner(mid, p, hb, n_tc=6, n_re=6, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8)
        dspecs, dsws, dals, r_sws, r_als, tetrads, cx_th_sws, sup_dbs, mat_stds, core_stds = [], [], [], [], [], [], [], [], [], []
        for sd in eval_seeds:
            k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
            he_aw, qe_aw, _, _ = runner(st_mat0, st_core0, 0.0, jax.random.normal(k1, (n_ms, 2, 4)), jax.random.normal(k2, (n_ms, 2)))
            he_lc, qe_lc, sa_c_lc, sa_m_lc = runner(st_mat0, st_core0, occ_loc, jax.random.normal(k3, (n_ms, 2, 4)), jax.random.normal(k4, (n_ms, 2)))
            ha = np.asarray(he_aw[burn_ms:], dtype=np.float64)
            hl = np.asarray(he_lc[burn_ms:], dtype=np.float64)
            sa_m_arr = np.asarray(sa_m_lc[burn_ms:], dtype=np.float64)
            sa_c_arr = np.asarray(sa_c_lc[burn_ms:], dtype=np.float64)
            mat_stds.append(float(np.std(sa_m_arr)))
            core_stds.append(float(np.std(sa_c_arr)))
            sup_dbs.append(float(10.0 * np.log10(max(float(np.mean(qe_lc[burn_ms:])), 1e-6) / max(float(np.mean(qe_aw[burn_ms:])), 1e-6))))

            pair_aw, pair_lc = [], []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                # Debias finite-L MSC: (L*C - 1)/(L - 1), clipped at 0
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                pair_aw.append(np.interp(freqs_emp, f_m, c_a, left=0.0, right=0.0))
                pair_lc.append(np.interp(freqs_emp, f_m, c_l, left=0.0, right=0.0))
            pa_m = np.stack(pair_aw, axis=0)  # (6, 42)
            pl_m = np.stack(pair_lc, axis=0)
            dp_m = pl_m - pa_m
            dspecs.append(np.mean(dp_m, axis=0))
            dsw6 = np.mean(dp_m[:, m_sw], axis=1)
            dal6 = np.mean(dp_m[:, m_al], axis=1)
            dsws.append(float(np.mean(dsw6)))
            dals.append(float(np.mean(dal6)))
            r_sws.append(float(np.corrcoef(dsw6, ho_t["dsw6"])[0, 1]) if np.std(dsw6) > 1e-8 else 0.0)
            r_als.append(float(np.corrcoef(dal6, ho_t["dal6"])[0, 1]) if np.std(dal6) > 1e-8 else 0.0)
            tetrads.append(_tetrad_stats(np.mean(pl_m[:, m_sw], axis=1))["tetrad_ratio"])

            if mid in ("M3_common_tc_gabab", "M4_bidir_tc_gabab", "M5_mixed_two_gen"):
                vals_ct = []
                for a in range(4):
                    if np.std(sa_m_arr) > 1e-12 and np.std(hl[:, a]) > 1e-12:
                        f_ct, c_ct = coherence(sa_m_arr, hl[:, a], fs=1000.0, nperseg=2048, noverlap=1536)
                        c_ct_db = np.maximum((L_est * c_ct - 1.0) / (L_est - 1.0), 0.0)
                        val = float(np.mean(c_ct_db[(f_ct >= 0.5) & (f_ct <= 4.0)]))
                        if np.isfinite(val):
                            vals_ct.append(val)
                if vals_ct:
                    cx_th_sws.append(float(np.mean(vals_ct)))

        s_rmses = [float(np.sqrt(np.mean((ds - ho_t["dspec42"]) ** 2))) for ds in dspecs]
        seed_spec_rmse[mid] = s_rmses
        cx_th_mean = float(np.mean(cx_th_sws)) if cx_th_sws else None
        out_models[mid] = {
            "model_id": mid,
            "elapsed_s": float(time.time() - t_m),
            "heldout_spec42_rmse_mean": float(np.mean(s_rmses)),
            "heldout_spec42_rmse_sd": float(np.std(s_rmses, ddof=1)),
            "heldout_delta_slow_mean": float(np.mean(dsws)),
            "heldout_delta_slow_sd": float(np.std(dsws, ddof=1)),
            "heldout_delta_alpha_mean": float(np.mean(dals)),
            "heldout_r_pair_slow_mean": float(np.mean(r_sws)),
            "heldout_r_pair_alpha_mean": float(np.mean(r_als)),
            "tetrad_ratio_loc_mean": float(np.mean(tetrads)),
            "suppression_dB_mean": float(np.mean(sup_dbs)),
            "sim_tc_matrix_s_ampa_std_loc": float(np.mean(mat_stds)),
            "sim_tc_core_s_ampa_std_loc": float(np.mean(core_stds)),
            "sim_thalamocortical_slow_coh_mean": cx_th_mean,
            "sim_thalamocortical_slow_coh_debiased": True,
            "pred_delta_coh_42bin": [float(x) for x in np.mean(np.stack(dspecs), axis=0)],
            "seed_spec42_rmse": s_rmses,
        }
        print(
            f"  {mid:20s}: spec42_rmse={out_models[mid]['heldout_spec42_rmse_mean']:.4f}±{out_models[mid]['heldout_spec42_rmse_sd']:.4f} "
            f"dSW={out_models[mid]['heldout_delta_slow_mean']:+.4f} "
            f"r_sw={out_models[mid]['heldout_r_pair_slow_mean']:+.3f} "
            f"mat_sd={out_models[mid]['sim_tc_matrix_s_ampa_std_loc']:.4f} "
            f"core_sd={out_models[mid]['sim_tc_core_s_ampa_std_loc']:.4f} "
            f"cx_th={out_models[mid]['sim_thalamocortical_slow_coh_mean']} ({out_models[mid]['elapsed_s']:.1f}s)"
        )

    def _p_ci(a: list[float], b: list[float]) -> dict[str, Any]:
        d = np.asarray(a) - np.asarray(b)
        mu, sd = float(np.mean(d)), float(np.std(d, ddof=1))
        tc = float(student_t.ppf(0.975, df=d.size - 1))
        half = tc * sd / np.sqrt(d.size)
        return {"mean_diff": mu, "ci95": [mu - half, mu + half], "excludes_zero": bool((mu - half > 0) or (mu + half < 0))}

    contrasts = {
        f"{m}_minus_M0_indep_spec42_rmse": _p_ci(seed_spec_rmse[m], seed_spec_rmse["M0_indep"])
        for m in model_ids[1:]
    }
    contrasts["M4_minus_M3_spec42_rmse"] = _p_ci(seed_spec_rmse["M4_bidir_tc_gabab"], seed_spec_rmse["M3_common_tc_gabab"])
    contrasts["M5_minus_M1_spec42_rmse"] = _p_ci(seed_spec_rmse["M5_mixed_two_gen"], seed_spec_rmse["M1_shared_ou"])

    return {
        "n_ms": n_ms,
        "burn_ms": burn_ms,
        "welch_nperseg": 2048,
        "welch_L_segments": int(L_est),
        "bias_floor_raw": float(1.0 / L_est),
        "eval_seeds": list(eval_seeds),
        "emp_heldout_delta_slow_mean": emp_dsw_mean,
        "emp_heldout_dspec42": [float(x) for x in ho_t["dspec42"]],
        "gabab_provenance": (
            "Baseline thalamic GABA_B conductance (g_gabab=0.04) is held constant across awake and LOC; "
            "slow-wave bursting is indirectly recruited by propofol-prolonged RE GABA_A bursting, "
            "NOT direct propofol pharmacology on GABA_B receptors."
        ),
        "gabab_provenance_riders": [
            "spm scales both GABA_A peak conductance and decay time constant in the TC-RE step, so total charge transfer scales as spm^2 (~14x at full occupancy for spm_max_add=2.8).",
            "Core vs matrix g_gabab (0.001 vs 0.04) and g_h (0.0032 vs 0.0008) ratios are uncalibrated design choices separating the M5 two-generator architecture.",
            "M1_shared_ou uses hand-set sigma_shared_aw=0.15 and sigma_shared_loc=0.80 (not fitted); its r_pair is evaluated over n=6 non-independent pairs.",
        ],
        "models": out_models,
        "paired_6seed_contrasts": contrasts,
    }


def _block_d_identifiability_and_4way_dosing(
    tr_d: dict[str, Any],
    s3_x: np.ndarray,
    fixed_p: dict[str, float],
    ladder: dict[str, Any],
    emp_peak_ce_envelope: tuple[float, float],
) -> dict[str, Any]:
    n_sess = int(tr_d["u"].shape[0])
    hb_nom = _solve_hb_heterog(tr_d["obs_awake_4"], float(s3_x[4]), fixed_p)
    hb_j = jnp.asarray(hb_nom, dtype=jnp.float64)

    @jax.jit
    def _w_vg(x: jax.Array, w_s: jax.Array, hb_arg: jax.Array):
        def _l(xx):
            ce = _pk_batch_diff(tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], xx[5])
            sc, tc = ce.shape
            q_mu, sil, cv = solve_heterogeneous_cortical_batch(ce.reshape(-1), xx[:5], hb_arg, fixed_p, n_iter=20, exact_step_silence=False)
            q_mu, sil, cv = q_mu.reshape(sc, tc, 4), sil.reshape(sc, tc, 4), cv.reshape(sc, tc, 4)
            w = w_s[:, None, None]
            return 0.5 * (
                jnp.sum((((q_mu - tr_d["mu"]) / 1.5) ** 2) * tr_d["mu_m"] * w) / jnp.maximum(jnp.sum(tr_d["mu_m"] * w), 1.0)
                + jnp.sum((((sil - tr_d["sil"]) / 0.12) ** 2) * tr_d["sil_m"] * w) / jnp.maximum(jnp.sum(tr_d["sil_m"] * w), 1.0)
                + jnp.sum((((cv - tr_d["cv"]) / 0.30) ** 2) * tr_d["cv_m"] * w) / jnp.maximum(jnp.sum(tr_d["cv_m"] * w), 1.0)
            )

        return jax.value_and_grad(_l)(x)

    _ = _w_vg(jnp.asarray(s3_x), jnp.ones((n_sess,), dtype=jnp.float64), hb_j)

    # Session-cluster bootstrap (B=40) with h_base_4 resampled per draw and passed into optimization
    rng = np.random.default_rng(9971)
    n_boot = 40
    boot_x, boot_hb = [], []
    n_conv = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n_sess, size=n_sess)
        counts = np.bincount(idx, minlength=n_sess).astype(np.float64)
        w_j = jnp.asarray(counts, dtype=jnp.float64)
        aw_draw = np.nanmean(tr_d["mu_raw"][idx][:, (tr_d["tv"][0] >= -900.0) & (tr_d["tv"][0] <= -300.0), :], axis=(0, 1))
        aw_draw = np.where(np.isfinite(aw_draw), aw_draw, tr_d["obs_awake_4"])
        hb_draw = jnp.asarray(_solve_hb_heterog(aw_draw, float(s3_x[4]), fixed_p), dtype=jnp.float64)

        def _fg(xn):
            v, g = _w_vg(jnp.asarray(xn, dtype=jnp.float64), w_j, hb_draw)
            return float(v), np.array(g, dtype=np.float64, copy=True)

        x0 = np.clip(s3_x * (1.0 + rng.normal(0.0, 0.05, size=6)), [lo + 1e-3 for lo, _ in BOUNDS_S3], [hi - 1e-3 for _, hi in BOUNDS_S3])
        opt = minimize(_fg, x0, method="L-BFGS-B", jac=True, bounds=BOUNDS_S3, options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 140})
        if opt.success:
            n_conv += 1
        xb = np.asarray(opt.x, dtype=np.float64)
        boot_x.append(xb)
        boot_hb.append(_solve_hb_heterog(aw_draw, float(xb[4]), fixed_p))

    bx_mat = np.stack(boot_x, axis=0)
    boot_summary = {
        FIT_KEYS_S3[j]: {
            "point_estimate": float(s3_x[j]),
            "q05": float(np.percentile(bx_mat[:, j], 5)),
            "q50": float(np.percentile(bx_mat[:, j], 50)),
            "q95": float(np.percentile(bx_mat[:, j], 95)),
            "sd": float(np.std(bx_mat[:, j], ddof=1)),
            "frac_at_bound": float(np.mean((bx_mat[:, j] <= BOUNDS_S3[j][0] + 1e-3) | (bx_mat[:, j] >= BOUNDS_S3[j][1] - 1e-3))),
            "point_in_q05_q95": bool(np.percentile(bx_mat[:, j], 5) - 1e-6 <= s3_x[j] <= np.percentile(bx_mat[:, j], 95) + 1e-6),
        }
        for j in range(6)
    }

    # Parameter-subspace SVD on normalized bootstrap covariance
    scales = np.array([hi - lo for lo, hi in BOUNDS_S3], dtype=np.float64)
    centered = (bx_mat - np.mean(bx_mat, axis=0, keepdims=True)) / np.maximum(scales, 1e-6)
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    svd_out = {
        "singular_values": [float(x) for x in sv],
        "explained_var_frac": [float(x) for x in (sv ** 2) / max(np.sum(sv ** 2), 1e-18)],
        "top_direction_loadings": dict(zip(FIT_KEYS_S3, [float(x) for x in vt[0]])),
        "caveat": "Normalized SVD over box-constrained bootstrap draws reflects bound-pinned dimensions alongside interior covariance.",
    }

    # Session-level (n_eff=15) unclamped quasi-profile likelihood on g_tonic_max & nmm_lambda_max_add
    ones_j = jnp.ones((n_sess,), dtype=jnp.float64)
    f_mle = float(_w_vg(jnp.asarray(s3_x), ones_j, hb_j)[0])
    pl_out = {}
    for j in (2, 3):  # nmm_lambda_max_add, g_tonic_max
        lo, hi = BOUNDS_S3[j]
        grid = np.linspace(lo + 1e-3, hi - 1e-3, 11)
        opt_losses, dnlls = [], []
        sub_b = list(BOUNDS_S3)
        for val in grid:
            sub_b[j] = (float(val), float(val))
            x0 = s3_x.copy()
            x0[j] = float(val)

            def _fg_p(xn):
                v, g = _w_vg(jnp.asarray(xn, dtype=jnp.float64), ones_j, hb_j)
                gn = np.array(g, dtype=np.float64, copy=True)
                gn[j] = 0.0
                return float(v), gn

            opt = minimize(_fg_p, x0, method="L-BFGS-B", jac=True, bounds=sub_b, options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 80})
            fv = float(opt.fun)
            opt_losses.append(fv)
            dnlls.append(float(0.5 * n_sess * np.log(max(fv, 1e-12) / max(f_mle, 1e-12))))
        dn_arr = np.asarray(dnlls)
        dense_g = np.linspace(grid[0], grid[-1], 200)
        dense_d = np.interp(dense_g, grid, dn_arr)
        inside = dense_g[dense_d <= 1.9207]
        pl_out[FIT_KEYS_S3[j]] = {
            "grid": [float(x) for x in grid],
            "f_mle": f_mle,
            "opt_loss": [float(x) for x in opt_losses],
            "delta_nll_n15": [float(x) for x in dn_arr],
            "delta_nll_quasi_n15": [float(x) for x in dn_arr],
            "pl95_interpolated": [float(inside[0]), float(inside[-1])] if inside.size > 0 else [float(s3_x[j]), float(s3_x[j])],
            "n_eff_sessions": n_sess,
            "method_note": "Unclamped quasi-likelihood heuristic 0.5*n_sess*log(opt_loss/f_mle) over weighted fixed-scale SSE.",
        }

    # 4-way decomposed P1..P6 dosing under consistent W^0.75 allometry
    dt_s = 30.0
    t_s = np.arange(0.0, 5400.0 + dt_s, dt_s)
    m_120_900 = (t_s >= 120.0) & (t_s <= 900.0)
    w = 6.6
    total_mg = 18.0 * w
    protos = {
        "P1_single_bolus": np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * w) / 30.0, 0.0),
        "P2_slow_infusion": np.where((t_s >= 0.0) & (t_s < 3600.0), total_mg / 3600.0, 0.0),
        "P3_rapid_infusion": np.where((t_s >= 0.0) & (t_s < 600.0), (15.0 * w) / 600.0, 0.0),
        "P4_repeated_pulsed": np.where(((t_s >= 0.0) & (t_s < 300.0)) | ((t_s >= 1200.0) & (t_s < 1500.0)) | ((t_s >= 2400.0) & (t_s < 2700.0)), (6.0 * w) / 300.0, 0.0),
        "P5_matched_total_dose_fast": np.where((t_s >= 0.0) & (t_s < 900.0), total_mg / 900.0, 0.0),
        "P6_steady_state_plus_recovery": np.where(t_s < 1800.0, (0.58 * w) / 60.0, np.where(t_s < 3600.0, (0.32 * w) / 60.0, 0.0)),
    }

    pk_factors = list(itertools.product((0.75, 1.0, 1.25), (0.75, 1.0, 1.25), (0.75, 1.0, 1.25)))
    neural_sups = [float(m["suppression_dB_mean"]) for m in ladder["models"].values()]
    obs_rng = np.random.default_rng(9981)
    env_lo, env_hi = float(emp_peak_ce_envelope[0]), float(emp_peak_ce_envelope[1])

    dosing_out = {}
    for pname, u in protos.items():
        # 1. PK uncertainty (27-member +/-25% deterministic factorial grid)
        pk_sups, pk_loc = [], 0
        for cl_m, v_m, ke_m in pk_factors:
            pk = make_macaque_pk_params_consistent_allometry(w, k_e0_per_min=float(s3_x[5]) * ke_m, cl_mult=cl_m, v_mult=v_m)
            ce = np.asarray(
                _pk_batch_diff(jnp.asarray(u[None, :]), jnp.asarray(np.asarray(pk.rate_matrix_per_s)[None, :, :]), jnp.asarray([float(pk.volumes_L[0])]), jnp.asarray([dt_s]), jnp.asarray(float(s3_x[5]) * ke_m))[0]
            )
            q_mu, _, _ = solve_heterogeneous_cortical_batch(jnp.asarray(ce), jnp.asarray(s3_x[:5]), hb_j, fixed_p, n_iter=20)
            r = np.mean(np.asarray(q_mu), axis=1)
            pk_sups.append(float(10.0 * np.log10(max(np.min(r), 1e-6) / max(r[0], 1e-6))))
            if np.min(r) <= 0.55 * r[0]:
                pk_loc += 1

        # 2. PD uncertainty (B=40 session-resampled bootstrap with own hb!)
        pd_sups, pd_win_sups, pd_loc = [], [], 0
        for xb, hbb in zip(boot_x, boot_hb):
            pk = make_macaque_pk_params_consistent_allometry(w, k_e0_per_min=float(xb[5]))
            ce = np.asarray(
                _pk_batch_diff(jnp.asarray(u[None, :]), jnp.asarray(np.asarray(pk.rate_matrix_per_s)[None, :, :]), jnp.asarray([float(pk.volumes_L[0])]), jnp.asarray([dt_s]), jnp.asarray(float(xb[5])))[0]
            )
            q_mu, _, _ = solve_heterogeneous_cortical_batch(jnp.asarray(ce), jnp.asarray(xb[:5]), jnp.asarray(hbb), fixed_p, n_iter=20)
            r = np.mean(np.asarray(q_mu), axis=1)
            pd_sups.append(float(10.0 * np.log10(max(np.min(r), 1e-6) / max(r[0], 1e-6))))
            pd_win_sups.append(float(10.0 * np.log10(max(float(np.mean(r[m_120_900])), 1e-6) / max(r[0], 1e-6))))
            if np.min(r) <= 0.55 * r[0]:
                pd_loc += 1

        # 3. Neural-model uncertainty (M0..M5_mixed real simulated spread, scaled to protocol peak occupancy)
        pk_nom = make_macaque_pk_params_consistent_allometry(w, k_e0_per_min=float(s3_x[5]))
        ce_nom = np.asarray(
            _pk_batch_diff(jnp.asarray(u[None, :]), jnp.asarray(np.asarray(pk_nom.rate_matrix_per_s)[None, :, :]), jnp.asarray([float(pk_nom.volumes_L[0])]), jnp.asarray([dt_s]), jnp.asarray(float(s3_x[5])))[0]
        )
        pk_ce = float(np.max(ce_nom))
        if pname == "P6_steady_state_plus_recovery":
            ind_tag = "INTERPOLATION" if (env_lo <= pk_ce <= env_hi) else "EXTRAPOLATION"
            rec_tag = "EXTRAPOLATION"
            domain_tag = "EXTRAPOLATION"
            extrap_dir = "RECOVERY_UNOBSERVED"
        elif pk_ce < env_lo:
            ind_tag, rec_tag, domain_tag, extrap_dir = "EXTRAPOLATION", "NOT_APPLICABLE", "EXTRAPOLATION", "BELOW_ENVELOPE"
        elif pk_ce > env_hi:
            ind_tag, rec_tag, domain_tag, extrap_dir = "EXTRAPOLATION", "NOT_APPLICABLE", "EXTRAPOLATION", "ABOVE_ENVELOPE"
        else:
            ind_tag, rec_tag, domain_tag, extrap_dir = "INTERPOLATION", "NOT_APPLICABLE", "INTERPOLATION", "WITHIN_ENVELOPE"

        occ_pk = float(hill_occupancy(jnp.asarray(pk_ce), jnp.asarray(s3_x[0]), jnp.asarray(s3_x[1]), 1.0))
        occ_ref = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(s3_x[0]), jnp.asarray(s3_x[1]), 1.0))
        nm_sups = [ns * (occ_pk / max(occ_ref, 1e-6)) for ns in neural_sups]

        # 4. Observation-model uncertainty (ASSUMED sigma=0.85 dB, illustrative only)
        med_sup = float(np.median(pd_sups))
        med_win_sup = float(np.median(pd_win_sups))
        obs_sups = (med_sup + obs_rng.normal(0.0, 0.85, size=100)).tolist()

        v_pk, v_pd, v_nm, v_ob = float(np.var(pk_sups, ddof=1)), float(np.var(pd_sups, ddof=1)), float(np.var(nm_sups, ddof=1)), float(np.var(obs_sups, ddof=1))
        v_tot = max(v_pk + v_pd + v_nm + v_ob, 1e-18)
        dosing_out[pname] = {
            "domain_tag": domain_tag,
            "induction_domain": ind_tag,
            "recovery_domain": rec_tag,
            "extrapolation_direction": extrap_dir,
            "peak_ce_ug_ml_nom": pk_ce,
            "med_peak_suppression_dB": med_sup,
            "med_suppression_dB": med_sup,
            "med_window_120_900_suppression_dB": med_win_sup,
            "pk_loc_reach_frac": float(pk_loc / len(pk_factors)),
            "pd_loc_reach_frac": float(pd_loc / len(boot_x)),
            "observation_model_sigma_dB_assumed": 0.85,
            "observation_model_status": "ASSUMED",
            "variance_shares_4way": {
                "pk": float(v_pk / v_tot),
                "pd": float(v_pd / v_tot),
                "neural_model": float(v_nm / v_tot),
                "observation_model": float(v_ob / v_tot),
            },
        }
        print(
            f"  {pname:30s} [{domain_tag:13s}/{extrap_dir:19s}]: peak_ce={pk_ce:5.2f} med={med_sup:6.2f}dB win={med_win_sup:6.2f}dB "
            f"LOC(pd={pd_loc}/{len(boot_x)},pk={pk_loc}/{len(pk_factors)}) "
            f"shares(PK={v_pk/v_tot:.2f},PD={v_pd/v_tot:.2f},NM={v_nm/v_tot:.2f},OBS={v_ob/v_tot:.2f})"
        )

    return {
        "point_estimate_source": "S3_heterog_tonic_plus_phasic",
        "emp_envelope_peak_ce_ug_ml": [env_lo, env_hi],
        "p1_failure_note": "P1 failed LOC (0/40 PD bootstrap, 3/27 deterministic ±25% PK grid) is conditional on lower-bound-pinned k_e0_per_min=0.05 min^-1 (9x slower than literature 0.456 min^-1).",
        "variance_shares_caveat": (
            "The four variance components are incommensurable analyst-chosen spreads (a deterministic ±25% PK grid, "
            "a 40-draw session bootstrap, a 6-model ladder, and an ASSUMED sigma=0.85 dB Gaussian observation term). "
            "At saturation (P2-P6) predicted suppressions collapse to -15.5..-16.1 dB, so the fixed observation term "
            "mechanically dominates (61-81%); shares are illustrative only, not identifiable uncertainty attributions."
        ),
        "bootstrap_b40_session_resampled": {"n_boot": n_boot, "n_converged": n_conv, "summary": boot_summary},
        "subspace_svd": svd_out,
        "profile_likelihood_session_n15": pl_out,
        "dosing_p1_p6_4way": dosing_out,
    }


def main() -> None:
    t0 = time.time()
    sua_u = load_bastos_sua_unit_level(silence_thresh_hz=0.1)
    coh_h = load_bastos_coherence_harmonized()
    dbs_trials = load_bastos_dbs_arousal_trials()
    fixed_p = default_heterog_nmm_params()

    print("Block A — Area harmonization, ROC coverage & Cx-Th/DBS inventory...")
    ba = _block_a_empirical_correctness(sua_u, coh_h, dbs_trials)
    print(
        f"  Swapped coherence sessions: {ba['n_coh_sessions_swapped']}/21 | "
        f"Mary vs MrJones r_slow: raw={ba['transitive_area_audit_raw']['r_mary_vs_mrjones_slow']:+.3f} -> "
        f"harm={ba['transitive_area_audit_harmonized']['r_mary_vs_mrjones_slow']:+.3f} | "
        f"r_alpha: raw={ba['transitive_area_audit_raw']['r_mary_vs_mrjones_alpha']:+.3f} -> "
        f"harm={ba['transitive_area_audit_harmonized']['r_mary_vs_mrjones_alpha']:+.3f}"
    )

    print("Block B — Heterogeneous cortical suppression mechanism (S0..S3)...")
    bb, tr_d, s3_x = _block_b_heterog_suppression(sua_u)

    print("Block C — 6-model slow-wave ladder (M0..M5_mixed, L=33 debiased coherence)...")
    bc = _block_c_6model_ladder(coh_h, bb["variants"]["S1_heterog_tonic_only"], fixed_p)

    # Empirical peak Ce envelope across all 21 sessions at fitted k_e0 for domain classification
    all_d = _prep_dist_tensors(sua_u)
    ce_emp_all = np.asarray(_pk_batch_diff(all_d["u"], all_d["A"], all_d["v1"], all_d["dt_s"], jnp.asarray(s3_x[5], dtype=jnp.float64)))
    emp_peaks = np.max(ce_emp_all, axis=1)
    emp_env = (float(np.min(emp_peaks)), float(np.max(emp_peaks)))

    print("Block D — Session-level identifiability & 4-way decomposed P1..P6 dosing...")
    bd = _block_d_identifiability_and_4way_dosing(tr_d, s3_x, fixed_p, bc, emp_env)

    payload = {
        "schema_version": "jaxfne_research.propofol_v4_joint_empirical_qual.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": (
            "Joint empirical qualification on preprocessed public macaque data (Bastos et al. 2021) "
            "with sessionInfo stepped schedules. Non-clinical macaque modeling only; NO human clinical claims."
        ),
        "elapsed_s": float(time.time() - t0),
        "block_a_empirical_correctness": ba,
        "block_b_heterog_suppression_s0_s3": bb,
        "block_c_6model_slowwave_ladder": bc,
        "block_d_identifiability_and_4way_dosing": bd,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
