#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v7 — OCMA Automata Qualification Runner.

Implements the sealed specification docs/programme/SPEC_PROPOFOL_V7_AUTOMATA_QUAL_V1.md:
  - Block 1: Leakage-free train/heldout split BEFORE dispersion estimation;
      train-only F_raw, F_detrend, F_local; within-epoch nonstationarity audit;
      matched Negative-Binomial silence P_NB(N=0) = F^(-q_k T / (F-1));
      5-cell observation comparison; reconciled shape estimands (within-area & pooled);
      exact n=6 sign-flip p_sf + paired t-CI + session-bootstrap CI;
      cross-animal zero-shot transfer; active box-bound hits.
  - Block 2: 3-mechanism slow-wave generator ladder (n=24 unseen seeds 7201..7224,
      2 Hz FWHM smoothing, L=33 debiased Welch, train-fitted w4):
      M0_indep, M1d_ou_fast, M1c_res_input, M2_endog_cort_adapt (no resonant osc),
      M3_tc_feedback_loop (closed-loop TC-RE slow-wave oscillator, no resonant osc).
      Exact n=6 sign-flip p_sf (m=3 Holm) + session-bootstrap 95% CIs.
  - Block 3: P1..P6 + novel P7_OED_bolus_pause_ramp 4-param JAX jacfwd FIM
      (ec50, hill_n, g_tonic_max, k_e0_per_min) + B=30 converged session-bootstrap
      uncertainty propagation with INTERPOLATION/EXTRAPOLATION tagging.
  - Block 4: Numerical convergence & null controls:
      PK expm vs rk4 (dt in {1, 5, 30} s, mass-balance < 1e-14),
      GH-15 (n_iter=20) vs GH-31 (n_iter=60),
      SDE dt_ms=0.5 vs 0.25 on M3_tc_feedback_loop,
      sigma_loc=0.0 null control (< 1e-12).

Strict JSON (allow_nan=False). Public preprocessed empirical data only; NO clinical claims.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.signal import coherence
from scipy.stats import spearmanr, t as student_t

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    W_CORT_BASE,
    _GH_P_15,
    _GH_Z_15,
    default_heterog_nmm_params,
    git_head,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_consistent_allometry,
    simulate_pk_trajectory,
)
from jomission.propofol_public_loaders import (
    ABASTOS_WEIGHT_KG,
    DEFAULT_ABASTOS_DIR,
    PAIR_INDICES_6,
    load_bastos_coherence_harmonized,
    make_stepped_infusion_from_session,
)

OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v7_automata_qual_v1.json"
BIN_DT_EXACT_S = 5.001

# Precompute 31-node Gauss-Hermite quadrature for Block 4 convergence check
_gh31_x, _gh31_w = hermgauss(31)
_GH_Z_31 = jnp.asarray(_gh31_x * np.sqrt(2.0), dtype=jnp.float64)
_GH_P_31 = jnp.asarray(_gh31_w / np.sqrt(np.pi), dtype=jnp.float64)


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value across paired session diffs."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(d)))
    if obs == 0.0:
        return 1.0
    cnt = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        total += 1
        if abs(float(np.mean(np.asarray(signs) * d))) >= obs - 1e-15:
            cnt += 1
    return float(cnt / total)


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjustment."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = float(running_max)
    return out


def _paired_t_ci95(diffs: np.ndarray) -> list[float]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        m = float(np.mean(d)) if n == 1 else 0.0
        return [m, m]
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    tcrit = float(student_t.ppf(0.975, df=n - 1))
    return [m - tcrit * se, m + tcrit * se]


def _session_boot_ci(sess_vals: np.ndarray, seed: int = 701, n_boot: int = 2000) -> list[float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(sess_vals, dtype=np.float64)
    n = v.size
    boots = [float(np.mean(v[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _load_sessions_raw_counts(data_dir: Path = DEFAULT_ABASTOS_DIR) -> list[dict[str, Any]]:
    """Load 21 SUA sessions preserving per-unit on-grid count matrices (NO global stats)."""
    files = sorted(Path(data_dir).glob("*_SUA_LOC_Locked_NoPuffTones.mat"))
    sessions = []
    for p in files:
        sid = p.name.split("_SUA_")[0]
        animal = sid.split("-Anesthesia-")[0]
        with h5py.File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            tv = np.asarray(hf["timevec_seconds"], dtype=np.float64).ravel()
            sr_ref = hf["spike_rates"]
            area_mu = np.full((tv.size, 4), np.nan)
            area_sil = np.full((tv.size, 4), np.nan)
            area_cv = np.full((tv.size, 4), np.nan)
            area_counts: list[np.ndarray] = []
            area_rates: list[np.ndarray] = []
            on_grid_fracs: list[float] = []

            for a in range(4):
                mat = np.asarray(hf[sr_ref[0, a]], dtype=np.float64)
                counts = mat * BIN_DT_EXACT_S
                on_grid = np.isfinite(mat) & (np.abs(counts - np.round(counts)) < 1e-3)
                fin_raw = np.isfinite(mat)
                if np.any(fin_raw):
                    on_grid_fracs.append(float(np.mean(on_grid[fin_raw])))
                mc = np.where(on_grid, mat, np.nan)
                nc = np.where(on_grid, np.round(counts), np.nan)
                area_rates.append(mc)
                area_counts.append(nc)

                with np.errstate(all="ignore"):
                    mu = np.nanmean(mc, axis=1)
                    sd = np.nanstd(mc, axis=1, ddof=1) if mc.shape[1] > 1 else np.zeros_like(mu)
                    area_mu[:, a] = mu
                    area_cv[:, a] = np.where(mu > 1e-6, sd / mu, np.nan)
                    fin = np.isfinite(mc)
                    denom = np.maximum(np.sum(fin, axis=1), 1)
                    area_sil[:, a] = np.where(
                        np.sum(fin, axis=1) > 0,
                        np.sum((mc < 0.1) & fin, axis=1) / denom,
                        np.nan,
                    )

            sessions.append({
                "session_id": sid,
                "animal_id": animal,
                "weight_kg": float(ABASTOS_WEIGHT_KG.get(animal, 8.0)),
                "timevec_s": tv,
                "drug_start_s": float(np.asarray(hf["drugStart"]).flat[0]),
                "drug_start2_s": float(np.asarray(hf["drugStart2"]).flat[0]),
                "drug_end_s": float(np.asarray(hf["drugEnd"]).flat[0]),
                "loc_raw_s": float(np.asarray(hf["LOC"]).flat[0]),
                "drug_dose_mg_kg_min": [float(x) for x in np.asarray(si["drugDose"], dtype=np.float64).ravel()],
                "area_rates_hz": area_mu,
                "area_silence_frac": area_sil,
                "area_cvs": area_cv,
                "area_unit_rates": area_rates,
                "area_unit_counts": area_counts,
                "on_grid_frac_median": float(np.median(on_grid_fracs)) if on_grid_fracs else 1.0,
            })
    return sessions


def _compute_split_dispersion_and_nonstat(sessions: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Compute F_raw, F_detrend, F_local, nonstationarity, and both shape estimands for ONE split."""
    f_raw_aw, f_raw_lc = [], []
    f_det_aw, f_det_lc = [], []
    f_loc_aw, f_loc_lc = [], []
    slopes_aw, slopes_lc = [], []
    rho_gt03_aw, rho_gt03_lc = [], []
    slog_pool_aw, slog_pool_lc = [], []
    q9050_pool_aw, q9050_pool_lc = [], []
    slog_area_aw, slog_area_lc = [], []
    q9050_area_aw, q9050_area_lc = [], []

    for s in sessions:
        tv = s["timevec_s"]
        m_aw = (tv >= -900.0) & (tv <= -300.0)
        m_lc = (tv >= 120.0) & (tv <= 900.0)
        pool_u_aw, pool_u_lc = [], []

        for a in range(4):
            nc = s["area_unit_counts"][a]
            mc = s["area_unit_rates"][a]
            for ep_mask, fr_l, fd_l, fl_l, slp_l, rho_l, pu_l, sa_l, qa_l in (
                (m_aw, f_raw_aw, f_det_aw, f_loc_aw, slopes_aw, rho_gt03_aw, pool_u_aw, slog_area_aw, q9050_area_aw),
                (m_lc, f_raw_lc, f_det_lc, f_loc_lc, slopes_lc, rho_gt03_lc, pool_u_lc, slog_area_lc, q9050_area_lc),
            ):
                n_ep = nc[ep_mask, :]
                r_ep = mc[ep_mask, :]
                t_ep_min = (tv[ep_mask] - tv[ep_mask][0]) / 60.0
                for u in range(n_ep.shape[1]):
                    col = n_ep[:, u]
                    fin = np.isfinite(col)
                    if np.sum(fin) < 10:
                        continue
                    cf = col[fin]
                    mu = float(np.mean(cf))
                    if mu < 1.0:
                        continue
                    var_raw = float(np.var(cf, ddof=1))
                    fr_l.append(var_raw / mu)

                    # Linear detrend within epoch
                    tf = t_ep_min[fin]
                    t_c = tf - np.mean(tf)
                    denom = float(np.sum(t_c * t_c))
                    if denom > 1e-12:
                        slope = float(np.sum(t_c * (cf - mu)) / denom)
                        resid = (cf - mu) - slope * t_c
                        var_det = float(np.sum(resid * resid) / max(cf.size - 2, 1))
                        fd_l.append(var_det / mu)
                        slp_l.append(slope / BIN_DT_EXACT_S)  # Hz/min

                    # First-difference local Fano (consecutive valid bins)
                    d_ok = np.isfinite(col[:-1]) & np.isfinite(col[1:])
                    if np.sum(d_ok) >= 5:
                        diffs = col[1:][d_ok] - col[:-1][d_ok]
                        fl_l.append(float(0.5 * np.mean(diffs * diffs) / mu))

                    # Spearman trend diagnostic on rate
                    rf = r_ep[fin, u]
                    if np.std(rf) > 1e-12 and np.std(tf) > 1e-12:
                        rho, _ = spearmanr(tf, rf)
                        if np.isfinite(rho):
                            rho_l.append(1.0 if abs(float(rho)) > 0.30 else 0.0)

                with np.errstate(all="ignore"):
                    u_mean = np.nanmean(r_ep, axis=0)
                pos_a = u_mean[np.isfinite(u_mean) & (u_mean > 0.05)]
                pu_l.extend(u_mean[np.isfinite(u_mean)].tolist())
                if pos_a.size >= 5:
                    sa_l.append(float(np.std(np.log(pos_a), ddof=1)))
                    med_a = float(np.median(pos_a))
                    if med_a > 0.05:
                        qa_l.append(float(np.percentile(pos_a, 90) / med_a))

        for arr_l, sl_l, ql_l in (
            (pool_u_aw, slog_pool_aw, q9050_pool_aw),
            (pool_u_lc, slog_pool_lc, q9050_pool_lc),
        ):
            arr = np.asarray(arr_l, dtype=np.float64)
            pos = arr[arr > 0.05]
            if pos.size >= 10:
                sl_l.append(float(np.std(np.log(pos), ddof=1)))
                med = float(np.median(pos))
                if med > 0.05:
                    ql_l.append(float(np.percentile(pos, 90) / med))

    return {
        "split": label,
        "n_sessions": len(sessions),
        "n_unit_epochs_awake": len(f_raw_aw),
        "n_unit_epochs_loc": len(f_raw_lc),
        "fano_raw_awake_median": float(np.median(f_raw_aw)),
        "fano_raw_loc_median": float(np.median(f_raw_lc)),
        "fano_raw_combined_median": float(np.median(f_raw_aw + f_raw_lc)),
        "fano_detrend_awake_median": float(np.median(f_det_aw)),
        "fano_detrend_loc_median": float(np.median(f_det_lc)),
        "fano_detrend_combined_median": float(np.median(f_det_aw + f_det_lc)),
        "fano_local_awake_median": float(np.median(f_loc_aw)),
        "fano_local_loc_median": float(np.median(f_loc_lc)),
        "fano_local_combined_median": float(np.median(f_loc_aw + f_loc_lc)),
        "nonstat_slope_hz_per_min_awake_median": float(np.median(slopes_aw)),
        "nonstat_slope_hz_per_min_loc_median": float(np.median(slopes_lc)),
        "nonstat_abs_slope_hz_per_min_awake_median": float(np.median(np.abs(slopes_aw))),
        "nonstat_abs_slope_hz_per_min_loc_median": float(np.median(np.abs(slopes_lc))),
        "nonstat_frac_abs_spearman_gt_0p3_awake": float(np.mean(rho_gt03_aw)),
        "nonstat_frac_abs_spearman_gt_0p3_loc": float(np.mean(rho_gt03_lc)),
        "shape_pooled_4area": {
            "sigma_log_r_awake_median": float(np.median(slog_pool_aw)),
            "sigma_log_r_loc_median": float(np.median(slog_pool_lc)),
            "r90_r50_awake_median": float(np.median(q9050_pool_aw)),
            "r90_r50_loc_median": float(np.median(q9050_pool_lc)),
        },
        "shape_within_area_median": {
            "sigma_log_r_awake_median": float(np.median(slog_area_aw)),
            "sigma_log_r_loc_median": float(np.median(slog_area_lc)),
            "r90_r50_awake_median": float(np.median(q9050_area_aw)),
            "r90_r50_loc_median": float(np.median(q9050_area_lc)),
        },
    }


def _pk_one(u_arr: np.ndarray, A3: np.ndarray, v1: float, dt_s: float, k_e0_per_min: float) -> np.ndarray:
    k_e0 = k_e0_per_min / 60.0
    A4 = np.zeros((4, 4), dtype=np.float64)
    A4[:3, :3] = A3
    A4[3, 0] = k_e0
    A4[3, 3] = -k_e0
    M = np.zeros((5, 5), dtype=np.float64)
    M[:4, :4] = A4 * dt_s
    M[0, 4] = (1.0 / v1) * dt_s
    from scipy.linalg import expm

    E = expm(M)
    Ad, Bd = E[:4, :4], E[:4, 4]
    st = np.zeros(4, dtype=np.float64)
    out = np.empty(u_arr.size, dtype=np.float64)
    for i, u in enumerate(u_arr):
        st = Ad @ st + Bd * u
        out[i] = st[3]
    return out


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


def _solve_gh_v7(
    ce_arr: jax.Array,
    p5: jax.Array,
    h_base_4: jax.Array,
    fixed_p: dict[str, float],
    *,
    var_mode: str,   # "det" | "poisson" | "fano"
    sil_mode: str,   # "sigmoid" | "exp" | "nb"
    fano_val: float = 1.0,
    n_iter: int = 20,
    gh_z: jax.Array = _GH_Z_15,
    gh_p: jax.Array = _GH_P_15,
):
    ec50, hill_n, lam_add, g_tonic_max, sigma_h = p5[0], p5[1], p5[2], p5[3], p5[4]
    wc = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    w_ee = float(fixed_p.get("w_ee", 0.35))
    w_ei = float(fixed_p.get("w_ei", 1.80))
    w_ie = float(fixed_p.get("w_ie", 1.20))
    w_ii = float(fixed_p.get("w_ii", 0.40))
    w_cg = float(fixed_p.get("w_cg", 0.22))
    q_max_e = float(fixed_p.get("q_max_e", 30.0))
    q_max_i = float(fixed_p.get("q_max_i", 30.0))
    sig_e = float(fixed_p.get("sig_slope_e", 0.20))
    sig_i = float(fixed_p.get("sig_slope_i", 0.20))
    v0_e = float(fixed_p.get("v0_e", -34.0))
    v0_i = float(fixed_p.get("v0_i", -42.0))
    i_dc = float(fixed_p.get("i_drive_cort", 0.0))
    i_dc_i = float(fixed_p.get("i_drive_i", 4.0))
    e_exc = float(fixed_p.get("e_exc_mv", 0.0))
    e_cl = float(fixed_p.get("e_cl_mv", -75.0))
    h_ref = float(fixed_p.get("h_ref_mv", -50.0))
    f_mult = 0.0 if var_mode == "det" else (1.0 if var_mode == "poisson" else float(fano_val))

    def _one(ce):
        occ = hill_occupancy(ce, ec50, hill_n, 1.0)
        lam = 1.0 + lam_add * occ
        g_t = g_tonic_max * occ
        q_init = q_max_e * jax.nn.sigmoid(sig_e * (h_base_4 - v0_e)) * (1.0 - 0.65 * occ)
        hi_init = jnp.full((4,), -50.0, dtype=jnp.float64) - 5.0 * occ

        def _fp(_, carry):
            q_bar, hi = carry
            cort_in = w_cg * (wc @ q_bar)
            q_i = q_max_i * jax.nn.sigmoid(sig_i * (hi - v0_i))
            psi_ei = jnp.clip((e_exc - hi) / (e_exc - h_ref), 0.0, 2.0)
            psi_ii = jnp.clip((hi - e_cl) / (h_ref - e_cl), 0.0, 2.0)
            hi_tgt = -50.0 + (w_ie * q_bar + 0.3 * cort_in + i_dc_i) * psi_ei - lam * w_ii * q_i * psi_ii - 0.5 * g_t * (hi - e_cl)
            hi_n = 0.5 * hi + 0.5 * jnp.clip(hi_tgt, -85.0, 15.0)
            exc = w_ee * q_bar + cort_in + i_dc
            inh = lam * w_ei * q_i
            g_tot = 1.0 + exc / (e_exc - h_ref) + inh / (h_ref - e_cl) + g_t
            num_base = h_base_4 + exc * (e_exc / (e_exc - h_ref)) + (inh / (h_ref - e_cl) + g_t) * e_cl
            he_k = jnp.clip((num_base[:, None] + sigma_h * gh_z[None, :]) / g_tot[:, None], -85.0, 15.0)
            q_k = q_max_e * jax.nn.sigmoid(sig_e * (he_k - v0_e))
            return (0.5 * q_bar + 0.5 * (q_k @ gh_p), hi_n)

        q_bar, hi_f = jax.lax.fori_loop(0, n_iter, _fp, (q_init, hi_init))
        cort_in = w_cg * (wc @ q_bar)
        q_i = q_max_i * jax.nn.sigmoid(sig_i * (hi_f - v0_i))
        exc = w_ee * q_bar + cort_in + i_dc
        inh = lam * w_ei * q_i
        g_tot = 1.0 + exc / (e_exc - h_ref) + inh / (h_ref - e_cl) + g_t
        num_base = h_base_4 + exc * (e_exc / (e_exc - h_ref)) + (inh / (h_ref - e_cl) + g_t) * e_cl
        he_k = jnp.clip((num_base[:, None] + sigma_h * gh_z[None, :]) / g_tot[:, None], -85.0, 15.0)
        q_k = q_max_e * jax.nn.sigmoid(sig_e * (he_k - v0_e))
        q_mu = q_k @ gh_p
        q_var = jnp.maximum(((q_k - q_mu[:, None]) ** 2) @ gh_p, 0.0) + f_mult * q_mu / BIN_DT_EXACT_S
        q_cv = jnp.sqrt(q_var + 1e-12) / jnp.maximum(q_mu, 1e-6)
        q_pos = jnp.maximum(q_k, 0.0)
        if sil_mode == "nb":
            # Negative-Binomial zero probability matched to Fano factor F: F^(-mu / (F-1))
            if fano_val > 1.0 + 1e-6:
                sil_frac = jnp.exp(-(q_pos * BIN_DT_EXACT_S) * np.log(fano_val) / (fano_val - 1.0)) @ gh_p
            else:
                sil_frac = jnp.exp(-q_pos * BIN_DT_EXACT_S) @ gh_p
        elif sil_mode == "exp":
            sil_frac = jnp.exp(-q_pos * BIN_DT_EXACT_S) @ gh_p
        else:
            sil_frac = jax.nn.sigmoid((0.1 - q_k) / 0.05) @ gh_p
        return q_mu, sil_frac, q_cv, q_k

    return jax.vmap(_one)(ce_arr)


def _shape_from_qk(q_k: np.ndarray) -> dict[str, float]:
    """Compute both pooled-4-area and within-area-median unseen shape stats from GH-15."""
    w = np.asarray(_GH_P_15, dtype=np.float64)
    # q_k shape: (n_samples, 4, 15)
    vals_pool = q_k.reshape(-1, 15)
    slogs_p, qratios_p = [], []
    for row in vals_pool:
        pos = row > 0.05
        if np.sum(w[pos]) < 0.25:
            continue
        wp = w[pos] / np.sum(w[pos])
        lr = np.log(row[pos])
        mu = float(np.sum(wp * lr))
        var = float(np.sum(wp * (lr - mu) ** 2))
        slogs_p.append(float(np.sqrt(max(var, 0.0))))
        order = np.argsort(row)
        rs, ws = row[order], np.cumsum(w[order])
        r50 = float(np.interp(0.50, ws, rs))
        r90 = float(np.interp(0.90, ws, rs))
        if r50 > 0.05:
            qratios_p.append(r90 / r50)
    # For GH model each area shares the same sigma_h conditional on q_bar,
    # so compute area-averaged medians cleanly as well.
    slogs_a, qratios_a = [], []
    for a in range(4):
        rows = q_k[:, a, :]
        sa, qa = [], []
        for row in rows:
            pos = row > 0.05
            if np.sum(w[pos]) < 0.25:
                continue
            wp = w[pos] / np.sum(w[pos])
            lr = np.log(row[pos])
            mu = float(np.sum(wp * lr))
            var = float(np.sum(wp * (lr - mu) ** 2))
            sa.append(float(np.sqrt(max(var, 0.0))))
            order = np.argsort(row)
            rs, ws = row[order], np.cumsum(w[order])
            r50 = float(np.interp(0.50, ws, rs))
            r90 = float(np.interp(0.90, ws, rs))
            if r50 > 0.05:
                qa.append(r90 / r50)
        if sa:
            slogs_a.append(float(np.median(sa)))
        if qa:
            qratios_a.append(float(np.median(qa)))
    return {
        "pooled_sigma_log_r": float(np.median(slogs_p)) if slogs_p else 0.0,
        "pooled_r90_r50": float(np.median(qratios_p)) if qratios_p else 0.0,
        "within_area_sigma_log_r": float(np.median(slogs_a)) if slogs_a else 0.0,
        "within_area_r90_r50": float(np.median(qratios_a)) if qratios_a else 0.0,
    }


def _prep_tensors(sessions: list[dict[str, Any]], stride: int = 6) -> dict[str, Any]:
    u_l, a_l, v1_l, dt_l, tv_l, mu_l, sil_l, cv_l = [], [], [], [], [], [], [], []
    for s in sessions:
        tv = s["timevec_s"][::stride]
        dt_s = float(np.median(np.diff(tv)))
        u = make_stepped_infusion_from_session(
            tv, weight_kg=s["weight_kg"], drug_start_s=s["drug_start_s"],
            drug_start2_s=s["drug_start2_s"], drug_end_s=s["drug_end_s"],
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
    mu_arr, sil_arr, cv_arr = np.stack(mu_l), np.stack(sil_l), np.stack(cv_l)
    aw_rows = [
        np.nanmean(s["area_rates_hz"][(s["timevec_s"] >= -900.0) & (s["timevec_s"] <= -300.0)], axis=0)
        for s in sessions
    ]
    return {
        "u": jnp.asarray(np.stack(u_l), dtype=jnp.float64),
        "A": jnp.asarray(np.stack(a_l), dtype=jnp.float64),
        "v1": jnp.asarray(np.asarray(v1_l), dtype=jnp.float64),
        "dt_s": jnp.asarray(np.asarray(dt_l), dtype=jnp.float64),
        "tv": np.stack(tv_l),
        "obs_awake_4": np.nanmean(np.stack(aw_rows, axis=0), axis=0),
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


def _solve_hb(obs_aw4: np.ndarray, sigma_h: float, fixed_p: dict[str, float]) -> np.ndarray:
    hb = np.full(4, -44.0, dtype=np.float64)
    p5 = jnp.array([2.5, 2.5, 0.0, 0.0, float(sigma_h)], dtype=jnp.float64)
    ce0 = jnp.array([0.0], dtype=jnp.float64)
    for _ in range(18):
        qm, _, _, _ = _solve_gh_v7(ce0, p5, jnp.asarray(hb), fixed_p, var_mode="det", sil_mode="sigmoid")
        hb = np.clip(hb - 0.8 * (np.asarray(qm[0]) - obs_aw4), -65.0, -25.0)
    return hb


def _fit_obs_cell(
    tr_d: dict[str, Any],
    fixed_p: dict[str, float],
    *,
    var_mode: str,
    sil_mode: str,
    fano_val: float,
    n_starts: int = 3,
    seed: int = 7005,
    init_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    names = ["ec50", "hill_n", "lam_add", "g_tonic_max", "sigma_h", "k_e0_per_min"]
    bnds = [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.05, 1.50)]
    init_x = np.array([2.5, 3.2, 0.0, 3.0, 7.0, 0.12]) if init_override is None else np.asarray(init_override, dtype=np.float64)

    def _eval_tr(x, hb_arg):
        ce = _pk_batch_diff(tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], x[5])
        sc, tc = ce.shape
        q_mu, sil, cv, _ = _solve_gh_v7(
            ce.reshape(-1), x[:5], hb_arg, fixed_p,
            var_mode=var_mode, sil_mode=sil_mode, fano_val=fano_val,
        )
        q_mu, sil, cv = q_mu.reshape(sc, tc, 4), sil.reshape(sc, tc, 4), cv.reshape(sc, tc, 4)
        lm = jnp.sum((((q_mu - tr_d["mu"]) / 1.5) ** 2) * tr_d["mu_m"]) / jnp.maximum(jnp.sum(tr_d["mu_m"]), 1.0)
        ls = jnp.sum((((sil - tr_d["sil"]) / 0.12) ** 2) * tr_d["sil_m"]) / jnp.maximum(jnp.sum(tr_d["sil_m"]), 1.0)
        lc = jnp.sum((((cv - tr_d["cv"]) / 0.30) ** 2) * tr_d["cv_m"]) / jnp.maximum(jnp.sum(tr_d["cv_m"]), 1.0)
        return 0.5 * (lm + ls + lc)

    vg = jax.jit(jax.value_and_grad(_eval_tr))
    hb_j = jnp.asarray(_solve_hb(tr_d["obs_awake_4"], float(init_x[4]), fixed_p), dtype=jnp.float64)
    _ = vg(jnp.asarray(init_x), hb_j)

    def _fg(xn):
        v, g = vg(jnp.asarray(xn, dtype=jnp.float64), hb_j)
        gn = np.array(g, dtype=np.float64, copy=True)
        if not np.isfinite(float(v)) or not np.all(np.isfinite(gn)):
            return 1e12, np.zeros_like(gn)
        return float(v), gn

    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        x0 = init_x.copy() if k == 0 else np.array([rng.uniform(lo, hi) for lo, hi in bnds])
        opt = minimize(_fg, x0, method="L-BFGS-B", jac=True, bounds=bnds, options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 140})
        if best is None or (np.isfinite(opt.fun) and opt.fun < best.fun):
            best = opt
    bx = np.asarray(best.x, dtype=np.float64)
    hb_f = _solve_hb(tr_d["obs_awake_4"], float(bx[4]), fixed_p)
    hb_j = jnp.asarray(hb_f, dtype=jnp.float64)
    opt_p = minimize(_fg, bx, method="L-BFGS-B", jac=True, bounds=bnds, options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 140})
    if np.isfinite(opt_p.fun):
        best, bx = opt_p, np.asarray(opt_p.x, dtype=np.float64)
        hb_f = _solve_hb(tr_d["obs_awake_4"], float(bx[4]), fixed_p)

    bound_hits = []
    for nm, val, (lo, hi) in zip(names, bx, bnds):
        if hi > lo:
            if abs(val - lo) <= 1e-3 * (hi - lo):
                bound_hits.append(f"{nm}@LOWER({lo})")
            elif abs(val - hi) <= 1e-3 * (hi - lo):
                bound_hits.append(f"{nm}@UPPER({hi})")
    return bx, hb_f, float(best.fun), bound_hits


def _eval_sessions(
    ho_d: dict[str, Any],
    bx: np.ndarray,
    hb_f: np.ndarray,
    fixed_p: dict[str, float],
    *,
    var_mode: str,
    sil_mode: str,
    fano_val: float,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    ce_ho = _pk_batch_diff(ho_d["u"], ho_d["A"], ho_d["v1"], ho_d["dt_s"], jnp.asarray(bx[5]))
    sc, _ = ce_ho.shape
    sess_losses = []
    qk_all = []
    for si in range(sc):
        q, s, c, qk = _solve_gh_v7(
            ce_ho[si], jnp.asarray(bx[:5]), jnp.asarray(hb_f), fixed_p,
            var_mode=var_mode, sil_mode=sil_mode, fano_val=fano_val,
        )
        qn, sn, cn = np.asarray(q), np.asarray(s), np.asarray(c)
        qk_all.append(np.asarray(qk))
        fm, fs, fc = np.isfinite(ho_d["mu_raw"][si]), np.isfinite(ho_d["sil_raw"][si]), np.isfinite(ho_d["cv_raw"][si])
        lm = float(np.mean(((qn[fm] - ho_d["mu_raw"][si][fm]) / 1.5) ** 2))
        ls = float(np.mean(((sn[fs] - ho_d["sil_raw"][si][fs]) / 0.12) ** 2))
        lc = float(np.mean(((cn[fc] - ho_d["cv_raw"][si][fc]) / 0.30) ** 2))
        sess_losses.append(0.5 * (lm + ls + lc))
    qk_mat = np.stack(qk_all, axis=0)
    tv0 = ho_d["tv"][0]
    sh_aw = _shape_from_qk(qk_mat[:, (tv0 >= -900.0) & (tv0 <= -300.0)].reshape(-1, 4, 15))
    sh_lc = _shape_from_qk(qk_mat[:, (tv0 >= 120.0) & (tv0 <= 900.0)].reshape(-1, 4, 15))
    return np.asarray(sess_losses, dtype=np.float64), {"awake": sh_aw, "loc": sh_lc}


def _block1_leakage_free_obs(sessions: list[dict[str, Any]], fixed_p: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split FIRST, compute train-only dispersion, run 5-cell comparison, cross-animal transfer."""
    mary = [s for s in sessions if s["animal_id"] == "Mary"]
    jones = [s for s in sessions if s["animal_id"] == "MrJones"]
    tr_sess = mary[:7] + jones[:8]
    ho_sess = mary[7:] + jones[8:]

    tr_stats = _compute_split_dispersion_and_nonstat(tr_sess, "train_n15")
    ho_stats = _compute_split_dispersion_and_nonstat(ho_sess, "heldout_n6")

    f_raw_tr = tr_stats["fano_raw_combined_median"]
    f_loc_tr = tr_stats["fano_local_combined_median"]
    print(f"  Block 1 train-only Fano: F_raw={f_raw_tr:.3f}, F_detrend={tr_stats['fano_detrend_combined_median']:.3f}, F_local={f_loc_tr:.3f}")
    print(f"  Block 1 held-out   Fano (diagnostic only, NEVER used in fit): F_raw={ho_stats['fano_raw_combined_median']:.3f}, F_local={ho_stats['fano_local_combined_median']:.3f}")

    tr_d = _prep_tensors(tr_sess)
    ho_d = _prep_tensors(ho_sess)
    # Peak train Ce p95 for Block 3 interpolation/extrapolation check
    ce_tr_base = np.asarray(_pk_batch_diff(tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], jnp.asarray(0.12)))
    train_ce_p95 = float(np.percentile(np.max(ce_tr_base, axis=1), 95))

    cell_specs = [
        ("det__sigmoid", "det", "sigmoid", 1.0),
        ("poisson__exp", "poisson", "exp", 1.0),
        ("fano_raw_train__exp", "fano", "exp", f_raw_tr),
        ("fano_raw_train__nb", "fano", "nb", f_raw_tr),
        ("fano_local_train__nb", "fano", "nb", f_loc_tr),
    ]
    cells: dict[str, Any] = {}
    sess_loss_map: dict[str, np.ndarray] = {}
    primary_fit_state: dict[str, Any] = {}

    for cname, vm, sm, fval in cell_specs:
        bx, hb_f, tr_loss, bhits = _fit_obs_cell(tr_d, fixed_p, var_mode=vm, sil_mode=sm, fano_val=fval)
        sl_arr, shapes = _eval_sessions(ho_d, bx, hb_f, fixed_p, var_mode=vm, sil_mode=sm, fano_val=fval)
        sess_loss_map[cname] = sl_arr
        cells[cname] = {
            "var_mode": vm,
            "sil_mode": sm,
            "fano_used_train_only": float(fval),
            "train_loss": tr_loss,
            "strict_oos_loss_mean": float(np.mean(sl_arr)),
            "strict_oos_loss_per_session": [float(x) for x in sl_arr],
            "strict_oos_loss_ci95_boot": _session_boot_ci(sl_arr),
            "ec50": float(bx[0]),
            "hill_n": float(bx[1]),
            "lam_add": float(bx[2]),
            "g_tonic_max": float(bx[3]),
            "sigma_h_mv": float(bx[4]),
            "k_e0_per_min": float(bx[5]),
            "active_box_bound_hits": bhits,
            "unseen_shape_model": shapes,
        }
        print(f"  B1 {cname:22s}: oos={np.mean(sl_arr):.3f} CI={cells[cname]['strict_oos_loss_ci95_boot']} ec50={bx[0]:.2f} ke0={bx[5]:.3f} bounds={bhits}")
        if cname == "fano_local_train__nb":
            primary_fit_state = {"bx": bx, "hb_f": hb_f, "fano_val": fval, "tr_sess": tr_sess, "tr_d": tr_d, "train_ce_p95": train_ce_p95}

    # Exact n=6 sign-flip tests + paired t-CI + bootstrap CI
    d_loc_vs_det = sess_loss_map["fano_local_train__nb"] - sess_loss_map["det__sigmoid"]
    d_loc_vs_v6 = sess_loss_map["fano_local_train__nb"] - sess_loss_map["fano_raw_train__exp"]
    d_nb_vs_exp = sess_loss_map["fano_raw_train__nb"] - sess_loss_map["fano_raw_train__exp"]
    contrasts = {
        "fano_local_nb_minus_det_sigmoid": {
            "mean_diff": float(np.mean(d_loc_vs_det)),
            "paired_t_ci95": _paired_t_ci95(d_loc_vs_det),
            "session_boot_ci95": _session_boot_ci(d_loc_vs_det, seed=702),
            "exact_sign_flip_p": _exact_sign_flip_p(d_loc_vs_det),
            "n_sessions": int(d_loc_vs_det.size),
            "min_attainable_p_sf": float(2.0 / (2 ** d_loc_vs_det.size)),
        },
        "fano_local_nb_minus_fano_raw_exp": {
            "mean_diff": float(np.mean(d_loc_vs_v6)),
            "paired_t_ci95": _paired_t_ci95(d_loc_vs_v6),
            "session_boot_ci95": _session_boot_ci(d_loc_vs_v6, seed=703),
            "exact_sign_flip_p": _exact_sign_flip_p(d_loc_vs_v6),
            "n_sessions": int(d_loc_vs_v6.size),
            "min_attainable_p_sf": float(2.0 / (2 ** d_loc_vs_v6.size)),
        },
        "fano_raw_nb_minus_fano_raw_exp": {
            "mean_diff": float(np.mean(d_nb_vs_exp)),
            "paired_t_ci95": _paired_t_ci95(d_nb_vs_exp),
            "session_boot_ci95": _session_boot_ci(d_nb_vs_exp, seed=704),
            "exact_sign_flip_p": _exact_sign_flip_p(d_nb_vs_exp),
            "n_sessions": int(d_nb_vs_exp.size),
            "min_attainable_p_sf": float(2.0 / (2 ** d_nb_vs_exp.size)),
        },
    }

    # Cross-animal zero-shot generalization (Mary->Jones, Jones->Mary) using primary cell
    mary_tr_d = _prep_tensors(mary[:7])
    jones_tr_d = _prep_tensors(jones[:8])
    mary_ho_d = _prep_tensors(mary[7:])
    jones_ho_d = _prep_tensors(jones[8:])
    bx_m, hb_m, _, _ = _fit_obs_cell(mary_tr_d, fixed_p, var_mode="fano", sil_mode="nb", fano_val=f_loc_tr, n_starts=2)
    bx_j, hb_j, _, _ = _fit_obs_cell(jones_tr_d, fixed_p, var_mode="fano", sil_mode="nb", fano_val=f_loc_tr, n_starts=2)
    sl_m2j, _ = _eval_sessions(jones_ho_d, bx_m, hb_m, fixed_p, var_mode="fano", sil_mode="nb", fano_val=f_loc_tr)
    sl_j2m, _ = _eval_sessions(mary_ho_d, bx_j, hb_j, fixed_p, var_mode="fano", sil_mode="nb", fano_val=f_loc_tr)
    cross_animal = {
        "mary_train_to_mrjones_heldout_loss_mean": float(np.mean(sl_m2j)),
        "mrjones_train_to_mary_heldout_loss_mean": float(np.mean(sl_j2m)),
        "mary_fit_ec50": float(bx_m[0]),
        "mrjones_fit_ec50": float(bx_j[0]),
        "mary_fit_ke0": float(bx_m[5]),
        "mrjones_fit_ke0": float(bx_j[5]),
    }
    print(f"  B1 cross-animal: M->J={cross_animal['mary_train_to_mrjones_heldout_loss_mean']:.3f} (ec50_M={bx_m[0]:.2f}), J->M={cross_animal['mrjones_train_to_mary_heldout_loss_mean']:.3f} (ec50_J={bx_j[0]:.2f})")

    out = {
        "zero_heldout_leakage": True,
        "split_rule": "Mary[:7]+MrJones[:8] train (n=15); Mary[7:]+MrJones[8:] heldout (n=6)",
        "train_dispersion_and_nonstat": tr_stats,
        "heldout_dispersion_and_nonstat_diagnostic_only": ho_stats,
        "cells_5": cells,
        "paired_contrasts": contrasts,
        "cross_animal_transfer": cross_animal,
    }
    return out, cells["fano_local_train__nb"], primary_fit_state


def _smooth_to_2hz(freqs: np.ndarray, spec: np.ndarray, fwhm_hz: float = 2.0) -> np.ndarray:
    sig = fwhm_hz / 2.35482
    out = np.empty_like(spec)
    for i, f0 in enumerate(freqs):
        w = np.exp(-0.5 * ((freqs - f0) / sig) ** 2)
        out[i] = np.sum(w * spec) / np.maximum(np.sum(w), 1e-12)
    return out


def _make_gen_runner_v7(
    model_id: str,
    p: dict[str, float],
    w4: np.ndarray,
    *,
    f0_hz: float = 1.6,
    gamma_ms: float = 0.005,
    tau_ms: float = 100.0,
    tau_adapt_ms: float = 400.0,
    g_adapt: float = 0.12,
    g_tc_re: float = 0.25,
    g_re_tc: float = 0.35,
    g_ct: float = 0.15,
    dt_ms: float = 0.5,
):
    """Unified JAX runner supporting M0, M1d, M1c, M2 (endogenous cort adapt), M3 (closed-loop TC-RE)."""
    hb = jnp.full((4,), -44.0, dtype=jnp.float64)
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    wv = jnp.asarray(w4 / np.mean(w4), dtype=jnp.float64)
    w_cg = 0.0 if model_id == "M0_indep" else float(p["w_cort_gain"])
    ou_decay = jnp.exp(-dt_ms / max(tau_ms, 5.0))
    ou_std = jnp.sqrt(jnp.maximum(1.0 - ou_decay * ou_decay, 0.0))
    omega = 2.0 * np.pi * f0_hz / 1000.0
    res_decay = jnp.exp(-gamma_ms * dt_ms)
    res_gain = jnp.sqrt(jnp.maximum(1.0 - res_decay * res_decay, 0.0))
    cos_w, sin_w = jnp.cos(omega * dt_ms), jnp.sin(omega * dt_ms)
    tau_tc_ms = 60.0
    tau_re_ms = 90.0

    @jax.jit
    def _run(occ_val: float, sig_sh_loc: float, nmm_eps: jax.Array, sh_eps: jax.Array):
        occ = jnp.asarray(occ_val, dtype=jnp.float64)
        lam = 1.0 + p["nmm_lambda_max_add"] * occ
        g_tonic = p["g_tonic_max"] * occ
        tau_e = p["tau_e0_ms"] * (1.0 + p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        tau_i = p["tau_i0_ms"] * (1.0 + p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        sig_sh = jnp.asarray(sig_sh_loc, dtype=jnp.float64) * occ
        ns = float(p["noise_scale"])

        def _outer(carry, inp):
            he, hi, z, x1, x2, ad, x_tc, x_re = carry
            eps_ms, es_ms = inp

            def _sub(c, si):
                h_e, h_i, zc, xr, yr, adapt, tc, re = c
                eps, e1 = si
                zn = ou_decay * zc + ou_std * e1
                xrn = res_decay * (cos_w * xr - sin_w * yr) + res_gain * e1
                yrn = res_decay * (sin_w * xr + cos_w * yr)

                qe = p["q_max_e"] * jax.nn.sigmoid(p["sig_slope_e"] * (h_e - p["v0_e"]))
                qi = p["q_max_i"] * jax.nn.sigmoid(p["sig_slope_i"] * (h_i - p["v0_i"]))

                # Endogenous cortical slow adaptation (M2): zero exogenous resonant osc
                adapt_n = adapt + (dt_ms / tau_adapt_ms) * (-adapt + g_adapt * qe)
                # Closed-loop TC-RE slow-wave oscillator (M3): zero exogenous resonant osc
                mean_cort = jnp.sum(wv * (qe - 5.0)) / 4.0
                # Propofol potentiates RE->TC inhibition and slows TC-RE loop gain
                re_inh = (1.0 + 1.8 * occ) * g_re_tc * re
                tc_n = tc + (dt_ms / tau_tc_ms) * (-tc - re_inh + g_ct * occ * mean_cort) + 0.12 * jnp.sqrt(dt_ms) * e1 * occ
                re_n = re + (dt_ms / tau_re_ms) * (-re + g_tc_re * (1.0 + 1.5 * occ) * tc)

                if model_id == "M1d_ou_fast":
                    sh_d = sig_sh * zn * wv
                elif model_id == "M1c_res_input":
                    sh_d = sig_sh * xrn * wv
                elif model_id == "M2_endog_cort_adapt":
                    # Endogenous slow adaptation + fast broadband common fluctuation (no resonant osc)
                    sh_d = sig_sh * zn * wv - (0.8 + 1.2 * occ) * adapt_n
                elif model_id == "M3_tc_feedback_loop":
                    # Purely thalamocortical closed-loop feedback (no resonant noise, no OU)
                    sh_d = sig_sh * tc_n * wv
                else:
                    sh_d = jnp.zeros((4,), dtype=jnp.float64)

                psi_ee = jnp.clip((p["e_exc_mv"] - h_e) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ei = jnp.clip((p["e_exc_mv"] - h_i) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ie = jnp.clip((h_e - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                psi_ii = jnp.clip((h_i - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                cort = w_cg * (w_cort @ qe)
                de = (p["w_ee"] * qe + cort + sh_d + p["i_drive_cort"]) * psi_ee - lam * p["w_ei"] * qi * psi_ie - g_tonic * (h_e - p["e_cl_mv"])
                di = (p["w_ie"] * qe + 0.3 * cort + p["i_drive_i"]) * psi_ei - lam * p["w_ii"] * qi * psi_ii
                hen = jnp.clip(h_e + (dt_ms / tau_e) * (hb - h_e + de) + ns * jnp.sqrt(dt_ms) * eps, -85.0, 15.0)
                hin = jnp.clip(h_i + (dt_ms / tau_i) * (-50.0 - h_i + di), -85.0, 15.0)
                return (hen, hin, zn, xrn, yrn, adapt_n, tc_n, re_n), hen

            cn, htr = jax.lax.scan(_sub, (he, hi, z, x1, x2, ad, x_tc, x_re), (eps_ms, es_ms))
            return cn, htr[-1]

        init = (
            hb,
            jnp.full((4,), -50.0, dtype=jnp.float64),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.zeros((4,), dtype=jnp.float64),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
        )
        _, hout = jax.lax.scan(_outer, init, (nmm_eps, sh_eps))
        return hout

    return _run


def _block2_3mech_slowwave(coh_h: list[dict[str, Any]], base_fit: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
    freqs = coh_h[0]["freqs_hz"]
    m_sw = (freqs >= 0.5) & (freqs <= 4.0)
    mary_c = [s for s in coh_h if s["animal_id"] == "Mary"]
    jones_c = [s for s in coh_h if s["animal_id"] == "MrJones"]
    tr_c, ho_c = mary_c[:7] + jones_c[:8], mary_c[7:] + jones_c[8:]

    def _sess_dspec(slist):
        dspecs, dsw6s, lc6s = [], [], []
        for s in slist:
            c = s["coh_pair_tf_harm"]
            with np.errstate(all="ignore"):
                ds = np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2)) - np.nanmean(c[s["awake_mask"]], axis=(0, 2))
                d6 = np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1))
                l6 = np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1))
            dspecs.append(ds)
            dsw6s.append(d6)
            lc6s.append(l6)
        return np.stack(dspecs), np.stack(dsw6s), np.stack(lc6s)

    tr_ds, _, tr_l6 = _sess_dspec(tr_c)
    ho_ds, ho_d6, _ = _sess_dspec(ho_c)
    tr_mean = np.nanmean(tr_ds, axis=0)
    ho_mean = np.nanmean(ho_ds, axis=0)
    ho_sw6 = np.nanmean(ho_d6, axis=0)

    # Train-only rank-1 spatial loading w4
    rows = []
    for i, j, _ in PAIR_INDICES_6:
        r = np.zeros(4)
        r[i] = r[j] = 1.0
        rows.append(r)
    X_w = np.vstack(rows)
    y_w = np.log(np.maximum(np.nanmean(tr_l6, axis=0), 1e-4))
    u_w, _, _, _ = np.linalg.lstsq(X_w, y_w, rcond=None)
    w4_fit = np.exp(u_w - np.mean(u_w))

    p = dict(fixed_p)
    p["ec50_ug_ml"] = min(float(base_fit["ec50"]), 8.0)
    p["hill_n"] = float(base_fit["hill_n"])
    p["nmm_lambda_max_add"] = 0.0
    p["g_tonic_max"] = float(base_fit["g_tonic_max"])
    p["w_ee"] = 0.35
    p["w_cort_gain"] = 0.22
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    n_ms, burn_ms, L_est = 20000, 2000, 33.0
    cal_seeds = (7101, 7102)
    eval_seeds = tuple(range(7201, 7225))  # n=24 unseen seeds

    def _sim_seed_avg(runner, sig_loc: float, seeds: tuple[int, ...], dt_ms: float = 0.5):
        sub = int(round(1.0 / dt_ms))
        dspecs, dsw6s = [], []
        for sd in seeds:
            k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
            ha = np.asarray(runner(0.0, 0.0, jax.random.normal(k1, (n_ms, sub, 4)), jax.random.normal(k2, (n_ms, sub)))[burn_ms:], dtype=np.float64)
            hl = np.asarray(runner(occ_loc, sig_loc, jax.random.normal(k3, (n_ms, sub, 4)), jax.random.normal(k4, (n_ms, sub)))[burn_ms:], dtype=np.float64)
            pa_l, pl_l = [], []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                sa = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_a, left=0.0, right=0.0), 2.0)
                sl = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_l, left=0.0, right=0.0), 2.0)
                pa_l.append(sa)
                pl_l.append(sl)
            dp = np.stack(pl_l) - np.stack(pa_l)
            dspecs.append(np.mean(dp, axis=0))
            dsw6s.append(np.mean(dp[:, m_sw], axis=1))
        return np.mean(np.stack(dspecs), axis=0), np.mean(np.stack(dsw6s), axis=0)

    # Train-only tuning of each mechanism
    best_ou = (1e9, 100.0, 0.20)
    for tau in (40.0, 70.0, 100.0, 150.0, 280.0):
        rn = _make_gen_runner_v7("M1d_ou_fast", p, w4_fit, tau_ms=tau)
        for sg in (0.12, 0.20, 0.28):
            ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
            rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
            if rm < best_ou[0]:
                best_ou = (rm, tau, sg)
    print(f"  B2 M1d_ou_fast train: tau={best_ou[1]:.0f}ms sig={best_ou[2]:.2f} rmse={best_ou[0]:.4f}")

    best_res = (1e9, 1.6, 0.005, 0.20)
    for f0 in (0.8, 1.2, 1.6, 2.0):
        for gam in (0.002, 0.005, 0.010):
            rn = _make_gen_runner_v7("M1c_res_input", p, w4_fit, f0_hz=f0, gamma_ms=gam)
            for sg in (0.15, 0.22):
                ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_res[0]:
                    best_res = (rm, f0, gam, sg)
    q_fit = float(np.pi * best_res[1] / (1000.0 * best_res[2]))
    print(f"  B2 M1c_res_input train: f0={best_res[1]:.2f}Hz gam={best_res[2]:.4f}/ms Q={q_fit:.2f} sig={best_res[3]:.2f} rmse={best_res[0]:.4f}")

    best_m2 = (1e9, 400.0, 0.12, 0.20)
    for tau_a in (200.0, 400.0, 800.0):
        for g_a in (0.05, 0.12, 0.25):
            rn = _make_gen_runner_v7("M2_endog_cort_adapt", p, w4_fit, tau_ms=100.0, tau_adapt_ms=tau_a, g_adapt=g_a)
            for sg in (0.15, 0.25):
                ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_m2[0]:
                    best_m2 = (rm, tau_a, g_a, sg)
    print(f"  B2 M2_endog_cort_adapt train: tau_a={best_m2[1]:.0f}ms g_a={best_m2[2]:.2f} sig={best_m2[3]:.2f} rmse={best_m2[0]:.4f}")

    best_m3 = (1e9, 0.25, 0.35, 0.15, 0.35)
    for g_re_tc in (0.25, 0.45, 0.70):
        for g_ct in (0.05, 0.18):
            rn = _make_gen_runner_v7("M3_tc_feedback_loop", p, w4_fit, g_tc_re=0.25, g_re_tc=g_re_tc, g_ct=g_ct)
            for sg in (0.25, 0.45):
                ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_m3[0]:
                    best_m3 = (rm, 0.25, g_re_tc, g_ct, sg)
    print(f"  B2 M3_tc_feedback_loop train: g_re_tc={best_m3[2]:.2f} g_ct={best_m3[3]:.2f} sig={best_m3[4]:.2f} rmse={best_m3[0]:.4f}")

    specs_eval = {
        "M0_indep": (_make_gen_runner_v7("M0_indep", p, w4_fit), 0.0, {}),
        "M1d_ou_fast": (_make_gen_runner_v7("M1d_ou_fast", p, w4_fit, tau_ms=best_ou[1]), best_ou[2], {"tau_ms": best_ou[1]}),
        "M1c_res_input": (_make_gen_runner_v7("M1c_res_input", p, w4_fit, f0_hz=best_res[1], gamma_ms=best_res[2]), best_res[3], {"f0_hz": best_res[1], "gamma_ms": best_res[2], "Q": q_fit}),
        "M2_endog_cort_adapt": (_make_gen_runner_v7("M2_endog_cort_adapt", p, w4_fit, tau_ms=100.0, tau_adapt_ms=best_m2[1], g_adapt=best_m2[2]), best_m2[3], {"tau_adapt_ms": best_m2[1], "g_adapt": best_m2[2], "exogenous_resonant_osc": False}),
        "M3_tc_feedback_loop": (_make_gen_runner_v7("M3_tc_feedback_loop", p, w4_fit, g_tc_re=best_m3[1], g_re_tc=best_m3[2], g_ct=best_m3[3]), best_m3[4], {"g_tc_re": best_m3[1], "g_re_tc": best_m3[2], "g_ct": best_m3[3], "exogenous_resonant_osc": False}),
    }

    rng = np.random.default_rng(7301)
    n_ho = ho_ds.shape[0]
    boot_idx = [rng.integers(0, n_ho, size=n_ho) for _ in range(2000)]

    out_models: dict[str, Any] = {}
    ho_preds: dict[str, np.ndarray] = {}
    per_sess_rmse: dict[str, np.ndarray] = {}
    for mid, (rn, sg, extra) in specs_eval.items():
        ds_m, d6_m = _sim_seed_avg(rn, sg, eval_seeds)
        ho_preds[mid] = ds_m
        ib_rmse = float(np.sqrt(np.mean((ds_m[m_sw] - ho_mean[m_sw]) ** 2)))
        ps = np.array([float(np.sqrt(np.mean((ds_m[m_sw] - ho_ds[i, m_sw]) ** 2))) for i in range(n_ho)], dtype=np.float64)
        per_sess_rmse[mid] = ps
        b_rmses = [float(np.sqrt(np.mean((ds_m[m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))) for idx in boot_idx]
        r_sw = float(np.corrcoef(d6_m, ho_sw6)[0, 1]) if np.std(d6_m) > 1e-8 else 0.0
        out_models[mid] = {
            "model_id": mid,
            "sigma_loc": float(sg),
            "params": extra,
            "inband_rmse_seedavg": ib_rmse,
            "inband_rmse_session_ci95": [float(np.percentile(b_rmses, 2.5)), float(np.percentile(b_rmses, 97.5))],
            "per_session_inband_rmse": [float(x) for x in ps],
            "delta_slow_mean": float(np.mean(d6_m)),
            "r_pair_slow": r_sw,
            "pred_delta_coh_42bin": [float(x) for x in ds_m],
        }
        print(f"  B2 eval {mid:22s}: ib_rmse={ib_rmse:.4f} CI={out_models[mid]['inband_rmse_session_ci95']} dSW={np.mean(d6_m):+.4f} r_sw={r_sw:+.3f}")

    # Primary contrasts (m=3 Holm): M2 vs M0, M3 vs M0, M3 vs M1c
    raw_p = {}
    contrasts = {}
    for label, m_a, m_b in (
        ("M2_minus_M0", "M2_endog_cort_adapt", "M0_indep"),
        ("M3_minus_M0", "M3_tc_feedback_loop", "M0_indep"),
        ("M3_minus_M1c", "M3_tc_feedback_loop", "M1c_res_input"),
    ):
        diffs = per_sess_rmse[m_a] - per_sess_rmse[m_b]
        p_sf = _exact_sign_flip_p(diffs)
        raw_p[label] = p_sf
        bvals = [
            float(
                np.sqrt(np.mean((ho_preds[m_a][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
                - np.sqrt(np.mean((ho_preds[m_b][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
            )
            for idx in boot_idx
        ]
        pt = out_models[m_a]["inband_rmse_seedavg"] - out_models[m_b]["inband_rmse_seedavg"]
        lo, hi = float(np.percentile(bvals, 2.5)), float(np.percentile(bvals, 97.5))
        contrasts[label] = {
            "mean_diff_seedavg": pt,
            "mean_diff_per_session": float(np.mean(diffs)),
            "session_boot_ci95": [lo, hi],
            "paired_t_ci95": _paired_t_ci95(diffs),
            "exact_sign_flip_p": p_sf,
            "excludes_zero_boot": bool(lo > 0 or hi < 0),
        }
    adj_p = _holm_adjust(raw_p)
    for k, v in adj_p.items():
        contrasts[k]["p_holm_m3"] = v

    # Null control for Block 4 (sigma_loc = 0.0 on M3 -> exact zero diff)
    rn_m3 = specs_eval["M3_tc_feedback_loop"][0]
    ds_null, _ = _sim_seed_avg(rn_m3, 0.0, (7201,))
    null_max_abs = float(np.max(np.abs(ds_null)))

    # SDE dt convergence for Block 4 (dt=0.5 vs dt=0.25 on M3, 2 paired seeds)
    rn_m3_fine = _make_gen_runner_v7("M3_tc_feedback_loop", p, w4_fit, g_tc_re=best_m3[1], g_re_tc=best_m3[2], g_ct=best_m3[3], dt_ms=0.25)
    ds_c, _ = _sim_seed_avg(rn_m3, best_m3[4], (7201, 7202), dt_ms=0.5)
    ds_f, _ = _sim_seed_avg(rn_m3_fine, best_m3[4], (7201, 7202), dt_ms=0.25)
    sde_conv = {
        "slow_band_mean_dt_0p5": float(np.mean(ds_c[m_sw])),
        "slow_band_mean_dt_0p25": float(np.mean(ds_f[m_sw])),
        "slow_band_max_abs_diff": float(np.max(np.abs(ds_c[m_sw] - ds_f[m_sw]))),
    }

    b2_out = {
        "n_eval_seeds": len(eval_seeds),
        "smoothing_fwhm_hz": 2.0,
        "w4_fitted_on_train": [float(x) for x in w4_fit],
        "emp_heldout_delta_slow": float(np.mean(ho_sw6)),
        "emp_heldout_dspec42": [float(x) for x in ho_mean],
        "freqs_hz": [float(x) for x in freqs],
        "models": out_models,
        "primary_contrasts_m3_holm": contrasts,
    }
    return b2_out, {"null_sigma0_max_abs_delta_coh": null_max_abs, "sde_dt_convergence_m3": sde_conv}


def _protocol_infusions(t_s: np.ndarray, wt_kg: float = 6.6) -> dict[str, np.ndarray]:
    wt = float(wt_kg)
    return {
        "P1_bolus_2p5": np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * wt) / 30.0, 0.0),
        "P2_low_inf_0p15": np.where((t_s >= 60.0) & (t_s < 3660.0), 0.15 * wt / 60.0, 0.0),
        "P3_std_inf_0p25": np.where((t_s >= 60.0) & (t_s < 3660.0), 0.25 * wt / 60.0, 0.0),
        "P4_high_inf_0p40": np.where((t_s >= 60.0) & (t_s < 3660.0), 0.40 * wt / 60.0, 0.0),
        "P5_eisen_load_maint": make_eisen_infusion_mg_s(t_s, weight_kg=wt, load_mg_kg_min=0.40, maint_mg_kg_min=0.20, load_end_s=1800.0, maint_end_s=3600.0),
        "P6_two_step_ramp": np.where(t_s < 1200.0, 0.10 * wt / 60.0, np.where(t_s < 2400.0, 0.30 * wt / 60.0, np.where(t_s < 3600.0, 0.50 * wt / 60.0, 0.0))),
        "P7_OED_bolus_pause_ramp": np.where(
            (t_s >= 60.0) & (t_s < 90.0), (2.0 * wt) / 30.0,
            np.where((t_s >= 570.0) & (t_s < 1470.0), 0.12 * wt / 60.0,
                     np.where((t_s >= 2070.0) & (t_s < 3270.0), 0.45 * wt / 60.0, 0.0))
        ),
    }


def _block3_dosing_fim_oed(primary_state: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
    bx = primary_state["bx"]
    hb_f = primary_state["hb_f"]
    fano_val = float(primary_state["fano_val"])
    tr_sess = primary_state["tr_sess"]
    train_ce_p95 = float(primary_state["train_ce_p95"])

    t_s = np.arange(0.0, 5400.0 + 30.0, 30.0)
    prots = _protocol_infusions(t_s, wt_kg=6.6)
    pk_ref = make_macaque_pk_params_consistent_allometry(6.6, k_e0_per_min=float(bx[5]))
    A3_j = jnp.asarray(pk_ref.rate_matrix_per_s, dtype=jnp.float64)
    v1_j = jnp.asarray(pk_ref.volumes_L[0], dtype=jnp.float64)
    hb_j = jnp.asarray(hb_f, dtype=jnp.float64)
    sigma_h_fix = float(bx[4])
    theta0 = jnp.array([bx[0], bx[1], bx[3], bx[5]], dtype=jnp.float64)  # (ec50, hill_n, g_tonic_max, k_e0_per_min)

    def _make_obs_fn(u_np: np.ndarray):
        u_j = jnp.asarray(u_np, dtype=jnp.float64)

        def _obs(th: jax.Array) -> jax.Array:
            ec50, hill_n, g_t, ke0 = th[0], th[1], th[2], th[3]
            ce = _pk_batch_diff(u_j[None, :], A3_j[None, :, :], v1_j[None], jnp.asarray([30.0]), ke0)[0]
            p5 = jnp.array([ec50, hill_n, 0.0, g_t, sigma_h_fix], dtype=jnp.float64)
            q_mu, _, _, _ = _solve_gh_v7(ce[::2], p5, hb_j, fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val)
            return jnp.mean(q_mu, axis=1)

        return _obs

    # B=30 converged session-bootstrap refits for uncertainty propagation
    rng = np.random.default_rng(7401)
    boot_thetas = []
    boot_hbs = []
    n_tr = len(tr_sess)
    print("  B3 Running B=30 session-bootstrap refits for P1..P7 uncertainty propagation...")
    for b in range(30):
        idx = rng.integers(0, n_tr, size=n_tr)
        bd = _prep_tensors([tr_sess[i] for i in idx])
        b_bx, b_hb, _, _ = _fit_obs_cell(
            bd, fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val,
            n_starts=1, seed=7500 + b, init_override=bx,
        )
        boot_thetas.append(b_bx)
        boot_hbs.append(b_hb)

    out_prots: dict[str, Any] = {}
    for pname, u_np in prots.items():
        obs_fn = _make_obs_fn(u_np)
        r_ref = np.asarray(obs_fn(theta0), dtype=np.float64)
        J = np.asarray(jax.jacfwd(obs_fn)(theta0), dtype=np.float64)
        J_norm = J * np.asarray(theta0)[None, :]
        F = J_norm.T @ J_norm
        evals = np.linalg.eigvalsh(F)
        sign, logdet = np.linalg.slogdet(F + 1e-12 * np.eye(4))
        cond = float(np.max(evals) / max(float(np.min(evals)), 1e-12))
        lam_min = float(np.min(evals))
        tr_inv = float(np.sum(1.0 / np.maximum(evals, 1e-12)))

        ce_ref = _pk_one(u_np, np.asarray(pk_ref.rate_matrix_per_s), float(pk_ref.volumes_L[0]), 30.0, float(bx[5]))
        peak_ce = float(np.max(ce_ref))
        regime = "INTERPOLATION" if peak_ce <= train_ce_p95 else "EXTRAPOLATION"
        sup_db_ref = float(10.0 * np.log10(max(np.min(r_ref), 1e-6) / max(r_ref[0], 1e-6)))

        b_sup = []
        b_loc = []
        for b_bx, b_hb in zip(boot_thetas, boot_hbs):
            ce_b = _pk_one(u_np, np.asarray(pk_ref.rate_matrix_per_s), float(pk_ref.volumes_L[0]), 30.0, float(b_bx[5]))
            q_b, _, _, _ = _solve_gh_v7(jnp.asarray(ce_b[::2]), jnp.asarray(b_bx[:5]), jnp.asarray(b_hb), fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val)
            rb = np.mean(np.asarray(q_b), axis=1)
            b_sup.append(float(10.0 * np.log10(max(np.min(rb), 1e-6) / max(rb[0], 1e-6))))
            b_loc.append(1.0 if np.min(rb) <= 0.55 * rb[0] else 0.0)

        out_prots[pname] = {
            "peak_ce_ug_ml": peak_ce,
            "domain_regime": regime,
            "suppression_dB_point": sup_db_ref,
            "suppression_dB_boot_ci95": [float(np.percentile(b_sup, 2.5)), float(np.percentile(b_sup, 97.5))],
            "prob_loc_boot": float(np.mean(b_loc)),
            "fim_logdet_norm": float(logdet if sign > 0 else -1e9),
            "fim_cond_norm": cond,
            "fim_lam_min_norm": lam_min,
            "fim_trace_inv_norm": tr_inv,
        }
        print(f"  B3 {pname:24s}: Ce_pk={peak_ce:.2f} ({regime:13s}) sup={sup_db_ref:.2f}dB CI={out_prots[pname]['suppression_dB_boot_ci95']} logdet={logdet:.2f} cond={cond:.1e}")

    return {
        "param_order": ["ec50", "hill_n", "g_tonic_max", "k_e0_per_min"],
        "theta0": [float(x) for x in theta0],
        "train_ce_p95_ug_ml": train_ce_p95,
        "n_bootstrap_refits": 30,
        "protocols": out_prots,
    }


def _block4_convergence_and_nulls(primary_state: dict[str, Any], fixed_p: dict[str, float], b2_checks: dict[str, Any]) -> dict[str, Any]:
    bx = primary_state["bx"]
    hb_f = primary_state["hb_f"]
    fano_val = float(primary_state["fano_val"])

    # 1. PK expm vs rk4 across dt in {1, 5, 30} s + exact mass balance check
    pk_p = make_macaque_pk_params_consistent_allometry(6.6, k_e0_per_min=float(bx[5]))
    pk_conv = {}
    for dt_s in (1.0, 5.0, 30.0):
        t_s = np.arange(0.0, 5400.0, dt_s)
        u = make_eisen_infusion_mg_s(t_s, weight_kg=6.6, load_mg_kg_min=0.40, maint_mg_kg_min=0.20, load_end_s=1800.0, maint_end_s=3600.0)
        res_exp = simulate_pk_trajectory(u, dt_s, pk_p, integrator="exp")
        res_rk4 = simulate_pk_trajectory(u, dt_s, pk_p, integrator="rk4")
        max_ce_diff = float(np.max(np.abs(res_exp["c_eff"] - res_rk4["c_eff"])))
        # Exact mass balance for expm: total infused == final amounts + integrated elimination
        V = np.asarray(pk_p.volumes_L, dtype=np.float64)
        A = np.asarray(pk_p.rate_matrix_per_s, dtype=np.float64)
        k10 = -float(np.sum((V[:, None] * A)[:, 0]) / V[0])
        c_end = res_exp["states"][-1, :3]
        amt_end = float(np.sum(V * c_end))
        tot_in = float(np.sum(u) * dt_s)
        # Trapezoidal + exact mid-step elimination check using rate_matrix column sum == -k10*V1
        elim = float(np.sum(k10 * V[0] * res_exp["states"][:, 0]) * dt_s)
        rel_mb = float(abs((amt_end + elim) - tot_in) / max(tot_in, 1e-12))
        pk_conv[f"dt_{int(dt_s)}s"] = {
            "max_abs_ce_diff_expm_vs_rk4": max_ce_diff,
            "expm_mass_balance_rel_err": rel_mb,
        }
    print(f"  B4 PK conv: dt=1s diff={pk_conv['dt_1s']['max_abs_ce_diff_expm_vs_rk4']:.2e}, dt=30s diff={pk_conv['dt_30s']['max_abs_ce_diff_expm_vs_rk4']:.2e}")

    # 2. GH-15 (n_iter=20) vs GH-31 (n_iter=60)
    ce_grid = jnp.linspace(0.0, 12.0, 25)
    p5 = jnp.asarray(bx[:5], dtype=jnp.float64)
    hb_j = jnp.asarray(hb_f, dtype=jnp.float64)
    q15, s15, c15, _ = _solve_gh_v7(ce_grid, p5, hb_j, fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val, n_iter=20, gh_z=_GH_Z_15, gh_p=_GH_P_15)
    q31, s31, c31, _ = _solve_gh_v7(ce_grid, p5, hb_j, fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val, n_iter=60, gh_z=_GH_Z_31, gh_p=_GH_P_31)
    gh_conv = {
        "max_abs_rate_diff_hz": float(np.max(np.abs(np.asarray(q15) - np.asarray(q31)))),
        "max_abs_silence_diff": float(np.max(np.abs(np.asarray(s15) - np.asarray(s31)))),
        "max_abs_cv_diff": float(np.max(np.abs(np.asarray(c15) - np.asarray(c31)))),
    }
    print(f"  B4 GH-15 vs GH-31: rate={gh_conv['max_abs_rate_diff_hz']:.2e} Hz, sil={gh_conv['max_abs_silence_diff']:.2e}, cv={gh_conv['max_abs_cv_diff']:.2e}")

    return {
        "pk_expm_vs_rk4": pk_conv,
        "gh15_vs_gh31": gh_conv,
        "sde_dt_convergence_m3": b2_checks["sde_dt_convergence_m3"],
        "null_sigma0_max_abs_delta_coh": b2_checks["null_sigma0_max_abs_delta_coh"],
    }


def main() -> None:
    t0 = time.time()
    print("Loading 21 SUA sessions (raw counts, no global statistics)...")
    sessions = _load_sessions_raw_counts()
    fixed_p = default_heterog_nmm_params()

    print("Block 1 — Leakage-free observation model, nonstationarity & estimand audit...")
    b1, primary_cell, primary_state = _block1_leakage_free_obs(sessions, fixed_p)

    print("Block 2 — 3-mechanism slow-wave ladder (M0, M1d, M1c, M2, M3; n=24 unseen seeds)...")
    coh_h = load_bastos_coherence_harmonized()
    b2, b2_checks = _block2_3mech_slowwave(coh_h, primary_cell, fixed_p)

    print("Block 3 — P1..P6 + P7 OED 4-param JAX jacfwd FIM & B=30 bootstrap uncertainty...")
    b3 = _block3_dosing_fim_oed(primary_state, fixed_p)

    print("Block 4 — Numerical convergence & null controls...")
    b4 = _block4_convergence_and_nulls(primary_state, fixed_p, b2_checks)

    payload = {
        "schema_version": "jaxfne_research.propofol_v7_automata_qual.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": "Non-clinical macaque modeling only; NO human clinical claims. Disjoint SUA and coherence sessions.",
        "elapsed_s": float(time.time() - t0),
        "block1_leakage_free_obs_and_audit": b1,
        "block2_3mech_slowwave": b2,
        "block3_dosing_fim_oed": b3,
        "block4_convergence_and_nulls": b4,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
