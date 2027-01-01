#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v6 — Direct Execution of Opus 5.6 Falsifiers (A, B, C).

Directly tests every prediction and falsifier from the live Claude Opus 5.6
adversarial review of v5 (dev@afd9af88):

  - Block A (Observation-Model 2x3 Factorial + Measured Fano F + Unseen Shape Targets):
      * Exact T = 5.001 s bin duration verified; drops the ~1-3% off-grid puff/tone bins.
      * Measures empirical within-epoch Fano factor F from recovered counts N = r * 5.001
        (fixed from data, NEVER fitted).
      * Runs the clean 2x3 factorial:
          var_term in {det, poisson_mu_over_T, fano_F_mu_over_T}
          sil_term in {sigmoid, exp_minus_lambda_T}
        separating the two changes that v5 bundled into one `poisson_obs` flag.
      * Evaluates two UNSEEN shape observables never seen by the fit:
          across-unit sigma_log_r and quantile ratio r90/r50 (awake & LOC).
      * Session-level bootstrap 95% CIs across the 6 held-out sessions.

  - Block B (k_e0 = 0.05 vs 0.456 Non-Circular Pre-Test B1 & Per-Animal Unbounded Profile B2):
      * B1 (zero refit, 21 SUA sessions): Delta_s = argmax_{Delta in [-600, 600]} corr(-r_s(t), Ce_s(t-Delta))
        at k_e0 = 0.456 min^-1; OLS regression Delta_s ~ LOC_latency + weight + animal.
        Tests Opus 5.6's prediction: slope(LOC_latency) ~ +1 (LOC-alignment artifact).
      * B2: profiles strict OOS loss over k_e0 in {0.05, 0.1, 0.2, 0.456, 0.8} with
        ec50 ceiling raised to 30 ug/mL and per-animal ec50 (Mary vs MrJones).
      * Reports joint Pareto table: (strict OOS loss, P1 2.5 mg/kg bolus LOC check).

  - Block C (Non-Peeked Slow-Wave Generator Test, 2 Hz Smoothing, n=30 Unseen Seeds):
      * Retires peeked f0 = 1.80 Hz. Fits ALL generator parameters strictly on TRAINING
        coherence sessions (Mary[:7] + MrJones[:8]):
          - M0_indep
          - M1d_ou_fast: tau in [30, 400] ms (matched broadband rival!)
          - M1c_res_fit: (f0, gamma) free (reports Q = pi*f0/gamma!)
          - M1e_detuned_low (0.5*f0_fit) & M1e_detuned_high (2.0*f0_fit) negative controls
      * Fits 4-area spatial loading w on training sessions and promotes r_pair_slow to primary.
      * Smooths simulated coherence to the data's ~2 Hz resolution before comparison.
      * Evaluates 12 in-band bins (0.5-4 Hz) of the SEED-AVERAGED spectrum (n=30 unseen seeds)
        with 95% CIs by bootstrap over the 6 held-out SESSIONS.

Strict JSON (allow_nan=False). Public preprocessed empirical data only; NO clinical claims.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.signal import coherence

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
    make_macaque_pk_params_consistent_allometry,
)
from jomission.propofol_public_loaders import (
    ABASTOS_WEIGHT_KG,
    DEFAULT_ABASTOS_DIR,
    PAIR_INDICES_6,
    load_bastos_coherence_harmonized,
    make_stepped_infusion_from_session,
)

OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v6_opus_falsifiers_v1.json"
BIN_DT_EXACT_S = 5.001  # Observed exact grid spacing (99% of bins)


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
    return {"tetrad_ratio": ratio, "rank1_ceiling_r": r_ceil}


def _load_clean_sua_with_fano(data_dir: Path = DEFAULT_ABASTOS_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load 21 SUA sessions, mask off-grid puff/tone-contaminated bins, measure Fano F & shape stats."""
    files = sorted(Path(data_dir).glob("*_SUA_LOC_Locked_NoPuffTones.mat"))
    sessions = []
    fano_aw, fano_lc = [], []
    slog_aw, slog_lc, q9050_aw, q9050_lc = [], [], [], []
    on_grid_fracs = []

    for p in files:
        sid = p.name.split("_SUA_")[0]
        animal = sid.split("-Anesthesia-")[0]
        with h5py.File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            tv = np.asarray(hf["timevec_seconds"], dtype=np.float64).ravel()
            m_aw = (tv >= -900.0) & (tv <= -300.0)
            m_lc = (tv >= 120.0) & (tv <= 900.0)
            sr_ref = hf["spike_rates"]
            area_mu = np.full((tv.size, 4), np.nan)
            area_sil = np.full((tv.size, 4), np.nan)
            area_cv = np.full((tv.size, 4), np.nan)
            all_u_aw, all_u_lc = [], []

            for a in range(4):
                mat = np.asarray(hf[sr_ref[0, a]], dtype=np.float64)  # (421, n_u)
                # Keep only exact N / 5.001 grid entries (drops ~1-3% puff/tone contaminated bins)
                counts = mat * BIN_DT_EXACT_S
                on_grid = np.isfinite(mat) & (np.abs(counts - np.round(counts)) < 1e-3)
                on_grid_fracs.append(float(np.mean(on_grid[np.isfinite(mat)])))
                mc = np.where(on_grid, mat, np.nan)
                nc = np.where(on_grid, np.round(counts), np.nan)

                with np.errstate(all="ignore"):
                    mu = np.nanmean(mc, axis=1)
                    sd = np.nanstd(mc, axis=1, ddof=1) if mc.shape[1] > 1 else np.zeros_like(mu)
                    area_mu[:, a] = mu
                    area_cv[:, a] = np.where(mu > 1e-6, sd / mu, np.nan)
                    fin = np.isfinite(mc)
                    area_sil[:, a] = np.where(np.sum(fin, axis=1) > 0, np.sum((mc < 0.1) & fin, axis=1) / np.maximum(np.sum(fin, axis=1), 1), np.nan)

                    # Within-epoch Fano factor per unit after dividing out area slow-mean trend
                    for ep_mask, flist in ((m_aw, fano_aw), (m_lc, fano_lc)):
                        n_ep = nc[ep_mask, :]
                        mu_ep = np.nanmean(n_ep, axis=0)
                        var_ep = np.nanvar(n_ep, axis=0, ddof=1)
                        good = np.isfinite(mu_ep) & np.isfinite(var_ep) & (mu_ep >= 1.0)
                        if np.any(good):
                            flist.extend((var_ep[good] / mu_ep[good]).tolist())

                    u_aw = np.nanmean(mc[m_aw, :], axis=0)
                    u_lc = np.nanmean(mc[m_lc, :], axis=0)
                    all_u_aw.extend(u_aw[np.isfinite(u_aw)].tolist())
                    all_u_lc.extend(u_lc[np.isfinite(u_lc)].tolist())

            uaw = np.asarray(all_u_aw)
            ulc = np.asarray(all_u_lc)
            for arr, sl, ql in ((uaw, slog_aw, q9050_aw), (ulc, slog_lc, q9050_lc)):
                pos = arr[arr > 0.05]
                if pos.size >= 10:
                    sl.append(float(np.std(np.log(pos), ddof=1)))
                    med = float(np.median(pos))
                    if med > 0.05:
                        ql.append(float(np.percentile(pos, 90) / med))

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
            })

    f_med_aw = float(np.median(fano_aw))
    f_med_lc = float(np.median(fano_lc))
    f_fixed = float(np.median(fano_aw + fano_lc))
    obs_meta = {
        "bin_dt_exact_s": BIN_DT_EXACT_S,
        "on_grid_frac_median": float(np.median(on_grid_fracs)),
        "on_grid_frac_min": float(np.min(on_grid_fracs)),
        "fano_median_awake": f_med_aw,
        "fano_median_loc": f_med_lc,
        "fano_iqr_awake": [float(np.percentile(fano_aw, 25)), float(np.percentile(fano_aw, 75))],
        "fano_iqr_loc": [float(np.percentile(fano_lc, 25)), float(np.percentile(fano_lc, 75))],
        "fano_fixed_combined": f_fixed,
        "emp_sigma_log_r_awake_median": float(np.median(slog_aw)),
        "emp_sigma_log_r_awake_iqr": [float(np.percentile(slog_aw, 25)), float(np.percentile(slog_aw, 75))],
        "emp_sigma_log_r_loc_median": float(np.median(slog_lc)),
        "emp_sigma_log_r_loc_iqr": [float(np.percentile(slog_lc, 25)), float(np.percentile(slog_lc, 75))],
        "emp_r90_over_r50_awake_median": float(np.median(q9050_aw)),
        "emp_r90_over_r50_loc_median": float(np.median(q9050_lc)),
    }
    return sessions, obs_meta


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


def _solve_gh_general(
    ce_arr: jax.Array,
    p5: jax.Array,
    h_base_4: jax.Array,
    fixed_p: dict[str, float],
    *,
    var_mode: str,   # "det" | "poisson" | "fano"
    sil_mode: str,   # "sigmoid" | "exp"
    fano_val: float = 1.0,
    n_iter: int = 20,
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
            he_k = jnp.clip((num_base[:, None] + sigma_h * _GH_Z_15[None, :]) / g_tot[:, None], -85.0, 15.0)
            q_k = q_max_e * jax.nn.sigmoid(sig_e * (he_k - v0_e))
            return (0.5 * q_bar + 0.5 * (q_k @ _GH_P_15), hi_n)

        q_bar, hi_f = jax.lax.fori_loop(0, n_iter, _fp, (q_init, hi_init))
        cort_in = w_cg * (wc @ q_bar)
        q_i = q_max_i * jax.nn.sigmoid(sig_i * (hi_f - v0_i))
        exc = w_ee * q_bar + cort_in + i_dc
        inh = lam * w_ei * q_i
        g_tot = 1.0 + exc / (e_exc - h_ref) + inh / (h_ref - e_cl) + g_t
        num_base = h_base_4 + exc * (e_exc / (e_exc - h_ref)) + (inh / (h_ref - e_cl) + g_t) * e_cl
        he_k = jnp.clip((num_base[:, None] + sigma_h * _GH_Z_15[None, :]) / g_tot[:, None], -85.0, 15.0)
        q_k = q_max_e * jax.nn.sigmoid(sig_e * (he_k - v0_e))
        q_mu = q_k @ _GH_P_15
        q_var = jnp.maximum(((q_k - q_mu[:, None]) ** 2) @ _GH_P_15, 0.0) + f_mult * q_mu / BIN_DT_EXACT_S
        q_cv = jnp.sqrt(q_var + 1e-12) / jnp.maximum(q_mu, 1e-6)
        if sil_mode == "exp":
            sil_frac = jnp.exp(-jnp.maximum(q_k, 0.0) * BIN_DT_EXACT_S) @ _GH_P_15
        else:
            sil_frac = jax.nn.sigmoid((0.1 - q_k) / 0.05) @ _GH_P_15
        return q_mu, sil_frac, q_cv, q_k

    return jax.vmap(_one)(ce_arr)


def _shape_from_qk(q_k: np.ndarray) -> tuple[float, float]:
    """Compute unseen across-unit sigma_log_r and r90/r50 from GH-15 quadrature nodes."""
    w = np.asarray(_GH_P_15, dtype=np.float64)
    # q_k shape: (n_time, 4, 15)
    vals = q_k.reshape(-1, 15)
    slogs, qratios = [], []
    for row in vals:
        pos = row > 0.05
        if np.sum(w[pos]) < 0.25:
            continue
        wp = w[pos] / np.sum(w[pos])
        lr = np.log(row[pos])
        mu = float(np.sum(wp * lr))
        var = float(np.sum(wp * (lr - mu) ** 2))
        slogs.append(float(np.sqrt(max(var, 0.0))))
        # Weighted quantiles r50, r90
        order = np.argsort(row)
        rs, ws = row[order], np.cumsum(w[order])
        r50 = float(np.interp(0.50, ws, rs))
        r90 = float(np.interp(0.90, ws, rs))
        if r50 > 0.05:
            qratios.append(r90 / r50)
    return float(np.median(slogs)) if slogs else float("nan"), float(np.median(qratios)) if qratios else float("nan")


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
    aw_rows = [np.nanmean(s["area_rates_hz"][(s["timevec_s"] >= -900.0) & (s["timevec_s"] <= -300.0)], axis=0) for s in sessions]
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
        "mu_raw": mu_arr, "sil_raw": sil_arr, "cv_raw": cv_arr,
        "animal_is_jones": jnp.asarray([1.0 if s["animal_id"] == "MrJones" else 0.0 for s in sessions], dtype=jnp.float64),
    }


def _solve_hb(obs_aw4: np.ndarray, sigma_h: float, fixed_p: dict[str, float]) -> np.ndarray:
    hb = np.full(4, -44.0, dtype=np.float64)
    p5 = jnp.array([2.5, 2.5, 0.0, 0.0, float(sigma_h)], dtype=jnp.float64)
    ce0 = jnp.array([0.0], dtype=jnp.float64)
    for _ in range(18):
        qm, _, _, _ = _solve_gh_general(ce0, p5, jnp.asarray(hb), fixed_p, var_mode="det", sil_mode="sigmoid")
        hb = np.clip(hb - 0.8 * (np.asarray(qm[0]) - obs_aw4), -65.0, -25.0)
    return hb


def _session_boot_ci(sess_losses: np.ndarray, seed: int = 601) -> list[float]:
    rng = np.random.default_rng(seed)
    n = sess_losses.size
    boots = [float(np.mean(sess_losses[rng.integers(0, n, size=n)])) for _ in range(2000)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _block_a_2x3_factorial(sessions: list[dict[str, Any]], obs_meta: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
    mary = [s for s in sessions if s["animal_id"] == "Mary"]
    jones = [s for s in sessions if s["animal_id"] == "MrJones"]
    tr_d = _prep_tensors(mary[:7] + jones[:8])
    ho_d = _prep_tensors(mary[7:] + jones[8:])
    fano_val = obs_meta["fano_fixed_combined"]

    def _fit_cell(var_mode: str, sil_mode: str, free_lam: bool = False, k_e0_fix: float | None = None, per_animal_ec50: bool = False):
        lam_b = (0.0, 3.0) if free_lam else (0.0, 0.0)
        ke_b = (k_e0_fix, k_e0_fix) if k_e0_fix is not None else (0.05, 1.50)
        ec_hi = 30.0 if per_animal_ec50 else 8.0
        bnds = [(0.4, ec_hi), (0.8, 5.0), lam_b, (0.1, 8.0), (0.5, 14.0), ke_b]
        init_x = np.array([2.5, 3.2, 0.2 if free_lam else 0.0, 3.0, 7.0, k_e0_fix if k_e0_fix is not None else 0.12])
        if per_animal_ec50:
            bnds.append((0.4, ec_hi))
            init_x = np.append(init_x, 2.5)

        def _eval_tr(x, hb_arg):
            ce = _pk_batch_diff(tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], x[5])
            sc, tc = ce.shape
            if per_animal_ec50:
                ec_s = x[0] * (1.0 - tr_d["animal_is_jones"]) + x[6] * tr_d["animal_is_jones"]
                def _one_s(ce_r, ec_v):
                    p5 = jnp.array([ec_v, x[1], x[2], x[3], x[4]], dtype=jnp.float64)
                    q, s, c, _ = _solve_gh_general(ce_r, p5, hb_arg, fixed_p, var_mode=var_mode, sil_mode=sil_mode, fano_val=fano_val)
                    return q, s, c
                q_mu, sil, cv = jax.vmap(_one_s)(ce, ec_s)
            else:
                q_mu, sil, cv, _ = _solve_gh_general(ce.reshape(-1), x[:5], hb_arg, fixed_p, var_mode=var_mode, sil_mode=sil_mode, fano_val=fano_val)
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

        rng = np.random.default_rng(6005)
        best = None
        for k in range(3):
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

        # Held-out per-session losses + unseen shape observables
        ce_ho = _pk_batch_diff(ho_d["u"], ho_d["A"], ho_d["v1"], ho_d["dt_s"], jnp.asarray(bx[5]))
        sc, tc = ce_ho.shape
        sess_losses = []
        qk_all = []
        for si in range(sc):
            ec_v = bx[6] if (per_animal_ec50 and float(ho_d["animal_is_jones"][si]) > 0.5) else bx[0]
            p5 = jnp.array([ec_v, bx[1], bx[2], bx[3], bx[4]], dtype=jnp.float64)
            q, s, c, qk = _solve_gh_general(ce_ho[si], p5, jnp.asarray(hb_f), fixed_p, var_mode=var_mode, sil_mode=sil_mode, fano_val=fano_val)
            qn, sn, cn = np.asarray(q), np.asarray(s), np.asarray(c)
            qk_all.append(np.asarray(qk))
            fm, fs, fc = np.isfinite(ho_d["mu_raw"][si]), np.isfinite(ho_d["sil_raw"][si]), np.isfinite(ho_d["cv_raw"][si])
            lm = float(np.mean(((qn[fm] - ho_d["mu_raw"][si][fm]) / 1.5) ** 2))
            ls = float(np.mean(((sn[fs] - ho_d["sil_raw"][si][fs]) / 0.12) ** 2))
            lc = float(np.mean(((cn[fc] - ho_d["cv_raw"][si][fc]) / 0.30) ** 2))
            sess_losses.append(0.5 * (lm + ls + lc))
        sl_arr = np.asarray(sess_losses)
        qk_mat = np.stack(qk_all, axis=0)  # (6, T, 4, 15)
        tv0 = ho_d["tv"][0]
        sl_aw, qr_aw = _shape_from_qk(qk_mat[:, (tv0 >= -900.0) & (tv0 <= -300.0)].reshape(-1, 4, 15))
        sl_lc, qr_lc = _shape_from_qk(qk_mat[:, (tv0 >= 120.0) & (tv0 <= 900.0)].reshape(-1, 4, 15))

        # P1 bolus check (Mary 6.6 kg)
        t_s = np.arange(0.0, 5400.0 + 30.0, 30.0)
        u_p1 = np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * 6.6) / 30.0, 0.0)
        pk_p1 = make_macaque_pk_params_consistent_allometry(6.6, k_e0_per_min=float(bx[5]))
        ce_p1 = _pk_one(u_p1, np.asarray(pk_p1.rate_matrix_per_s), float(pk_p1.volumes_L[0]), 30.0, float(bx[5]))
        qp1, _, _, _ = _solve_gh_general(jnp.asarray(ce_p1), jnp.asarray(bx[:5]), jnp.asarray(hb_f), fixed_p, var_mode=var_mode, sil_mode=sil_mode, fano_val=fano_val)
        rp1 = np.mean(np.asarray(qp1), axis=1)
        p1_sup = float(10.0 * np.log10(max(np.min(rp1), 1e-6) / max(rp1[0], 1e-6)))
        out = {
            "var_mode": var_mode, "sil_mode": sil_mode, "free_lam": free_lam,
            "strict_oos_loss_mean": float(np.mean(sl_arr)),
            "strict_oos_loss_ci95": _session_boot_ci(sl_arr),
            "ec50_mary": float(bx[0]), "ec50_jones": float(bx[6]) if per_animal_ec50 else float(bx[0]),
            "hill_n": float(bx[1]), "lambda_add": float(bx[2]), "g_tonic_max": float(bx[3]),
            "sigma_h_mv": float(bx[4]), "k_e0_per_min": float(bx[5]),
            "unseen_sigma_log_r_awake": sl_aw, "unseen_sigma_log_r_loc": sl_lc,
            "unseen_r90_r50_awake": qr_aw, "unseen_r90_r50_loc": qr_lc,
            "p1_peak_ce": float(np.max(ce_p1)), "p1_sup_dB": p1_sup, "p1_loc": bool(np.min(rp1) <= 0.55 * rp1[0]),
        }
        return out

    factorial = {}
    for vm in ("det", "poisson", "fano"):
        for sm in ("sigmoid", "exp"):
            key = f"{vm}__{sm}"
            r = _fit_cell(vm, sm)
            factorial[key] = r
            print(f"  A2 {key:18s}: oos={r['strict_oos_loss_mean']:.3f} {r['strict_oos_loss_ci95']} sig_h={r['sigma_h_mv']:.2f} slog_aw={r['unseen_sigma_log_r_awake']:.3f} P1={r['p1_sup_dB']:.2f}dB")

    # A6: unfreeze nmm_lambda_max_add
    a6 = _fit_cell("fano", "exp", free_lam=True)
    print(f"  A6 fano__exp_free_lam: oos={a6['strict_oos_loss_mean']:.3f} lam={a6['lambda_add']:.3f} g_t={a6['g_tonic_max']:.3f} sig_h={a6['sigma_h_mv']:.2f}")

    # B2: k_e0 profile with ec50 ceiling raised to 30 and per-animal ec50
    b2_prof = []
    for ke in (0.05, 0.10, 0.20, 0.456, 0.80):
        r = _fit_cell("fano", "exp", k_e0_fix=ke, per_animal_ec50=True)
        b2_prof.append(r)
        print(f"  B2 ke0={ke:.3f}: oos={r['strict_oos_loss_mean']:.3f} {r['strict_oos_loss_ci95']} ec50_M={r['ec50_mary']:.2f} ec50_J={r['ec50_jones']:.2f} P1=({r['p1_sup_dB']:.2f}dB, LOC={r['p1_loc']})")

    return {"obs_meta": obs_meta, "factorial_2x3": factorial, "a6_free_lambda": a6, "b2_ke0_profile_per_animal_ec50": b2_prof}


def _block_b1_lag_pretest(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Non-circular <60 s pre-test: Delta_s = argmax corr(-r_s(t), Ce_s(t-Delta)) at k_e0=0.456."""
    deltas, lats, wts, is_jones = [], [], [], []
    shift_grid = np.arange(-600, 605, 5, dtype=np.float64)
    for s in sessions:
        tv = s["timevec_s"]
        dt_s = float(np.median(np.diff(tv)))
        u = make_stepped_infusion_from_session(
            tv, weight_kg=s["weight_kg"], drug_start_s=s["drug_start_s"],
            drug_start2_s=s["drug_start2_s"], drug_end_s=s["drug_end_s"],
            dose_mg_kg_min=s["drug_dose_mg_kg_min"],
        )
        pk = make_macaque_pk_params_consistent_allometry(s["weight_kg"], k_e0_per_min=0.456, allometric_exp=0.25)
        ce = _pk_one(u, np.asarray(pk.rate_matrix_per_s), float(pk.volumes_L[0]), dt_s, 0.456)
        r = np.nanmean(s["area_rates_hz"], axis=1)
        fin = np.isfinite(r)
        best_d, best_c = 0.0, -2.0
        for d in shift_grid:
            ce_sh = np.interp(tv - d, tv, ce, left=0.0, right=ce[-1])
            if np.std(ce_sh[fin]) > 1e-8 and np.std(r[fin]) > 1e-8:
                c = float(np.corrcoef(-r[fin], ce_sh[fin])[0, 1])
                if c > best_c:
                    best_c, best_d = c, float(d)
        deltas.append(best_d)
        lats.append(-float(s["drug_start_s"]))
        wts.append(float(s["weight_kg"]))
        is_jones.append(1.0 if s["animal_id"] == "MrJones" else 0.0)

    y = np.asarray(deltas)
    lat = np.asarray(lats)
    ani = np.asarray(is_jones)
    # OLS: Delta_s = b0 + b1*LOC_latency + b2*is_jones  (weight is collinear with animal)
    X = np.column_stack([np.ones_like(lat), lat, ani])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(np.sum(resid ** 2) / max(len(y) - 3, 1))
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    # Simple 1D slope on LOC_latency alone
    b1_1d = float(np.cov(lat, y, ddof=1)[0, 1] / np.var(lat, ddof=1))
    print(f"  B1 lag pre-test (n=21): mean_Delta={np.mean(y):+.1f}s (SD {np.std(y,ddof=1):.1f}s) | OLS b0={beta[0]:+.1f}, b_latency={beta[1]:+.3f}±{se[1]:.3f}, b_jones={beta[2]:+.1f}±{se[2]:.1f} | 1D_slope={b1_1d:+.3f}")
    return {
        "n_sessions": len(sessions),
        "k_e0_fixed_per_min": 0.456,
        "deltas_s": deltas,
        "loc_latencies_s": lats,
        "mean_delta_s": float(np.mean(y)),
        "sd_delta_s": float(np.std(y, ddof=1)),
        "ols_intercept_s": float(beta[0]),
        "ols_slope_loc_latency": float(beta[1]),
        "ols_se_loc_latency": float(se[1]),
        "ols_coef_mrjones_vs_mary_s": float(beta[2]),
        "ols_se_mrjones_s": float(se[2]),
        "slope_1d_loc_latency": b1_1d,
        "interpretation_rule": "slope~+1 => LOC-alignment artifact; large animal coef & slope~0 => per-animal PK/EC50; constant offset => genuine slow compartment.",
    }


def _smooth_to_2hz(freqs: np.ndarray, spec: np.ndarray, fwhm_hz: float = 2.0) -> np.ndarray:
    """Gaussian smooth model coherence to match the data's ~2 Hz spectral resolution."""
    sig = fwhm_hz / 2.35482
    out = np.empty_like(spec)
    for i, f0 in enumerate(freqs):
        w = np.exp(-0.5 * ((freqs - f0) / sig) ** 2)
        out[i] = np.sum(w * spec) / np.maximum(np.sum(w), 1e-12)
    return out


def _make_gen_runner(model_id: str, p: dict[str, float], w4: np.ndarray, *, f0_hz: float = 1.5, gamma_ms: float = 0.005, tau_ms: float = 100.0, dt_ms: float = 0.5):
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
            he, hi, z, x1, x2 = carry
            eps_ms, es_ms = inp

            def _sub(c, si):
                h_e, h_i, zc, xr, yr = c
                eps, e1 = si
                zn = ou_decay * zc + ou_std * e1
                xrn = res_decay * (cos_w * xr - sin_w * yr) + res_gain * e1
                yrn = res_decay * (sin_w * xr + cos_w * yr)
                if model_id == "M1d_ou_fast":
                    sh_d = sig_sh * zn * wv
                elif model_id.startswith("M1c") or model_id.startswith("M1e"):
                    sh_d = sig_sh * xrn * wv
                else:
                    sh_d = jnp.zeros((4,), dtype=jnp.float64)
                qe = p["q_max_e"] * jax.nn.sigmoid(p["sig_slope_e"] * (h_e - p["v0_e"]))
                qi = p["q_max_i"] * jax.nn.sigmoid(p["sig_slope_i"] * (h_i - p["v0_i"]))
                psi_ee = jnp.clip((p["e_exc_mv"] - h_e) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ei = jnp.clip((p["e_exc_mv"] - h_i) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ie = jnp.clip((h_e - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                psi_ii = jnp.clip((h_i - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                cort = w_cg * (w_cort @ qe)
                de = (p["w_ee"] * qe + cort + sh_d + p["i_drive_cort"]) * psi_ee - lam * p["w_ei"] * qi * psi_ie - g_tonic * (h_e - p["e_cl_mv"])
                di = (p["w_ie"] * qe + 0.3 * cort + p["i_drive_i"]) * psi_ei - lam * p["w_ii"] * qi * psi_ii
                hen = jnp.clip(h_e + (dt_ms / tau_e) * (hb - h_e + de) + ns * jnp.sqrt(dt_ms) * eps, -85.0, 15.0)
                hin = jnp.clip(h_i + (dt_ms / tau_i) * (-50.0 - h_i + di), -85.0, 15.0)
                return (hen, hin, zn, xrn, yrn), hen

            cn, htr = jax.lax.scan(_sub, (he, hi, z, x1, x2), (eps_ms, es_ms))
            return cn, htr[-1]

        init = (hb, jnp.full((4,), -50.0, dtype=jnp.float64), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
        _, hout = jax.lax.scan(_outer, init, (nmm_eps, sh_eps))
        return hout

    return _run


def _block_c_nonpeeked_slowwave(coh_h: list[dict[str, Any]], base_fit: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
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

    tr_ds, _tr_d6, tr_l6 = _sess_dspec(tr_c)
    ho_ds, ho_d6, ho_l6 = _sess_dspec(ho_c)
    tr_mean = np.nanmean(tr_ds, axis=0)
    ho_mean = np.nanmean(ho_ds, axis=0)
    ho_sw6 = np.nanmean(ho_d6, axis=0)

    # C5: fit rank-1 loading w4 strictly on TRAINING sessions (log-space OLS on positive LOC slow coh)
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
    p["ec50_ug_ml"] = min(float(base_fit["ec50_mary"]), 8.0)
    p["hill_n"] = float(base_fit["hill_n"])
    p["nmm_lambda_max_add"] = 0.0
    p["g_tonic_max"] = float(base_fit["g_tonic_max"])
    p["w_ee"] = 0.35
    p["w_cort_gain"] = 0.22
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    n_ms, burn_ms, L_est = 20000, 2000, 33.0
    cal_seeds = (6101, 6102)
    eval_seeds = tuple(range(6201, 6231))  # 30 unseen seeds

    def _sim_seed_avg(runner, sig_loc: float, seeds: tuple[int, ...]):
        dspecs, dsw6s = [], []
        for sd in seeds:
            k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
            ha = np.asarray(runner(0.0, 0.0, jax.random.normal(k1, (n_ms, 2, 4)), jax.random.normal(k2, (n_ms, 2)))[burn_ms:], dtype=np.float64)
            hl = np.asarray(runner(occ_loc, sig_loc, jax.random.normal(k3, (n_ms, 2, 4)), jax.random.normal(k4, (n_ms, 2)))[burn_ms:], dtype=np.float64)
            pa_l, pl_l = [], []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                # C7: smooth model coherence to data's ~2 Hz resolution before interpolating
                sa = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_a, left=0.0, right=0.0), 2.0)
                sl = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_l, left=0.0, right=0.0), 2.0)
                pa_l.append(sa)
                pl_l.append(sl)
            dp = np.stack(pl_l) - np.stack(pa_l)
            dspecs.append(np.mean(dp, axis=0))
            dsw6s.append(np.mean(dp[:, m_sw], axis=1))
        return np.mean(np.stack(dspecs), axis=0), np.mean(np.stack(dsw6s), axis=0)

    # Fit M1d_ou_fast on TRAINING in-band bins
    best_ou = (1e9, 100.0, 0.2)
    for tau in (40.0, 70.0, 100.0, 150.0, 280.0):
        rn = _make_gen_runner("M1d_ou_fast", p, w4_fit, tau_ms=tau)
        for sg in (0.10, 0.15, 0.20, 0.28):
            ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
            rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
            if rm < best_ou[0]:
                best_ou = (rm, tau, sg)
    print(f"  C2 M1d_ou_fast train best: tau={best_ou[1]:.0f}ms sig={best_ou[2]:.2f} tr_inband_rmse={best_ou[0]:.4f}")

    # Fit M1c_res_fit (f0, gamma, sig) on TRAINING in-band bins (NO v3 peeking!)
    best_res = (1e9, 1.5, 0.004, 0.2)
    for f0 in (0.8, 1.2, 1.6, 2.0):
        for gam in (0.002, 0.005, 0.010):  # Q = pi*f0/(1000*gam)
            rn = _make_gen_runner("M1c_res_fit", p, w4_fit, f0_hz=f0, gamma_ms=gam)
            for sg in (0.12, 0.18, 0.25):
                ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_res[0]:
                    best_res = (rm, f0, gam, sg)
    q_fit = float(np.pi * best_res[1] / (1000.0 * best_res[2]))
    print(f"  C1 M1c_res_fit train best: f0={best_res[1]:.2f}Hz gam={best_res[2]:.4f}/ms (Q={q_fit:.2f}) sig={best_res[3]:.2f} tr_inband_rmse={best_res[0]:.4f}")

    # Negative controls: detuned 0.5*f0 and 2.0*f0, sigma refit on training
    def _fit_detuned(f_det: float):
        rn = _make_gen_runner("M1e_detuned", p, w4_fit, f0_hz=f_det, gamma_ms=best_res[2])
        b = (1e9, 0.2)
        for sg in (0.10, 0.18, 0.25, 0.35):
            ds_m, _ = _sim_seed_avg(rn, sg, cal_seeds)
            rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
            if rm < b[0]:
                b = (rm, sg)
        return rn, b[1], b[0]

    rn_lo, sig_lo, _ = _fit_detuned(0.5 * best_res[1])
    rn_hi, sig_hi, _ = _fit_detuned(2.0 * best_res[1])

    # Evaluate ALL models on n=30 unseen seeds against 6 held-out sessions (seed-averaged spectrum!)
    specs_eval = {
        "M0_indep": (_make_gen_runner("M0_indep", p, w4_fit), 0.0, {}),
        "M1d_ou_fast": (_make_gen_runner("M1d_ou_fast", p, w4_fit, tau_ms=best_ou[1]), best_ou[2], {"tau_ms": best_ou[1]}),
        "M1c_res_fit": (_make_gen_runner("M1c_res_fit", p, w4_fit, f0_hz=best_res[1], gamma_ms=best_res[2]), best_res[3], {"f0_hz": best_res[1], "gamma_ms": best_res[2], "Q": q_fit}),
        "M1e_detuned_low": (rn_lo, sig_lo, {"f0_hz": 0.5 * best_res[1]}),
        "M1e_detuned_high": (rn_hi, sig_hi, {"f0_hz": 2.0 * best_res[1]}),
    }

    rng = np.random.default_rng(6301)
    n_ho = ho_ds.shape[0]
    boot_idx = [rng.integers(0, n_ho, size=n_ho) for _ in range(2000)]

    out_models = {}
    ho_preds = {}
    for mid, (rn, sg, extra) in specs_eval.items():
        ds_m, d6_m = _sim_seed_avg(rn, sg, eval_seeds)
        ho_preds[mid] = ds_m
        ib_rmse = float(np.sqrt(np.mean((ds_m[m_sw] - ho_mean[m_sw]) ** 2)))
        b_rmses = [float(np.sqrt(np.mean((ds_m[m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))) for idx in boot_idx]
        r_sw = float(np.corrcoef(d6_m, ho_sw6)[0, 1]) if np.std(d6_m) > 1e-8 else 0.0
        out_models[mid] = {
            "model_id": mid,
            "sigma_loc": float(sg),
            "params": extra,
            "inband_rmse_seedavg": ib_rmse,
            "inband_rmse_session_ci95": [float(np.percentile(b_rmses, 2.5)), float(np.percentile(b_rmses, 97.5))],
            "delta_slow_mean": float(np.mean(d6_m)),
            "r_pair_slow": r_sw,
            "pred_delta_coh_42bin": [float(x) for x in ds_m],
        }
        print(f"  C6 {mid:18s}: ib_rmse={ib_rmse:.4f} CI={out_models[mid]['inband_rmse_session_ci95']} dSW={np.mean(d6_m):+.4f} r_sw={r_sw:+.3f}")

    # Pre-registered Delta = inband_rmse(M1c_res_fit) - inband_rmse(M1d_ou_fast), session-bootstrap CI
    def _delta_ci(m_a: str, m_b: str):
        vals = [
            float(np.sqrt(np.mean((ho_preds[m_a][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
                  - np.sqrt(np.mean((ho_preds[m_b][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2)))
            for idx in boot_idx
        ]
        pt = out_models[m_a]["inband_rmse_seedavg"] - out_models[m_b]["inband_rmse_seedavg"]
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        return {"mean_diff": pt, "session_boot_ci95": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0)}

    contrasts = {
        "M1c_minus_M1d_ou_fast": _delta_ci("M1c_res_fit", "M1d_ou_fast"),
        "M1c_minus_M0_indep": _delta_ci("M1c_res_fit", "M0_indep"),
        "M1d_ou_fast_minus_M0_indep": _delta_ci("M1d_ou_fast", "M0_indep"),
        "M1c_minus_M1e_detuned_low": _delta_ci("M1c_res_fit", "M1e_detuned_low"),
        "M1c_minus_M1e_detuned_high": _delta_ci("M1c_res_fit", "M1e_detuned_high"),
    }
    return {
        "n_eval_seeds": len(eval_seeds),
        "smoothing_fwhm_hz": 2.0,
        "w4_fitted_on_train": [float(x) for x in w4_fit],
        "emp_heldout_delta_slow": float(np.mean(ho_sw6)),
        "emp_heldout_dspec42": [float(x) for x in ho_mean],
        "freqs_hz": [float(x) for x in freqs],
        "models": out_models,
        "session_bootstrap_contrasts": contrasts,
    }


def main() -> None:
    t0 = time.time()
    sessions, obs_meta = _load_clean_sua_with_fano()
    print(f"Loaded 21 SUA (exact 5.001s on-grid med={obs_meta['on_grid_frac_median']:.4f}, F_aw={obs_meta['fano_median_awake']:.2f}, F_lc={obs_meta['fano_median_loc']:.2f}, F_comb={obs_meta['fano_fixed_combined']:.2f})")
    print(f"  Unseen targets: sigma_log_r aw={obs_meta['emp_sigma_log_r_awake_median']:.3f} lc={obs_meta['emp_sigma_log_r_loc_median']:.3f} | r90/r50 aw={obs_meta['emp_r90_over_r50_awake_median']:.2f} lc={obs_meta['emp_r90_over_r50_loc_median']:.2f}")

    print("Block B1 — Non-circular lag pre-test (21 SUA, no refit, k_e0=0.456)...")
    b1 = _block_b1_lag_pretest(sessions)

    fixed_p = default_heterog_nmm_params()
    print("Block A/B2 — 2x3 observation factorial, free lambda, and unbounded per-animal k_e0 profile...")
    pa = _block_a_2x3_factorial(sessions, obs_meta, fixed_p)

    print("Block C — Non-peeked slow-wave generator test (2 Hz smoothed, n=30 unseen seeds)...")
    coh_h = load_bastos_coherence_harmonized()
    pc = _block_c_nonpeeked_slowwave(coh_h, pa["factorial_2x3"]["fano__exp"], fixed_p)

    payload = {
        "schema_version": "jaxfne_research.propofol_v6_opus_falsifiers.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": "Non-clinical macaque modeling only; NO human clinical claims. Disjoint SUA and coherence sessions.",
        "elapsed_s": float(time.time() - t0),
        "block_b1_lag_pretest": b1,
        "block_a_and_b2_obs_factorial": pa,
        "block_c_nonpeeked_slowwave": pc,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
