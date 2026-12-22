#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v6b — Unclamped B1 Lag Pre-Test & C4 Equalized In-Band Power Control.

Closes the final two items from Claude Opus 5.6's v6 falsifier checklist (dev@81ca3d46):
  1. Unclamped B1 ([-600, +1200] s, zero refit, 21 SUA sessions, k_e0 = 0.456 min^-1):
     Removes the +600 s upper shift clamp that touched 2/21 longest-latency sessions in v6.
     Verifies 0/21 sessions touch either boundary and reports exact OLS b_latency, b_MrJones, R^2.
  2. C4 Equalized In-Band Power Control (M1c_res_fit vs M1d_ou_fast, n=30 unseen seeds, 2 Hz smoothed):
     Analytically matches M1d_ou_fast's 0.5-4.0 Hz in-band shared-drive variance to M1c_res_fit
     (f0=1.60 Hz, gamma=0.0020/ms, sigma=0.25) to < 1%, then evaluates both against the 6 held-out
     coherence sessions with 2000-draw session-bootstrap 95% CIs on in-band RMSE, dSW, tetrad_ratio,
     and r_pair_slow. Directly tests whether M1c's advantage over M1d_ou_fast is spectral shape or SNR.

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
from scipy.linalg import expm
from scipy.signal import coherence

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    W_CORT_BASE,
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

OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v6b_b1_unclamped_and_c4_v1.json"
BIN_DT_EXACT_S = 5.001
V6_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v6_opus_falsifiers_v1.json"


def _pk_one(u_arr: np.ndarray, A3: np.ndarray, v1: float, dt_s: float, k_e0_per_min: float) -> np.ndarray:
    k_e0 = k_e0_per_min / 60.0
    A4 = np.zeros((4, 4), dtype=np.float64)
    A4[:3, :3] = A3
    A4[3, 0] = k_e0
    A4[3, 3] = -k_e0
    M = np.zeros((5, 5), dtype=np.float64)
    M[:4, :4] = A4 * dt_s
    M[0, 4] = (1.0 / v1) * dt_s
    E = expm(M)
    Ad, Bd = E[:4, :4], E[:4, 4]
    st = np.zeros(4, dtype=np.float64)
    out = np.empty(u_arr.size, dtype=np.float64)
    for i, u in enumerate(u_arr):
        st = Ad @ st + Bd * u
        out[i] = st[3]
    return out


def _tetrad_ratio(vec6: np.ndarray) -> float:
    p01, p02, p03, p12, p13, p23 = [max(float(x), 1e-6) for x in vec6]
    t1, t2, t3 = p01 * p23, p02 * p13, p03 * p12
    return float(max(t1, t2, t3) / min(t1, t2, t3))


def _run_b1_unclamped(data_dir: Path = DEFAULT_ABASTOS_DIR) -> dict[str, Any]:
    files = sorted(Path(data_dir).glob("*_SUA_LOC_Locked_NoPuffTones.mat"))
    shift_grid = np.arange(-600, 1205, 5, dtype=np.float64)
    deltas, lats, is_jones = [], [], []
    sids = []

    for p in files:
        sid = p.name.split("_SUA_")[0]
        animal = sid.split("-Anesthesia-")[0]
        with h5py.File(str(p), "r") as hf:
            si = hf["sessionInfo"]
            tv = np.asarray(hf["timevec_seconds"], dtype=np.float64).ravel()
            sr_ref = hf["spike_rates"]
            area_mu = np.full((tv.size, 4), np.nan)
            for a in range(4):
                mat = np.asarray(hf[sr_ref[0, a]], dtype=np.float64)
                counts = mat * BIN_DT_EXACT_S
                on_grid = np.isfinite(mat) & (np.abs(counts - np.round(counts)) < 1e-3)
                mc = np.where(on_grid, mat, np.nan)
                with np.errstate(all="ignore"):
                    area_mu[:, a] = np.nanmean(mc, axis=1)
            drug_start_s = float(np.asarray(hf["drugStart"]).flat[0])
            drug_start2_s = float(np.asarray(hf["drugStart2"]).flat[0])
            drug_end_s = float(np.asarray(hf["drugEnd"]).flat[0])
            dose = [float(x) for x in np.asarray(si["drugDose"], dtype=np.float64).ravel()]

        w_kg = float(ABASTOS_WEIGHT_KG.get(animal, 8.0))
        dt_s = float(np.median(np.diff(tv)))
        u = make_stepped_infusion_from_session(
            tv, weight_kg=w_kg, drug_start_s=drug_start_s,
            drug_start2_s=drug_start2_s, drug_end_s=drug_end_s, dose_mg_kg_min=dose,
        )
        pk = make_macaque_pk_params_consistent_allometry(w_kg, k_e0_per_min=0.456, allometric_exp=0.25)
        ce = _pk_one(u, np.asarray(pk.rate_matrix_per_s), float(pk.volumes_L[0]), dt_s, 0.456)
        with np.errstate(all="ignore"):
            r = np.nanmean(area_mu, axis=1)
        fin = np.isfinite(r)
        best_d, best_c = 0.0, -2.0
        for d in shift_grid:
            ce_sh = np.interp(tv - d, tv, ce, left=0.0, right=ce[-1])
            if np.std(ce_sh[fin]) > 1e-8 and np.std(r[fin]) > 1e-8:
                c = float(np.corrcoef(-r[fin], ce_sh[fin])[0, 1])
                if c > best_c:
                    best_c, best_d = c, float(d)
        deltas.append(best_d)
        lats.append(-drug_start_s)
        is_jones.append(1.0 if animal == "MrJones" else 0.0)
        sids.append(sid)

    y = np.asarray(deltas, dtype=np.float64)
    lat = np.asarray(lats, dtype=np.float64)
    ani = np.asarray(is_jones, dtype=np.float64)
    X = np.column_stack([np.ones_like(lat), lat, ani])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(np.sum(resid ** 2) / max(len(y) - 3, 1))
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = float(1.0 - np.sum(resid ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-12))
    n_at_lo = int(np.sum(y <= shift_grid[0] + 1e-9))
    n_at_hi = int(np.sum(y >= shift_grid[-1] - 1e-9))
    print(
        f"B1 unclamped [-600,+1200] s: mean={np.mean(y):+.1f}s max={np.max(y):.1f}s "
        f"at_bounds=({n_at_lo},{n_at_hi}) | b_lat={beta[1]:+.3f}±{se[1]:.3f} "
        f"b_jones={beta[2]:+.1f}±{se[2]:.1f} R2={r2:.3f}"
    )
    return {
        "n_sessions": len(sids),
        "shift_bounds_s": [float(shift_grid[0]), float(shift_grid[-1])],
        "n_at_lower_bound": n_at_lo,
        "n_at_upper_bound": n_at_hi,
        "k_e0_fixed_per_min": 0.456,
        "session_ids": sids,
        "loc_latencies_s": lats,
        "deltas_s": deltas,
        "mean_delta_s": float(np.mean(y)),
        "sd_delta_s": float(np.std(y, ddof=1)),
        "max_delta_s": float(np.max(y)),
        "ols_intercept_s": float(beta[0]),
        "ols_slope_loc_latency": float(beta[1]),
        "ols_se_loc_latency": float(se[1]),
        "ols_coef_mrjones_vs_mary_s": float(beta[2]),
        "ols_se_mrjones_s": float(se[2]),
        "ols_r2": r2,
    }


def _smooth_to_2hz(freqs: np.ndarray, spec: np.ndarray, fwhm_hz: float = 2.0) -> np.ndarray:
    sig = fwhm_hz / 2.35482
    out = np.empty_like(spec)
    for i, f0 in enumerate(freqs):
        w = np.exp(-0.5 * ((freqs - f0) / sig) ** 2)
        out[i] = np.sum(w * spec) / np.maximum(np.sum(w), 1e-12)
    return out


def _inband_drive_power(mode: str, *, f0_hz: float, gamma_ms: float, tau_ms: float, sigma: float, dt_ms: float = 0.5) -> float:
    """Compute exact discrete-time 0.5-4.0 Hz variance fraction * sigma^2 via long PSD integral."""
    # Exact analytic discrete-time PSD over f in [0.5, 4.0] Hz (df = 0.005 Hz):
    f = np.arange(0.5, 4.0001, 0.005, dtype=np.float64)
    theta = 2.0 * np.pi * f * (dt_ms / 1000.0)
    z_inv = np.exp(-1j * theta)
    fs = 1000.0 / dt_ms
    if mode == "ou":
        a = np.exp(-dt_ms / tau_ms)
        g = np.sqrt(max(1.0 - a * a, 0.0))
        psd = (g * g) / (np.abs(1.0 - a * z_inv) ** 2)
    else:
        omega = 2.0 * np.pi * f0_hz / 1000.0
        r = np.exp(-gamma_ms * dt_ms)
        g = np.sqrt(max(1.0 - r * r, 0.0))
        # Complex pole z_p = r * exp(i * omega * dt_ms); Re(z_n) driven by two unit-var iid Gaussians
        p1 = r * np.exp(1j * omega * dt_ms)
        p2 = np.conj(p1)
        psd = 0.5 * (g * g) * (1.0 / (np.abs(1.0 - p1 * z_inv) ** 2) + 1.0 / (np.abs(1.0 - p2 * z_inv) ** 2))
    # Two-sided integral over [0.5, 4.0] Hz in units of variance (multiply by 2 / fs * df)
    inband_frac = float(np.trapezoid(psd, f) * (2.0 / fs))
    return float((sigma ** 2) * inband_frac)


def _make_gen_runner(model_id: str, p: dict[str, float], w4: np.ndarray, *, f0_hz: float, gamma_ms: float, tau_ms: float, dt_ms: float = 0.5):
    hb = jnp.full((4,), -44.0, dtype=jnp.float64)
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    wv = jnp.asarray(w4 / np.mean(w4), dtype=jnp.float64)
    w_cg = float(p["w_cort_gain"])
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
                sh_d = sig_sh * (zn if model_id == "M1d_ou_fast_eq_power" else xrn) * wv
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


def _run_c4_equal_power() -> dict[str, Any]:
    v6 = json.loads(V6_PATH.read_text())
    base_fit = v6["block_a_and_b2_obs_factorial"]["factorial_2x3"]["fano__exp"]
    pc = v6["block_c_nonpeeked_slowwave"]
    w4_fit = np.asarray(pc["w4_fitted_on_train"], dtype=np.float64)
    f0_hz = float(pc["models"]["M1c_res_fit"]["params"]["f0_hz"])
    gamma_ms = float(pc["models"]["M1c_res_fit"]["params"]["gamma_ms"])
    sig_res = float(pc["models"]["M1c_res_fit"]["sigma_loc"])
    tau_ms = float(pc["models"]["M1d_ou_fast"]["params"]["tau_ms"])

    # Compute exact matched sigma for M1d_ou_fast to match M1c's 0.5-4.0 Hz shared-drive power
    pwr_res = _inband_drive_power("res", f0_hz=f0_hz, gamma_ms=gamma_ms, tau_ms=tau_ms, sigma=sig_res)
    pwr_ou_unit = _inband_drive_power("ou", f0_hz=f0_hz, gamma_ms=gamma_ms, tau_ms=tau_ms, sigma=1.0)
    sig_ou_eq = float(np.sqrt(pwr_res / max(pwr_ou_unit, 1e-18)))
    pwr_ou_check = _inband_drive_power("ou", f0_hz=f0_hz, gamma_ms=gamma_ms, tau_ms=tau_ms, sigma=sig_ou_eq)
    rel_err = float(abs(pwr_ou_check - pwr_res) / max(pwr_res, 1e-18))

    coh_h = load_bastos_coherence_harmonized()
    freqs = coh_h[0]["freqs_hz"]
    m_sw = (freqs >= 0.5) & (freqs <= 4.0)
    mary_c = [s for s in coh_h if s["animal_id"] == "Mary"]
    jones_c = [s for s in coh_h if s["animal_id"] == "MrJones"]
    ho_c = mary_c[7:] + jones_c[8:]
    ho_ds, ho_d6 = [], []
    for s in ho_c:
        c = s["coh_pair_tf_harm"]
        with np.errstate(all="ignore"):
            ho_ds.append(np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2)) - np.nanmean(c[s["awake_mask"]], axis=(0, 2)))
            ho_d6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1)))
    ho_ds_arr = np.stack(ho_ds)
    ho_mean = np.nanmean(ho_ds_arr, axis=0)
    ho_sw6 = np.nanmean(np.stack(ho_d6), axis=0)

    p = dict(default_heterog_nmm_params())
    p["ec50_ug_ml"] = min(float(base_fit["ec50_mary"]), 8.0)
    p["hill_n"] = float(base_fit["hill_n"])
    p["nmm_lambda_max_add"] = 0.0
    p["g_tonic_max"] = float(base_fit["g_tonic_max"])
    p["w_ee"] = 0.35
    p["w_cort_gain"] = 0.22
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    n_ms, burn_ms, L_est = 20000, 2000, 33.0
    eval_seeds = tuple(range(6201, 6231))  # Same 30 unseen seeds as v6

    def _sim(mid: str, sig: float):
        rn = _make_gen_runner(mid, p, w4_fit, f0_hz=f0_hz, gamma_ms=gamma_ms, tau_ms=tau_ms)
        dspecs, dsw6s, lc6s = [], [], []
        for sd in eval_seeds:
            k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
            ha = np.asarray(rn(0.0, 0.0, jax.random.normal(k1, (n_ms, 2, 4)), jax.random.normal(k2, (n_ms, 2)))[burn_ms:], dtype=np.float64)
            hl = np.asarray(rn(occ_loc, sig, jax.random.normal(k3, (n_ms, 2, 4)), jax.random.normal(k4, (n_ms, 2)))[burn_ms:], dtype=np.float64)
            pa_l, pl_l = [], []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                pa_l.append(_smooth_to_2hz(freqs, np.interp(freqs, f_m, c_a, left=0.0, right=0.0), 2.0))
                pl_l.append(_smooth_to_2hz(freqs, np.interp(freqs, f_m, c_l, left=0.0, right=0.0), 2.0))
            dp = np.stack(pl_l) - np.stack(pa_l)
            dspecs.append(np.mean(dp, axis=0))
            dsw6s.append(np.mean(dp[:, m_sw], axis=1))
            lc6s.append(np.mean(np.stack(pl_l)[:, m_sw], axis=1))
        ds_m = np.mean(np.stack(dspecs), axis=0)
        d6_m = np.mean(np.stack(dsw6s), axis=0)
        l6_m = np.mean(np.stack(lc6s), axis=0)
        return ds_m, d6_m, _tetrad_ratio(l6_m)

    ds_res, d6_res, tet_res = _sim("M1c_res_fit", sig_res)
    ds_ou, d6_ou, tet_ou = _sim("M1d_ou_fast_eq_power", sig_ou_eq)

    rng = np.random.default_rng(6401)
    boot_idx = [rng.integers(0, ho_ds_arr.shape[0], size=ho_ds_arr.shape[0]) for _ in range(2000)]

    def _stats(ds_m, d6_m, tet):
        ib = float(np.sqrt(np.mean((ds_m[m_sw] - ho_mean[m_sw]) ** 2)))
        b = [float(np.sqrt(np.mean((ds_m[m_sw] - np.nanmean(ho_ds_arr[idx][:, m_sw], axis=0)) ** 2))) for idx in boot_idx]
        r_sw = float(np.corrcoef(d6_m, ho_sw6)[0, 1]) if np.std(d6_m) > 1e-8 else 0.0
        return {
            "inband_rmse_seedavg": ib,
            "inband_rmse_session_ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "delta_slow_mean": float(np.mean(d6_m)),
            "tetrad_ratio_loc": tet,
            "r_pair_slow": r_sw,
        }

    st_res = _stats(ds_res, d6_res, tet_res)
    st_ou = _stats(ds_ou, d6_ou, tet_ou)
    diffs = [
        float(np.sqrt(np.mean((ds_res[m_sw] - np.nanmean(ho_ds_arr[idx][:, m_sw], axis=0)) ** 2))
              - np.sqrt(np.mean((ds_ou[m_sw] - np.nanmean(ho_ds_arr[idx][:, m_sw], axis=0)) ** 2)))
        for idx in boot_idx
    ]
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    pt_diff = st_res["inband_rmse_seedavg"] - st_ou["inband_rmse_seedavg"]
    print(
        f"C4 equal power (rel_err={rel_err:.2e}, sig_res={sig_res:.3f}, sig_ou_eq={sig_ou_eq:.3f}):\n"
        f"  M1c_res_fit         : ib={st_res['inband_rmse_seedavg']:.4f} CI={st_res['inband_rmse_session_ci95']} dSW={st_res['delta_slow_mean']:+.4f} tet={tet_res:.2f} r_sw={st_res['r_pair_slow']:+.3f}\n"
        f"  M1d_ou_fast_eq_power: ib={st_ou['inband_rmse_seedavg']:.4f} CI={st_ou['inband_rmse_session_ci95']} dSW={st_ou['delta_slow_mean']:+.4f} tet={tet_ou:.2f} r_sw={st_ou['r_pair_slow']:+.3f}\n"
        f"  M1c - M1d_eq_power  : diff={pt_diff:+.4f} CI95=[{lo:+.4f}, {hi:+.4f}] excl0={bool(lo > 0 or hi < 0)}"
    )
    return {
        "n_eval_seeds": len(eval_seeds),
        "smoothing_fwhm_hz": 2.0,
        "inband_drive_power_res": pwr_res,
        "inband_drive_power_ou_eq": pwr_ou_check,
        "power_match_rel_err": rel_err,
        "sigma_res": sig_res,
        "sigma_ou_eq_power": sig_ou_eq,
        "models": {"M1c_res_fit": st_res, "M1d_ou_fast_eq_power": st_ou},
        "contrast_M1c_minus_M1d_eq_power": {
            "mean_diff": pt_diff,
            "session_boot_ci95": [lo, hi],
            "excludes_zero": bool(lo > 0 or hi < 0),
        },
    }


def main() -> None:
    t0 = time.time()
    b1 = _run_b1_unclamped()
    c4 = _run_c4_equal_power()
    payload = {
        "schema_version": "jaxfne_research.propofol_v6b_b1_unclamped_and_c4.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": "Non-clinical macaque modeling only; NO human clinical claims. Disjoint SUA and coherence sessions.",
        "elapsed_s": float(time.time() - t0),
        "b1_unclamped": b1,
        "c4_equal_inband_power": c4,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
