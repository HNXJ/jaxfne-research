"""Block 3 — Practical, stochastic, heterogeneous, and circuit-level identifiability.

Part 3A: Noise & finite-sampling degradation sweep on the canonical 3-trial battery.
Part 3B: Incomplete observability matrix across 6 measurement modalities (M1..M6).
Part 3C: Exact OU stochastic background noise (R=16 CRN realizations) + N=16 heterogeneous
         population aggregate bias & sensitivity.
Part 3D: Differentiable 2-population adaptive E-I circuit identifiability comparing
         aggregate LFP proxy vs population rates under single tonic vs targeted E/I perturbations.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import jaxfne  # noqa: E402
from jaxfne.analysis.fisher_design import fisher_report, protocol_gain  # noqa: E402
from jomission.biophysics_identifiability import (  # noqa: E402
    DT_MS,
    N_STEPS,
    PARAM_NAMES,
    SIGMA_R_HZ,
    SIGMA_T_MS,
    SIGMA_V_MV,
    THETA_TRUE,
    actual_spike_times_ms,
    clipped_voltage,
    fisher_summary,
    git_head,
    sample_ou_current,
    simulate_adex_exp,
    soft_spike_rate_kernel,
    voltage_sample_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "biophysics" / "biophys_block3_practical_multiscale_v1.json"


def _default_battery() -> dict[str, np.ndarray]:
    """Use Block 2's D_optimal if available on disk, else fallback to (S1_sub, S5_dp, S8_ou)."""
    b2_path = REPO_ROOT / "results" / "biophysics" / "biophys_block2_oed_v1.json"
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    lib = {
        "S1_sub_step": np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0),
        "S2_hyper_step": np.where((t >= 20.0) & (t < 140.0), -100.0, 0.0),
        "S3_supra_step": np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0),
        "S4_ramp": np.where(t >= 15.0, np.clip(380.0 * (t - 15.0) / 185.0, 0.0, 380.0), 0.0),
        "S5_double_pulse": np.where(((t >= 15.0) & (t < 75.0)) | ((t >= 125.0) & (t < 185.0)), 340.0, 0.0),
        "S6_sinusoid": np.where((t >= 15.0) & (t < 185.0), 260.0 + 80.0 * np.sin(2.0 * np.pi * 0.012 * t), 0.0),
        "S7_chirp": np.clip(np.where(t >= 15.0, 180.0 + 1.1 * (t - 15.0) + 45.0 * np.sin(2.0 * np.pi * (0.015 * t + 0.0002 * t * t)), 0.0), -150.0, 400.0),
        "S8_ou_broadband": np.clip(np.asarray(sample_ou_current(N_STEPS, DT_MS, 220.0, 85.0, 10.0, jax.random.PRNGKey(9500))), -150.0, 400.0),
    }
    if b2_path.is_file():
        b2 = json.loads(b2_path.read_text(encoding="utf-8"))
        chosen = b2["named_optima"]["D_optimal"]["protocols"]
        return {nm: lib[nm] for nm in chosen}
    return {nm: lib[nm] for nm in ("S1_sub_step", "S5_double_pulse", "S7_chirp")}


def _part_3a_noise_and_sampling(battery: dict[str, np.ndarray], eta_true: np.ndarray) -> dict[str, Any]:
    theta_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    pnames = list(battery.keys())
    meta = {}
    for nm, curr in battery.items():
        cj = jnp.asarray(curr, dtype=jnp.float64)
        _, _, spk, _ = simulate_adex_exp(theta_j, cj)
        meta[nm] = {"i_jnp": cj, "spk_idx": np.flatnonzero(np.asarray(spk)).astype(np.int32)}

    noise_rows = []
    for sig_v, sig_t in ((0.2, 0.1), (0.5, 0.2), (1.5, 0.5), (3.0, 1.0)):
        obs_l, sig_l = [], []
        for nm in pnames:
            cj = meta[nm]["i_jnp"]; si = meta[nm]["spk_idx"]
            vi = voltage_sample_indices(si, stride=5)
            obs_l.append(lambda e, _c=cj, _v=jnp.asarray(vi): simulate_adex_exp(jnp.exp(e), _c)[0][_v])
            sig_l.append(np.full(vi.size, sig_v))
            if si.size > 0:
                obs_l.append(lambda e, _c=cj, _s=jnp.asarray(si): _s.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), _c)[3][_s])
                sig_l.append(np.full(si.size, sig_t))
        rep = fisher_report(obs_l, eta_true, noise_sigma=np.concatenate(sig_l))
        fs = fisher_summary(rep)
        noise_rows.append({
            "sigma_v_mV": sig_v, "sigma_t_ms": sig_t,
            "rank": fs["rank"], "condition": fs["condition"],
            "max_crlb_pct": max(fs["crlb_rel_pct"]) if fs["crlb_rel_pct"] else None,
            "crlb_pct": dict(zip(PARAM_NAMES, fs["crlb_rel_pct"])) if fs["crlb_rel_pct"] else None,
        })

    samp_rows = []
    for dt_obs in (0.2, 1.0, 2.0, 5.0):
        stride = max(1, int(round(dt_obs / DT_MS)))
        obs_l, sig_l = [], []
        for nm in pnames:
            cj = meta[nm]["i_jnp"]; si = meta[nm]["spk_idx"]
            vi = voltage_sample_indices(si, stride=stride)
            obs_l.append(lambda e, _c=cj, _v=jnp.asarray(vi): simulate_adex_exp(jnp.exp(e), _c)[0][_v])
            sig_l.append(np.full(vi.size, SIGMA_V_MV))
            if si.size > 0:
                obs_l.append(lambda e, _c=cj, _s=jnp.asarray(si): _s.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), _c)[3][_s])
                sig_l.append(np.full(si.size, SIGMA_T_MS))
        rep = fisher_report(obs_l, eta_true, noise_sigma=np.concatenate(sig_l))
        fs = fisher_summary(rep)
        samp_rows.append({
            "dt_obs_ms": dt_obs, "m_obs": fs["m_obs"],
            "rank": fs["rank"], "condition": fs["condition"],
            "max_crlb_pct": max(fs["crlb_rel_pct"]) if fs["crlb_rel_pct"] else None,
            "crlb_pct": dict(zip(PARAM_NAMES, fs["crlb_rel_pct"])) if fs["crlb_rel_pct"] else None,
        })

    return {"protocols": pnames, "noise_sweep": noise_rows, "sampling_sweep": samp_rows}


def _part_3b_modalities(battery: dict[str, np.ndarray], eta_true: np.ndarray) -> dict[str, Any]:
    theta_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    pnames = list(battery.keys())
    meta = {}
    for nm, curr in battery.items():
        cj = jnp.asarray(curr, dtype=jnp.float64)
        _, _, spk, _ = simulate_adex_exp(theta_j, cj)
        meta[nm] = {"i_jnp": cj, "spk_idx": np.flatnonzero(np.asarray(spk)).astype(np.int32)}

    # Ensure we also have a guaranteed passive reference (S1_sub_step) for M6
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_sub_j = jnp.asarray(np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0), dtype=jnp.float64)

    def _rates_obs(e):
        rs = []
        for nm in pnames:
            si = meta[nm]["spk_idx"]
            if si.size >= 2:
                si_j = jnp.asarray(si)
                ts = si_j.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), meta[nm]["i_jnp"])[3][si_j]
                rs.append(1000.0 / jnp.mean(ts[1:] - ts[:-1]))
        return jnp.stack(rs) if rs else jnp.zeros((1,), dtype=jnp.float64)

    def _spikes_obs(e):
        parts = []
        for nm in pnames:
            si = meta[nm]["spk_idx"]
            if si.size > 0:
                si_j = jnp.asarray(si)
                parts.append(si_j.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), meta[nm]["i_jnp"])[3][si_j])
        return jnp.concatenate(parts)

    def _v_clipped_obs(e):
        parts = []
        for nm in pnames:
            v_tr = simulate_adex_exp(jnp.exp(e), meta[nm]["i_jnp"])[0]
            parts.append(clipped_voltage(v_tr)[::5])
        return jnp.concatenate(parts)

    def _full_v_obs(e):
        parts = []
        for nm in pnames:
            si = meta[nm]["spk_idx"]
            vi = jnp.asarray(voltage_sample_indices(si, stride=5))
            parts.append(simulate_adex_exp(jnp.exp(e), meta[nm]["i_jnp"])[0][vi])
        return jnp.concatenate(parts)

    def _agg_fi_adapt_obs(e):
        feats = []
        for nm in pnames:
            si = meta[nm]["spk_idx"]
            if si.size >= 3:
                si_j = jnp.asarray(si)
                ts = si_j.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), meta[nm]["i_jnp"])[3][si_j]
                isis = ts[1:] - ts[:-1]
                feats.extend([1000.0 / jnp.mean(isis), isis[-1] / isis[0]])
            elif si.size == 2:
                si_j = jnp.asarray(si)
                ts = si_j.astype(jnp.float64) * DT_MS + simulate_adex_exp(jnp.exp(e), meta[nm]["i_jnp"])[3][si_j]
                feats.append(1000.0 / jnp.mean(ts[1:] - ts[:-1]))
        # Add passive steady-state & early-rise voltage
        vs = simulate_adex_exp(jnp.exp(e), i_sub_j)[0]
        feats.extend([jnp.mean(vs[500:650]), vs[140] - vs[100]])
        return jnp.stack(feats)

    def _passive_summary_obs(e):
        vs = simulate_adex_exp(jnp.exp(e), i_sub_j)[0]
        return jnp.stack([jnp.mean(vs[500:650]), vs[140] - vs[100]])

    n_sp = int(sum(meta[nm]["spk_idx"].size for nm in pnames))
    n_vc = int(len(pnames) * (N_STEPS // 5))
    n_vf = int(sum(voltage_sample_indices(meta[nm]["spk_idx"], stride=5).size for nm in pnames))

    specs = {
        "M1_rates_only": ([_rates_obs], SIGMA_R_HZ),
        "M2_spike_times_only": ([_spikes_obs], SIGMA_T_MS),
        "M3_voltage_clipped_only": ([_v_clipped_obs], SIGMA_V_MV),
        "M4_voltage_plus_spikes": ([_full_v_obs, _spikes_obs], np.concatenate([np.full(n_vf, SIGMA_V_MV), np.full(n_sp, SIGMA_T_MS)])),
        "M5_agg_fI_and_adapt": ([_agg_fi_adapt_obs], 0.5),
        "M6_spikes_plus_passive": ([_spikes_obs, _passive_summary_obs], np.concatenate([np.full(n_sp, SIGMA_T_MS), np.full(2, SIGMA_V_MV)])),
    }
    res = {}
    for mname, (olist, sig) in specs.items():
        rep = fisher_report(olist, eta_true, noise_sigma=sig)
        fs = fisher_summary(rep)
        res[mname] = {
            "m_obs": fs["m_obs"],
            "rank": fs["rank"],
            "condition": fs["condition"],
            "null_space_dim": fs["null_space_dim"],
            "null_space_vectors": fs["null_space_vectors"],
            "crlb_pct": dict(zip(PARAM_NAMES, fs["crlb_rel_pct"])) if fs["crlb_rel_pct"] else None,
        }
    return res


def _part_3c_stochastic_and_heterogeneity(eta_true: np.ndarray) -> dict[str, Any]:
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_sup = jnp.asarray(np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0), dtype=jnp.float64)
    # Smooth event-aware observable (robust to spike-timing jitter under OU noise)
    def _obs_smooth(eta, ou_trace):
        v_tr, _, _, _ = simulate_adex_exp(jnp.exp(eta), i_sup + ou_trace)
        return jnp.concatenate([
            clipped_voltage(v_tr)[::20],
            soft_spike_rate_kernel(v_tr, dt_ms=DT_MS, stride=25) * 20.0,
        ])

    r_trials = 16
    base_keys = [jax.random.PRNGKey(9601 + i) for i in range(r_trials)]
    stoch_rows = []
    for sig_ou in (0.0, 15.0, 40.0, 80.0):
        if sig_ou == 0.0:
            ou_traces = [jnp.zeros((N_STEPS,), dtype=jnp.float64) for _ in range(r_trials)]
        else:
            ou_traces = [sample_ou_current(N_STEPS, DT_MS, 0.0, sig_ou, 5.0, k) for k in base_keys]
        ys = []
        js = []
        for tr in ou_traces:
            f_tr = lambda e, _tr=tr: _obs_smooth(e, _tr)
            ys.append(np.asarray(f_tr(jnp.asarray(eta_true))))
            js.append(np.asarray(jax.jacfwd(f_tr)(jnp.asarray(eta_true))))
        y_mat = np.asarray(ys)  # (R, m)
        j_mean = np.mean(np.asarray(js), axis=0)  # (m, 6)
        m_dim = int(y_mat.shape[1])
        cov_trial = np.cov(y_mat, rowvar=False) if sig_ou > 0.0 else np.zeros((m_dim, m_dim))
        cov_tot = (SIGMA_V_MV ** 2) * np.eye(m_dim) + cov_trial / r_trials
        # Compute I = J^T Sigma_tot^{-1} J stably via solve
        info = j_mean.T @ np.linalg.solve(cov_tot, j_mean)
        info = 0.5 * (info + info.T)
        eigs = np.linalg.eigvalsh(info)
        lam_min = float(max(eigs[0], 0.0))
        lam_max = float(max(eigs[-1], 0.0))
        cov_est = np.linalg.inv(info) if lam_min > 1e-12 else None
        stoch_rows.append({
            "ou_sigma_pA": sig_ou,
            "r_trials": r_trials,
            "mean_trial_var": float(np.mean(np.diag(cov_trial))),
            "lam_min": lam_min,
            "condition": float(np.sqrt(lam_max / lam_min)) if lam_min > 1e-12 else None,
            "max_crlb_pct": float(np.max(np.sqrt(np.diag(cov_est)) * 100.0)) if cov_est is not None else None,
            "crlb_pct": dict(zip(PARAM_NAMES, (np.sqrt(np.maximum(np.diag(cov_est), 0.0)) * 100.0).tolist())) if cov_est is not None else None,
        })

    # Population heterogeneity (N=16, fit homogeneous single cell to population-aggregate trace)
    n_pop = 16
    rng_h = np.random.default_rng(9650)
    z_mat = rng_h.normal(0.0, 1.0, size=(n_pop, 6))
    het_rows = []
    f_hom = lambda e: _obs_smooth(e, jnp.zeros((N_STEPS,), dtype=jnp.float64))
    @jax.jit
    def vg_h_p(e, ya):
        return jax.value_and_grad(lambda x: 0.5 * jnp.mean(((f_hom(x) - ya) / SIGMA_V_MV) ** 2))(e)
    b6 = [(float(np.log(0.2 * THETA_TRUE[j])), float(np.log(5.0 * THETA_TRUE[j]))) for j in range(6)]
    for cv in (0.0, 0.10, 0.25):
        thetas_pop = THETA_TRUE[None, :] * np.exp(cv * z_mat)
        agg_traces = []
        for k in range(n_pop):
            v_k, _, _, _ = simulate_adex_exp(jnp.asarray(thetas_pop[k]), i_sup)
            agg_traces.append(np.concatenate([
                np.asarray(clipped_voltage(v_k)[::20]),
                np.asarray(soft_spike_rate_kernel(v_k, dt_ms=DT_MS, stride=25) * 20.0),
            ]))
        y_agg = jnp.asarray(np.mean(np.asarray(agg_traces), axis=0), dtype=jnp.float64)
        res = minimize(lambda x, _ya=y_agg: (float(vg_h_p(jnp.asarray(x), _ya)[0]), np.asarray(vg_h_p(jnp.asarray(x), _ya)[1], dtype=np.float64)),
                       eta_true.copy(), method="L-BFGS-B", jac=True, bounds=b6, options={"maxiter": 60, "ftol": 1e-12})
        bias_pct = (np.exp(res.x) - THETA_TRUE) / THETA_TRUE * 100.0
        het_rows.append({
            "cv_theta": cv,
            "n_pop": n_pop,
            "fit_loss": float(res.fun),
            "converged": bool(res.success),
            "max_abs_bias_pct": float(np.max(np.abs(bias_pct))),
            "bias_pct": dict(zip(PARAM_NAMES, bias_pct.tolist())),
        })

    return {"stochastic_ou_sweep": stoch_rows, "heterogeneity_bias_sweep": het_rows}


def _part_3d_circuit_ei() -> dict[str, Any]:
    """2-population adaptive E-I rate circuit: aggregate LFP proxy vs population rates & targeted I pert."""
    names = ("wEE", "wEI", "wIE", "wII", "bE", "tauwE_ms")
    theta_c_true = np.array([1.4, 1.8, 1.6, 0.8, 0.6, 120.0], dtype=np.float64)
    eta_c_true = np.log(theta_c_true)
    dt_c = 1.0
    n_c = 250
    t_c = np.arange(n_c, dtype=np.float64) * dt_c
    tau_e, tau_i = 10.0, 8.0

    def _sim_ei(eta, u_e, u_i):
        wEE, wEI, wIE, wII, bE, tauwE = jnp.exp(eta)
        st0 = (jnp.asarray(0.2, dtype=jnp.float64), jnp.asarray(0.15, dtype=jnp.float64), jnp.asarray(0.05, dtype=jnp.float64))
        def _body(st, ui):
            rE, rI, wE = st
            ue_t, ui_t = ui
            dE = (-rE + jax.nn.softplus(wEE * rE - wEI * rI - wE + ue_t)) * (dt_c / tau_e)
            dI = (-rI + jax.nn.softplus(wIE * rE - wII * rI + ui_t)) * (dt_c / tau_i)
            dw = (-wE + bE * rE) * (dt_c / tauwE)
            sn = (rE + dE, rI + dI, wE + dw)
            # LFP-like synaptic current proxy
            lfp = 1.0 * wEE * sn[0] - 0.8 * wEI * sn[1]
            return sn, (sn[0], sn[1], lfp)
        _, (re_tr, ri_tr, lfp_tr) = jax.lax.scan(_body, st0, (u_e, u_i))
        return re_tr[::5], ri_tr[::5], lfp_tr[::5]

    ue_tonic = jnp.asarray(np.where((t_c >= 20.0) & (t_c < 220.0), 1.2, 0.4), dtype=jnp.float64)
    ui_zero = jnp.full((n_c,), 0.2, dtype=jnp.float64)
    # Targeted E-step + I-step (optogenetic PV-like modulation) + oscillatory chirp
    ue_pert = jnp.asarray(np.where(t_c >= 20.0, 1.0 + 0.5 * np.sin(2.0 * np.pi * (0.01 * t_c + 0.00015 * t_c * t_c)), 0.4), dtype=jnp.float64)
    ui_pert = jnp.asarray(np.where((t_c >= 80.0) & (t_c < 160.0), 1.1, 0.2), dtype=jnp.float64)

    obs_c1 = lambda e: _sim_ei(e, ue_tonic, ui_zero)[2]
    obs_c2 = lambda e: jnp.concatenate([_sim_ei(e, ue_tonic, ui_zero)[0], _sim_ei(e, ue_tonic, ui_zero)[1]])
    obs_c3 = lambda e: jnp.concatenate([_sim_ei(e, ue_tonic, ui_zero)[2], _sim_ei(e, ue_pert, ui_pert)[2]])
    obs_c4 = lambda e: jnp.concatenate([
        _sim_ei(e, ue_tonic, ui_zero)[0], _sim_ei(e, ue_tonic, ui_zero)[1],
        _sim_ei(e, ue_pert, ui_pert)[0], _sim_ei(e, ue_pert, ui_pert)[1],
    ])

    sig_c = 0.02
    reps = {
        "C1_lfp_proxy_single": fisher_report([obs_c1], eta_c_true, noise_sigma=sig_c),
        "C2_rates_single": fisher_report([obs_c2], eta_c_true, noise_sigma=sig_c),
        "C3_lfp_targeted_pert": fisher_report([obs_c3], eta_c_true, noise_sigma=sig_c),
        "C4_rates_targeted_pert": fisher_report([obs_c4], eta_c_true, noise_sigma=sig_c),
    }

    # 5-seed recovery comparison: C1 vs C3 vs C4 (hoisted JIT per protocol)
    bounds_c = [(float(np.log(0.2 * theta_c_true[j])), float(np.log(4.0 * theta_c_true[j]))) for j in range(6)]
    rec_summary = {}
    for cname, fn in (("C1_lfp_proxy_single", obs_c1), ("C3_lfp_targeted_pert", obs_c3), ("C4_rates_targeted_pert", obs_c4)):
        y_clean = np.asarray(fn(jnp.asarray(eta_c_true)))
        vg_c_p = jax.jit(lambda e, _y, _f=fn: jax.value_and_grad(lambda x: 0.5 * jnp.mean(((_f(x) - _y) / sig_c) ** 2))(e))
        errs = []
        for seed in range(9681, 9686):
            rng = np.random.default_rng(seed)
            yn = jnp.asarray(y_clean + rng.normal(0.0, sig_c, y_clean.shape))
            eta0 = eta_c_true + rng.choice([-1.0, 1.0], size=6) * np.log(1.25)
            res = minimize(lambda x, _y=yn, _vg=vg_c_p: (float(_vg(jnp.asarray(x), _y)[0]), np.asarray(_vg(jnp.asarray(x), _y)[1], dtype=np.float64)),
                           eta0, method="L-BFGS-B", jac=True, bounds=bounds_c, options={"maxiter": 100, "ftol": 1e-12})
            errs.append(float(np.mean(np.abs(np.exp(res.x) - theta_c_true) / theta_c_true * 100.0)))
        rec_summary[cname] = {"mean_param_err_pct": float(np.mean(errs)), "max_seed_mean_err_pct": float(np.max(errs))}

    return {
        "param_names": list(names),
        "theta_true": theta_c_true.tolist(),
        "fisher": {k: fisher_summary(r, p=6) for k, r in reps.items()},
        "gain_C1_to_C3": {k: (float(v) if isinstance(v, (int, float)) and np.isfinite(v) else (int(v) if isinstance(v, int) else None)) for k, v in protocol_gain(reps["C1_lfp_proxy_single"], reps["C3_lfp_targeted_pert"]).items()},
        "gain_C1_to_C4": {k: (float(v) if isinstance(v, (int, float)) and np.isfinite(v) else (int(v) if isinstance(v, int) else None)) for k, v in protocol_gain(reps["C1_lfp_proxy_single"], reps["C4_rates_targeted_pert"]).items()},
        "recovery_5seed": rec_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    eta_true = np.log(THETA_TRUE)
    battery = _default_battery()

    p3a = _part_3a_noise_and_sampling(battery, eta_true)
    p3b = _part_3b_modalities(battery, eta_true)
    p3c = _part_3c_stochastic_and_heterogeneity(eta_true)
    p3d = _part_3d_circuit_ei()

    out = {
        "schema": "jaxfne_research.biophys_block3_practical_multiscale.v1",
        "wall_s": round(time.perf_counter() - t0, 3),
        "provenance": {
            "jaxfne_file": str(jaxfne.__file__),
            "jaxfne_git_head": git_head(Path(jaxfne.__file__).resolve().parents[1]),
            "research_git_head": git_head(REPO_ROOT),
            "python": sys.executable,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
        "part_3a_noise_sampling": p3a,
        "part_3b_modalities": p3b,
        "part_3c_stochastic_heterogeneity": p3c,
        "part_3d_circuit_ei": p3d,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} in {out['wall_s']:.2f}s")
    print("Part 3B Modalities:")
    for k, v in p3b.items():
        print(f"  {k:26s} m={v['m_obs']:3d} rank={v['rank']}/6 cond={v['condition']}")
    print("Part 3C OU sweep:")
    for r in p3c["stochastic_ou_sweep"]:
        print(f"  sigma_OU={r['ou_sigma_pA']:4.0f} pA  cond={r['condition']}  max_CRLB={r['max_crlb_pct']}")
    print("Part 3C Heterogeneity:")
    for r in p3c["heterogeneity_bias_sweep"]:
        print(f"  CV={r['cv_theta']:.2f}  max_abs_bias={r['max_abs_bias_pct']:.2f}%  loss={r['fit_loss']:.4f}")
    print("Part 3D Circuit E-I:")
    for k, v in p3d["fisher"].items():
        print(f"  {k:26s} rank={v['rank']}/6 cond={v['condition']}")
    print("  Recovery 5-seed:", p3d["recovery_5seed"])


if __name__ == "__main__":
    main()
