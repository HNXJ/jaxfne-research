"""Block 1 — Qualify the AdEx inverse problem.

1. 1D coordinate slices & Fisher-eigenvector slices comparing fixed-s_idx,
   smooth event-aware (clipped V + multi-scale kernel), and matched event distance.
2. Profile-loss curves L_prof(eta_j) = min_{eta_{-j}} L(eta_j, eta_{-j}) for
   (a_nS, b_pA, tauw_ms, Delta_mV) comparing P2 (subthreshold) vs P4 (multi-protocol).
3. Multi-start recoverability across 4 objectives (dev seeds 9301..9306, +/-10/25/40%).
4. Matched AdEx vs adaptation-ablated EIF (dev seeds 9311..9315) on two independent
   held-out protocols (H1_sine_step, H2_pulse_train).
5. 20-seed Monte Carlo CRLB vs empirical uncertainty calibration (dev seeds 9401..9420).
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
from jaxfne.analysis.fisher_design import fisher_report  # noqa: E402
from jomission.biophysics_identifiability import (  # noqa: E402
    BOUNDS_ADEX_6,
    BOUNDS_EIF_3,
    DT_MS,
    N_STEPS,
    PARAM_NAMES,
    SIGMA_T_MS,
    SIGMA_V_MV,
    THETA_TRUE,
    actual_spike_times_ms,
    clipped_voltage,
    fisher_summary,
    fit_two_stage_hybrid,
    git_head,
    make_smooth_protocol_obs,
    matched_event_distance,
    simulate_adex_exp,
    voltage_sample_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "biophysics" / "biophys_block1_inverse_qual_v1.json"


def _protocols() -> dict[str, np.ndarray]:
    t = np.arange(N_STEPS, dtype=np.float64) * DT_MS
    i_sub = np.where((t >= 20.0) & (t < 140.0), 120.0, 0.0)
    i_sup = np.where((t >= 20.0) & (t < 180.0), 300.0, 0.0)
    chirp = 40.0 * np.sin(2.0 * np.pi * (0.015 * t + 0.0002 * t * t))
    i_ramp = np.where(t >= 15.0, 180.0 + 1.1 * (t - 15.0) + chirp, 0.0)
    i_h1 = np.where((t >= 15.0) & (t < 185.0), 270.0 + 60.0 * np.sin(2.0 * np.pi * t / 55.0), 0.0)
    # Paired bursts with 50 ms recovery gap (probes tau_w directly)
    i_h2 = np.where(((t >= 15.0) & (t < 75.0)) | ((t >= 125.0) & (t < 185.0)), 330.0, 0.0)
    return {"sub": i_sub, "sup": i_sup, "ramp": i_ramp, "H1_sine_step": i_h1, "H2_pulse_train": i_h2}


def _monotonic_basin_width(alphas: np.ndarray, losses: np.ndarray) -> float:
    """Measure contiguous half-width around alpha=0 where loss strictly increases outward."""
    mid = int(np.argmin(np.abs(alphas)))
    left = mid
    while left > 0 and losses[left - 1] >= losses[left] - 1e-12:
        left -= 1
    right = mid
    while right < losses.size - 1 and losses[right + 1] >= losses[right] - 1e-12:
        right += 1
    return float(0.5 * (alphas[right] - alphas[left]))


def _random_perturbation(seed: int, frac: float, dim: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=dim)
    return np.log(THETA_TRUE) + signs * np.log(1.0 + frac)


def main() -> None:
    t0 = time.perf_counter()
    protos = _protocols()
    theta_true_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
    eta_true = np.log(THETA_TRUE)

    # Probe ground-truth P4 & holdout trajectories
    sim_true: dict[str, dict[str, Any]] = {}
    for nm, curr in protos.items():
        cj = jnp.asarray(curr, dtype=jnp.float64)
        v_tr, _, spk_tr, d_tr = simulate_adex_exp(theta_true_j, cj)
        spk_np = np.asarray(spk_tr)
        s_idx = np.flatnonzero(spk_np).astype(np.int32)
        t_spk = actual_spike_times_ms(spk_np, np.asarray(d_tr))
        v_idx = voltage_sample_indices(s_idx, stride=5)
        sim_true[nm] = {
            "i_jnp": cj,
            "v": np.asarray(v_tr),
            "spk_idx": s_idx,
            "t_spk": t_spk,
            "v_idx": v_idx,
        }

    # Exact-index observables for P2 & P4 Fisher + Stage-2 polish
    def obs_p2_exact(eta):
        v_tr, _, _, _ = simulate_adex_exp(jnp.exp(eta), sim_true["sub"]["i_jnp"])
        return v_tr[jnp.asarray(sim_true["sub"]["v_idx"])]

    def _make_exact_pair(nm: str):
        vi = jnp.asarray(sim_true[nm]["v_idx"])
        si = jnp.asarray(sim_true[nm]["spk_idx"])
        ij = sim_true[nm]["i_jnp"]

        def _ov(eta):
            v_tr, _, _, _ = simulate_adex_exp(jnp.exp(eta), ij)
            return v_tr[vi]

        def _ot(eta):
            _, _, _, d_tr = simulate_adex_exp(jnp.exp(eta), ij)
            return si.astype(jnp.float64) * DT_MS + d_tr[si]

        return _ov, _ot

    obs_sup_v, obs_sup_t = _make_exact_pair("sup")
    obs_ramp_v, obs_ramp_t = _make_exact_pair("ramp")

    def _make_exact_pair_eif(nm: str):
        vi = jnp.asarray(sim_true[nm]["v_idx"])
        si = jnp.asarray(sim_true[nm]["spk_idx"])
        ij = sim_true[nm]["i_jnp"]

        def _ov(eta3):
            v_tr, _, _, _ = simulate_adex_exp(jnp.exp(eta3), ij, eif_ablate=True)
            return v_tr[vi]

        def _ot(eta3):
            _, _, _, d_tr = simulate_adex_exp(jnp.exp(eta3), ij, eif_ablate=True)
            return si.astype(jnp.float64) * DT_MS + d_tr[si]

        return _ov, _ot

    obs_p2_eif = lambda eta3: simulate_adex_exp(jnp.exp(eta3), sim_true["sub"]["i_jnp"], eif_ablate=True)[0][jnp.asarray(sim_true["sub"]["v_idx"])]
    obs_sup_v_eif, obs_sup_t_eif = _make_exact_pair_eif("sup")
    obs_ramp_v_eif, obs_ramp_t_eif = _make_exact_pair_eif("ramp")

    # Smooth event-aware observables for P4 (AdEx & EIF)
    sm_sub = make_smooth_protocol_obs(sim_true["sub"]["i_jnp"])
    sm_sup = make_smooth_protocol_obs(sim_true["sup"]["i_jnp"])
    sm_ramp = make_smooth_protocol_obs(sim_true["ramp"]["i_jnp"])
    sm_sub_eif = make_smooth_protocol_obs(sim_true["sub"]["i_jnp"], eif_ablate=True)
    sm_sup_eif = make_smooth_protocol_obs(sim_true["sup"]["i_jnp"], eif_ablate=True)
    sm_ramp_eif = make_smooth_protocol_obs(sim_true["ramp"]["i_jnp"], eif_ablate=True)

    # Fisher matrices for P2 and P4
    sig_p2 = np.full(sim_true["sub"]["v_idx"].size, SIGMA_V_MV)
    sig_p4 = np.concatenate([
        sig_p2,
        np.full(sim_true["sup"]["v_idx"].size, SIGMA_V_MV),
        np.full(sim_true["sup"]["spk_idx"].size, SIGMA_T_MS),
        np.full(sim_true["ramp"]["v_idx"].size, SIGMA_V_MV),
        np.full(sim_true["ramp"]["spk_idx"].size, SIGMA_T_MS),
    ])
    rep_p2 = fisher_report([obs_p2_exact], eta_true, noise_sigma=sig_p2)
    rep_p4 = fisher_report([obs_p2_exact, obs_sup_v, obs_sup_t, obs_ramp_v, obs_ramp_t], eta_true, noise_sigma=sig_p4)
    _, _, vh_p4 = np.linalg.svd(rep_p4.jacobian, full_matrices=False)

    # Clean reference vectors
    y_sub_c = np.asarray(obs_p2_exact(jnp.asarray(eta_true)))
    y_sup_vc = np.asarray(obs_sup_v(jnp.asarray(eta_true)))
    y_sup_tc = np.asarray(obs_sup_t(jnp.asarray(eta_true)))
    y_ramp_vc = np.asarray(obs_ramp_v(jnp.asarray(eta_true)))
    y_ramp_tc = np.asarray(obs_ramp_t(jnp.asarray(eta_true)))
    y_sm_c = np.concatenate([
        np.asarray(sm_sub(jnp.asarray(eta_true))),
        np.asarray(sm_sup(jnp.asarray(eta_true))),
        np.asarray(sm_ramp(jnp.asarray(eta_true))),
    ])

    def _p4_exact_loss_fn(ys):
        ys_sub, ys_sv, ys_st, ys_rv, ys_rt = [jnp.asarray(a, dtype=jnp.float64) for a in ys]
        def _loss(eta):
            rs = [
                (obs_p2_exact(eta) - ys_sub) / SIGMA_V_MV,
                (obs_sup_v(eta) - ys_sv) / SIGMA_V_MV,
                (obs_sup_t(eta) - ys_st) / SIGMA_T_MS,
                (obs_ramp_v(eta) - ys_rv) / SIGMA_V_MV,
                (obs_ramp_t(eta) - ys_rt) / SIGMA_T_MS,
            ]
            return 0.5 * jnp.mean(jnp.concatenate(rs) ** 2)
        return _loss

    def _p4_smooth_loss_fn(y_sm_target):
        yt = jnp.asarray(y_sm_target, dtype=jnp.float64)
        def _loss(eta):
            yp = jnp.concatenate([sm_sub(eta), sm_sup(eta), sm_ramp(eta)])
            return 0.5 * jnp.mean(((yp - yt) / SIGMA_V_MV) ** 2)
        return _loss

    @jax.jit
    def _sim_p4_all(eta):
        th = jnp.exp(eta)
        out_l = []
        for nm in ("sub", "sup", "ramp"):
            v_tr, _, spk_tr, d_tr = simulate_adex_exp(th, sim_true[nm]["i_jnp"])
            out_l.append((clipped_voltage(v_tr)[::5], spk_tr, d_tr))
        return out_l

    def _p4_matched_wass_loss(eta_np: np.ndarray, ys_targets: dict[str, Any]) -> float:
        outs = _sim_p4_all(jnp.asarray(eta_np, dtype=jnp.float64))
        total = 0.0
        for nm, (vc_p, spk_tr, d_tr) in zip(("sub", "sup", "ramp"), outs):
            vc_t = ys_targets[nm]["v_clip"]
            total += float(np.mean(((np.asarray(vc_p) - vc_t) / SIGMA_V_MV) ** 2))
            tp = actual_spike_times_ms(np.asarray(spk_tr), np.asarray(d_tr))
            td = matched_event_distance(tp, ys_targets[nm]["t_spk"])
            total += float((td / SIGMA_T_MS) ** 2)
        return 0.5 * total

    # Hoisted JIT value_and_grad functions taking targets as arguments (compiled ONCE each!)
    @jax.jit
    def adex_sm_vg_p(eta, yt):
        def _l(e):
            yp = jnp.concatenate([sm_sub(e), sm_sup(e), sm_ramp(e)])
            return 0.5 * jnp.mean(((yp - yt) / SIGMA_V_MV) ** 2)
        return jax.value_and_grad(_l)(eta)

    @jax.jit
    def adex_ex_vg_p(eta, ys_sub, ys_sv, ys_st, ys_rv, ys_rt):
        def _l(e):
            rs = [
                (obs_p2_exact(e) - ys_sub) / SIGMA_V_MV,
                (obs_sup_v(e) - ys_sv) / SIGMA_V_MV,
                (obs_sup_t(e) - ys_st) / SIGMA_T_MS,
                (obs_ramp_v(e) - ys_rv) / SIGMA_V_MV,
                (obs_ramp_t(e) - ys_rt) / SIGMA_T_MS,
            ]
            return 0.5 * jnp.mean(jnp.concatenate(rs) ** 2)
        return jax.value_and_grad(_l)(eta)

    @jax.jit
    def eif_sm_vg_p(e3, yt):
        def _l(e):
            yp = jnp.concatenate([sm_sub_eif(e), sm_sup_eif(e), sm_ramp_eif(e)])
            return 0.5 * jnp.mean(((yp - yt) / SIGMA_V_MV) ** 2)
        return jax.value_and_grad(_l)(e3)

    @jax.jit
    def eif_ex_vg_p(e3, ys_sub, ys_sv, ys_st, ys_rv, ys_rt):
        def _l(e):
            rs = [
                (obs_p2_eif(e) - ys_sub) / SIGMA_V_MV,
                (obs_sup_v_eif(e) - ys_sv) / SIGMA_V_MV,
                (obs_sup_t_eif(e) - ys_st) / SIGMA_T_MS,
                (obs_ramp_v_eif(e) - ys_rv) / SIGMA_V_MV,
                (obs_ramp_t_eif(e) - ys_rt) / SIGMA_T_MS,
            ]
            return 0.5 * jnp.mean(jnp.concatenate(rs) ** 2)
        return jax.value_and_grad(_l)(e3)

    # Hoisted JIT spike-count helper (compiled once per model)
    @jax.jit
    def _adex_counts(eta):
        th = jnp.exp(eta)
        return jnp.stack([
            jnp.sum(simulate_adex_exp(th, sim_true[nm]["i_jnp"])[2].astype(jnp.int32))
            for nm in ("sub", "sup", "ramp")
        ])

    @jax.jit
    def _eif_counts(e3):
        th = jnp.exp(e3)
        return jnp.stack([
            jnp.sum(simulate_adex_exp(th, sim_true[nm]["i_jnp"], eif_ablate=True)[2].astype(jnp.int32))
            for nm in ("sub", "sup", "ramp")
        ])

    target_counts = np.array([sim_true[nm]["spk_idx"].size for nm in ("sub", "sup", "ramp")], dtype=np.int32)

    def _spike_count_match(eta_np: np.ndarray) -> bool:
        return bool(np.array_equal(np.asarray(_adex_counts(jnp.asarray(eta_np, dtype=jnp.float64))), target_counts))

    def _eif_match(e3_np: np.ndarray) -> bool:
        return bool(np.array_equal(np.asarray(_eif_counts(jnp.asarray(e3_np, dtype=jnp.float64))), target_counts))

    clean_ys_targets = {
        nm: {"v_clip": np.asarray(clipped_voltage(jnp.asarray(sim_true[nm]["v"])))[::5], "t_spk": sim_true[nm]["t_spk"]}
        for nm in ("sub", "sup", "ramp")
    }
    clean_ys_j = tuple(jnp.asarray(a, dtype=jnp.float64) for a in (y_sub_c, y_sup_vc, y_sup_tc, y_ramp_vc, y_ramp_tc))
    y_sm_cj = jnp.asarray(y_sm_c, dtype=jnp.float64)
    clean_exact_loss = lambda e: adex_ex_vg_p(e, *clean_ys_j)[0]
    clean_smooth_loss = lambda e: adex_sm_vg_p(e, y_sm_cj)[0]
    fix_vg = lambda e: adex_ex_vg_p(e, *clean_ys_j)
    sm_vg = lambda e: adex_sm_vg_p(e, y_sm_cj)

    # --- 1. 1D Coordinate & Fisher-Eigenvector Slices ---
    alphas = np.linspace(-0.45, 0.45, 37)
    slices: dict[str, Any] = {}
    directions: list[tuple[str, np.ndarray]] = []
    for j, pname in enumerate(PARAM_NAMES):
        e = np.zeros(6, dtype=np.float64); e[j] = 1.0
        directions.append((f"param_{pname}", e))
    directions.append(("fisher_stiff_v0", vh_p4[0]))
    directions.append(("fisher_sloppy_v5", vh_p4[-1]))

    for dname, dvec in directions:
        l_fix, l_sm, l_ws, n_spk_tot = [], [], [], []
        for a in alphas:
            eta_a = eta_true + float(a) * dvec
            l_fix.append(float(clean_exact_loss(jnp.asarray(eta_a))))
            l_sm.append(float(clean_smooth_loss(jnp.asarray(eta_a))))
            l_ws.append(float(_p4_matched_wass_loss(eta_a, clean_ys_targets)))
            n_spk_tot.append(int(np.sum(np.asarray(_adex_counts(jnp.asarray(eta_a))))))
        lf = np.asarray(l_fix); ls = np.asarray(l_sm); lw = np.asarray(l_ws)
        slices[dname] = {
            "alphas": alphas.tolist(),
            "fixed_idx_loss": l_fix,
            "smooth_vr_loss": l_sm,
            "matched_wass_loss": l_ws,
            "total_spikes": n_spk_tot,
            "max_jump_fixed_idx": float(np.max(np.abs(np.diff(lf)))),
            "max_jump_smooth_vr": float(np.max(np.abs(np.diff(ls)))),
            "max_jump_matched_wass": float(np.max(np.abs(np.diff(lw)))),
            "basin_width_fixed_idx": _monotonic_basin_width(alphas, lf),
            "basin_width_smooth_vr": _monotonic_basin_width(alphas, ls),
            "basin_width_matched_wass": _monotonic_basin_width(alphas, lw),
        }

    # --- 2. True Profile-Loss Curves (P2 vs P4) ---
    prof_offsets = np.linspace(-0.30, 0.30, 7)
    profiles: dict[str, Any] = {}
    p2_clean_loss = jax.jit(lambda e: 0.5 * jnp.mean(((obs_p2_exact(e) - jnp.asarray(y_sub_c)) / SIGMA_V_MV) ** 2))
    p2_vg = jax.jit(jax.value_and_grad(p2_clean_loss))
    p4_sm_vg = jax.jit(jax.value_and_grad(clean_smooth_loss))

    for pname in ("a_nS", "b_pA", "tauw_ms", "Delta_mV"):
        j_fix = PARAM_NAMES.index(pname)
        p2_vals, p4_vals = [], []
        for off in prof_offsets:
            b_prof = list(BOUNDS_ADEX_6)
            fixed_val = float(eta_true[j_fix] + off)
            b_prof[j_fix] = (fixed_val, fixed_val)
            x0 = eta_true.copy(); x0[j_fix] = fixed_val
            r2 = minimize(lambda x: (float(p2_vg(jnp.asarray(x))[0]), np.asarray(p2_vg(jnp.asarray(x))[1], dtype=np.float64)),
                          x0, method="L-BFGS-B", jac=True, bounds=b_prof, options={"maxiter": 40, "ftol": 1e-12})
            r4 = minimize(lambda x: (float(p4_sm_vg(jnp.asarray(x))[0]), np.asarray(p4_sm_vg(jnp.asarray(x))[1], dtype=np.float64)),
                          x0, method="L-BFGS-B", jac=True, bounds=b_prof, options={"maxiter": 40, "ftol": 1e-12})
            p2_vals.append(float(r2.fun))
            p4_vals.append(float(r4.fun))
        profiles[pname] = {
            "eta_offsets": prof_offsets.tolist(),
            "p2_subthreshold_profile_loss": p2_vals,
            "p4_smooth_profile_loss": p4_vals,
            "p2_profile_range": float(np.max(p2_vals) - np.min(p2_vals)),
            "p4_profile_range": float(np.max(p4_vals) - np.min(p4_vals)),
        }

    # --- 3. Multi-Start Global vs Local Recoverability (6 seeds: 9301..9306) ---
    ms_configs = [(9301, 0.10), (9302, 0.10), (9303, 0.25), (9304, 0.25), (9305, 0.40), (9306, 0.40)]
    multistart_rows = []

    for seed, frac in ms_configs:
        eta0 = _random_perturbation(seed, frac)
        row: dict[str, Any] = {"seed": seed, "perturbation_frac": frac}

        # O_fixed_idx
        t_s = time.perf_counter()
        rf = minimize(lambda x: (float(fix_vg(jnp.asarray(x))[0]), np.asarray(fix_vg(jnp.asarray(x))[1], dtype=np.float64)),
                      eta0, method="L-BFGS-B", jac=True, bounds=BOUNDS_ADEX_6, options={"maxiter": 100, "ftol": 1e-12})
        row["O_fixed_idx"] = {
            "max_rel_err_pct": float(np.max(np.abs(np.exp(rf.x) - THETA_TRUE) / THETA_TRUE * 100.0)),
            "median_rel_err_pct": float(np.median(np.abs(np.exp(rf.x) - THETA_TRUE) / THETA_TRUE * 100.0)),
            "loss": float(rf.fun), "converged": bool(rf.success), "nit": int(rf.nit), "nfev": int(rf.nfev),
            "wall_s": round(time.perf_counter() - t_s, 3), "message": str(rf.message),
        }

        # O_vr_kernel
        t_s = time.perf_counter()
        rs = minimize(lambda x: (float(sm_vg(jnp.asarray(x))[0]), np.asarray(sm_vg(jnp.asarray(x))[1], dtype=np.float64)),
                      eta0, method="L-BFGS-B", jac=True, bounds=BOUNDS_ADEX_6, options={"maxiter": 100, "ftol": 1e-12})
        row["O_vr_kernel"] = {
            "max_rel_err_pct": float(np.max(np.abs(np.exp(rs.x) - THETA_TRUE) / THETA_TRUE * 100.0)),
            "median_rel_err_pct": float(np.median(np.abs(np.exp(rs.x) - THETA_TRUE) / THETA_TRUE * 100.0)),
            "loss": float(rs.fun), "converged": bool(rs.success), "nit": int(rs.nit), "nfev": int(rs.nfev),
            "wall_s": round(time.perf_counter() - t_s, 3), "message": str(rs.message),
        }

        # O_matched_wass (Powell derivative-free, bounded budget)
        t_s = time.perf_counter()
        rw = minimize(lambda x: _p4_matched_wass_loss(x, clean_ys_targets), eta0, method="Powell",
                      bounds=BOUNDS_ADEX_6, options={"maxfev": 250, "ftol": 1e-6})
        row["O_matched_wass"] = {
            "max_rel_err_pct": float(np.max(np.abs(np.exp(rw.x) - THETA_TRUE) / THETA_TRUE * 100.0)),
            "median_rel_err_pct": float(np.median(np.abs(np.exp(rw.x) - THETA_TRUE) / THETA_TRUE * 100.0)),
            "loss": float(rw.fun), "converged": bool(rw.success), "nit": int(rw.nit), "nfev": int(rw.nfev),
            "wall_s": round(time.perf_counter() - t_s, 3), "message": str(rw.message),
        }

        # O_hybrid_2stage
        t_s = time.perf_counter()
        rh = fit_two_stage_hybrid(eta0, BOUNDS_ADEX_6, sm_vg, fix_vg, _spike_count_match, pre_jitted_vg=True)
        row["O_hybrid_2stage"] = {
            "max_rel_err_pct": float(np.max(np.abs(rh["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0)),
            "median_rel_err_pct": float(np.median(np.abs(rh["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0)),
            "stage1_loss": rh["stage1_loss"], "stage1_converged": rh["stage1_converged"],
            "stage2_activated": rh["stage2_activated"], "stage2_converged": rh["stage2_converged"],
            "exact_loss_final": rh["exact_loss_final"], "nfev_total": rh["nfev_total"],
            "wall_s": round(time.perf_counter() - t_s, 3), "stage2_message": rh["stage2_message"],
        }
        multistart_rows.append(row)

    # --- 4. Matched AdEx vs EIF (5 dev seeds: 9311..9315, 2 independent holdouts) ---
    def _eval_holdouts(theta_vec: np.ndarray, *, eif_ablate: bool = False) -> dict[str, Any]:
        res = {}
        for hnm in ("H1_sine_step", "H2_pulse_train"):
            v_p, _, spk_p, d_p = simulate_adex_exp(jnp.asarray(theta_vec, dtype=jnp.float64), sim_true[hnm]["i_jnp"], eif_ablate=eif_ablate)
            vi = sim_true[hnm]["v_idx"]
            v_rmse = float(np.sqrt(np.mean((np.asarray(v_p)[vi] - sim_true[hnm]["v"][vi]) ** 2)))
            tp = actual_spike_times_ms(np.asarray(spk_p), np.asarray(d_p))
            to = sim_true[hnm]["t_spk"]
            n_m = min(int(tp.size), int(to.size))
            t_rmse = float(np.sqrt(np.mean((tp[:n_m] - to[:n_m]) ** 2))) if n_m > 0 else None
            res[hnm] = {
                "v_rmse_mV": v_rmse,
                "t_spk_rmse_ms": t_rmse,
                "n_spk_pred": int(tp.size),
                "n_spk_true": int(to.size),
                "matched_dist_ms": matched_event_distance(tp, to),
            }
        return res

    eif_cmp_rows = []
    n_obs_sm = int(y_sm_c.size)
    for seed in range(9311, 9316):
        rng = np.random.default_rng(seed)
        ys_sub = y_sub_c + rng.normal(0.0, SIGMA_V_MV, y_sub_c.shape)
        ys_sv = y_sup_vc + rng.normal(0.0, SIGMA_V_MV, y_sup_vc.shape)
        ys_st = y_sup_tc + rng.normal(0.0, SIGMA_T_MS, y_sup_tc.shape)
        ys_rv = y_ramp_vc + rng.normal(0.0, SIGMA_V_MV, y_ramp_vc.shape)
        ys_rt = y_ramp_tc + rng.normal(0.0, SIGMA_T_MS, y_ramp_tc.shape)
        y_sm_n = y_sm_c + rng.normal(0.0, SIGMA_V_MV, y_sm_c.shape)

        eta0_6 = _random_perturbation(seed, 0.20, dim=6)
        eta0_3 = np.array([eta0_6[0], eta0_6[1], eta0_6[5]], dtype=np.float64)

        ys_j = tuple(jnp.asarray(a, dtype=jnp.float64) for a in (ys_sub, ys_sv, ys_st, ys_rv, ys_rt))
        yt_j = jnp.asarray(y_sm_n, dtype=jnp.float64)

        r_adex = fit_two_stage_hybrid(
            eta0_6, BOUNDS_ADEX_6,
            lambda e, _yt=yt_j: adex_sm_vg_p(e, _yt),
            lambda e, _ys=ys_j: adex_ex_vg_p(e, *_ys),
            _spike_count_match,
            pre_jitted_vg=True,
        )
        r_eif = fit_two_stage_hybrid(
            eta0_3, BOUNDS_EIF_3,
            lambda e, _yt=yt_j: eif_sm_vg_p(e, _yt),
            lambda e, _ys=ys_j: eif_ex_vg_p(e, *_ys),
            _eif_match,
            pre_jitted_vg=True,
        )

        # AIC / BIC on smooth standardized residual loss (2 * loss * n_obs = chi^2)
        chi2_adex = 2.0 * r_adex["stage1_loss"] * n_obs_sm
        chi2_eif = 2.0 * r_eif["stage1_loss"] * n_obs_sm
        eif_cmp_rows.append({
            "seed": seed,
            "adex": {
                "stage1_loss": r_adex["stage1_loss"], "stage2_activated": r_adex["stage2_activated"],
                "aic": float(chi2_adex + 2 * 6), "bic": float(chi2_adex + 6 * np.log(n_obs_sm)),
                "max_rel_err_pct": float(np.max(np.abs(r_adex["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0)),
                "holdouts": _eval_holdouts(r_adex["theta_hat"], eif_ablate=False),
            },
            "eif": {
                "stage1_loss": r_eif["stage1_loss"], "stage2_activated": r_eif["stage2_activated"],
                "aic": float(chi2_eif + 2 * 3), "bic": float(chi2_eif + 3 * np.log(n_obs_sm)),
                "holdouts": _eval_holdouts(r_eif["theta_hat"], eif_ablate=True),
            },
        })

    # --- 5. 20-Seed Monte Carlo CRLB Calibration (dev seeds 9401..9420, +/-15%) ---
    mc_eta_hats = []
    mc_s1_conv = 0
    mc_s2_act = 0
    mc_s2_conv = 0
    mc_rows = []
    for seed in range(9401, 9421):
        rng = np.random.default_rng(seed)
        ys_sub = y_sub_c + rng.normal(0.0, SIGMA_V_MV, y_sub_c.shape)
        ys_sv = y_sup_vc + rng.normal(0.0, SIGMA_V_MV, y_sup_vc.shape)
        ys_st = y_sup_tc + rng.normal(0.0, SIGMA_T_MS, y_sup_tc.shape)
        ys_rv = y_ramp_vc + rng.normal(0.0, SIGMA_V_MV, y_ramp_vc.shape)
        ys_rt = y_ramp_tc + rng.normal(0.0, SIGMA_T_MS, y_ramp_tc.shape)
        y_sm_n = y_sm_c + rng.normal(0.0, SIGMA_V_MV, y_sm_c.shape)
        ys_j = tuple(jnp.asarray(a, dtype=jnp.float64) for a in (ys_sub, ys_sv, ys_st, ys_rv, ys_rt))
        yt_j = jnp.asarray(y_sm_n, dtype=jnp.float64)
        eta0 = _random_perturbation(seed, 0.15, dim=6)
        r = fit_two_stage_hybrid(
            eta0, BOUNDS_ADEX_6,
            lambda e, _yt=yt_j: adex_sm_vg_p(e, _yt),
            lambda e, _ys=ys_j: adex_ex_vg_p(e, *_ys),
            _spike_count_match,
            pre_jitted_vg=True,
        )
        mc_eta_hats.append(r["eta_hat"])
        mc_s1_conv += int(r["stage1_converged"])
        mc_s2_act += int(r["stage2_activated"])
        mc_s2_conv += int(r["stage2_converged"])
        mc_rows.append({
            "seed": seed,
            "max_rel_err_pct": float(np.max(np.abs(r["theta_hat"] - THETA_TRUE) / THETA_TRUE * 100.0)),
            "stage1_converged": r["stage1_converged"],
            "stage2_activated": r["stage2_activated"],
            "stage2_converged": r["stage2_converged"],
            "exact_loss_final": r["exact_loss_final"],
        })

    mc_mat = np.asarray(mc_eta_hats)  # (20, 6)
    p4_fsum = fisher_summary(rep_p4)
    crlb_pct = np.asarray(p4_fsum["crlb_rel_pct"], dtype=np.float64)
    emp_bias_pct = (np.mean(mc_mat - eta_true[None, :], axis=0) * 100.0)
    emp_sd_pct = (np.std(mc_mat, axis=0, ddof=1) * 100.0)
    emp_rmse_pct = (np.sqrt(np.mean((mc_mat - eta_true[None, :]) ** 2, axis=0)) * 100.0)

    out = {
        "schema": "jaxfne_research.biophys_block1_inverse_qual.v1",
        "wall_s": round(time.perf_counter() - t0, 3),
        "provenance": {
            "jaxfne_file": str(jaxfne.__file__),
            "jaxfne_git_head": git_head(Path(jaxfne.__file__).resolve().parents[1]),
            "research_git_head": git_head(REPO_ROOT),
            "python": sys.executable,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
        "fisher_p2": fisher_summary(rep_p2),
        "fisher_p4": p4_fsum,
        "slices": slices,
        "profile_loss": profiles,
        "multistart_comparison": multistart_rows,
        "adex_vs_eif_matched": {
            "rows": eif_cmp_rows,
            "summary": {
                "adex_mean_h1_v_rmse_mV": float(np.mean([r["adex"]["holdouts"]["H1_sine_step"]["v_rmse_mV"] for r in eif_cmp_rows])),
                "eif_mean_h1_v_rmse_mV": float(np.mean([r["eif"]["holdouts"]["H1_sine_step"]["v_rmse_mV"] for r in eif_cmp_rows])),
                "adex_mean_h2_v_rmse_mV": float(np.mean([r["adex"]["holdouts"]["H2_pulse_train"]["v_rmse_mV"] for r in eif_cmp_rows])),
                "eif_mean_h2_v_rmse_mV": float(np.mean([r["eif"]["holdouts"]["H2_pulse_train"]["v_rmse_mV"] for r in eif_cmp_rows])),
                "adex_mean_h2_matched_dist_ms": float(np.mean([r["adex"]["holdouts"]["H2_pulse_train"]["matched_dist_ms"] for r in eif_cmp_rows])),
                "eif_mean_h2_matched_dist_ms": float(np.mean([r["eif"]["holdouts"]["H2_pulse_train"]["matched_dist_ms"] for r in eif_cmp_rows])),
                "adex_mean_aic": float(np.mean([r["adex"]["aic"] for r in eif_cmp_rows])),
                "eif_mean_aic": float(np.mean([r["eif"]["aic"] for r in eif_cmp_rows])),
            },
        },
        "crlb_calibration_20seed": {
            "seeds": list(range(9401, 9421)),
            "stage1_converged_count": int(mc_s1_conv),
            "stage2_activated_count": int(mc_s2_act),
            "stage2_converged_count": int(mc_s2_conv),
            "per_param": {
                pname: {
                    "crlb_pct": float(crlb_pct[j]),
                    "emp_sd_pct": float(emp_sd_pct[j]),
                    "emp_bias_pct": float(emp_bias_pct[j]),
                    "emp_rmse_pct": float(emp_rmse_pct[j]),
                    "sd_over_crlb": float(emp_sd_pct[j] / max(crlb_pct[j], 1e-12)),
                }
                for j, pname in enumerate(PARAM_NAMES)
            },
            "rows": mc_rows,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} in {out['wall_s']:.2f}s")
    print(f"jaxfne={out['provenance']['jaxfne_file']} ({out['provenance']['jaxfne_git_head'][:8]})")
    print(f"CRLB 20-seed: s1_conv={mc_s1_conv}/20, s2_act={mc_s2_act}/20, s2_conv={mc_s2_conv}/20")
    for pname, d in out["crlb_calibration_20seed"]["per_param"].items():
        print(f"  {pname:10s} CRLB={d['crlb_pct']:6.2f}%  emp_SD={d['emp_sd_pct']:6.2f}%  bias={d['emp_bias_pct']:+6.2f}%  ratio={d['sd_over_crlb']:.2f}")
    s = out["adex_vs_eif_matched"]["summary"]
    print(f"AdEx vs EIF H2: v_rmse={s['adex_mean_h2_v_rmse_mV']:.3f} vs {s['eif_mean_h2_v_rmse_mV']:.3f} mV | dist={s['adex_mean_h2_matched_dist_ms']:.3f} vs {s['eif_mean_h2_matched_dist_ms']:.3f} ms | AIC={s['adex_mean_aic']:.1f} vs {s['eif_mean_aic']:.1f}")


if __name__ == "__main__":
    main()
