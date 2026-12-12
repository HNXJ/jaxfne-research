#!/usr/bin/env python3
"""LANSA v2.11:
1. Complex frequency-dependent effective interactions L(omega), Nyquist/resolvent stability margin,
   loop amplitude/phase, and resolvent-predicted vs. realized AdEx collective covariance modes
2. Spectrum-blind biophysical operating-point sweep (C0..C5, n=2 seeds, zero spectral optimization)
3. Controlled 2x2x2 cross-area operator swaps (morphology x Chen2023 abundance x circuit dynamics)
   with exact Shapley attribution and 3x3 cross-area transfer matrix
"""
from __future__ import annotations

import inspect
import json
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import linearized_circuit_realizability as lcr  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_adex_transfer_and_area_residuals import _fit_gain_bounded_m0  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    B_AB,
    B_GM40,
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    _build_allen_mask_9x9,
    _e_layer_masks,
    _score_power_map_full,
)

IN_REALIZ_JSON = ROOT / "results" / "lansa_divergence" / "realizability_audit_and_spiking_transfer_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "complex_L_collective_modes_and_swaps_v1.json"

POP9 = [(lay, ct) for lay in ("S", "M", "D") for ct in ("E", "PV", "SST")]
POP9_INDEX = {k: i for i, k in enumerate(POP9)}


def _measure_open_loop_chi(
    spec: dict[str, Any],
    *,
    no_adapt: bool,
    ext_hz: float,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Measure open-loop AdEx susceptibility chi_c(f) (Hz/nA) for E, PV, SST."""
    dt_ms = 0.2
    duration_s = 5.0
    discard_ms = 1000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)
    n_per_layer = 50
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])

    params = spec["params"]
    if no_adapt:
        params = params._replace(
            a_nS=params.a_nS * 0.0,
            b_pA=params.b_pA * 0.0,
        )

    eph_base = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
    n_eph_ch = int(eph_base["R_eph"].shape[0])
    R_zero = np.zeros_like(eph_base["R_eph"])
    e_zero = np.zeros_like(eph_base["e_op"])

    rng_p = np.random.default_rng(12345 + (100 if no_adapt else 0))
    raw_probe = rng_p.normal(0.0, 1.0, size=n_steps)
    sos = signal.butter(4, 150.0, btype="low", fs=1000.0 / dt_ms, output="sos")
    filt_probe = signal.sosfiltfilt(sos, raw_probe)
    filt_probe = (filt_probe - np.mean(filt_probe)) * (25.0 / max(float(np.std(filt_probe)), 1e-12))
    q_replay = np.zeros((n_steps, n_eph_ch), dtype=np.float32)
    q_replay[:, 0] = filt_probe.astype(np.float32)
    probe_1ms = filt_probe[discard_steps:].reshape(int(round(eval_s * 1000.0)), 5).mean(axis=1)

    lam_vec = np.full(spec["n_total"], ext_hz * (dt_ms / 1000.0), dtype=np.float64)
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    w_zero = np.zeros_like(spec["edge_weight_nS"])

    chi_curves: dict[str, np.ndarray] = {}
    mean_rates: dict[str, float] = {}
    fw_ref: np.ndarray | None = None

    for ct in ("E", "PV", "SST"):
        C_probe = np.zeros((spec["n_total"], n_eph_ch), dtype=np.float32)
        target_mask = np.zeros(spec["n_total"], dtype=bool)
        for lay in em.LAYERS:
            sl = spec["pop_slices"][f"{lay}_{ct}"]
            C_probe[sl, 0] = 1.0
            target_mask[sl] = True

        sim = ec.simulate_adex_with_ephaptic_and_currents(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec["edge_pre"],
            edge_post=spec["edge_post"],
            edge_weight_nS=w_zero,
            edge_receptor=spec["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"],
            receptor_tau_ms=spec["receptor_tau_ms"],
            I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
            ext_targets=spec["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(6000 + seed + hash(ct) % 100),
            sample_e_idx=sample_e_idx,
            shared_ext_frac=0.0,
            R_eph=R_zero,
            C_eph=C_probe,
            e_op=e_zero,
            alpha_eph=1.0,
            q_replay=q_replay,
            record_q=False,
            e_layer_masks=_e_layer_masks(spec),
        )
        sp_eval = sim["spikes"][discard_steps:, target_mask]
        n_tgt = int(np.sum(target_mask))
        rate_1ms = sp_eval.reshape(int(round(eval_s * 1000.0)), 5, n_tgt).sum(axis=(1, 2)) / (float(n_tgt) * 1e-3)
        mr = float(np.mean(rate_1ms))
        mean_rates[ct] = mr
        fw, p_ii = signal.welch(probe_1ms, fs=1000.0, nperseg=512, noverlap=256)
        _, p_ri = signal.csd(rate_1ms - mr, probe_1ms, fs=1000.0, nperseg=512, noverlap=256)
        fw_ref = fw
        chi_curves[ct] = (p_ri / np.maximum(p_ii, 1e-30)) * 1000.0  # Hz/nA

    assert fw_ref is not None
    return fw_ref, chi_curves, mean_rates


def _build_M_syn_9x9(spec: dict[str, Any], w_arm: np.ndarray, receptor_tau_ms: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    nct_all = [""] * spec["n_total"]
    for pname, sl in spec["pop_slices"].items():
        _, ct = pname.split("_")
        for idx in range(sl.start, sl.stop):
            nct_all[idx] = ct
    v_bar = -58.0
    rev_arr = np.asarray(spec["receptor_reversal_mV"], dtype=np.float64)
    tau_rec_arr = np.asarray(receptor_tau_ms, dtype=np.float64) * 1e-3
    pre_arr = spec["edge_pre"]
    post_arr = spec["edge_post"]

    w_sum_pq = np.zeros((9, 9), dtype=np.float64)
    for ei in range(w_arm.size):
        pi = POP9_INDEX[(spec["neuron_layer"][int(post_arr[ei])], nct_all[int(post_arr[ei])])]
        qi = POP9_INDEX[(spec["neuron_layer"][int(pre_arr[ei])], nct_all[int(pre_arr[ei])])]
        w_sum_pq[pi, qi] += float(w_arm[ei])

    M_syn = np.zeros((9, 9), dtype=np.float64)
    tau_by_q = np.zeros(9, dtype=np.float64)
    for pi, (lp, cp) in enumerate(POP9):
        n_p = spec["pop_slices"][f"{lp}_{cp}"].stop - spec["pop_slices"][f"{lp}_{cp}"].start
        for qi, (_, cq) in enumerate(POP9):
            r_idx = em._receptor_for_ctype(cq)
            tau_r = tau_rec_arr[r_idx]
            tau_by_q[qi] = tau_r
            M_syn[pi, qi] = (w_sum_pq[pi, qi] / float(n_p)) * (rev_arr[r_idx] - v_bar) * tau_r * 1e-3
    return M_syn, tau_by_q


def _analyze_complex_L(
    fw: np.ndarray,
    chi_curves: dict[str, np.ndarray],
    M_syn: np.ndarray,
    tau_by_q: np.ndarray,
    mean_rates: dict[str, float],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute Nyquist stability margin, resolvent gain, loop amp/phase, and LR covariance S_I^LR."""
    f_mask = (fw >= 1.0) & (fw <= 150.0)
    f_sub = fw[f_mask]
    eye9 = np.eye(9, dtype=np.complex128)
    d_syn_s = em.DELAY_MS * 1e-3

    sigma_mins, res_norms, det_vals = [], [], []
    S_lr_f = np.zeros((f_sub.size, 9, 9), dtype=np.complex128)
    # Uncorrelated external + shot drive variance proportional to population baseline rates
    s0_diag = np.array([max(mean_rates[cp], 1.0) for _, cp in POP9], dtype=np.float64)
    S0_mat = np.diag(s0_diag)

    idx_20 = int(np.argmin(np.abs(f_sub - 20.0)))
    idx_60 = int(np.argmin(np.abs(f_sub - 60.0)))
    L_20: np.ndarray | None = None
    L_60: np.ndarray | None = None

    for fi, f_hz in enumerate(f_sub):
        f_idx = int(np.flatnonzero(f_mask)[fi])
        chi_p = np.array([chi_curves[cp][f_idx] for _, cp in POP9], dtype=np.complex128)
        h_q = np.exp(-1j * 2.0 * np.pi * f_hz * d_syn_s) / (1.0 + 1j * 2.0 * np.pi * f_hz * tau_by_q)
        K_syn = M_syn * h_q[None, :]
        L_w = chi_p[:, None] * K_syn
        if fi == idx_20:
            L_20 = L_w.copy()
        if fi == idx_60:
            L_60 = L_w.copy()

        ImL = eye9 - L_w
        svals = np.linalg.svd(ImL, compute_uv=False)
        sigma_mins.append(float(svals[-1]))
        R_w = np.linalg.inv(ImL)
        res_norms.append(float(np.linalg.norm(R_w, ord=2)))
        det_vals.append(complex(np.linalg.det(ImL)))

        # Linear-response synaptic current covariance driven by uncorrelated input fluctuations
        T_w = K_syn @ R_w
        S_w = T_w @ S0_mat @ T_w.conj().T
        S_lr_f[fi] = 0.5 * (S_w + S_w.conj().T)

    ab_m = (f_sub >= 10.0) & (f_sub <= 30.0)
    gm_m = (f_sub >= 40.0) & (f_sub <= 100.0)
    idx_min_sig = int(np.argmin(sigma_mins))
    det_arr = np.asarray(det_vals, dtype=np.complex128)
    phases = np.unwrap(np.angle(det_arr))
    winding_turns = float((phases[-1] - phases[0]) / (2.0 * np.pi))

    # Key loop pairs at 20 Hz and 60 Hz
    key_pairs = {
        "D_E->D_PV": (POP9_INDEX[("D", "PV")], POP9_INDEX[("D", "E")]),
        "D_PV->D_E": (POP9_INDEX[("D", "E")], POP9_INDEX[("D", "PV")]),
        "S_E->S_PV": (POP9_INDEX[("S", "PV")], POP9_INDEX[("S", "E")]),
        "M_SST->D_PV": (POP9_INDEX[("D", "PV")], POP9_INDEX[("M", "SST")]),
    }
    pair_amp_phase = {}
    assert L_20 is not None and L_60 is not None
    for pname, (pi, qi) in key_pairs.items():
        pair_amp_phase[pname] = {
            "amp_20Hz": float(abs(L_20[pi, qi])),
            "phase_20Hz_rad": float(np.angle(L_20[pi, qi])),
            "amp_60Hz": float(abs(L_60[pi, qi])),
            "phase_60Hz_rad": float(np.angle(L_60[pi, qi])),
        }

    S_lr_ab = np.mean(S_lr_f[ab_m], axis=0)
    S_lr_gm = np.mean(S_lr_f[gm_m], axis=0)
    summary = {
        "min_sigma_min_I_minus_L": float(sigma_mins[idx_min_sig]),
        "f_min_margin_hz": float(f_sub[idx_min_sig]),
        "peak_resolvent_ab": float(np.max(np.asarray(res_norms)[ab_m])),
        "peak_resolvent_gm40": float(np.max(np.asarray(res_norms)[gm_m])),
        "det_min_mod": float(np.min(np.abs(det_arr))),
        "det_winding_turns_1_150Hz": winding_turns,
        "key_loop_amp_phase": pair_amp_phase,
    }
    return summary, S_lr_ab, S_lr_gm


def _scale_condition_weights(spec: dict[str, Any], cond_name: str) -> np.ndarray:
    w = spec["edge_weight_nS"].copy()
    nlay = spec["neuron_layer"]
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    if cond_name in ("C0_baseline", "C1_no_adaptation", "C2_slow_inh_kinetics"):
        return w
    if cond_name in ("C3_balanced_high_rec", "C4_high_rec_no_adapt"):
        return w * 2.5
    if cond_name == "C5_laminar_asym_biophys":
        for ei in range(w.size):
            lp = nlay[int(pre[ei])]
            lq = nlay[int(post[ei])]
            if lp == "D" and lq == "D":
                w[ei] *= 3.0
            elif lp == "S" and lq == "S":
                w[ei] *= 2.0
        return w
    raise ValueError(f"Unknown cond_name={cond_name!r}")


def _eigen_stats(S: np.ndarray, S_ref: np.ndarray | None = None) -> dict[str, Any]:
    evals, evecs = np.linalg.eigh(0.5 * (S + S.conj().T))
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 0.0)
    U = evecs[:, idx]
    erank, pr = lcr._effective_rank_stats(S)
    out: dict[str, Any] = {
        "top1_var_frac": float(evals[0] / max(float(np.sum(evals)), 1e-30)),
        "top3_var_frac": [float(v / max(float(np.sum(evals)), 1e-30)) for v in evals[:3]],
        "effective_rank": erank,
        "participation_ratio": pr,
    }
    if S_ref is not None:
        er, ur = np.linalg.eigh(0.5 * (S_ref + S_ref.conj().T))
        ir = np.argsort(er)[::-1]
        Ur = ur[:, ir]
        out["u1_overlap_sq"] = float(abs(np.vdot(U[:, 0], Ur[:, 0])) ** 2)
        out["top3_subspace_overlap"] = float(np.sum(np.abs(U[:, :3].conj().T @ Ur[:, :3]) ** 2) / 3.0)
    return out


def _part1_and_part2_biophysical_sweep(
    pop_data: dict[str, dict[str, Any]],
    S_lin_ab_target: np.ndarray,
    S_lin_gm_target: np.ndarray,
) -> dict[str, Any]:
    spec0 = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    print("  Measuring open-loop AdEx susceptibilities (nominal & zero adaptation)...", flush=True)
    fw_nom, chi_nom, rates_nom = _measure_open_loop_chi(spec0, no_adapt=False, ext_hz=1200.0, seed=0)
    fw_noad, chi_noad, rates_noad = _measure_open_loop_chi(spec0, no_adapt=True, ext_hz=900.0, seed=0)

    cond_specs = {
        "C0_baseline": {"no_adapt": False, "rec_tau": (2.0, 5.0, 15.0), "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0}},
        "C1_no_adaptation": {"no_adapt": True, "rec_tau": (2.0, 5.0, 15.0), "ext_hz": {"S": 900.0, "M": 900.0, "D": 900.0}},
        "C2_slow_inh_kinetics": {"no_adapt": False, "rec_tau": (2.0, 8.0, 25.0), "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0}},
        "C3_balanced_high_rec": {"no_adapt": False, "rec_tau": (2.0, 5.0, 15.0), "ext_hz": {"S": 850.0, "M": 850.0, "D": 850.0}},
        "C4_high_rec_no_adapt": {"no_adapt": True, "rec_tau": (2.0, 5.0, 15.0), "ext_hz": {"S": 700.0, "M": 700.0, "D": 700.0}},
        "C5_laminar_asym_biophys": {"no_adapt": False, "rec_tau": (2.0, 5.0, 25.0), "ext_hz": {"S": 1000.0, "M": 1150.0, "D": 850.0}},
    }

    dt_ms = 0.2
    duration_s = 6.0
    discard_ms = 1000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)
    n_per_layer = 50

    results: dict[str, Any] = {}
    for cname, cfg in cond_specs.items():
        print(f"  Running {cname} (n=2 seeds)...", flush=True)
        w0_arm = _scale_condition_weights(spec0, cname)
        M_syn, tau_by_q = _build_M_syn_9x9(spec0, w0_arm, cfg["rec_tau"])
        fw_use = fw_noad if cfg["no_adapt"] else fw_nom
        chi_use = chi_noad if cfg["no_adapt"] else chi_nom
        mr_use = rates_noad if cfg["no_adapt"] else rates_nom
        L_summary, S_lr_ab, S_lr_gm = _analyze_complex_L(fw_use, chi_use, M_syn, tau_by_q, mr_use)

        seed_rows = []
        for seed in (0, 1):
            spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=seed)
            w_arm = _scale_condition_weights(spec, cname)
            params = spec["params"]
            if cfg["no_adapt"]:
                params = params._replace(a_nS=params.a_nS * 0.0, b_pA=params.b_pA * 0.0)
            delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([
                np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
                for lay in em.LAYERS
            ])
            eph_base = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
            lam_vec = np.asarray([cfg["ext_hz"][lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)

            sim = ec.simulate_adex_with_ephaptic_and_currents(
                params,
                n_steps=n_steps,
                dt_ms=dt_ms,
                edge_pre=spec["edge_pre"],
                edge_post=spec["edge_post"],
                edge_weight_nS=w_arm,
                edge_receptor=spec["edge_receptor"],
                edge_delay_steps=delays,
                receptor_reversal_mV=spec["receptor_reversal_mV"],
                receptor_tau_ms=cfg["rec_tau"],
                I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
                ext_targets=spec["ext_targets"],
                ext_lambda=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]),
                ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(9100 + seed),
                sample_e_idx=sample_e_idx,
                shared_ext_frac=0.0,
                R_eph=eph_base["R_eph"],
                C_eph=eph_base["C_eph"],
                e_op=eph_base["e_op"],
                alpha_eph=0.0,
                q_replay=None,
                record_q=False,
                e_layer_masks=_e_layer_masks(spec),
            )
            sp_eval = sim["spikes"][discard_steps:]
            log_errs = []
            for pname, sl in spec["pop_slices"].items():
                lay, ct = pname.split("_")
                r_hz = float(sp_eval[:, sl].sum() / (eval_s * (sl.stop - sl.start)))
                tgt_hz = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
                log_errs.append(abs(float(np.log(max(r_hz, 0.05) / tgt_hz))))

            lfp_res = ec.evaluate_endogenous_lfp_forward(
                sim["I_tot_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=discard_ms, m_eff_extrap=500
            )
            sc = _score_power_map_full(lfp_res["P_endog"])

            arr = np.asarray(sim["I_tot_1ms"][discard_ms:], dtype=np.float64)
            pop_curr = arr.reshape(arr.shape[0], 3, n_per_layer, 3).sum(axis=2).reshape(arr.shape[0], 9).T
            fw_c, _ = signal.welch(pop_curr[0], fs=1000.0, nperseg=512, noverlap=256)
            S_f = np.zeros((fw_c.size, 9, 9), dtype=np.complex128)
            for p in range(9):
                for q in range(p, 9):
                    _, cxy = signal.csd(pop_curr[p], pop_curr[q], fs=1000.0, nperseg=512, noverlap=256)
                    S_f[:, p, q] = cxy
                    S_f[:, q, p] = np.conj(cxy)
            ab_c = (fw_c >= 10.0) & (fw_c <= 30.0)
            gm_c = (fw_c >= 40.0) & (fw_c <= 100.0)
            S_adex_ab = np.mean(S_f[ab_c], axis=0)
            S_adex_gm = np.mean(S_f[gm_c], axis=0)

            st_lr_ab = _eigen_stats(S_adex_ab, S_lr_ab)
            st_tgt_ab = _eigen_stats(S_adex_ab, S_lin_ab_target)
            st_lr_gm = _eigen_stats(S_adex_gm, S_lr_gm)
            seed_rows.append({
                "seed": seed,
                "all_finite": bool(sim["all_finite"]),
                "mean_abs_log_rate_err": float(np.mean(log_errs)),
                "V1_r_ab": sc["r_ab"],
                "V1_r_gm40": sc["r_gm40"],
                "V1_ds_ab": sc["ds_ab"],
                "V1_sd_gm40": sc["sd_gm40"],
                "effective_rank_ab": st_lr_ab["effective_rank"],
                "top1_var_frac_ab": st_lr_ab["top1_var_frac"],
                "effective_rank_gm40": st_lr_gm["effective_rank"],
                "top1_var_frac_gm40": st_lr_gm["top1_var_frac"],
                "u1_overlap_LR_vs_AdEx_ab": st_lr_ab["u1_overlap_sq"],
                "u1_overlap_AdEx_vs_linTarget_ab": st_tgt_ab["u1_overlap_sq"],
                "u1_overlap_LR_vs_AdEx_gm40": st_lr_gm["u1_overlap_sq"],
            })

        def _agg(key: str) -> dict[str, float]:
            vals = np.asarray([r[key] for r in seed_rows], dtype=np.float64)
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}

        results[cname] = {
            "linear_response_L_omega": L_summary,
            "lr_eigen_ab": _eigen_stats(S_lr_ab, S_lin_ab_target),
            "lr_eigen_gm40": _eigen_stats(S_lr_gm, S_lin_gm_target),
            "all_finite": all(r["all_finite"] for r in seed_rows),
            "mean_abs_log_rate_err": _agg("mean_abs_log_rate_err"),
            "V1_r_ab": _agg("V1_r_ab"),
            "V1_r_gm40": _agg("V1_r_gm40"),
            "effective_rank_ab": _agg("effective_rank_ab"),
            "top1_var_frac_ab": _agg("top1_var_frac_ab"),
            "effective_rank_gm40": _agg("effective_rank_gm40"),
            "top1_var_frac_gm40": _agg("top1_var_frac_gm40"),
            "u1_overlap_LR_vs_AdEx_ab": _agg("u1_overlap_LR_vs_AdEx_ab"),
            "u1_overlap_AdEx_vs_linTarget_ab": _agg("u1_overlap_AdEx_vs_linTarget_ab"),
            "seed_runs": seed_rows,
        }
        print(
            f"    {cname}: min_sig={L_summary['min_sigma_min_I_minus_L']:.3f}, res_ab={L_summary['peak_resolvent_ab']:.2f}, "
            f"r_ab={results[cname]['V1_r_ab']['mean']:.3f}, r_gm={results[cname]['V1_r_gm40']['mean']:.3f}, "
            f"top1_ab={results[cname]['top1_var_frac_ab']['mean']:.3f}",
            flush=True,
        )
    return results


def _part3_controlled_operator_swaps(K_bars: dict[str, np.ndarray], allen_mask: np.ndarray) -> dict[str, Any]:
    """2x2x2 controlled operator swaps (Morphology x Chen2023 abundance x Circuit dynamics) & 3x3 matrix."""
    tensor = json.loads(em.MACAQUE_TENSOR_PATH.read_text(encoding="utf-8"))
    area_map = {"V1_macaque": "V1", "V4_IT_macaque": "V4", "dlPFC_macaque": "46d"}
    layer_groups = {"S": ("L2", "L3"), "M": ("L4",), "D": ("L5", "L6")}

    chen_9pop: dict[str, np.ndarray] = {}
    for sgf_name, t_name in area_map.items():
        lays6 = tensor["areas"][t_name]["layers_6"]
        vec = [
            sum(float(lays6[sl]["derived_neuronal_share_of_area"]) * float(lays6[sl]["derived_neuronal_simplex"][ct]) for sl in layer_groups[lay])
            for lay in ("S", "M", "D")
            for ct in ("E", "PV", "SST")
        ]
        arr = np.asarray(vec, dtype=np.float64)
        chen_9pop[sgf_name] = arr / np.sum(arr)

    areas = ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque")
    S_by_area = {
        a: _fit_gain_bounded_m0(K_bars, allen_mask, g_max=2.0, train_areas=(a,), n_restarts=2, seed=20261700 + i)["S_I_full"]
        for i, a in enumerate(areas)
    }

    # 3x3 cross-area transfer matrix (row=K_area, col=S_I_area)
    transfer_3x3: dict[str, Any] = {}
    for ka in areas:
        transfer_3x3[ka] = {}
        for sa in areas:
            P = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_bars[ka], S_by_area[sa], K_bars[ka].conj()).real, 0.0)
            transfer_3x3[ka][sa] = _score_power_map_full(P)

    # 2x2x2 controlled operator swaps for V1 -> target_area
    swaps: dict[str, Any] = {}
    for tgt_area in ("V4_IT_macaque", "dlPFC_macaque"):
        cells_rab: dict[tuple[int, int, int], float] = {}
        cells_rgm: dict[tuple[int, int, int], float] = {}
        ratio_tgt = np.sqrt(np.maximum(chen_9pop[tgt_area], 1e-6) / np.maximum(chen_9pop["V1_macaque"], 1e-6))
        for m in (0, 1):
            K_use = K_bars[tgt_area] if m == 1 else K_bars["V1_macaque"]
            for p in (0, 1):
                w_p = np.outer(ratio_tgt, ratio_tgt)[None, :, :] if p == 1 else np.ones((1, 9, 9), dtype=np.float64)
                for c in (0, 1):
                    S_base = S_by_area[tgt_area] if c == 1 else S_by_area["V1_macaque"]
                    S_use = S_base * w_p
                    P = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_use, S_use, K_use.conj()).real, 0.0)
                    sc = _score_power_map_full(P)
                    cells_rab[(m, p, c)] = sc["r_ab"]
                    cells_rgm[(m, p, c)] = sc["r_gm40"]

        swaps[f"V1_to_{tgt_area}"] = {
            "note": "c=1 uses compensatory area-reoptimized S_I, not unique causal attribution",
            "cells_r_ab": {f"{m}{p}{c}": v for (m, p, c), v in cells_rab.items()},
            "cells_r_gm40": {f"{m}{p}{c}": v for (m, p, c), v in cells_rgm.items()},
            "factorial_shapley_r_ab": sgf.compute_3way_factorial_and_shapley(cells_rab),
            "factorial_shapley_r_gm40": sgf.compute_3way_factorial_and_shapley(cells_rgm),
        }

    sealed_realiz = json.loads(IN_REALIZ_JSON.read_text(encoding="utf-8"))
    preserved_loao = {
        k: v["held_out_eval"]
        for k, v in sealed_realiz["part1b_gain_bounded_linear_circuit_audits"]["leave_one_area_out_holdout_at_G2"].items()
    }
    return {
        "transfer_matrix_3x3_G2": transfer_3x3,
        "controlled_swaps_2x2x2_G2": swaps,
        "preserved_sealed_loao_holdout_G2": preserved_loao,
    }


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    src_hdp = inspect.getsource(ec.train_hdp_with_ephaptic)
    for forbidden in ("PROTO", "r_ab", "r_gm", "welch", "evaluate_blind_spectra"):
        if forbidden in src_hdp:
            raise RuntimeError(f"Anti-leakage violation: {forbidden!r}")

    t0 = time.perf_counter()
    areas = ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque")
    pop_data = {
        area: sgf.draw_heterogeneous_macaque_population(area, CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
        for area in areas
    }
    K_bars = {a: np.mean(np.asarray(pd["K_pop"], dtype=np.complex128), axis=0) for a, pd in pop_data.items()}
    allen_mask = _build_allen_mask_9x9()

    print("[Setup] Fitting reference G_max=0.5 linear circuit target...", flush=True)
    fit_lin = _fit_gain_bounded_m0(K_bars, allen_mask, g_max=0.5, train_areas=("V1_macaque",), n_restarts=2, seed=20261261)
    S_lin_ab_tgt = np.mean(fit_lin["S_I_full"][B_AB], axis=0)
    S_lin_gm_tgt = np.mean(fit_lin["S_I_full"][B_GM40], axis=0)

    print("[Part 1 & 2] Running complex L(omega) + spectrum-blind biophysical sweep (C0..C5)...", flush=True)
    part12 = _part1_and_part2_biophysical_sweep(pop_data, S_lin_ab_tgt, S_lin_gm_tgt)

    print("[Part 3] Running 2x2x2 controlled cross-area operator swaps & Shapley attribution...", flush=True)
    part3 = _part3_controlled_operator_swaps(K_bars, allen_mask)

    res = {
        "schema_version": "lansa_complex_L_collective_modes_and_swaps_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "backend": jax.default_backend(),
        "part1_2_complex_L_and_biophysical_sweep": part12,
        "part3_controlled_cross_area_swaps": part3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
