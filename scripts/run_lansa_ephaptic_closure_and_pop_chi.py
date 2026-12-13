#!/usr/bin/env python3
"""LANSA Priorities 1, 2 & 3:
1. Physical closure of linear-spiking ephaptic discrepancy (root-cause audit of v2.12,
   corrected spiking AdEx MS4 physical closure sweep alpha in [0..500] with mV & ratio
   readouts and spike-level divergence, dimensionally matched linear ephaptic closure via
   eph1 operators, and acute removal vs. matched generic perturbation control).
2. Population-specific measured complex susceptibilities chi_pop(omega) across all 9
   populations at exact operating DC currents + direct closed-loop 9x9 response G_cl(omega)
   for MS0, MS1, MS3, MS4, and mode reconstruction comparing uniform chi_nom vs. chi_pop.
"""
from __future__ import annotations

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
from jomission.laminar import eph1  # noqa: E402
from jomission.laminar import linearized_circuit_realizability as lcr  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_adex_transfer_and_area_residuals import _fit_gain_bounded_m0  # noqa: E402
from run_lansa_complex_L_and_operator_swaps import (  # noqa: E402
    POP9,
    POP9_INDEX,
    _analyze_complex_L,
    _build_M_syn_9x9,
    _eigen_stats,
    _measure_open_loop_chi,
)
from run_lansa_mode_selective_and_ephaptic_sweep import (  # noqa: E402
    _apply_structured_adaptation,
    _build_linear_ephaptic_operator,
    _eval_linear_with_ephaptic,
    _mode_loading_ratios,
    _reoptimize_linear_with_ephaptic,
    _scale_ms_weights,
)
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "ephaptic_physical_closure_and_pop_chi_v1.json"


def _make_9_independent_probes(n_steps: int, dt_ms: float, sigma_pA: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate 9 mutually independent 4th-order Butterworth (150 Hz) broadband probes."""
    rng = np.random.default_rng(seed)
    sos = signal.butter(4, 150.0, btype="low", fs=1000.0 / dt_ms, output="sos")
    probes_step = np.zeros((n_steps, 9), dtype=np.float32)
    for k in range(9):
        raw = rng.normal(0.0, 1.0, size=n_steps)
        filt = signal.sosfiltfilt(sos, raw)
        filt = (filt - np.mean(filt)) * (sigma_pA / max(float(np.std(filt)), 1e-12))
        probes_step[:, k] = filt.astype(np.float32)
    return probes_step, probes_step.astype(np.float64)


def _measure_pop9_chi_and_Gcl(
    spec: dict[str, Any],
    w_arm: np.ndarray,
    params: Any,
    rec_tau: tuple[float, float, float],
    ext_hz: dict[str, float],
    *,
    duration_s: float = 8.0,
    discard_ms: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure unprobed operating rates, open-loop 9-pop chi_p(w), and closed-loop 9x9 G_cl(w)."""
    dt_ms = 0.2
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)
    n_eval_ms = int(round(eval_s * 1000.0))
    n_per_layer = 50
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph_zero = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
    R_zero = np.zeros_like(eph_zero["R_eph"])
    e_zero = np.zeros_like(eph_zero["e_op"])
    lam_vec = np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)

    # 1. Unprobed closed-loop baseline -> operating firing rates & realized S_I^AdEx
    sim_base = ec.simulate_adex_with_ephaptic_and_currents(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=w_arm,
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=rec_tau,
        I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
        ext_targets=spec["ext_targets"],
        ext_lambda=lam_vec,
        ext_weight_nS=float(spec["ext_weight_nS"]),
        ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(9500 + seed),
        sample_e_idx=sample_e_idx,
        shared_ext_frac=0.0,
        R_eph=R_zero,
        C_eph=np.zeros_like(eph_zero["C_eph"]),
        e_op=e_zero,
        alpha_eph=0.0,
        q_replay=None,
        record_q=False,
        e_layer_masks=_e_layer_masks(spec),
    )
    sp_base = sim_base["spikes"][discard_steps:]
    r_cl = np.zeros(9, dtype=np.float64)
    for pi, (lay, ct) in enumerate(POP9):
        sl = spec["pop_slices"][f"{lay}_{ct}"]
        r_cl[pi] = float(sp_base[:, sl].sum() / (eval_s * (sl.stop - sl.start)))

    M_syn, tau_by_q = _build_M_syn_9x9(spec, w_arm, rec_tau)
    I_rec_mean_nA = M_syn @ r_cl  # nA per cell (mean recurrent current)
    I_op_pA = np.zeros(spec["n_total"], dtype=np.float32)
    for pi, (lay, ct) in enumerate(POP9):
        sl = spec["pop_slices"][f"{lay}_{ct}"]
        I_op_pA[sl] = float(I_rec_mean_nA[pi] * 1000.0)

    # Realized closed-loop AdEx S_I
    arr = np.asarray(sim_base["I_tot_1ms"][discard_ms:], dtype=np.float64)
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

    # 2. Simultaneous 9-probe open-loop chi_pop(omega) at exact operating DC current I_op_pA
    C_probe9 = np.zeros((spec["n_total"], 12), dtype=np.float32)
    for pi, (lay, ct) in enumerate(POP9):
        sl = spec["pop_slices"][f"{lay}_{ct}"]
        C_probe9[sl, pi] = 1.0

    probes_ol_step, probes_ol_64 = _make_9_independent_probes(n_steps, dt_ms, sigma_pA=20.0, seed=41000 + seed)
    q_ol = np.zeros((n_steps, 12), dtype=np.float32)
    q_ol[:, :9] = probes_ol_step
    u_ol_1ms = probes_ol_64[discard_steps:].reshape(n_eval_ms, 5, 9).mean(axis=1)

    sim_ol = ec.simulate_adex_with_ephaptic_and_currents(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=np.zeros_like(w_arm),
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=rec_tau,
        I_ext_pA=I_op_pA,
        ext_targets=spec["ext_targets"],
        ext_lambda=lam_vec,
        ext_weight_nS=float(spec["ext_weight_nS"]),
        ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(42000 + seed),
        sample_e_idx=sample_e_idx,
        shared_ext_frac=0.0,
        R_eph=R_zero,
        C_eph=C_probe9,
        e_op=e_zero,
        alpha_eph=1.0,
        q_replay=q_ol,
        record_q=False,
        e_layer_masks=_e_layer_masks(spec),
    )
    sp_ol = sim_ol["spikes"][discard_steps:]
    chi_pop = np.zeros((fw_c.size, 9), dtype=np.complex128)
    ol_rates = np.zeros(9, dtype=np.float64)
    for pi, (lay, ct) in enumerate(POP9):
        sl = spec["pop_slices"][f"{lay}_{ct}"]
        n_p = sl.stop - sl.start
        rate_1ms = sp_ol[:, sl].reshape(n_eval_ms, 5, n_p).sum(axis=(1, 2)) / (float(n_p) * 1e-3)
        ol_rates[pi] = float(np.mean(rate_1ms))
        _, p_uu = signal.welch(u_ol_1ms[:, pi], fs=1000.0, nperseg=512, noverlap=256)
        _, p_ru = signal.csd(rate_1ms - ol_rates[pi], u_ol_1ms[:, pi], fs=1000.0, nperseg=512, noverlap=256)
        chi_pop[:, pi] = (p_ru / np.maximum(p_uu, 1e-30)) * 1000.0  # Hz/nA

    # 3. Direct closed-loop 9x9 response matrix G_cl(omega)
    probes_cl_step, probes_cl_64 = _make_9_independent_probes(n_steps, dt_ms, sigma_pA=15.0, seed=43000 + seed)
    q_cl = np.zeros((n_steps, 12), dtype=np.float32)
    q_cl[:, :9] = probes_cl_step
    u_cl_1ms = probes_cl_64[discard_steps:].reshape(n_eval_ms, 5, 9).mean(axis=1)

    sim_cl = ec.simulate_adex_with_ephaptic_and_currents(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=w_arm,
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=rec_tau,
        I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
        ext_targets=spec["ext_targets"],
        ext_lambda=lam_vec,
        ext_weight_nS=float(spec["ext_weight_nS"]),
        ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(44000 + seed),
        sample_e_idx=sample_e_idx,
        shared_ext_frac=0.0,
        R_eph=R_zero,
        C_eph=C_probe9,
        e_op=e_zero,
        alpha_eph=1.0,
        q_replay=q_cl,
        record_q=False,
        e_layer_masks=_e_layer_masks(spec),
    )
    sp_cl = sim_cl["spikes"][discard_steps:]
    rate_cl_1ms = np.zeros((n_eval_ms, 9), dtype=np.float64)
    for pi, (lay, ct) in enumerate(POP9):
        sl = spec["pop_slices"][f"{lay}_{ct}"]
        n_p = sl.stop - sl.start
        rate_cl_1ms[:, pi] = sp_cl[:, sl].reshape(n_eval_ms, 5, n_p).sum(axis=(1, 2)) / (float(n_p) * 1e-3)
    G_cl = np.zeros((fw_c.size, 9, 9), dtype=np.complex128)
    for qi in range(9):
        _, p_uu = signal.welch(u_cl_1ms[:, qi], fs=1000.0, nperseg=512, noverlap=256)
        for pi in range(9):
            _, p_ru = signal.csd(rate_cl_1ms[:, pi] - np.mean(rate_cl_1ms[:, pi]), u_cl_1ms[:, qi], fs=1000.0, nperseg=512, noverlap=256)
            G_cl[:, pi, qi] = (p_ru / np.maximum(p_uu, 1e-30)) * 1000.0

    return {
        "fw": fw_c,
        "M_syn": M_syn,
        "tau_by_q": tau_by_q,
        "r_cl": r_cl,
        "ol_rates": ol_rates,
        "I_rec_mean_nA": I_rec_mean_nA,
        "chi_pop": chi_pop,
        "G_cl": G_cl,
        "S_adex_ab": S_adex_ab,
        "S_adex_gm": S_adex_gm,
        "sim_base_I_tot_1ms": sim_base["I_tot_1ms"],
    }


def _analyze_L_with_chi_pop(
    fw: np.ndarray,
    chi_pop: np.ndarray,
    M_syn: np.ndarray,
    tau_by_q: np.ndarray,
    r_cl: np.ndarray,
    G_cl: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Construct L_pop(w) = diag(chi_pop(w)) M_syn(w) and compare resolvent predictions vs G_cl(w)."""
    f_mask = (fw >= 1.0) & (fw <= 150.0)
    f_sub = fw[f_mask]
    eye9 = np.eye(9, dtype=np.complex128)
    d_syn_s = em.DELAY_MS * 1e-3
    S0_mat = np.diag(np.maximum(r_cl, 1.0))

    sigma_mins, res_norms, det_vals = [], [], []
    S_lr_f = np.zeros((f_sub.size, 9, 9), dtype=np.complex128)
    G_pred_f = np.zeros((f_sub.size, 9, 9), dtype=np.complex128)
    for i, f_hz in enumerate(f_sub):
        fi = int(np.argmin(np.abs(fw - f_hz)))
        omega = 2.0 * np.pi * float(f_hz)
        H_rec = np.exp(-1j * omega * d_syn_s) / (1.0 + 1j * omega * tau_by_q)
        M_w = M_syn * H_rec[None, :]
        chi_diag = np.diag(chi_pop[fi])
        L_w = chi_diag @ M_w
        I_m_L = eye9 - L_w
        svals = np.linalg.svd(I_m_L, compute_uv=False)
        sigma_mins.append(float(svals[-1]))
        det_vals.append(complex(np.linalg.det(I_m_L)))
        R_w = np.linalg.inv(I_m_L)
        res_norms.append(float(np.linalg.norm(R_w, ord=2)))
        G_pred_f[i] = R_w @ chi_diag
        C_w = M_w @ R_w
        S_lr_f[i] = C_w @ S0_mat @ C_w.conj().T

    ab_m = (f_sub >= 10.0) & (f_sub <= 30.0)
    gm_m = (f_sub >= 40.0) & (f_sub <= 100.0)
    idx_20 = int(np.argmin(np.abs(f_sub - 20.0)))
    idx_60 = int(np.argmin(np.abs(f_sub - 60.0)))
    fi_20 = int(np.argmin(np.abs(fw - 20.0)))
    fi_60 = int(np.argmin(np.abs(fw - 60.0)))

    def _rel_frob(A: np.ndarray, B: np.ndarray) -> float:
        return float(np.linalg.norm(A - B) / max(float(np.linalg.norm(B)), 1e-12))

    det_arr = np.asarray(det_vals, dtype=np.complex128)
    summary = {
        "min_sigma_min_I_minus_L_pop": float(np.min(sigma_mins)),
        "unstructured_sv_margin_note": "Unstructured singular-value margin only; NOT a complete Nyquist stability certificate.",
        "det_min_mod_pop": float(np.min(np.abs(det_arr))),
        "peak_resolvent_ab_pop": float(np.max(np.asarray(res_norms)[ab_m])),
        "peak_resolvent_gm40_pop": float(np.max(np.asarray(res_norms)[gm_m])),
        "Gcl_vs_pred_rel_frob_20Hz": _rel_frob(G_pred_f[idx_20], G_cl[fi_20]),
        "Gcl_vs_pred_rel_frob_60Hz": _rel_frob(G_pred_f[idx_60], G_cl[fi_60]),
        "chi_pop_20Hz_mag": {f"{l}_{c}": float(np.abs(chi_pop[fi_20, i])) for i, (l, c) in enumerate(POP9)},
        "chi_pop_20Hz_phase_rad": {f"{l}_{c}": float(np.angle(chi_pop[fi_20, i])) for i, (l, c) in enumerate(POP9)},
        "chi_pop_60Hz_mag": {f"{l}_{c}": float(np.abs(chi_pop[fi_60, i])) for i, (l, c) in enumerate(POP9)},
    }
    return summary, np.mean(S_lr_f[ab_m], axis=0), np.mean(S_lr_f[gm_m], axis=0)


def _build_physical_M_eph_9x9(spec: dict[str, Any], e_op: np.ndarray) -> np.ndarray:
    """Build exact dimensionally-matched 9x9 per-cell ephaptic operator M_eph (nA_eph per nA_syn).

    For excitatory population l in (S, M, D) and receptor r in (0:AMPA, 1:GABA_PV, 2:GABA_SST):
    per-cell synaptic current I_{l,r} (nA) produces N_{E_l} * 1000 * I_{l,r} * RECEPTOR_PLANES[r] (pA)
    on layer l's 4 channels -> e_op[k, :] gives E_k (mV/mm) -> alpha * K_EPH_MM['E'] * mean_gL_E[k] * 1e-3 (nA/cell).
    """
    rec_names = ("ampa", "gaba", "gaba_sst")
    gL_all = np.asarray(spec["params"].gL_nS, dtype=np.float64)
    M_eph = np.zeros((9, 9), dtype=np.float64)
    for k_i, lay_post in enumerate(em.LAYERS):
        p_e = POP9_INDEX[(lay_post, "E")]
        sl_post_e = spec["pop_slices"][f"{lay_post}_E"]
        mean_gL_e = float(np.mean(gL_all[sl_post_e]))
        for l_i, lay_src in enumerate(em.LAYERS):
            sl_src_e = spec["pop_slices"][f"{lay_src}_E"]
            n_e_src = float(sl_src_e.stop - sl_src_e.start)
            for r_i, rname in enumerate(rec_names):
                q_ch = np.zeros(12, dtype=np.float64)
                q_ch[4 * l_i : 4 * l_i + 4] = 1000.0 * n_e_src * np.asarray(eph1.RECEPTOR_PLANES[rname], dtype=np.float64)
                E_k = float(e_op[k_i] @ q_ch)  # mV/mm per nA of per-cell I_{l,r}
                I_eph_nA = eph1.K_EPH_MM["E"] * mean_gL_e * E_k * 1e-3
                q_pop = 3 * l_i + r_i
                M_eph[p_e, q_pop] = I_eph_nA
    return M_eph


def _part1_physical_ephaptic_closure(
    pop_data: dict[str, dict[str, Any]],
    allen_mask: np.ndarray,
    fit_g05: dict[str, Any],
    ms4_meas: dict[str, Any],
) -> dict[str, Any]:
    spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    w_ms4 = _scale_ms_weights(spec, "MS4_combined_mode_selective")
    params_ms4 = _apply_structured_adaptation(spec, spec["params"], True)
    gL_all = np.asarray(params_ms4.gL_nS, dtype=np.float64)
    mean_gL_E = float(np.mean([np.mean(gL_all[spec["pop_slices"][f"{lay}_E"]]) for lay in em.LAYERS]))
    I_leak_ref_pA = mean_gL_E * 12.0  # |V_rest - EL| ~ 12 mV typical depolarization

    dt_ms = 0.2
    duration_s = 6.0
    discard_ms = 1000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)
    n_per_layer = 50
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])
    ext_hz = {"S": 950.0, "M": 1100.0, "D": 1050.0}
    lam_vec = np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)

    alpha_grid = [0.0, 0.25, 0.50, 0.75, 1.0, 5.0, 20.0, 100.0, 500.0]
    spiking_closure: list[dict[str, Any]] = []
    spikes_alpha0: np.ndarray | None = None

    print("  [Part 1] Running corrected AdEx MS4 physical ephaptic closure sweep...", flush=True)
    for alpha in alpha_grid:
        eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha))
        c_max = float(np.max(np.abs(eph["C_eph"])))
        if alpha > 0.0 and c_max <= 0.0:
            raise RuntimeError(f"Expected nonzero C_eph at alpha={alpha}, got {c_max}")

        sim = ec.simulate_adex_with_ephaptic_and_currents(
            params_ms4,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec["edge_pre"],
            edge_post=spec["edge_post"],
            edge_weight_nS=w_ms4,
            edge_receptor=spec["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"],
            receptor_tau_ms=(2.0, 4.0, 28.0),
            I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
            ext_targets=spec["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(9600),
            sample_e_idx=sample_e_idx,
            shared_ext_frac=0.0,
            R_eph=eph["R_eph"],
            C_eph=eph["C_eph"],
            e_op=eph["e_op"],
            alpha_eph=float(alpha),
            q_replay=None,
            record_q=True,
            e_layer_masks=_e_layer_masks(spec),
        )
        all_fin = bool(sim["all_finite"])
        sp_eval = sim["spikes"][discard_steps:]
        if alpha == 0.0:
            spikes_alpha0 = sp_eval.copy()
        assert spikes_alpha0 is not None
        n_diff = int(np.sum(sp_eval != spikes_alpha0))
        tot_sp0 = int(np.sum(spikes_alpha0))

        q_tr = np.asarray(sim["q_used_trace"], dtype=np.float64)[discard_steps:]
        E_step = q_tr @ np.asarray(eph["e_op"], dtype=np.float64).T  # (T_steps, 3) mV/mm
        E_peak_mV_mm = np.max(np.abs(E_step), axis=0)
        dV_peak_mV = float(alpha) * eph1.K_EPH_MM["E"] * E_peak_mV_mm
        E_rms_mV_mm = np.sqrt(np.mean(sim["E_axis_sq_1ms"][discard_ms:], axis=0))
        dV_rms_mV = np.sqrt(np.mean(sim["dV_eph_sq_1ms"][discard_ms:], axis=0))
        I_eph_rms_pA = np.sqrt(np.mean(sim["I_eph_sq_1ms"][discard_ms:], axis=0))
        I_syn_rms_pA = np.sqrt(np.mean(sim["I_syn_sq_1ms"][discard_ms:], axis=0))

        mean_e_hz = float(np.mean([
            sp_eval[:, spec["pop_slices"][f"{lay}_E"]].sum() / (eval_s * (spec["pop_slices"][f"{lay}_E"].stop - spec["pop_slices"][f"{lay}_E"].start))
            for lay in em.LAYERS
        ]))
        if all_fin:
            lfp_res = ec.evaluate_endogenous_lfp_forward(
                sim["I_tot_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=discard_ms, m_eff_extrap=500
            )
            sc = _score_power_map_full(lfp_res["P_endog"])
        else:
            sc = {"r_ab": float("nan"), "r_gm40": float("nan"), "ds_ab": float("nan"), "sd_gm40": float("nan")}

        row = {
            "alpha_eph": float(alpha),
            "C_eph_max_abs": c_max,
            "all_finite": all_fin,
            "E_rms_mV_mm": [float(v) for v in E_rms_mV_mm],
            "E_peak_mV_mm": [float(v) for v in E_peak_mV_mm],
            "dV_eph_rms_mV": [float(v) for v in dV_rms_mV],
            "dV_eph_peak_mV": [float(v) for v in dV_peak_mV],
            "I_eph_rms_pA": [float(v) for v in I_eph_rms_pA],
            "I_syn_rms_pA": [float(v) for v in I_syn_rms_pA],
            "I_leak_ref_pA": float(I_leak_ref_pA),
            "I_eph_over_I_syn": [float(I_eph_rms_pA[i] / max(I_syn_rms_pA[i], 1e-12)) for i in range(3)],
            "I_eph_over_I_leak": [float(I_eph_rms_pA[i] / max(I_leak_ref_pA, 1e-12)) for i in range(3)],
            "n_spike_diffs_vs_alpha0": n_diff,
            "total_spikes_alpha0": tot_sp0,
            "frac_spikes_changed_vs_alpha0": float(n_diff / max(tot_sp0, 1)),
            "bit_identical_to_alpha0": bool(n_diff == 0),
            "mean_E_rate_hz": mean_e_hz,
            "V1_r_ab": sc["r_ab"],
            "V1_r_gm40": sc["r_gm40"],
        }
        spiking_closure.append(row)
        print(
            f"    alpha={alpha:6.2f}: dV_rms={max(row['dV_eph_rms_mV']):.5f} mV, "
            f"dV_peak={max(row['dV_eph_peak_mV']):.4f} mV, "
            f"spk_diff={n_diff}, r_ab={row['V1_r_ab']:+.3f}, r_gm40={row['V1_r_gm40']:+.3f}",
            flush=True,
        )

    # Dimensionally-matched linear ephaptic closure using exact eph1 operator + MS4 measured chi_pop(omega)
    eph1_ref = ec.build_eph1_operators_for_emergence_spec(spec, 1.0)
    M_eph_phys = _build_physical_M_eph_9x9(spec, eph1_ref["e_op"])
    fw = ms4_meas["fw"]
    f_mask = (fw >= 1.0) & (fw <= 150.0)
    f_sub = fw[f_mask]
    chi_pop = ms4_meas["chi_pop"]
    M_syn = ms4_meas["M_syn"]
    tau_by_q = ms4_meas["tau_by_q"]
    d_syn_s = em.DELAY_MS * 1e-3
    eye9 = np.eye(9, dtype=np.complex128)

    # Compute L_syn(w) and unit-alpha L_eph_unit(w) = diag(chi_pop(w)) @ M_eph_phys @ M_syn_eph_src(w)
    # Wait: M_eph_phys maps per-cell synaptic currents I_{l,r} (which equal M_syn_w * r) -> nA_eph on (k, E)
    linear_closure: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        rho_eph_max = 0.0
        rho_tot_max = 0.0
        sv_min = 1e9
        det_vals = []
        for f_hz in f_sub:
            fi = int(np.argmin(np.abs(fw - f_hz)))
            omega = 2.0 * np.pi * float(f_hz)
            H_rec = np.exp(-1j * omega * d_syn_s) / (1.0 + 1j * omega * tau_by_q)
            M_w = M_syn * H_rec[None, :]
            chi_diag = np.diag(chi_pop[fi])
            L_syn_w = chi_diag @ M_w
            L_eph_w = float(alpha) * (chi_diag @ M_eph_phys @ M_w)
            L_tot_w = L_syn_w + L_eph_w
            rho_eph_max = max(rho_eph_max, float(np.max(np.abs(np.linalg.eigvals(L_eph_w)))))
            rho_tot_max = max(rho_tot_max, float(np.max(np.abs(np.linalg.eigvals(L_tot_w)))))
            I_m_L = eye9 - L_tot_w
            svals = np.linalg.svd(I_m_L, compute_uv=False)
            sv_min = min(sv_min, float(svals[-1]))
            det_vals.append(complex(np.linalg.det(I_m_L)))
        det_arr = np.asarray(det_vals, dtype=np.complex128)
        angles = np.unwrap(np.angle(det_arr))
        winding = float((angles[-1] - angles[0]) / (2.0 * np.pi))
        linear_closure.append({
            "alpha_eph": float(alpha),
            "max_omega_rho_L_eph": rho_eph_max,
            "max_omega_rho_L_tot": rho_tot_max,
            "min_sigma_min_I_minus_L_tot": sv_min,
            "unstructured_sv_margin_note": "Unstructured singular-value margin only; NOT a complete Nyquist stability certificate.",
            "det_min_mod": float(np.min(np.abs(det_arr))),
            "det_winding_turns_1_150Hz": winding,
        })

    # Acute removal after reoptimization & matched generic perturbation control (G_max = 0.5)
    K_bar_v1 = pop_data["V1_macaque"]["K_bar"] if "K_bar" in pop_data["V1_macaque"] else np.mean(np.asarray(pop_data["V1_macaque"]["K_pop"], dtype=np.complex128), axis=0)
    E_eph_norm = _build_linear_ephaptic_operator(K_bar_v1)

    # Reoptimize at g_eph=0.50 (save W, q_diag, q_ext)
    pt = lcr.POP9_TAU_MS * 1e-3
    rt = lcr.REC_TAU_MS * 1e-3
    active_edges = np.argwhere(allen_mask)
    n_edges = int(active_edges.shape[0])
    f_ab_idx = np.flatnonzero(B_AB)[::2]
    f_gm_idx = np.flatnonzero(B_GM40)[::4]
    omegas_opt = 2.0 * np.pi * FREQS[np.concatenate([f_ab_idx, f_gm_idx])]
    from run_lansa_realizability_audit_and_spiking_transfer import TGT_AB, TGT_GM40, _pearson
    from scipy import optimize
    bounds = [(-9.0, float(np.log(0.5)))] * n_edges + [(-5.0, 5.0)] * 12
    H_rec_opt = 1.0 / (1.0 + 1j * omegas_opt[:, None] * rt[None, :])
    n_ab_f = f_ab_idx.size

    def _unpack_r(x: np.ndarray):
        g_vals = np.exp(np.clip(x[:n_edges], -9.0, float(np.log(0.5))))
        G = np.zeros((9, 9), dtype=np.float64)
        G[active_edges[:, 0], active_edges[:, 1]] = g_vals
        W = G / pt[:, None]
        q_diag = np.exp(np.clip(x[n_edges : n_edges + 9], -6.0, 6.0))
        q_ext = np.exp(np.clip(x[n_edges + 9 : n_edges + 12], -6.0, 6.0))
        return W, q_diag, q_ext

    def _obj_reopt(x: np.ndarray) -> float:
        W, q_diag, q_ext = _unpack_r(x)
        A_base = np.diag(-1.0 / pt) + W * lcr.POP9_DALE_SIGNS[None, :]
        M_base = np.zeros((9, 9), dtype=np.float64)
        for li in range(3):
            e_row = 3 * li
            for r in range(3):
                p = 3 * li + r
                for lp in range(3):
                    j = 3 * lp + r
                    M_base[p, j] = lcr.REC_SIGNS[r] * W[e_row, j]
        A_dc = A_base + (0.50 * 15.0) * (E_eph_norm @ M_base) / pt[:, None]
        max_re = float(np.max(np.linalg.eigvals(A_dc).real))
        if max_re > -5.0:
            return 10.0 + 2.0 * (max_re + 5.0) + 0.05 * ((max_re + 5.0) ** 2)
        Q_mat = np.diag(q_diag)
        S_sub = np.zeros((omegas_opt.size, 9, 9), dtype=np.complex128)
        for fi in range(omegas_opt.size):
            M_f = M_base * H_rec_opt[fi, np.arange(9) % 3][:, None]
            E_f = (0.50 * 15.0) * (E_eph_norm @ M_f) / pt[:, None]
            res = np.linalg.inv(1j * omegas_opt[fi] * eye9 - (A_base + E_f))
            S_x = res @ Q_mat @ res.conj().T
            S_rec = M_f @ S_x @ M_f.conj().T
            for li in range(3):
                p_ampa = 3 * li
                S_rec[p_ampa, p_ampa] += (abs(H_rec_opt[fi, 0]) ** 2) * q_ext[li]
            S_sub[fi] = 0.5 * (S_rec + S_rec.conj().T)
        P_ab = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_bar_v1[:, f_ab_idx, :], S_sub[:n_ab_f], K_bar_v1[:, f_ab_idx, :].conj()).real, 0.0)
        P_gm = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_bar_v1[:, f_gm_idx, :], S_sub[n_ab_f:], K_bar_v1[:, f_gm_idx, :].conj()).real, 0.0)
        r_ab = _pearson(((P_ab - P_ab.mean(0, keepdims=True)) / np.maximum(P_ab.std(0, keepdims=True), 1e-12)).mean(1), TGT_AB)
        r_gm = _pearson(((P_gm - P_gm.mean(0, keepdims=True)) / np.maximum(P_gm.std(0, keepdims=True), 1e-12)).mean(1), TGT_GM40)
        return (1.0 - r_ab) + (1.0 - r_gm) + 0.01 * float(np.mean(x ** 2))

    rng_r = np.random.default_rng(20261212 + 50)
    x0_r = np.concatenate([rng_r.uniform(-4.0, float(np.log(0.5)) - 0.5, size=n_edges), np.zeros(12)])
    res_r = optimize.minimize(_obj_reopt, x0_r, method="L-BFGS-B", bounds=bounds, options={"maxiter": 160})
    W_ro, qd_ro, qe_ro = _unpack_r(res_r.x)

    reopt_with_eph = _eval_linear_with_ephaptic(W_ro, qd_ro, qe_ro, K_bar_v1, E_eph_norm, 0.50)
    acute_removal_after_reopt = _eval_linear_with_ephaptic(W_ro, qd_ro, qe_ro, K_bar_v1, E_eph_norm, 0.0)

    # Matched generic perturbation control (n=5 Frobenius-matched random matrices)
    E_frob = float(np.linalg.norm(0.50 * E_eph_norm))
    generic_rows = []
    for k_g in range(5):
        rng_g = np.random.default_rng(7000 + k_g)
        G_rand = rng_g.normal(0.0, 1.0, size=(9, 9))
        G_rand = G_rand * (E_frob / max(float(np.linalg.norm(G_rand)), 1e-12))
        generic_rows.append(_eval_linear_with_ephaptic(fit_g05["W"], fit_g05["q_diag"], fit_g05["q_ext"], K_bar_v1, G_rand / 0.50, 0.50))

    return {
        "v2_12_root_cause_audit": {
            "spiking_implementation_inactivity": (
                "v2.12 called build_eph1_operators_for_emergence_spec(spec, 0.0) once and reused C_eph == 0 "
                "across alpha_eph in [0..1]; simulate_adex_with_ephaptic_and_currents only checks alpha_eph > 0.0 "
                "as an enable boolean, so I_eph = C_eph @ q_used remained identically zero."
            ),
            "linear_coupling_unit_mismatch": (
                "v2.12 linear sweep scaled a Frobenius-normalized V1 forward matrix by 15.0 / tau_p (~1500 s^-1), "
                "unrelated to eph1's physical mV/mm per pA operator and 0.12 mm coupling length."
            ),
        },
        "alpha_grid": alpha_grid,
        "spiking_AdEx_MS4_physical_closure": spiking_closure,
        "linear_MS4_dimensionally_matched_eph1_closure": linear_closure,
        "acute_removal_and_matched_generic_control_Gmax05": {
            "reoptimized_g050_on": reopt_with_eph,
            "acute_removal_g050_to_0": acute_removal_after_reopt,
            "matched_generic_perturbation_n5": {
                "V1_r_ab_mean": float(np.mean([r["V1_r_ab"] for r in generic_rows])),
                "V1_r_ab_sd": float(np.std([r["V1_r_ab"] for r in generic_rows])),
                "V1_r_gm40_mean": float(np.mean([r["V1_r_gm40"] for r in generic_rows])),
                "hurwitz_dc_count": int(sum(int(r["hurwitz_dc"]) for r in generic_rows)),
                "max_re_eig_dc_mean": float(np.mean([r["max_re_eig_dc"] for r in generic_rows])),
            },
        },
    }


def _part2_measured_pop_susceptibilities(pop_data: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure population-specific chi_pop(w) and closed-loop G_cl(w) for MS0, MS1, MS3, MS4."""
    spec0 = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    print("  [Part 2] Measuring uniform nominal chi_nom(w) baseline...", flush=True)
    fw_nom, chi_nom, rates_nom = _measure_open_loop_chi(spec0, no_adapt=False, ext_hz=1200.0, seed=0)

    conds = {
        "MS0_baseline": {"rec_tau": (2.0, 5.0, 15.0), "structured_adapt": False, "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0}},
        "MS1_laminar_selective_rec": {"rec_tau": (2.0, 5.0, 15.0), "structured_adapt": False, "ext_hz": {"S": 1000.0, "M": 1150.0, "D": 850.0}},
        "MS3_structured_adaptation": {"rec_tau": (2.0, 5.0, 15.0), "structured_adapt": True, "ext_hz": {"S": 1050.0, "M": 1150.0, "D": 1400.0}},
        "MS4_combined_mode_selective": {"rec_tau": (2.0, 4.0, 28.0), "structured_adapt": True, "ext_hz": {"S": 950.0, "M": 1100.0, "D": 1050.0}},
    }

    out: dict[str, Any] = {}
    ms4_meas: dict[str, Any] = {}
    for cname, cfg in conds.items():
        print(f"  [Part 2] Measuring 9-pop chi_pop(w) & 9x9 G_cl(w) for {cname}...", flush=True)
        w_arm = _scale_ms_weights(spec0, cname)
        params = _apply_structured_adaptation(spec0, spec0["params"], cfg["structured_adapt"])
        meas = _measure_pop9_chi_and_Gcl(
            spec0, w_arm, params, cfg["rec_tau"], cfg["ext_hz"], duration_s=8.0, discard_ms=1000, seed=0
        )
        if cname == "MS4_combined_mode_selective":
            ms4_meas = meas

        # Nominal uniform chi_nom prediction
        _, S_lr_nom_ab, S_lr_nom_gm = _analyze_complex_L(fw_nom, chi_nom, meas["M_syn"], meas["tau_by_q"], rates_nom)
        # Population-specific chi_pop prediction
        pop_summary, S_lr_pop_ab, S_lr_pop_gm = _analyze_L_with_chi_pop(
            meas["fw"], meas["chi_pop"], meas["M_syn"], meas["tau_by_q"], meas["r_cl"], meas["G_cl"]
        )

        st_nom_ab = _eigen_stats(meas["S_adex_ab"], S_lr_nom_ab)
        st_pop_ab = _eigen_stats(meas["S_adex_ab"], S_lr_pop_ab)
        st_nom_gm = _eigen_stats(meas["S_adex_gm"], S_lr_nom_gm)
        st_pop_gm = _eigen_stats(meas["S_adex_gm"], S_lr_pop_gm)

        load_adex_ab = _mode_loading_ratios(meas["S_adex_ab"])
        load_nom_ab = _mode_loading_ratios(S_lr_nom_ab)
        load_pop_ab = _mode_loading_ratios(S_lr_pop_ab)
        load_adex_gm = _mode_loading_ratios(meas["S_adex_gm"])
        load_nom_gm = _mode_loading_ratios(S_lr_nom_gm)
        load_pop_gm = _mode_loading_ratios(S_lr_pop_gm)

        lfp_res = ec.evaluate_endogenous_lfp_forward(
            meas["sim_base_I_tot_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=1000, m_eff_extrap=500
        )
        sc = _score_power_map_full(lfp_res["P_endog"])

        out[cname] = {
            "operating_rates_cl_hz": {f"{l}_{c}": float(meas["r_cl"][i]) for i, (l, c) in enumerate(POP9)},
            "operating_rates_ol_hz": {f"{l}_{c}": float(meas["ol_rates"][i]) for i, (l, c) in enumerate(POP9)},
            "V1_r_ab": sc["r_ab"],
            "V1_r_gm40": sc["r_gm40"],
            "u1_overlap_LR_nom_vs_AdEx_ab": st_nom_ab["u1_overlap_sq"],
            "u1_overlap_LR_pop_vs_AdEx_ab": st_pop_ab["u1_overlap_sq"],
            "u1_overlap_LR_nom_vs_AdEx_gm40": st_nom_gm["u1_overlap_sq"],
            "u1_overlap_LR_pop_vs_AdEx_gm40": st_pop_gm["u1_overlap_sq"],
            "u1_D_over_S_ab_realized_AdEx": load_adex_ab["u1_D_over_S_loading"],
            "u1_D_over_S_ab_pred_nom": load_nom_ab["u1_D_over_S_loading"],
            "u1_D_over_S_ab_pred_pop": load_pop_ab["u1_D_over_S_loading"],
            "u1_S_over_D_gm40_realized_AdEx": load_adex_gm["u1_S_over_D_loading"],
            "u1_S_over_D_gm40_pred_nom": load_nom_gm["u1_S_over_D_loading"],
            "u1_S_over_D_gm40_pred_pop": load_pop_gm["u1_S_over_D_loading"],
            **pop_summary,
        }
        print(
            f"    {cname}: ov_ab nom={st_nom_ab['u1_overlap_sq']:.3f} -> pop={st_pop_ab['u1_overlap_sq']:.3f}, "
            f"G_cl_err_20Hz={pop_summary['Gcl_vs_pred_rel_frob_20Hz']:.3f}",
            flush=True,
        )
    return out, ms4_meas


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    pop_data = {
        "V1_macaque": sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    }
    K_bars = {a: np.mean(np.asarray(pd["K_pop"], dtype=np.complex128), axis=0) for a, pd in pop_data.items()}
    pop_data["V1_macaque"]["K_bar"] = K_bars["V1_macaque"]
    allen_mask = _build_allen_mask_9x9()
    fit_g05 = _fit_gain_bounded_m0(K_bars, allen_mask, g_max=0.5, train_areas=("V1_macaque",), n_restarts=2, seed=20261261)

    part2, ms4_meas = _part2_measured_pop_susceptibilities(pop_data)
    part1 = _part1_physical_ephaptic_closure(pop_data, allen_mask, fit_g05, ms4_meas)

    res = {
        "schema_version": "lansa_ephaptic_physical_closure_and_pop_chi_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "part1_physical_ephaptic_closure": part1,
        "part2_measured_pop_susceptibilities": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
