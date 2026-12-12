#!/usr/bin/env python3
"""LANSA v2.12 (Priorities 2 & 3):
1. Spectrum-blind mode-selective AdEx sweep (MS0..MS4, N=1200, duration_s=6.0, discard_ms=1000, n=2 seeds [0, 1],
   ZERO spectral optimization): unstructured singular-value margin min_w sigma_min(I - L(w)) (explicitly NOT
   a complete Nyquist certificate), min_w |det(I - L(w))|, peak resolvent gain, dominant-mode condensation,
   mode geometry (D/S loading in alpha/beta, S/D loading in gamma), linear-nonlinear overlap, and blind V1 LFP.
2. 5-point ephaptic sweep g_eph in {0.0, 0.25, 0.50, 0.75, 1.0} on frozen SL-producing G_max=0.5 linear circuit
   (acute vs. independently reoptimized under G_max=0.5, plus 10x sensitivity check) AND GPU spiking AdEx MS4
   acute sweep (alpha_eph in {0.0, 0.25, 0.50, 0.75, 1.0}, seed=0).
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import optimize, signal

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
from run_lansa_complex_L_and_operator_swaps import (  # noqa: E402
    POP9,
    POP9_INDEX,
    _analyze_complex_L,
    _build_M_syn_9x9,
    _eigen_stats,
    _measure_open_loop_chi,
)
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    B_AB,
    B_GM40,
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    TGT_AB,
    TGT_GM40,
    _build_allen_mask_9x9,
    _e_layer_masks,
    _pearson,
    _score_power_map_full,
)

OUT_JSON = ROOT / "results" / "lansa_divergence" / "mode_selective_and_ephaptic_sweep_v1.json"

S_POP_IDX = [i for i, (lay, _) in enumerate(POP9) if lay == "S"]
D_POP_IDX = [i for i, (lay, _) in enumerate(POP9) if lay == "D"]


def _mode_loading_ratios(S: np.ndarray) -> dict[str, float]:
    evals, evecs = np.linalg.eigh(0.5 * (S + S.conj().T))
    idx = int(np.argmax(evals))
    u1 = evecs[:, idx]
    p_s = float(np.sum(np.abs(u1[S_POP_IDX]) ** 2))
    p_d = float(np.sum(np.abs(u1[D_POP_IDX]) ** 2))
    return {
        "u1_D_over_S_loading": float(p_d / max(p_s, 1e-12)),
        "u1_S_over_D_loading": float(p_s / max(p_d, 1e-12)),
    }


def _scale_ms_weights(spec: dict[str, Any], cond_name: str) -> np.ndarray:
    w = spec["edge_weight_nS"].copy()
    if cond_name in ("MS0_baseline", "MS2_pop_specific_kinetics", "MS3_structured_adaptation"):
        return w
    nlay = spec["neuron_layer"]
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    for ei in range(w.size):
        lp = nlay[int(pre[ei])]
        lq = nlay[int(post[ei])]
        if lp == "D" and lq == "D":
            w[ei] *= 3.0
        elif lp == "S" and lq == "S":
            w[ei] *= 2.0
        elif (lp == "S" and lq == "D") or (lp == "D" and lq == "S"):
            w[ei] *= 0.35
    return w


def _apply_structured_adaptation(spec: dict[str, Any], params: Any, structured: bool) -> Any:
    if not structured:
        return params
    a = np.asarray(params.a_nS, dtype=np.float32).copy()
    b = np.asarray(params.b_pA, dtype=np.float32).copy()
    sl_s = spec["pop_slices"]["S_E"]
    sl_d = spec["pop_slices"]["D_E"]
    a[sl_s] *= 0.3
    b[sl_s] *= 0.3
    a[sl_d] *= 2.5
    b[sl_d] *= 2.5
    return params._replace(a_nS=jax.numpy.asarray(a), b_pA=jax.numpy.asarray(b))


def _part1_mode_selective_sweep(
    pop_data: dict[str, dict[str, Any]],
    S_lin_ab_target: np.ndarray,
) -> dict[str, Any]:
    spec0 = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    print("  [Part 1] Measuring open-loop AdEx susceptibilities...", flush=True)
    fw_nom, chi_nom, rates_nom = _measure_open_loop_chi(spec0, no_adapt=False, ext_hz=1200.0, seed=0)

    cond_specs = {
        "MS0_baseline": {
            "rec_tau": (2.0, 5.0, 15.0),
            "structured_adapt": False,
            "ext_hz": {"S": 1200.0, "M": 1200.0, "D": 1200.0},
        },
        "MS1_laminar_selective_rec": {
            "rec_tau": (2.0, 5.0, 15.0),
            "structured_adapt": False,
            "ext_hz": {"S": 1000.0, "M": 1150.0, "D": 850.0},
        },
        "MS2_pop_specific_kinetics": {
            "rec_tau": (2.0, 4.0, 28.0),
            "structured_adapt": False,
            "ext_hz": {"S": 1150.0, "M": 1200.0, "D": 1150.0},
        },
        "MS3_structured_adaptation": {
            "rec_tau": (2.0, 5.0, 15.0),
            "structured_adapt": True,
            "ext_hz": {"S": 1050.0, "M": 1150.0, "D": 1400.0},
        },
        "MS4_combined_mode_selective": {
            "rec_tau": (2.0, 4.0, 28.0),
            "structured_adapt": True,
            "ext_hz": {"S": 950.0, "M": 1100.0, "D": 1050.0},
        },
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
        w0_arm = _scale_ms_weights(spec0, cname)
        M_syn, tau_by_q = _build_M_syn_9x9(spec0, w0_arm, cfg["rec_tau"])
        L_summary, S_lr_ab, S_lr_gm = _analyze_complex_L(fw_nom, chi_nom, M_syn, tau_by_q, rates_nom)

        seed_rows = []
        for seed in (0, 1):
            spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=seed)
            w_arm = _scale_ms_weights(spec, cname)
            params = _apply_structured_adaptation(spec, spec["params"], cfg["structured_adapt"])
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
                key=jax.random.PRNGKey(9500 + seed),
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
            load_ab = _mode_loading_ratios(S_adex_ab)
            load_gm = _mode_loading_ratios(S_adex_gm)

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
                "u1_D_over_S_loading_ab": load_ab["u1_D_over_S_loading"],
                "u1_S_over_D_loading_gm40": load_gm["u1_S_over_D_loading"],
                "u1_overlap_LR_vs_AdEx_ab": st_lr_ab["u1_overlap_sq"],
                "u1_overlap_AdEx_vs_linTarget_ab": st_tgt_ab["u1_overlap_sq"],
                "u1_overlap_LR_vs_AdEx_gm40": st_lr_gm["u1_overlap_sq"],
            })

        def _agg(k: str) -> dict[str, float]:
            vals = [float(r[k]) for r in seed_rows]
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=0))}

        results[cname] = {
            "linear_L_analysis": {
                "min_sigma_min_I_minus_L": L_summary["min_sigma_min_I_minus_L"],
                "unstructured_sv_margin_note": "Unstructured singular-value margin only; NOT a complete Nyquist stability certificate.",
                "f_min_margin_hz": L_summary["f_min_margin_hz"],
                "det_min_mod": L_summary["det_min_mod"],
                "det_winding_turns_1_150Hz": L_summary["det_winding_turns_1_150Hz"],
                "peak_resolvent_ab": L_summary["peak_resolvent_ab"],
                "peak_resolvent_gm40": L_summary["peak_resolvent_gm40"],
            },
            "mean_abs_log_rate_err": _agg("mean_abs_log_rate_err"),
            "V1_r_ab": _agg("V1_r_ab"),
            "V1_r_gm40": _agg("V1_r_gm40"),
            "V1_ds_ab": _agg("V1_ds_ab"),
            "V1_sd_gm40": _agg("V1_sd_gm40"),
            "top1_var_frac_ab": _agg("top1_var_frac_ab"),
            "top1_var_frac_gm40": _agg("top1_var_frac_gm40"),
            "u1_D_over_S_loading_ab": _agg("u1_D_over_S_loading_ab"),
            "u1_S_over_D_loading_gm40": _agg("u1_S_over_D_loading_gm40"),
            "u1_overlap_LR_vs_AdEx_ab": _agg("u1_overlap_LR_vs_AdEx_ab"),
            "u1_overlap_AdEx_vs_linTarget_ab": _agg("u1_overlap_AdEx_vs_linTarget_ab"),
            "seed_rows": seed_rows,
        }
        print(
            f"    {cname}: r_ab={results[cname]['V1_r_ab']['mean']:+.3f}, "
            f"r_gm40={results[cname]['V1_r_gm40']['mean']:+.3f}, "
            f"D/S_ab={results[cname]['u1_D_over_S_loading_ab']['mean']:.2f}, "
            f"S/D_gm={results[cname]['u1_S_over_D_loading_gm40']['mean']:.2f}",
            flush=True,
        )
    return results


def _build_linear_ephaptic_operator(K_bar_v1: np.ndarray) -> np.ndarray:
    """Build normalized 9x9 laminar ephaptic feedback matrix E_eph from V1 forward kernel."""
    # Map 12 channels into S (0..3), M (4..7), D (8..11) and 9 current channels back onto 9 populations
    ch_layers = [np.mean(K_bar_v1[0:4, :, :], axis=(0, 1)), np.mean(K_bar_v1[4:8, :, :], axis=(0, 1)), np.mean(K_bar_v1[8:12, :, :], axis=(0, 1))]
    E_raw = np.zeros((9, 9), dtype=np.float64)
    for li in range(3):
        v_row = np.real(ch_layers[li])
        for ct_i in range(3):
            E_raw[3 * li + ct_i, :] = v_row
    spec_norm = float(np.linalg.norm(E_raw, ord=2))
    return E_raw / max(spec_norm, 1e-12)


def _eval_linear_with_ephaptic(
    W: np.ndarray,
    q_diag: np.ndarray,
    q_ext: np.ndarray,
    K_bar_v1: np.ndarray,
    E_eph_norm: np.ndarray,
    g_eph: float,
    eph_scale_hz_per_unit: float = 15.0,
) -> dict[str, Any]:
    """Evaluate frozen G_max=0.5 linear circuit with ephaptic feedback g_eph * E_eph."""
    pt = lcr.POP9_TAU_MS * 1e-3
    rt = lcr.REC_TAU_MS * 1e-3
    A_base = np.diag(-1.0 / pt) + W * lcr.POP9_DALE_SIGNS[None, :]
    M_base = np.zeros((9, 9), dtype=np.float64)
    for li in range(3):
        e_row = 3 * li
        for r in range(3):
            p = 3 * li + r
            for lp in range(3):
                j = 3 * lp + r
                M_base[p, j] = lcr.REC_SIGNS[r] * W[e_row, j]

    # Effective DC + frequency-dependent feedback via E_eph_norm @ M_base
    E_eff = (g_eph * eph_scale_hz_per_unit) * (E_eph_norm @ M_base) / pt[:, None]
    A_eff = A_base + E_eff
    max_re = float(np.max(np.linalg.eigvals(A_eff).real))

    omegas = 2.0 * np.pi * FREQS
    H_rec = 1.0 / (1.0 + 1j * omegas[:, None] * rt[None, :])
    eye9 = np.eye(9, dtype=np.complex128)
    Q_mat = np.diag(q_diag)
    S_I = np.zeros((omegas.size, 9, 9), dtype=np.complex128)
    for fi in range(omegas.size):
        # Include synaptic low-pass in ephaptic current feedback
        M_f = M_base * H_rec[fi, np.arange(9) % 3][:, None]
        E_f = (g_eph * eph_scale_hz_per_unit) * (E_eph_norm @ M_f) / pt[:, None]
        res = np.linalg.inv(1j * omegas[fi] * eye9 - (A_base + E_f))
        S_x = res @ Q_mat @ res.conj().T
        S_rec = M_f @ S_x @ M_f.conj().T
        for li in range(3):
            p_ampa = 3 * li
            S_rec[p_ampa, p_ampa] += (abs(H_rec[fi, 0]) ** 2) * q_ext[li]
        S_I[fi] = 0.5 * (S_rec + S_rec.conj().T)

    P_map = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_bar_v1, S_I, K_bar_v1.conj()).real, 0.0)
    sc = _score_power_map_full(P_map)
    S_ab = np.mean(S_I[B_AB], axis=0)
    S_gm = np.mean(S_I[B_GM40], axis=0)
    st_ab = _eigen_stats(S_ab)
    st_gm = _eigen_stats(S_gm)
    return {
        "g_eph": float(g_eph),
        "max_re_eig_dc": max_re,
        "hurwitz_dc": bool(max_re < 0.0),
        "V1_r_ab": sc["r_ab"],
        "V1_r_gm40": sc["r_gm40"],
        "V1_ds_ab": sc["ds_ab"],
        "V1_sd_gm40": sc["sd_gm40"],
        "top1_var_frac_ab": st_ab["top1_var_frac"],
        "top1_var_frac_gm40": st_gm["top1_var_frac"],
    }


def _reoptimize_linear_with_ephaptic(
    K_bar_v1: np.ndarray,
    allen_mask: np.ndarray,
    E_eph_norm: np.ndarray,
    g_eph: float,
    g_max: float = 0.5,
    eph_scale_hz_per_unit: float = 15.0,
) -> dict[str, Any]:
    """Independently reoptimize G_max=0.5 linear circuit at fixed g_eph."""
    pt = lcr.POP9_TAU_MS * 1e-3
    rt = lcr.REC_TAU_MS * 1e-3
    active_edges = np.argwhere(allen_mask)
    n_edges = int(active_edges.shape[0])
    f_ab_idx = np.flatnonzero(B_AB)[::2]
    f_gm_idx = np.flatnonzero(B_GM40)[::4]
    omegas_opt = 2.0 * np.pi * FREQS[np.concatenate([f_ab_idx, f_gm_idx])]
    bounds = [(-9.0, float(np.log(g_max)))] * n_edges + [(-5.0, 5.0)] * 12

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_vals = np.exp(np.clip(x[:n_edges], -9.0, float(np.log(g_max))))
        G = np.zeros((9, 9), dtype=np.float64)
        G[active_edges[:, 0], active_edges[:, 1]] = g_vals
        W = G / pt[:, None]
        q_diag = np.exp(np.clip(x[n_edges : n_edges + 9], -6.0, 6.0))
        q_ext = np.exp(np.clip(x[n_edges + 9 : n_edges + 12], -6.0, 6.0))
        return W, q_diag, q_ext

    H_rec_opt = 1.0 / (1.0 + 1j * omegas_opt[:, None] * rt[None, :])
    eye9 = np.eye(9, dtype=np.complex128)
    n_ab_f = f_ab_idx.size

    def _obj(x: np.ndarray) -> float:
        W, q_diag, q_ext = _unpack(x)
        A_base = np.diag(-1.0 / pt) + W * lcr.POP9_DALE_SIGNS[None, :]
        M_base = np.zeros((9, 9), dtype=np.float64)
        for li in range(3):
            e_row = 3 * li
            for r in range(3):
                p = 3 * li + r
                for lp in range(3):
                    j = 3 * lp + r
                    M_base[p, j] = lcr.REC_SIGNS[r] * W[e_row, j]
        A_dc = A_base + (g_eph * eph_scale_hz_per_unit) * (E_eph_norm @ M_base) / pt[:, None]
        max_re = float(np.max(np.linalg.eigvals(A_dc).real))
        if max_re > -5.0:
            return 10.0 + 2.0 * (max_re + 5.0) + 0.05 * ((max_re + 5.0) ** 2)

        Q_mat = np.diag(q_diag)
        S_sub = np.zeros((omegas_opt.size, 9, 9), dtype=np.complex128)
        for fi in range(omegas_opt.size):
            M_f = M_base * H_rec_opt[fi, np.arange(9) % 3][:, None]
            E_f = (g_eph * eph_scale_hz_per_unit) * (E_eph_norm @ M_f) / pt[:, None]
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

    rng = np.random.default_rng(20261212 + int(round(g_eph * 100)))
    x0 = np.concatenate([rng.uniform(-4.0, float(np.log(g_max)) - 0.5, size=n_edges), np.zeros(12)])
    res = optimize.minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 160})
    W_opt, q_d_opt, q_e_opt = _unpack(res.x)
    return _eval_linear_with_ephaptic(W_opt, q_d_opt, q_e_opt, K_bar_v1, E_eph_norm, g_eph, eph_scale_hz_per_unit)


def _part2_ephaptic_sweep(
    pop_data: dict[str, dict[str, Any]],
    K_bar_v1: np.ndarray,
    allen_mask: np.ndarray,
    fit_g05: dict[str, Any],
) -> dict[str, Any]:
    E_eph_norm = _build_linear_ephaptic_operator(K_bar_v1)
    g_grid = [0.0, 0.25, 0.50, 0.75, 1.0]

    print("  [Part 2] Running 5-point linear ephaptic sweep (acute & reoptimized + 10x check)...", flush=True)
    acute_rows = [
        _eval_linear_with_ephaptic(fit_g05["W"], fit_g05["q_diag"], fit_g05["q_ext"], K_bar_v1, E_eph_norm, g)
        for g in g_grid
    ]
    acute_10x = _eval_linear_with_ephaptic(fit_g05["W"], fit_g05["q_diag"], fit_g05["q_ext"], K_bar_v1, E_eph_norm, 10.0)
    reopt_rows = [
        _reoptimize_linear_with_ephaptic(K_bar_v1, allen_mask, E_eph_norm, g, g_max=0.5)
        for g in g_grid
    ]

    print("  [Part 2] Running GPU spiking AdEx MS4 acute ephaptic sweep (seed=0)...", flush=True)
    spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    w_arm = _scale_ms_weights(spec, "MS4_combined_mode_selective")
    params = _apply_structured_adaptation(spec, spec["params"], True)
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
    eph_base = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
    ext_hz = {"S": 950.0, "M": 1100.0, "D": 1050.0}
    lam_vec = np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)

    spiking_rows = []
    for alpha_eph in g_grid:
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
            receptor_tau_ms=(2.0, 4.0, 28.0),
            I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
            ext_targets=spec["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(9600),
            sample_e_idx=sample_e_idx,
            shared_ext_frac=0.0,
            R_eph=eph_base["R_eph"],
            C_eph=eph_base["C_eph"],
            e_op=eph_base["e_op"],
            alpha_eph=float(alpha_eph),
            q_replay=None,
            record_q=False,
            e_layer_masks=_e_layer_masks(spec),
        )
        sp_eval = sim["spikes"][discard_steps:]
        mean_e_hz = float(np.mean([
            sp_eval[:, spec["pop_slices"][f"{lay}_E"]].sum() / (eval_s * (spec["pop_slices"][f"{lay}_E"].stop - spec["pop_slices"][f"{lay}_E"].start))
            for lay in em.LAYERS
        ]))
        lfp_res = ec.evaluate_endogenous_lfp_forward(
            sim["I_tot_1ms"], pop_data["V1_macaque"]["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=discard_ms, m_eff_extrap=500
        )
        sc = _score_power_map_full(lfp_res["P_endog"])
        spiking_rows.append({
            "alpha_eph": float(alpha_eph),
            "all_finite": bool(sim["all_finite"]),
            "mean_E_rate_hz": mean_e_hz,
            "V1_r_ab": sc["r_ab"],
            "V1_r_gm40": sc["r_gm40"],
            "V1_ds_ab": sc["ds_ab"],
            "V1_sd_gm40": sc["sd_gm40"],
        })
        print(f"    AdEx MS4 alpha_eph={alpha_eph:.2f}: r_ab={sc['r_ab']:+.3f}, r_gm40={sc['r_gm40']:+.3f}", flush=True)

    return {
        "g_eph_grid": g_grid,
        "linear_acute_Gmax05": acute_rows,
        "linear_acute_10x_sensitivity": acute_10x,
        "linear_reoptimized_Gmax05": reopt_rows,
        "spiking_AdEx_MS4_acute_seed0": spiking_rows,
    }


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    pop_data = {
        "V1_macaque": sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    }
    K_bars = {a: np.mean(np.asarray(pd["K_pop"], dtype=np.complex128), axis=0) for a, pd in pop_data.items()}
    allen_mask = _build_allen_mask_9x9()
    fit_g05 = _fit_gain_bounded_m0(K_bars, allen_mask, g_max=0.5, train_areas=("V1_macaque",), n_restarts=2, seed=20261261)

    S_lin_ab_target = np.mean(fit_g05["S_I_full"][B_AB], axis=0)
    part1 = _part1_mode_selective_sweep(pop_data, S_lin_ab_target)
    part2 = _part2_ephaptic_sweep(pop_data, K_bars["V1_macaque"], allen_mask, fit_g05)

    res = {
        "schema_version": "lansa_mode_selective_and_ephaptic_sweep_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "part1_mode_selective_sweep_MS0_to_MS4": part1,
        "part2_ephaptic_sweep": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
