#!/usr/bin/env python3
"""LANSA v2.10 Mechanistic Deepening:
1. Actual transient amplification ||exp(A t)||_2, Kreiss lower bound, band-resolved resolvent gain, H2 ratio
2. Open-loop AdEx population susceptibilities chi_p(f), effective frequency-dependent loop gain G_eff(f),
   and closed-loop AdEx vs. linear S_I covariance eigenmode alignment
3. Cross-area LOAO residual attribution (morphology K_area vs. Chen 2023 density vs. circuit dynamics)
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
from scipy import linalg, optimize, signal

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
    _scale_spiking_weights,
    _score_power_map_full,
)

IN_REALIZ_JSON = ROOT / "results" / "lansa_divergence" / "realizability_audit_and_spiking_transfer_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "adex_transfer_and_area_residuals_v1.json"


def _fit_gain_bounded_m0(
    K_bars: dict[str, np.ndarray],
    allen_mask: np.ndarray,
    *,
    g_max: float,
    train_areas: tuple[str, ...] = ("V1_macaque",),
    pop_tau_s: np.ndarray | None = None,
    rec_tau_s: np.ndarray | None = None,
    stability_margin_s: float = 5.0,
    n_restarts: int = 2,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Fit Hurwitz-stable Dale/Allen M0 with dimensionless gain bound G_ij <= g_max and return matrices."""
    pt = (lcr.POP9_TAU_MS * 1e-3) if pop_tau_s is None else np.asarray(pop_tau_s, dtype=np.float64)
    rt = (lcr.REC_TAU_MS * 1e-3) if rec_tau_s is None else np.asarray(rec_tau_s, dtype=np.float64)
    active_edges = np.argwhere(allen_mask)
    n_edges = int(active_edges.shape[0])
    f_ab_idx = np.flatnonzero(B_AB)[::2]
    f_gm_idx = np.flatnonzero(B_GM40)[::4]
    omega_opt = 2.0 * np.pi * FREQS[np.concatenate([f_ab_idx, f_gm_idx])]
    omega_full = 2.0 * np.pi * FREQS
    bounds = [(-9.0, float(np.log(g_max)))] * n_edges + [(-5.0, 5.0)] * 12

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g_vals = np.exp(np.clip(x[:n_edges], -9.0, float(np.log(g_max))))
        G = np.zeros((9, 9), dtype=np.float64)
        G[active_edges[:, 0], active_edges[:, 1]] = g_vals
        W = G / pt[:, None]
        A = np.diag(-1.0 / pt) + W * lcr.POP9_DALE_SIGNS[None, :]
        q_diag = np.exp(np.clip(x[n_edges : n_edges + 9], -6.0, 6.0))
        q_ext = np.exp(np.clip(x[n_edges + 9 : n_edges + 12], -6.0, 6.0))
        return G, W, A, q_diag, q_ext

    def _compute_S_I(W: np.ndarray, A: np.ndarray, q_diag: np.ndarray, q_ext: np.ndarray, omegas: np.ndarray) -> np.ndarray:
        n_f = omegas.size
        S_I = np.zeros((n_f, 9, 9), dtype=np.complex128)
        eye9 = np.eye(9, dtype=np.complex128)
        Q_mat = np.diag(q_diag)
        H_rec = 1.0 / (1.0 + 1j * omegas[:, None] * rt[None, :])
        M_base = np.zeros((9, 9), dtype=np.float64)
        for li in range(3):
            e_row = 3 * li
            for r in range(3):
                p = 3 * li + r
                for lp in range(3):
                    j = 3 * lp + r
                    M_base[p, j] = lcr.REC_SIGNS[r] * W[e_row, j]
        for fi in range(n_f):
            res = np.linalg.inv(1j * omegas[fi] * eye9 - A)
            S_x = res @ Q_mat @ res.conj().T
            M_f = M_base * H_rec[fi, np.arange(9) % 3][:, None]
            S_rec = M_f @ S_x @ M_f.conj().T
            for li in range(3):
                p_ampa = 3 * li
                S_rec[p_ampa, p_ampa] += (abs(H_rec[fi, 0]) ** 2) * q_ext[li]
            S_I[fi] = 0.5 * (S_rec + S_rec.conj().T)
        return S_I

    def _obj(x: np.ndarray) -> float:
        _, W, A, q_diag, q_ext = _unpack(x)
        max_re = float(np.max(np.linalg.eigvals(A).real))
        if max_re > -stability_margin_s:
            return 10.0 + 2.0 * (max_re + stability_margin_s) + 0.05 * ((max_re + stability_margin_s) ** 2)
        S_sub = _compute_S_I(W, A, q_diag, q_ext, omega_opt)
        n_ab_f = f_ab_idx.size
        loss = 0.0
        for a in train_areas:
            Kb = K_bars[a]
            P_ab = np.maximum(np.einsum("cfp,fpq,cfq->cf", Kb[:, f_ab_idx, :], S_sub[:n_ab_f], Kb[:, f_ab_idx, :].conj()).real, 0.0)
            P_gm = np.maximum(np.einsum("cfp,fpq,cfq->cf", Kb[:, f_gm_idx, :], S_sub[n_ab_f:], Kb[:, f_gm_idx, :].conj()).real, 0.0)
            rab = _pearson(((P_ab - P_ab.mean(0, keepdims=True)) / np.maximum(P_ab.std(0, keepdims=True), 1e-12)).mean(1), TGT_AB)
            rgm = _pearson(((P_gm - P_gm.mean(0, keepdims=True)) / np.maximum(P_gm.std(0, keepdims=True), 1e-12)).mean(1), TGT_GM40)
            loss -= (rab + rgm) / float(len(train_areas))
        return loss

    rng = np.random.default_rng(int(seed))
    best_val = 1e9
    best_x = np.concatenate([np.full(n_edges, min(0.0, float(np.log(g_max)) - 0.5)), np.zeros(12)])
    for ri in range(n_restarts):
        x0 = np.concatenate([
            rng.uniform(-2.5, float(np.log(g_max)) - 0.1, size=n_edges),
            rng.normal(0.0, 0.5, size=12),
        ]) if ri > 0 else best_x.copy()
        res = optimize.minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = res.x.copy()

    G, W, A, q_diag, q_ext = _unpack(best_x)
    S_I_full = _compute_S_I(W, A, q_diag, q_ext, omega_full)
    return {"G": G, "W": W, "A": A, "q_diag": q_diag, "q_ext": q_ext, "S_I_full": S_I_full}


def _part1_transient_amplification(K_bars: dict[str, np.ndarray], allen_mask: np.ndarray) -> dict[str, Any]:
    t_grid = np.unique(np.concatenate([np.geomspace(1e-4, 0.05, 70), np.linspace(0.05, 0.5, 50)]))
    re_z_grid = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0])
    im_z_grid = 2.0 * np.pi * np.array([0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 80.0, 120.0])
    eye9 = np.eye(9, dtype=np.complex128)
    f_ab = FREQS[B_AB]
    f_gm = FREQS[B_GM40]

    out: dict[str, Any] = {}
    m0_fits: dict[float, dict[str, Any]] = {}
    for gm in (0.5, 1.0, 2.0, 4.0):
        fit = _fit_gain_bounded_m0(
            K_bars, allen_mask, g_max=float(gm), train_areas=("V1_macaque",),
            n_restarts=2, seed=20261211 + int(round(gm * 100)),
        )
        m0_fits[float(gm)] = fit
        A = fit["A"]
        eigs = np.linalg.eigvals(A)
        alpha_A = float(np.max(eigs.real))
        omega_A = float(np.max(np.linalg.eigvalsh(0.5 * (A + A.T))))

        norms_t = [float(np.linalg.norm(linalg.expm(A * t), ord=2)) for t in t_grid]
        idx_pk = int(np.argmax(norms_t))
        m_peak = norms_t[idx_pk]
        t_peak_ms = float(t_grid[idx_pk] * 1000.0)

        kreiss_lb = 0.0
        for rz in re_z_grid:
            for iz in im_z_grid:
                z = complex(rz, iz)
                val = float(rz * np.linalg.norm(np.linalg.inv(z * eye9 - A), ord=2))
                if val > kreiss_lb:
                    kreiss_lb = val

        res_ab = max(float(np.linalg.norm(np.linalg.inv(1j * 2.0 * np.pi * f * eye9 - A), ord=2)) for f in f_ab)
        res_gm = max(float(np.linalg.norm(np.linalg.inv(1j * 2.0 * np.pi * f * eye9 - A), ord=2)) for f in f_gm)

        P_lyap = linalg.solve_continuous_lyapunov(A, -np.eye(9, dtype=np.float64))
        h2_actual = float(np.trace(P_lyap))
        h2_normal_equiv = float(np.sum(1.0 / np.maximum(-2.0 * eigs.real, 1e-12)))
        h2_amp_ratio = h2_actual / max(h2_normal_equiv, 1e-12)

        # Evaluate spectral score to verify fit consistency
        P_v1 = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_bars["V1_macaque"], fit["S_I_full"], K_bars["V1_macaque"].conj()).real, 0.0)
        sc = _score_power_map_full(P_v1)

        out[f"G_max_{gm}"] = {
            "g_max": float(gm),
            "spectral_abscissa_s_inv": alpha_A,
            "numerical_abscissa_s_inv": omega_A,
            "M_peak_expm_2norm": m_peak,
            "t_peak_ms": t_peak_ms,
            "kreiss_constant_lb": kreiss_lb,
            "peak_resolvent_ab": res_ab,
            "peak_resolvent_gm40": res_gm,
            "h2_trace_P": h2_actual,
            "h2_normal_equiv": h2_normal_equiv,
            "h2_amplification_ratio": h2_amp_ratio,
            "V1_r_ab": sc["r_ab"],
            "V1_r_gm40": sc["r_gm40"],
            "t_grid_ms_sample": [float(t * 1000.0) for t in t_grid[::6]],
            "expm_2norm_sample": [norms_t[i] for i in range(0, len(t_grid), 6)],
        }
    return {"by_g_max": out, "_m0_fits": m0_fits}


def _part2_adex_mechanistic_gap(
    m0_fits: dict[float, dict[str, Any]],
    pop_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """2A. Open-loop susceptibilities; 2B. Effective loop gain G_eff(f); 2C. Eigenmode alignment."""
    dt_ms = 0.2
    duration_s = 5.0
    discard_ms = 1000
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_s = duration_s - (discard_ms / 1000.0)

    spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=0)
    n_per_layer = 50
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph_base = ec.build_eph1_operators_for_emergence_spec(spec, 0.0)
    n_eph_ch = int(eph_base["R_eph"].shape[0])
    R_zero = np.zeros_like(eph_base["R_eph"])
    e_zero = np.zeros_like(eph_base["e_op"])

    # Broadband 1..150 Hz zero-mean probe current (RMS = 25 pA)
    rng_p = np.random.default_rng(12345)
    raw_probe = rng_p.normal(0.0, 1.0, size=n_steps)
    sos = signal.butter(4, 150.0, btype="low", fs=1000.0 / dt_ms, output="sos")
    filt_probe = signal.sosfiltfilt(sos, raw_probe)
    filt_probe = (filt_probe - np.mean(filt_probe)) * (25.0 / max(float(np.std(filt_probe)), 1e-12))
    q_replay = np.zeros((n_steps, n_eph_ch), dtype=np.float32)
    q_replay[:, 0] = filt_probe.astype(np.float32)
    probe_1ms = filt_probe[discard_steps:].reshape(int(round(eval_s * 1000.0)), 5).mean(axis=1)

    ext_hz_base = {"S": 1200.0, "M": 1200.0, "D": 1200.0}
    lam_vec = np.asarray([ext_hz_base[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    w_zero = np.zeros_like(spec["edge_weight_nS"])

    # 2A. Open-loop population susceptibilities per cell type (E, PV, SST)
    susceptibilities: dict[str, Any] = {}
    chi_curves: dict[str, np.ndarray] = {}
    freqs_w_ref: np.ndarray | None = None
    tau_mem_nom = {"E": 0.010, "PV": 0.005, "SST": 0.020}

    for ct in ("E", "PV", "SST"):
        C_probe = np.zeros((spec["n_total"], n_eph_ch), dtype=np.float32)
        target_mask = np.zeros(spec["n_total"], dtype=bool)
        for lay in em.LAYERS:
            sl = spec["pop_slices"][f"{lay}_{ct}"]
            C_probe[sl, 0] = 1.0
            target_mask[sl] = True

        sim = ec.simulate_adex_with_ephaptic_and_currents(
            spec["params"],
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
            key=jax.random.PRNGKey(5000 + hash(ct) % 100),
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
        # Rate in Hz per 1 ms bin
        rate_1ms = sp_eval.reshape(int(round(eval_s * 1000.0)), 5, n_tgt).sum(axis=(1, 2)) / (float(n_tgt) * 1e-3)
        mean_rate = float(np.mean(rate_1ms))

        fw, p_ii = signal.welch(probe_1ms, fs=1000.0, nperseg=512, noverlap=256)
        _, p_ri = signal.csd(rate_1ms - mean_rate, probe_1ms, fs=1000.0, nperseg=512, noverlap=256)
        # Convert Hz/pA -> Hz/nA by multiplying by 1000
        chi_f = (p_ri / np.maximum(p_ii, 1e-30)) * 1000.0
        freqs_w_ref = fw
        chi_curves[ct] = chi_f

        ab_m = (fw >= 10.0) & (fw <= 30.0)
        gm_m = (fw >= 40.0) & (fw <= 100.0)
        low_m = (fw >= 2.0) & (fw <= 8.0)
        mag = np.abs(chi_f)
        mag_low = float(np.mean(mag[low_m]))
        hi_idx = np.flatnonzero((fw >= 5.0) & (mag < mag_low / np.sqrt(2.0)))
        f3db = float(fw[hi_idx[0]]) if hi_idx.size > 0 else float(fw[-1])
        lin_f3db = float(1.0 / (2.0 * np.pi * tau_mem_nom[ct]))

        susceptibilities[ct] = {
            "open_loop_mean_rate_hz": mean_rate,
            "chi_mag_ab_hz_per_nA": float(np.mean(mag[ab_m])),
            "chi_mag_gm40_hz_per_nA": float(np.mean(mag[gm_m])),
            "chi_phase_ab_rad": float(np.angle(np.mean(chi_f[ab_m]))),
            "chi_phase_gm40_rad": float(np.angle(np.mean(chi_f[gm_m]))),
            "chi_gm_over_ab_ratio": float(np.mean(mag[gm_m]) / max(float(np.mean(mag[ab_m])), 1e-12)),
            "f_3db_hz": f3db,
            "linear_model_f_3db_hz": lin_f3db,
        }

    # 2B. Effective frequency-dependent dimensionless loop gain G_eff^AdEx(f)
    assert freqs_w_ref is not None
    idx_20 = int(np.argmin(np.abs(freqs_w_ref - 20.0)))
    idx_60 = int(np.argmin(np.abs(freqs_w_ref - 60.0)))
    v_bar = -58.0  # mV typical subthreshold working potential
    d_syn_s = em.DELAY_MS * 1e-3
    pop9 = [(lay, ct) for lay in ("S", "M", "D") for ct in ("E", "PV", "SST")]
    nct_all = [""] * spec["n_total"]
    for pname, sl in spec["pop_slices"].items():
        _, ct = pname.split("_")
        for idx in range(sl.start, sl.stop):
            nct_all[idx] = ct

    # Reference linear dimensionless gain matrix at 20 Hz and 60 Hz for G_max=0.5 and G_max=2.0
    lin_gains = {}
    pt_nom = lcr.POP9_TAU_MS * 1e-3
    for gm_ref in (0.5, 2.0):
        G_lin = m0_fits[gm_ref]["G"] * lcr.POP9_DALE_SIGNS[None, :]
        # Frequency-dependent transfer H_i(f) = 1 / (1 + i 2 pi f tau_i)
        res_f = {}
        for flabel, f_hz in (("20Hz", 20.0), ("60Hz", 60.0)):
            h_i = 1.0 / (1.0 + 1j * 2.0 * np.pi * f_hz * pt_nom)
            Gf = h_i[:, None] * G_lin
            res_f[flabel] = {
                "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(Gf)))),
                "op_2norm": float(np.linalg.norm(Gf, ord=2)),
            }
        lin_gains[f"G_max_{gm_ref}"] = res_f

    # Target S_I from G_max = 0.5 linear circuit for eigenmode comparison
    S_lin_full = m0_fits[0.5]["S_I_full"]
    S_lin_ab = np.mean(S_lin_full[B_AB], axis=0)
    S_lin_gm = np.mean(S_lin_full[B_GM40], axis=0)

    def _eigenmode_alignment(S_adex: np.ndarray, S_lin: np.ndarray) -> dict[str, Any]:
        ea_vals, ea_vecs = np.linalg.eigh(0.5 * (S_adex + S_adex.conj().T))
        el_vals, el_vecs = np.linalg.eigh(0.5 * (S_lin + S_lin.conj().T))
        idx_a = np.argsort(ea_vals)[::-1]
        idx_l = np.argsort(el_vals)[::-1]
        ea_vals = np.maximum(ea_vals[idx_a], 0.0)
        el_vals = np.maximum(el_vals[idx_l], 0.0)
        Ua = ea_vecs[:, idx_a]
        Ul = el_vecs[:, idx_l]
        u1_ov = float(abs(np.vdot(Ua[:, 0], Ul[:, 0])) ** 2)
        sub3_ov = float(np.sum(np.abs(Ua[:, :3].conj().T @ Ul[:, :3]) ** 2) / 3.0)
        frob_cos = float(np.real(np.vdot(S_adex, S_lin)) / max(np.linalg.norm(S_adex) * np.linalg.norm(S_lin), 1e-30))
        erank, pr = lcr._effective_rank_stats(S_adex)
        return {
            "top3_var_frac_adex": [float(v / max(np.sum(ea_vals), 1e-30)) for v in ea_vals[:3]],
            "top3_var_frac_lin": [float(v / max(np.sum(el_vals), 1e-30)) for v in el_vals[:3]],
            "effective_rank_adex": erank,
            "participation_ratio_adex": pr,
            "u1_overlap_sq": u1_ov,
            "top3_subspace_overlap": sub3_ov,
            "frobenius_cosine_sim": frob_cos,
        }

    # Closed-loop GPU AdEx runs for S0, S2, S3 (seed=0, 6.0s)
    dur_cl = 6.0
    disc_cl = 1000
    n_steps_cl = int(round((dur_cl * 1000.0) / dt_ms))
    disc_steps_cl = int(round(disc_cl / dt_ms))
    arm_ext = {
        "S0_baseline_L0": {"S": 1200.0, "M": 1200.0, "D": 1200.0},
        "S2_M0_pathway_transfer": {"S": 1100.0, "M": 1150.0, "D": 950.0},
        "S3_M0_pathway_plus_M_local": {"S": 1100.0, "M": 950.0, "D": 950.0},
    }
    arm_analysis: dict[str, Any] = {}

    for arm_name, ext_hz in arm_ext.items():
        w_arm, _ = _scale_spiking_weights(spec, arm_name)
        # Compute 9x9 static synaptic charge matrix M_syn[p, q] (nA*s / spike)
        M_syn = np.zeros((9, 9), dtype=np.float64)
        tau_rec_by_p = np.zeros(9, dtype=np.float64)
        rev_arr = np.asarray(spec["receptor_reversal_mV"], dtype=np.float64)
        tau_rec_arr = np.asarray(spec["receptor_tau_ms"], dtype=np.float64) * 1e-3

        pre_arr = spec["edge_pre"]
        post_arr = spec["edge_post"]
        rec_arr = spec["edge_receptor"]
        # Accumulate total weight sum onto post-population p from pre-population q, divided by N_p
        pop_index = {(lay, ct): i for i, (lay, ct) in enumerate(pop9)}
        w_sum_pq = np.zeros((9, 9), dtype=np.float64)
        rec_q = np.zeros(9, dtype=np.int32)
        for q_idx, (_, ct_q) in enumerate(pop9):
            rec_q[q_idx] = em._receptor_for_ctype(ct_q)
        for ei in range(w_arm.size):
            pi = pop_index[(spec["neuron_layer"][int(post_arr[ei])], nct_all[int(post_arr[ei])])]
            qi = pop_index[(spec["neuron_layer"][int(pre_arr[ei])], nct_all[int(pre_arr[ei])])]
            w_sum_pq[pi, qi] += float(w_arm[ei])
        for pi, (lp, cp) in enumerate(pop9):
            n_p = spec["pop_slices"][f"{lp}_{cp}"].stop - spec["pop_slices"][f"{lp}_{cp}"].start
            for qi in range(9):
                r_idx = rec_q[qi]
                tau_r = tau_rec_arr[r_idx]
                tau_rec_by_p[qi] = tau_r
                # 1 nS * 1 mV = 1 pA = 1e-3 nA
                M_syn[pi, qi] = (w_sum_pq[pi, qi] / float(n_p)) * (rev_arr[r_idx] - v_bar) * tau_r * 1e-3

        geff_summary = {}
        for flabel, f_idx, f_hz in (("20Hz", idx_20, 20.0), ("60Hz", idx_60, 60.0)):
            chi_p = np.array([chi_curves[cp][f_idx] for _, cp in pop9], dtype=np.complex128)
            h_syn_q = np.exp(-1j * 2.0 * np.pi * f_hz * d_syn_s) / (1.0 + 1j * 2.0 * np.pi * f_hz * tau_rec_by_p)
            G_eff = chi_p[:, None] * M_syn * h_syn_q[None, :]
            rho_eff = float(np.max(np.abs(np.linalg.eigvals(G_eff))))
            norm_eff = float(np.linalg.norm(G_eff, ord=2))
            geff_summary[flabel] = {
                "spectral_radius": rho_eff,
                "op_2norm": norm_eff,
                "max_abs_entry": float(np.max(np.abs(G_eff))),
                "ratio_vs_lin_G0p5": float(rho_eff / max(lin_gains["G_max_0.5"][flabel]["spectral_radius"], 1e-12)),
                "ratio_vs_lin_G2p0": float(rho_eff / max(lin_gains["G_max_2.0"][flabel]["spectral_radius"], 1e-12)),
            }

        # Closed-loop AdEx simulation for S_I eigenmode alignment
        lam_cl = np.asarray([ext_hz[lay] * (dt_ms / 1000.0) for lay in spec["neuron_layer"]], dtype=np.float64)
        sim_cl = ec.simulate_adex_with_ephaptic_and_currents(
            spec["params"],
            n_steps=n_steps_cl,
            dt_ms=dt_ms,
            edge_pre=spec["edge_pre"],
            edge_post=spec["edge_post"],
            edge_weight_nS=w_arm,
            edge_receptor=spec["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"],
            receptor_tau_ms=spec["receptor_tau_ms"],
            I_ext_pA=np.zeros(spec["n_total"], dtype=np.float32),
            ext_targets=spec["ext_targets"],
            ext_lambda=lam_cl,
            ext_weight_nS=float(spec["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(9000),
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
        arr = np.asarray(sim_cl["I_tot_1ms"][disc_cl:], dtype=np.float64)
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

        arm_analysis[arm_name] = {
            "all_finite": bool(sim_cl["all_finite"]),
            "effective_loop_gain": geff_summary,
            "eigenmode_alignment_ab": _eigenmode_alignment(S_adex_ab, S_lin_ab),
            "eigenmode_alignment_gm40": _eigenmode_alignment(S_adex_gm, S_lin_gm),
        }

    return {
        "open_loop_susceptibilities": susceptibilities,
        "linear_reference_gains": lin_gains,
        "v_bar_mV_assumed": v_bar,
        "closed_loop_adex_arms": arm_analysis,
    }


def _part3_cross_area_residuals(
    K_bars: dict[str, np.ndarray],
    allen_mask: np.ndarray,
    m0_fits: dict[float, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify forward-operator divergence, Chen 2023 density shifts, and counterfactual residual attribution."""
    tensor = json.loads(em.MACAQUE_TENSOR_PATH.read_text(encoding="utf-8"))
    area_map = {"V1_macaque": "V1", "V4_IT_macaque": "V4", "dlPFC_macaque": "46d"}
    layer_groups = {"S": ("L2", "L3"), "M": ("L4",), "D": ("L5", "L6")}

    chen_9pop_shares: dict[str, np.ndarray] = {}
    for sgf_name, t_name in area_map.items():
        lays6 = tensor["areas"][t_name]["layers_6"]
        vec = []
        for lay in ("S", "M", "D"):
            for ct in ("E", "PV", "SST"):
                w = sum(float(lays6[sl]["derived_neuronal_share_of_area"]) * float(lays6[sl]["derived_neuronal_simplex"][ct]) for sl in layer_groups[lay])
                vec.append(w)
        arr = np.asarray(vec, dtype=np.float64)
        chen_9pop_shares[sgf_name] = arr / np.sum(arr)

    def _js_div(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        kp = float(np.sum(np.where(p > 1e-15, p * np.log2(p / np.maximum(m, 1e-15)), 0.0)))
        kq = float(np.sum(np.where(q > 1e-15, q * np.log2(q / np.maximum(m, 1e-15)), 0.0)))
        return 0.5 * (kp + kq)

    K_v1 = K_bars["V1_macaque"]
    area_divergence = {}
    for a, Kb in K_bars.items():
        div_ab = float(np.linalg.norm(Kb[:, B_AB, :] - K_v1[:, B_AB, :]) / max(np.linalg.norm(K_v1[:, B_AB, :]), 1e-12))
        div_gm = float(np.linalg.norm(Kb[:, B_GM40, :] - K_v1[:, B_GM40, :]) / max(np.linalg.norm(K_v1[:, B_GM40, :]), 1e-12))
        area_divergence[a] = {
            "K_rel_frobenius_diff_vs_V1_ab": div_ab,
            "K_rel_frobenius_diff_vs_V1_gm40": div_gm,
            "chen2023_js_div_vs_V1_bits": _js_div(chen_9pop_shares[a], chen_9pop_shares["V1_macaque"]),
            "macaque_priors": sgf.MACAQUE_AREA_PRIORS[a],
            "chen2023_9pop_shares": chen_9pop_shares[a].tolist(),
        }

    # Counterfactual attribution at G_max = 2.0
    S_v1_fit = m0_fits[2.0]["S_I_full"]
    # Also refit LOAO holdout_V4_IT_macaque (train on V1 + dlPFC) and area-specific M0 fits
    fit_loao_v4 = _fit_gain_bounded_m0(
        K_bars, allen_mask, g_max=2.0, train_areas=("V1_macaque", "dlPFC_macaque"), n_restarts=2, seed=20261512
    )
    counterfactuals: dict[str, Any] = {}
    for a, Kb in K_bars.items():
        # 1. V1 circuit S_I evaluated on area K_area
        P_v1_on_a = np.maximum(np.einsum("cfp,fpq,cfq->cf", Kb, S_v1_fit, Kb.conj()).real, 0.0)
        # 2. V1 circuit S_I reweighted by Chen2023 population-share ratio (sqrt(p_a / p_v1))
        ratio = np.sqrt(np.maximum(chen_9pop_shares[a], 1e-6) / np.maximum(chen_9pop_shares["V1_macaque"], 1e-6))
        S_chen = S_v1_fit * np.outer(ratio, ratio)[None, :, :]
        P_chen_on_a = np.maximum(np.einsum("cfp,fpq,cfq->cf", Kb, S_chen, Kb.conj()).real, 0.0)
        # 3. Area-specific reoptimized M0 (upper bound of linear circuit on K_area)
        fit_a = _fit_gain_bounded_m0(K_bars, allen_mask, g_max=2.0, train_areas=(a,), n_restarts=2, seed=20261600 + hash(a) % 100)
        P_opt_a = np.maximum(np.einsum("cfp,fpq,cfq->cf", Kb, fit_a["S_I_full"], Kb.conj()).real, 0.0)
        counterfactuals[a] = {
            "V1_circuit_on_K_area": _score_power_map_full(P_v1_on_a),
            "V1_circuit_plus_Chen2023_reweight": _score_power_map_full(P_chen_on_a),
            "area_reoptimized_M0": _score_power_map_full(P_opt_a),
        }

    # Include preserved sealed LOAO holdout numbers for cross-reference
    sealed_realiz = json.loads(IN_REALIZ_JSON.read_text(encoding="utf-8"))
    preserved_loao = {
        k: v["held_out_eval"]
        for k, v in sealed_realiz["part1b_gain_bounded_linear_circuit_audits"]["leave_one_area_out_holdout_at_G2"].items()
    }
    P_loao_v4 = np.maximum(np.einsum("cfp,fpq,cfq->cf", K_bars["V4_IT_macaque"], fit_loao_v4["S_I_full"], K_bars["V4_IT_macaque"].conj()).real, 0.0)
    return {
        "area_biological_divergence": area_divergence,
        "counterfactual_residual_matrix_G2": counterfactuals,
        "loao_V4_reproduced": _score_power_map_full(P_loao_v4),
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

    print("[Part 1] Computing actual transient amplification, Kreiss LB, resolvent & H2 ratio...", flush=True)
    part1_full = _part1_transient_amplification(K_bars, allen_mask)
    m0_fits = part1_full.pop("_m0_fits")
    for k, v in part1_full["by_g_max"].items():
        print(f"  {k}: M_peak={v['M_peak_expm_2norm']:.3f} @ {v['t_peak_ms']:.1f}ms, K_LB={v['kreiss_constant_lb']:.3f}, H2_amp={v['h2_amplification_ratio']:.3f}", flush=True)

    print("[Part 2] Running GPU open-loop susceptibilities, G_eff(f), and eigenmode alignment...", flush=True)
    part2 = _part2_adex_mechanistic_gap(m0_fits, pop_data)
    for ct, s in part2["open_loop_susceptibilities"].items():
        print(f"  chi_{ct}: ab={s['chi_mag_ab_hz_per_nA']:.1f}, gm={s['chi_mag_gm40_hz_per_nA']:.1f} Hz/nA, f3dB={s['f_3db_hz']:.1f} Hz (lin={s['linear_model_f_3db_hz']:.1f} Hz)", flush=True)

    print("[Part 3] Attributing cross-area LOAO residuals...", flush=True)
    part3 = _part3_cross_area_residuals(K_bars, allen_mask, m0_fits)

    res = {
        "schema_version": "lansa_adex_transfer_and_area_residuals_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "backend": jax.default_backend(),
        "part1_transient_amplification_and_resolvent": part1_full["by_g_max"],
        "part2_adex_mechanistic_transfer_gap": part2,
        "part3_cross_area_loao_residuals": part3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
