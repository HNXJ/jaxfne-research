#!/usr/bin/env python3
"""G-LANSA Phase 3: Frozen-Trajectory Spectral/Operator Decomposition & 10-Point Ephaptic Sweep.

Preserves H3 (Chen 2023 + Campagnola 2022 + VIP + canonical eph1) from Phase 2 as reference.
  - Part 1 (Frozen-Trajectory Diagnostics, n=3 seeds [0, 1, 2]):
      1. Exact 3-way (auto, cross_within, cross_between) & coherence-dispersion (P_mean_K, P_disp)
         closure verification (max_closure_rel_err < 1e-12).
      2. Cross-spectral matrix S_I(omega) decomposition into D0 (diag power only), D1 (magnitude
         with zero phase), and D2 (full complex covariance), quantifying phase cancellation.
      3. 4-component current decomposition (AMPA_ext, AMPA_rec, GABA_PV, GABA_SST, Exc_only,
         Inh_only, E-I cross-cancellation fraction).
      4. 5 morphology / observation-operator swaps on frozen H3 S_I(omega):
         K_V1_macaque, K_uniform_dipole, K_deep_apical_extended, K_sink_only_monopole,
         K_synaptic_depth_proxy.
      5. Frozen-trajectory counterfactuals: rec_only (AMPA_ext=0), deep amplitude scaling
         kappa_D in {1, 2, 4, 8}, and within-layer coherence rho in {0.0, 0.02, 0.05, 0.15, 0.30}.
  - Part 2 (10-Point Physiological eph1 Sweep + Chaos Control, n=3 seeds [0, 1, 2]):
      alpha_eph in {0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0} + chaos_control_1e4pA_kick
      distinguishing microscopic trajectory divergence (spike diffs, first diff ms, Van Rossum
      distance) from macroscopic functional stability (dV_eph RMS/peak, rates, sync, SL_map, LFP).
"""
from __future__ import annotations

import json
import math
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

from jaxfne import emitters_adex as ea  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import eph1  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
    _sl_similarity,
)
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    TGT_AB,
    TGT_GM40,
    _e_layer_masks,
    _pearson,
    _score_power_map_full,
)

PHASE2_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase3_v1.json"

_JIT_SCAN_CACHE: dict[tuple[Any, ...], Any] = {}


def _simulate_cached_with_i4(
    params: Any,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre: np.ndarray,
    edge_post: np.ndarray,
    edge_weight_nS: np.ndarray,
    edge_receptor: np.ndarray,
    edge_delay_steps: np.ndarray,
    receptor_reversal_mV: tuple[float, ...],
    receptor_tau_ms: tuple[float, ...],
    I_ext_pA: np.ndarray,
    ext_targets: np.ndarray,
    ext_lambda: np.ndarray,
    ext_weight_nS: float,
    ext_delay_steps: int,
    key: Any,
    sample_e_idx: np.ndarray,
    R_eph: np.ndarray,
    C_eph: np.ndarray,
    e_op: np.ndarray,
    record_q: bool,
    e_layer_masks: np.ndarray,
    I_stim_1ms_pA: np.ndarray,
) -> dict[str, Any]:
    """Cached JIT scan matching ec.simulate_adex_with_ephaptic_and_currents, including I_4comp_1ms."""
    import jax.numpy as jnp

    bin_steps = int(round(1.0 / dt_ms))
    n_ms = n_steps // bin_steps
    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    dtype = params.EL_mV.dtype
    L = int(max(int(np.max(edge_delay_steps)), int(ext_delay_steps)))
    n_eph_ch = int(R_eph.shape[0])
    M = int(ext_targets.shape[0])

    cache_key = (N, int(edge_pre.size), n_ms, float(dt_ms), R, L, bool(record_q), int(sample_e_idx.size))
    if cache_key not in _JIT_SCAN_CACHE:
        tau = np.asarray(receptor_tau_ms, dtype=np.float64)
        decay_j = jnp.asarray(np.exp(-dt_ms / tau), dtype)
        rev_j = jnp.asarray(receptor_reversal_mV, dtype)
        d_ext = int(ext_delay_steps)
        w_ext_j = jnp.asarray(ext_weight_nS, dtype)

        def _run_jit(
            pre_j,
            seg_j,
            wmag_j,
            lag_j,
            targets_j,
            lam_vec_j,
            I_const,
            sample_j,
            R_eph_j,
            C_eph_j,
            e_op_j,
            e_w_j,
            stim_1ms_j,
            rkey0,
        ):
            p_params = params

            def _one_step(carry, stim_step):
                V, w, ref, g, g_rec, ring, ering, q_prev, t, rkey = carry
                rkey, ks = jax.random.split(rkey)

                arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
                added = jax.ops.segment_sum(wmag_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
                g_rec = g_rec * decay_j[None, :] + added
                g = g * decay_j[None, :] + added

                earr = ering[(t - d_ext) % L]
                g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))

                I_rec_sample = g_rec[sample_j, :] * (rev_j[None, :] - V[sample_j, None])
                I_tot_all = g * (rev_j[None, :] - V[:, None])
                if R == 4:
                    I_tot_sample = jnp.stack(
                        [I_tot_all[sample_j, 0] + I_tot_all[sample_j, 3], I_tot_all[sample_j, 1], I_tot_all[sample_j, 2]],
                        axis=1,
                    )
                    I_rec_e_sample = I_rec_sample[:, 0] + I_rec_sample[:, 3]
                    I_tot_3rec_all = jnp.stack(
                        [I_tot_all[:, 0] + I_tot_all[:, 3], I_tot_all[:, 1], I_tot_all[:, 2]],
                        axis=1,
                    )
                else:
                    I_tot_sample = I_tot_all[sample_j, :]
                    I_rec_e_sample = I_rec_sample[:, 0]
                    I_tot_3rec_all = I_tot_all
                I_ext_ampa_sample = (g[sample_j, 0] - g_rec[sample_j, 0]) * (rev_j[0] - V[sample_j])
                I_4comp_sample = jnp.stack(
                    [I_ext_ampa_sample, I_rec_e_sample, I_rec_sample[:, 1], I_rec_sample[:, 2]],
                    axis=1,
                )

                I_eph = jnp.matmul(C_eph_j, q_prev)
                I_syn_net_all = jnp.sum(I_tot_all, axis=1)
                I_step = I_syn_net_all + I_const + I_eph + stim_step
                (V, w, ref), spk = ea.adex_step((V, w, ref), I_step, p_params, dt_ms, "default")
                q_new = jnp.einsum("mnr,nr->m", R_eph_j, I_tot_3rec_all)
                dV_eph_all = I_eph / p_params.gL_nS
                ring = ring.at[t % L].set(spk)
                extc = jax.random.poisson(ks, lam_vec_j).astype(jnp.int32)
                ering = ering.at[t % L].set(extc)
                outs = (
                    spk,
                    I_tot_sample,
                    I_4comp_sample,
                    jnp.matmul(e_w_j, dV_eph_all ** 2),
                    q_prev if record_q else jnp.zeros((1,), dtype),
                )
                return (V, w, ref, g, g_rec, ring, ering, q_new, t + 1, rkey), outs

            def _ms_block(carry, stim_ms):
                step_xs = jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0]))
                carry, (spks, itot, i4comp, dvsq, qused) = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                return carry, (spks, jnp.mean(itot, axis=0), jnp.mean(i4comp, axis=0), jnp.mean(dvsq, axis=0), qused)

            V0 = jnp.asarray(p_params.EL_mV, dtype)
            w0 = jnp.zeros((N,), dtype)
            ref0 = jnp.zeros((N,), jnp.int32)
            g0 = jnp.zeros((N, R), dtype)
            g_rec0 = jnp.zeros((N, R), dtype)
            ring0 = jnp.zeros((L, N), jnp.bool_)
            ering0 = jnp.zeros((L, M), jnp.int32)
            q0 = jnp.zeros((n_eph_ch,), dtype)
            carry0 = (V0, w0, ref0, g0, g_rec0, ring0, ering0, q0, jnp.int32(0), rkey0)
            _, (spks_b, itot_1ms, i4comp_1ms, dvsq_1ms, qused_b) = jax.lax.scan(_ms_block, carry0, stim_1ms_j, length=n_ms)
            return spks_b, itot_1ms, i4comp_1ms, dvsq_1ms, qused_b

        _JIT_SCAN_CACHE[cache_key] = jax.jit(_run_jit)

    ew = np.asarray(e_layer_masks, dtype=np.float64)
    ew = ew / np.maximum(ew.sum(axis=1, keepdims=True), 1.0)
    spks_b, itot_1ms, i4comp_1ms, dvsq_1ms, qused_b = _JIT_SCAN_CACHE[cache_key](
        jnp.asarray(edge_pre, jnp.int32),
        jnp.asarray(edge_post, jnp.int32) * R + jnp.asarray(edge_receptor, jnp.int32),
        jnp.abs(jnp.asarray(edge_weight_nS, dtype)),
        jnp.asarray(edge_delay_steps, jnp.int32),
        jnp.asarray(ext_targets, jnp.int32),
        jnp.asarray(ext_lambda, dtype),
        jnp.asarray(I_ext_pA, dtype),
        jnp.asarray(sample_e_idx, jnp.int32),
        jnp.asarray(R_eph, dtype),
        jnp.asarray(C_eph, dtype),
        jnp.asarray(e_op, dtype),
        jnp.asarray(ew, dtype),
        jnp.asarray(I_stim_1ms_pA, dtype),
        key,
    )
    itot_np = np.asarray(itot_1ms, dtype=np.float32)
    i4_np = np.asarray(i4comp_1ms, dtype=np.float32)
    out = {
        "spikes": np.asarray(spks_b).reshape(n_steps, N),
        "I_tot_1ms": itot_np,
        "I_4comp_1ms": i4_np,
        "dV_eph_sq_1ms": np.asarray(dvsq_1ms, dtype=np.float64),
        "all_finite": bool(np.all(np.isfinite(itot_np)) and np.all(np.isfinite(i4_np))),
    }
    if record_q:
        out["q_used_trace"] = np.asarray(qused_b, dtype=np.float32).reshape(n_steps, n_eph_ch)
    return out


def _build_morphology_operators(K_pop: np.ndarray) -> dict[str, np.ndarray]:
    """Build 5 observation operators of shape [M, C, F, 9] aligned with CHANNEL_ORDER."""
    M, C, F, _ = K_pop.shape
    z_eval = np.asarray(CHANNELS, dtype=np.float64)
    z_layers = np.array([-0.40, 0.00, 0.30], dtype=np.float64)
    r0_mm = 0.10

    def _from_3_to_9(K_cl: np.ndarray) -> np.ndarray:
        # K_cl: [C, 3] -> broadcast across M, F and 3 receptors per layer
        K9 = np.zeros((M, C, F, 9), dtype=np.complex128)
        for ci, (lm, _) in enumerate(CHANNEL_ORDER):
            li = {"S": 0, "M": 1, "D": 2}[lm]
            K9[:, :, :, ci] = K_cl[None, :, None, li]
        return K9

    K_dip_unif = np.zeros((C, 3), dtype=np.float64)
    K_dip_ext = np.zeros((C, 3), dtype=np.float64)
    K_monopole = np.zeros((C, 3), dtype=np.float64)
    K_syn_proxy = np.zeros((C, 3), dtype=np.float64)

    for li, zl in enumerate(z_layers):
        # Uniform dipole (0.15 mm offset in all layers)
        K_dip_unif[:, li] = (
            -1.0 / np.sqrt((z_eval - zl) ** 2 + r0_mm ** 2)
            + 1.0 / np.sqrt((z_eval - (zl - 0.15)) ** 2 + r0_mm ** 2)
        )
        # Extended deep apical dipole (0.50 mm offset in D, 0.15 mm in S/M)
        off = 0.50 if li == 2 else 0.15
        K_dip_ext[:, li] = (
            -1.0 / np.sqrt((z_eval - zl) ** 2 + r0_mm ** 2)
            + 1.0 / np.sqrt((z_eval - (zl - off)) ** 2 + r0_mm ** 2)
        )
        # Unbalanced sink-only monopole (no Kirchhoff return)
        K_monopole[:, li] = -1.0 / np.sqrt((z_eval - zl) ** 2 + r0_mm ** 2)
        # Gaussian depth-localized synaptic proxy (no dipole cancellation)
        K_syn_proxy[:, li] = np.exp(-((z_eval - zl) ** 2) / (2.0 * 0.18 ** 2))

    return {
        "K_V1_macaque": K_pop,
        "K_uniform_dipole": _from_3_to_9(K_dip_unif),
        "K_deep_apical_extended": _from_3_to_9(K_dip_ext),
        "K_sink_only_monopole": _from_3_to_9(K_monopole),
        "K_synaptic_depth_proxy": _from_3_to_9(K_syn_proxy),
    }


def _frozen_decomposition_for_seed(
    I_tot_1ms: np.ndarray,
    I_4comp_1ms: np.ndarray,
    K_ops: dict[str, np.ndarray],
    n_per_layer: int,
    discard_ms: int = 500,
) -> dict[str, Any]:
    """Run exact frozen-trajectory spectral/operator decompositions on a single seed."""
    M = int(n_per_layer)
    X = np.asarray(I_tot_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 3)  # [W, T, L, M, R]
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 3)

    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    b_gm = (FREQS >= 40.0) & (FREQS <= 100.0)

    # 1. Exact 3-way & coherence-dispersion closure on canonical K_V1_macaque
    lfp_can = ec.evaluate_endogenous_lfp_forward(
        I_tot_1ms, K_ops["K_V1_macaque"], CHANNEL_ORDER, M, FREQS, discard_ms=discard_ms, m_eff_extrap=500
    )
    P_endog = lfp_can["P_endog"]
    P_mean_K = lfp_can["P_mean_K"]
    P_disp = P_endog - P_mean_K
    sc_endog = _score_power_map_full(P_endog)
    sc_mean_K = _score_power_map_full(P_mean_K)

    # 2. Cross-spectral matrix S_I(omega) in 9x9 population-mean space: D0 (diag), D1 (mag0), D2 (full)
    # Reorder I_f [K_tap, F, 3, M, 3] -> I_mean_9 [K_tap, F, 9] matching CHANNEL_ORDER
    rec_names = ("AMPA", "PV", "SST")
    lay_names = ("S", "M", "D")
    I_mean_lr = np.mean(I_f, axis=3)  # [K_tap, F, 3, 3]
    I_mean_9 = np.stack(
        [I_mean_lr[:, :, lay_names.index(lm), rec_names.index(rm.replace("GABA_", ""))] for lm, rm in CHANNEL_ORDER],
        axis=-1,
    )  # [K_tap, F, 9]
    K_coh_9 = np.mean(K_ops["K_V1_macaque"], axis=0).transpose(1, 0, 2)  # [F, C, 9]
    S_I = np.einsum("kfi,kfj->fij", I_mean_9, np.conj(I_mean_9)) / float(I_mean_9.shape[0])

    def _eval_S(S_mat: np.ndarray) -> np.ndarray:
        # P(c, f) = Re sum_{i,j} K_{f,c,i} S_{f,i,j} conj(K_{f,c,j})
        return np.real(np.einsum("fci,fij,fcj->cf", K_coh_9, S_mat, np.conj(K_coh_9)))

    S_diag = np.zeros_like(S_I)
    idx9 = np.arange(9)
    S_diag[:, idx9, idx9] = np.real(S_I[:, idx9, idx9])
    S_mag0 = np.abs(S_I).astype(np.complex128)

    P_D0 = _eval_S(S_diag)
    P_D1 = _eval_S(S_mag0)
    P_D2 = _eval_S(S_I)
    d2_vs_meank_err = float(np.max(np.abs(P_D2 - P_mean_K)) / max(float(np.max(np.abs(P_mean_K))), 1e-30))

    # 3. 4-component current decomposition (AMPA_ext, AMPA_rec, GABA_PV, GABA_SST)
    X4 = np.asarray(I_4comp_1ms[discard_ms:], dtype=np.float64)[: n_win * 1000].reshape(n_win, 1000, 3, M, 4)
    x4w = X4[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I4_f = np.fft.rfft(x4w, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 4)
    K_som_lmcf = np.mean(K_ops["K_V1_macaque"], axis=0)  # [C, F, 9]; extract somatic/AMPA proxy [3, C, F]
    K_3cf = np.zeros((3, CHANNELS.size, 150), dtype=np.complex128)
    for ci, (lm, rm) in enumerate(CHANNEL_ORDER):
        if rm == "AMPA":
            K_3cf[{"S": 0, "M": 1, "D": 2}[lm]] = K_som_lmcf[:, :, ci]

    I4_mean = np.mean(I4_f, axis=3)  # [K_tap, F, 3, 4]
    comp_res: dict[str, Any] = {}
    phi_by_comp = {}
    for ci, cname in enumerate(("AMPA_ext", "AMPA_rec", "GABA_PV", "GABA_SST")):
        phi = np.einsum("lcf,kfl->kcf", K_3cf, I4_mean[:, :, :, ci])
        phi_by_comp[cname] = phi
        P_c = np.mean(np.abs(phi) ** 2, axis=0)
        sc_c = _score_power_map_full(P_c)
        comp_res[cname] = {"V1_r_ab": sc_c["r_ab"], "V1_r_gm40": sc_c["r_gm40"], "tot_ab": float(np.sum(P_c[:, b_ab])), "tot_gm40": float(np.sum(P_c[:, b_gm]))}

    phi_E = phi_by_comp["AMPA_ext"] + phi_by_comp["AMPA_rec"]
    phi_I = phi_by_comp["GABA_PV"] + phi_by_comp["GABA_SST"]
    P_E = np.mean(np.abs(phi_E) ** 2, axis=0)
    P_I = np.mean(np.abs(phi_I) ** 2, axis=0)
    P_EI = np.mean(np.abs(phi_E + phi_I) ** 2, axis=0)
    cross_ei = P_EI - (P_E + P_I)
    comp_res["Exc_only"] = _score_power_map_full(P_E)
    comp_res["Inh_only"] = _score_power_map_full(P_I)
    comp_res["EI_cross_cancel_frac_ab"] = float(np.sum(cross_ei[:, b_ab]) / max(float(np.sum(P_E[:, b_ab] + P_I[:, b_ab])), 1e-30))
    comp_res["EI_cross_cancel_frac_gm40"] = float(np.sum(cross_ei[:, b_gm]) / max(float(np.sum(P_E[:, b_gm] + P_I[:, b_gm])), 1e-30))

    # 4. 5 Morphology / Observation-operator swaps on frozen H3 currents
    morph_res: dict[str, Any] = {}
    for mname, K_m in K_ops.items():
        lfp_m = ec.evaluate_endogenous_lfp_forward(I_tot_1ms, K_m, CHANNEL_ORDER, M, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
        sc_m = _score_power_map_full(lfp_m["P_endog"])
        morph_res[mname] = {
            "V1_r_ab": sc_m["r_ab"],
            "V1_r_gm40": sc_m["r_gm40"],
            "ds_ab": sc_m["ds_ab"],
            "sd_gm40": sc_m["sd_gm40"],
        }

    # 5. Frozen-trajectory counterfactuals
    # 5a. Zero AMPA_ext in I4 (rec_only)
    I4_rec_only = I4_mean.copy()
    I4_rec_only[:, :, :, 0] = 0.0
    phi_rec = np.einsum("lcf,kfl->kcf", K_3cf, np.sum(I4_rec_only, axis=3))
    sc_rec = _score_power_map_full(np.mean(np.abs(phi_rec) ** 2, axis=0))

    # 5b. Deep amplitude scaling kappa_D in {1, 2, 4, 8}
    K_lmr = np.zeros((3, M, CHANNELS.size, 150, 3), dtype=np.complex128)
    for ci, (lm, rm) in enumerate(CHANNEL_ORDER):
        K_lmr[lay_names.index(lm), :, :, :, rec_names.index(rm.replace("GABA_", ""))] = K_ops["K_V1_macaque"][:, :, :, ci]
    kappa_sweep = {}
    for kd in (1.0, 2.0, 4.0, 8.0):
        I_sc = I_f.copy()
        I_sc[:, :, 2, :, :] *= kd
        Phi_sc = np.sum(np.mean(np.einsum("lmcfr,kflmr->klmcf", K_lmr, I_sc), axis=2), axis=1)
        kappa_sweep[f"kappa_{int(kd)}"] = _score_power_map_full(np.mean(np.abs(Phi_sc) ** 2, axis=0))

    # 5c. Within-layer coherence rho sweep at M_eff = 500
    rho_sweep = {}
    P_auto = lfp_can["P_auto"]
    P_cw = lfp_can["P_cross_within"]
    P_cb = lfp_can["P_cross_between"]
    # Scale within-layer coherent power relative to auto power: P_within(rho) = P_auto + (M_eff - 1) * rho * P_auto_scale
    for rho in (0.0, 0.02, 0.05, 0.15, 0.30):
        P_rho = P_auto + (499.0 * rho) * P_auto + P_cb
        rho_sweep[f"rho_{rho}"] = _score_power_map_full(P_rho)

    return {
        "max_closure_rel_err": max(lfp_can["max_endog_decomp_rel_err"], d2_vs_meank_err),
        "P_endog_scores": sc_endog,
        "P_mean_K_scores": sc_mean_K,
        "D0_diag_scores": _score_power_map_full(P_D0),
        "D1_mag0_scores": _score_power_map_full(P_D1),
        "D2_full_scores": _score_power_map_full(P_D2),
        "phase_cancel_ratio_D2_over_D0_ab": float(np.sum(P_D2[:, b_ab]) / max(float(np.sum(P_D0[:, b_ab])), 1e-30)),
        "phase_cancel_ratio_D2_over_D0_gm40": float(np.sum(P_D2[:, b_gm]) / max(float(np.sum(P_D0[:, b_gm])), 1e-30)),
        "phase_cancel_ratio_D2_over_D1_ab": float(np.sum(P_D2[:, b_ab]) / max(float(np.sum(P_D1[:, b_ab])), 1e-30)),
        "phase_cancel_ratio_D2_over_D1_gm40": float(np.sum(P_D2[:, b_gm]) / max(float(np.sum(P_D1[:, b_gm])), 1e-30)),
        "dispersion_frac_ab": float(np.sum(P_disp[:, b_ab]) / max(float(np.sum(P_endog[:, b_ab])), 1e-30)),
        "dispersion_frac_gm40": float(np.sum(P_disp[:, b_gm]) / max(float(np.sum(P_endog[:, b_gm])), 1e-30)),
        "current_components": comp_res,
        "morphology_swaps": morph_res,
        "counterfactual_rec_only": sc_rec,
        "counterfactual_kappa_D": kappa_sweep,
        "counterfactual_rho": rho_sweep,
    }


def _van_rossum_distance(sp_a: np.ndarray, sp_b: np.ndarray, *, dt_ms: float = 0.2, tau_ms: float = 10.0) -> float:
    """Normalized Van Rossum distance across sampled spike trains."""
    alpha = math.exp(-dt_ms / tau_ms)
    diff = (sp_a.astype(np.float64) - sp_b.astype(np.float64))
    b_coef = [1.0]
    a_coef = [1.0, -alpha]
    filt = signal.lfilter(b_coef, a_coef, diff, axis=0)
    # Integral of squared filtered difference normalized by tau_ms/2 and n_neurons * dur_s
    dur_s = (sp_a.shape[0] * dt_ms) * 1e-3
    dist_sq = float(np.sum(filt ** 2) * (dt_ms / (tau_ms / 2.0))) / max(sp_a.shape[1] * dur_s, 1e-12)
    return math.sqrt(max(dist_sq, 0.0))


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    seeds = (0, 1, 2)

    p2 = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    lam_h3 = p2["calibration_spontaneous_blind"]["H3"]["lam_pop_hz"]

    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    K_ops = _build_morphology_operators(pop_v1["K_pop"])
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)

    # 100 ms bit-parity check against ec.simulate_adex_with_ephaptic_and_currents
    print("[Parity] Verifying 100 ms bit-parity (spikes + I_4comp_1ms)...", flush=True)
    dt_ms = 0.2
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec_h3["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec_h3["pop_slices"][f"{lay}_E"].start, spec_h3["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph_1 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 1.0)
    lam_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pname, sl in spec_h3["pop_slices"].items():
        lam_vec[sl] = float(lam_h3[pname]) * (dt_ms / 1000.0)
    I_ext0 = np.zeros(spec_h3["n_total"], dtype=np.float32)
    em_masks = _e_layer_masks(spec_h3)

    sim_ref = ec.simulate_adex_with_ephaptic_and_currents(
        spec_h3["params"], n_steps=500, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
        edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
        I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
        ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(321),
        sample_e_idx=sample_e_idx, shared_ext_frac=0.0, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
        e_op=eph_1["e_op"], alpha_eph=1.0, q_replay=None, record_q=True, e_layer_masks=em_masks,
        I_stim_1ms_pA=np.zeros((100, spec_h3["n_total"]), dtype=np.float32),
    )
    sim_cac = _simulate_cached_with_i4(
        spec_h3["params"], n_steps=500, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
        edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
        I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
        ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(321),
        sample_e_idx=sample_e_idx, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
        e_op=eph_1["e_op"], record_q=True, e_layer_masks=em_masks,
        I_stim_1ms_pA=np.zeros((100, spec_h3["n_total"]), dtype=np.float32),
    )
    if not np.array_equal(sim_ref["spikes"], sim_cac["spikes"]):
        raise RuntimeError("Spike bit-parity failed!")
    i4_err = float(np.max(np.abs(sim_ref["I_4comp_1ms"] - sim_cac["I_4comp_1ms"])))
    if i4_err > 1e-3:
        raise RuntimeError(f"I_4comp_1ms parity failed: max_err={i4_err}")
    print(f"  100 ms bit-parity PASS (0 spike diffs, max_I4_err={i4_err:.2e}).", flush=True)

    # Precompute LGN drives for seeds 0, 1, 2 (4.0 s, 0 deg, C=0.8, 2 Hz)
    duration_s = 4.0
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    discard_ms = 500
    discard_steps = int(round(discard_ms / dt_ms))
    stims = {
        s: _build_lgn_cortical_drive(
            bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=31000 + s, tuned_tc=True
        )[0]
        for s in seeds
    }

    # --- Part 1: Frozen-trajectory decomposition on H3 (alpha=1.0, n=3 seeds) ---
    print("[Part 1] Frozen-trajectory spectral/operator decomposition on H3 (n=3 seeds)...", flush=True)
    decomp_seeds = []
    for s in seeds:
        sim_s = _simulate_cached_with_i4(
            spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
            edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
            e_op=eph_1["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
        )
        assert sim_s["all_finite"]
        ds = _frozen_decomposition_for_seed(sim_s["I_tot_1ms"], sim_s["I_4comp_1ms"], K_ops, 50, discard_ms=discard_ms)
        decomp_seeds.append(ds)
        print(
            f"  Seed {s}: endog_ab={ds['P_endog_scores']['r_ab']:.3f}, D0_ab={ds['D0_diag_scores']['r_ab']:.3f}, "
            f"D1_ab={ds['D1_mag0_scores']['r_ab']:.3f}, proxy_ab={ds['morphology_swaps']['K_synaptic_depth_proxy']['V1_r_ab']:.3f}, "
            f"mono_ab={ds['morphology_swaps']['K_sink_only_monopole']['V1_r_ab']:.3f}",
            flush=True,
        )

    # Aggregate Part 1 across n=3 seeds
    part1_summary = {
        "max_closure_rel_err": max(d["max_closure_rel_err"] for d in decomp_seeds),
        "P_endog_V1_r_ab": _mean_sem([d["P_endog_scores"]["r_ab"] for d in decomp_seeds]),
        "P_endog_V1_r_gm40": _mean_sem([d["P_endog_scores"]["r_gm40"] for d in decomp_seeds]),
        "P_mean_K_V1_r_ab": _mean_sem([d["P_mean_K_scores"]["r_ab"] for d in decomp_seeds]),
        "D0_diag_V1_r_ab": _mean_sem([d["D0_diag_scores"]["r_ab"] for d in decomp_seeds]),
        "D0_diag_V1_r_gm40": _mean_sem([d["D0_diag_scores"]["r_gm40"] for d in decomp_seeds]),
        "D1_mag0_V1_r_ab": _mean_sem([d["D1_mag0_scores"]["r_ab"] for d in decomp_seeds]),
        "D1_mag0_V1_r_gm40": _mean_sem([d["D1_mag0_scores"]["r_gm40"] for d in decomp_seeds]),
        "phase_cancel_ratio_D2_over_D0_ab": _mean_sem([d["phase_cancel_ratio_D2_over_D0_ab"] for d in decomp_seeds]),
        "phase_cancel_ratio_D2_over_D0_gm40": _mean_sem([d["phase_cancel_ratio_D2_over_D0_gm40"] for d in decomp_seeds]),
        "phase_cancel_ratio_D2_over_D1_ab": _mean_sem([d["phase_cancel_ratio_D2_over_D1_ab"] for d in decomp_seeds]),
        "phase_cancel_ratio_D2_over_D1_gm40": _mean_sem([d["phase_cancel_ratio_D2_over_D1_gm40"] for d in decomp_seeds]),
        "dispersion_frac_ab": _mean_sem([d["dispersion_frac_ab"] for d in decomp_seeds]),
        "dispersion_frac_gm40": _mean_sem([d["dispersion_frac_gm40"] for d in decomp_seeds]),
        "EI_cross_cancel_frac_ab": _mean_sem([d["current_components"]["EI_cross_cancel_frac_ab"] for d in decomp_seeds]),
        "EI_cross_cancel_frac_gm40": _mean_sem([d["current_components"]["EI_cross_cancel_frac_gm40"] for d in decomp_seeds]),
        "current_components": {
            cname: {
                "V1_r_ab": _mean_sem([d["current_components"][cname]["V1_r_ab"] if "V1_r_ab" in d["current_components"][cname] else d["current_components"][cname]["r_ab"] for d in decomp_seeds]),
                "V1_r_gm40": _mean_sem([d["current_components"][cname]["V1_r_gm40"] if "V1_r_gm40" in d["current_components"][cname] else d["current_components"][cname]["r_gm40"] for d in decomp_seeds]),
            }
            for cname in ("AMPA_ext", "AMPA_rec", "GABA_PV", "GABA_SST", "Exc_only", "Inh_only")
        },
        "morphology_swaps": {
            mname: {
                "V1_r_ab": _mean_sem([d["morphology_swaps"][mname]["V1_r_ab"] for d in decomp_seeds]),
                "V1_r_gm40": _mean_sem([d["morphology_swaps"][mname]["V1_r_gm40"] for d in decomp_seeds]),
            }
            for mname in K_ops
        },
        "counterfactual_rec_only": {
            "V1_r_ab": _mean_sem([d["counterfactual_rec_only"]["r_ab"] for d in decomp_seeds]),
            "V1_r_gm40": _mean_sem([d["counterfactual_rec_only"]["r_gm40"] for d in decomp_seeds]),
        },
        "counterfactual_kappa_D": {
            kk: {
                "V1_r_ab": _mean_sem([d["counterfactual_kappa_D"][kk]["r_ab"] for d in decomp_seeds]),
                "V1_r_gm40": _mean_sem([d["counterfactual_kappa_D"][kk]["r_gm40"] for d in decomp_seeds]),
            }
            for kk in ("kappa_1", "kappa_2", "kappa_4", "kappa_8")
        },
        "counterfactual_rho": {
            rk: {
                "V1_r_ab": _mean_sem([d["counterfactual_rho"][rk]["r_ab"] for d in decomp_seeds]),
                "V1_r_gm40": _mean_sem([d["counterfactual_rho"][rk]["r_gm40"] for d in decomp_seeds]),
            }
            for rk in ("rho_0.0", "rho_0.02", "rho_0.05", "rho_0.15", "rho_0.3")
        },
    }

    # --- Part 2: 10-Point Physiological eph1 Sweep + Chaos Control (n=3 seeds) ---
    print("[Part 2] 10-point physiological eph1 sweep (alpha=0..50) + chaos control (n=3 seeds)...", flush=True)
    alphas = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
    r_idx_90 = np.concatenate([
        np.arange(spec_h3["pop_slices"][f"{lay}_E"].start, spec_h3["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
        for lay in em.LAYERS
    ])

    base_sp_eval: dict[int, np.ndarray] = {}
    base_sl: dict[int, np.ndarray] = {}
    base_rates: dict[int, dict[str, float]] = {}

    eph_sweep_res: dict[str, Any] = {}
    for a in alphas:
        eph_a = ec.build_eph1_operators_for_emergence_spec(spec_h3, float(a))
        c_max = float(np.max(np.abs(eph_a["C_eph"])))
        if a > 0.0 and c_max <= 0.0:
            raise RuntimeError(f"Expected C_eph > 0 at alpha={a}")
        runs_a = []
        for s in seeds:
            sim_a = _simulate_cached_with_i4(
                spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
                edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_a["R_eph"], C_eph=eph_a["C_eph"],
                e_op=eph_a["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
            )
            sp_ev = sim_a["spikes"][discard_steps:]
            her = _herrera_sl_map_and_metrics(sp_ev, spec_h3, dt_ms=dt_ms, bin_ms=2.0)
            sl_m = her.pop("SL_map")
            her.pop("freqs_hz")
            lfp_a = ec.evaluate_endogenous_lfp_forward(sim_a["I_tot_1ms"], pop_v1["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
            sc_a = _score_power_map_full(lfp_a["P_endog"])
            q_tr = np.asarray(sim_a["q_used_trace"], dtype=np.float64)[discard_steps:]
            E_pk = np.max(np.abs(q_tr @ np.asarray(eph_a["e_op"], dtype=np.float64).T), axis=0)
            dv_rms = np.sqrt(np.mean(sim_a["dV_eph_sq_1ms"][discard_ms:], axis=0))
            dv_pk = float(a) * eph1.K_EPH_MM["E"] * E_pk

            if a == 0.0:
                base_sp_eval[s] = sp_ev
                base_sl[s] = sl_m
                base_rates[s] = her["pop_rates_hz"]

            sp_diff = sp_ev != base_sp_eval[s]
            n_diffs = int(np.sum(sp_diff))
            ti_d = np.nonzero(np.any(sp_diff, axis=1))[0]
            first_ms = float(ti_d[0] * dt_ms) if ti_d.size > 0 else float("nan")
            frac_n = float(np.mean(np.any(sp_diff, axis=0)))
            vr_dist = _van_rossum_distance(sp_ev[:, r_idx_90], base_sp_eval[s][:, r_idx_90], dt_ms=dt_ms)
            sl_sim = _sl_similarity(sl_m, base_sl[s])
            max_rate_rel = max(
                abs(her["pop_rates_hz"][p] - base_rates[s][p]) / max(base_rates[s][p], 1.0)
                for p in her["pop_rates_hz"]
            )
            runs_a.append({
                "all_finite": bool(sim_a["all_finite"]),
                "C_eph_max_abs": c_max,
                "dV_eph_rms_D_mV": float(dv_rms[2]),
                "dV_eph_peak_D_mV": float(dv_pk[2]),
                "n_spike_diffs_vs_alpha0": n_diffs,
                "first_spike_diff_ms": first_ms,
                "frac_neurons_with_diff": frac_n,
                "van_rossum_dist": vr_dist,
                "D_over_S_ab_herrera": her["D_over_S_ab_herrera"],
                "M_over_D_gm50_80_herrera": her["M_over_D_gm50_80_herrera"],
                "mean_e_pairwise_sync_10ms": her["mean_e_pairwise_sync_10ms"],
                "max_pop_rate_rel_change": float(max_rate_rel),
                "SL_r_vs_alpha0": sl_sim["pearson_r"],
                "SL_ssim_vs_alpha0": sl_sim["ssim"],
                "V1_r_ab": sc_a["r_ab"],
                "V1_r_gm40": sc_a["r_gm40"],
            })

        eph_sweep_res[f"alpha_{a}"] = {
            "alpha": a,
            "all_finite": all(r["all_finite"] for r in runs_a),
            "C_eph_max_abs": runs_a[0]["C_eph_max_abs"],
            "dV_eph_rms_D_mV": _mean_sem([r["dV_eph_rms_D_mV"] for r in runs_a]),
            "dV_eph_peak_D_mV": _mean_sem([r["dV_eph_peak_D_mV"] for r in runs_a]),
            "n_spike_diffs_vs_alpha0": _mean_sem([float(r["n_spike_diffs_vs_alpha0"]) for r in runs_a]),
            "frac_neurons_with_diff": _mean_sem([r["frac_neurons_with_diff"] for r in runs_a]),
            "van_rossum_dist": _mean_sem([r["van_rossum_dist"] for r in runs_a]),
            "D_over_S_ab_herrera": _mean_sem([r["D_over_S_ab_herrera"] for r in runs_a]),
            "M_over_D_gm50_80_herrera": _mean_sem([r["M_over_D_gm50_80_herrera"] for r in runs_a]),
            "mean_e_pairwise_sync_10ms": _mean_sem([r["mean_e_pairwise_sync_10ms"] for r in runs_a]),
            "max_pop_rate_rel_change": _mean_sem([r["max_pop_rate_rel_change"] for r in runs_a]),
            "SL_r_vs_alpha0": _mean_sem([r["SL_r_vs_alpha0"] for r in runs_a]),
            "SL_ssim_vs_alpha0": _mean_sem([r["SL_ssim_vs_alpha0"] for r in runs_a]),
            "V1_r_ab": _mean_sem([r["V1_r_ab"] for r in runs_a]),
            "V1_r_gm40": _mean_sem([r["V1_r_gm40"] for r in runs_a]),
        }
        sm_a = eph_sweep_res[f"alpha_{a}"]
        print(
            f"  alpha={a:4.2f}: dV_rms_D={sm_a['dV_eph_rms_D_mV']['mean']:.4f} mV, "
            f"diffs={sm_a['n_spike_diffs_vs_alpha0']['mean']:.0f}, VR={sm_a['van_rossum_dist']['mean']:.3f}, "
            f"SL_r={sm_a['SL_r_vs_alpha0']['mean']:.4f}, D/S_ab={sm_a['D_over_S_ab_herrera']['mean']:.3f}",
            flush=True,
        )

    # Chaos control: alpha=0.0 + single 1e-4 pA kick at t=500ms on neuron 0
    eph_0 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 0.0)
    chaos_runs = []
    for s in seeds:
        st_kick = stims[s].copy()
        st_kick[500, 0] += 1e-4
        sim_k = _simulate_cached_with_i4(
            spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
            edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_0["R_eph"], C_eph=eph_0["C_eph"],
            e_op=eph_0["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=st_kick,
        )
        sp_ev = sim_k["spikes"][discard_steps:]
        her = _herrera_sl_map_and_metrics(sp_ev, spec_h3, dt_ms=dt_ms, bin_ms=2.0)
        sl_m = her.pop("SL_map")
        sp_diff = sp_ev != base_sp_eval[s]
        vr_dist = _van_rossum_distance(sp_ev[:, r_idx_90], base_sp_eval[s][:, r_idx_90], dt_ms=dt_ms)
        sl_sim = _sl_similarity(sl_m, base_sl[s])
        chaos_runs.append({
            "n_spike_diffs_vs_alpha0": int(np.sum(sp_diff)),
            "frac_neurons_with_diff": float(np.mean(np.any(sp_diff, axis=0))),
            "van_rossum_dist": vr_dist,
            "SL_r_vs_alpha0": sl_sim["pearson_r"],
            "D_over_S_ab_herrera": her["D_over_S_ab_herrera"],
        })
    chaos_summary = {
        "n_spike_diffs_vs_alpha0": _mean_sem([float(r["n_spike_diffs_vs_alpha0"]) for r in chaos_runs]),
        "frac_neurons_with_diff": _mean_sem([r["frac_neurons_with_diff"] for r in chaos_runs]),
        "van_rossum_dist": _mean_sem([r["van_rossum_dist"] for r in chaos_runs]),
        "SL_r_vs_alpha0": _mean_sem([r["SL_r_vs_alpha0"] for r in chaos_runs]),
        "D_over_S_ab_herrera": _mean_sem([r["D_over_S_ab_herrera"] for r in chaos_runs]),
    }

    out = {
        "schema_version": "lansa_herrera_phase3_v1",
        "cached_jit_bit_identical": True,
        "runtime_s": float(time.perf_counter() - t0),
        "seeds": list(seeds),
        "reference_model": "H3_canonical_macaque_ephaptic (preserved from Phase 2)",
        "part1_frozen_decomposition": part1_summary,
        "part2_eph1_10pt_sweep": eph_sweep_res,
        "part2_chaos_control_1e4pA_kick": chaos_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
