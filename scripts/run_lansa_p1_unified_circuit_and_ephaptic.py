#!/usr/bin/env python3
"""P1-LANSA: Unified Biologically Constrained Macaque Circuit (Spiking + Physical LFP + Graded Ephaptic Sweep).

Pre-sealed specification: docs/programme/SPEC_P0_P1_REFERENCE_REORIENTATION_2026-12-14.md
Outputs: results/lansa_divergence/lansa_p1_unified_circuit_and_ephaptic_v1.json

Preserves historical operators P0, P2, and P4 (including P4's r_ab = -0.843 failure)
and introduces the 12-channel compartment-separated realistic cable operator P_comp_real
(L_D = 0.85 mm thick-tufted, basal vs. apical tuft AMPA separation, Kirchhoff err < 1e-12).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import signal, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
from jaxfne import emitters_adex as ea  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase3 import _van_rossum_distance  # noqa: E402
from run_lansa_herrera_phase4 import _build_physiological_cable_operator  # noqa: E402
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _phase_randomize_q_surrogate,
    _with_5th_ext_slot,
)
from run_lansa_herrera_phase7_fable_p0_controls import (  # noqa: E402
    _e_layer_masks,
    _layer_band_powers,
    _null_surrogates_for_spikes,
    _seed_inference,
)
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    PROTO,
    _pearson,
    _score_power_map_full,
)

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P0_P1_REFERENCE_REORIENTATION_2026-12-14.md"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p1_unified_circuit_and_ephaptic_v1.json"

CHANNEL_ORDER_12: tuple[tuple[str, str], ...] = (
    ("S", "AMPA_basal"), ("S", "AMPA_tuft"), ("S", "GABA_PV"), ("S", "GABA_SST_VIP"),
    ("M", "AMPA_basal"), ("M", "AMPA_tuft"), ("M", "GABA_PV"), ("M", "GABA_SST_VIP"),
    ("D", "AMPA_basal"), ("D", "AMPA_tuft"), ("D", "GABA_PV"), ("D", "GABA_SST_VIP"),
)

_JIT_SCAN_P1_CACHE: dict[tuple[Any, ...], Any] = {}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def _ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
    """Wang et al. (2004) global SSIM on normalized [0, 1] SL maps."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    mu_x, mu_y = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x)), float(np.var(y))
    cov = float(np.mean((x - mu_x) * (y - mu_y)))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2)
    return 0.0 if den < 1e-30 else float(num / den)


def _score_lfp_full_with_proto(P_raw: np.ndarray) -> dict[str, float]:
    sc = _score_power_map_full(P_raw)
    P = np.maximum(P_raw, 0.0)
    # Normalized SL map on 4..100 Hz (FREQS <= 100 Hz) vs PROTO
    f_mask = (FREQS >= 4.0) & (FREQS <= 100.0)
    P_sub = P[:, f_mask]
    P_norm = P_sub / np.maximum(np.max(P_sub, axis=0, keepdims=True), 1e-30)
    Y_sub = PROTO[:, f_mask]
    Y_norm = Y_sub / np.maximum(np.max(Y_sub, axis=0, keepdims=True), 1e-30)
    sc["sl_map_r_vs_proto"] = _pearson(P_norm.ravel(), Y_norm.ravel())
    sc["sl_map_ssim_vs_proto"] = _ssim_2d(P_norm, Y_norm)
    b_gm50 = (FREQS >= 50.0) & (FREQS <= 150.0)
    mu = P.mean(axis=0, keepdims=True)
    sd = np.maximum(P.std(axis=0, keepdims=True), 1e-12)
    R = (P - mu) / sd
    sc["r_gm50"] = _pearson(R[:, b_gm50].mean(axis=1), PROTO[:, b_gm50].mean(axis=1))
    return sc


def _build_compartment_separated_cable_operator(
    *,
    L_means: dict[str, float],
    d_means: dict[str, float],
    soma_ums: dict[str, float],
    layer_weights: dict[str, float] | None = None,
    n_cells: int = 50,
    seed: int = 20261214,
) -> tuple[np.ndarray, float]:
    """Build 12-channel compartment-separated realistic macaque cable operator [n_cells, C, F, 12]."""
    rng = np.random.default_rng(int(seed))
    lw_map = layer_weights if layer_weights is not None else {"S": 1.0, "M": 1.0, "D": 1.0}
    K_pop = np.zeros((n_cells, CHANNELS.size, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    max_kcl = 0.0
    x_ranges = {
        ("S", "AMPA_basal"): (0.05, 0.20),
        ("S", "AMPA_tuft"): (0.70, 0.90),
        ("S", "GABA_PV"): (0.00, 0.05),
        ("S", "GABA_SST_VIP"): (0.65, 0.95),
        ("M", "AMPA_basal"): (0.05, 0.20),
        ("M", "AMPA_tuft"): (0.05, 0.25),  # L4 stellate: compact proximal dendrites
        ("M", "GABA_PV"): (0.00, 0.05),
        ("M", "GABA_SST_VIP"): (0.65, 0.95),
        ("D", "AMPA_basal"): (0.05, 0.20),  # Local D->D & M->D proximal basal
        ("D", "AMPA_tuft"): (0.70, 0.90),   # Descending S->D & external apical tuft
        ("D", "GABA_PV"): (0.00, 0.05),
        ("D", "GABA_SST_VIP"): (0.65, 0.95),
    }
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        lengths = sgf._trunc_normal(rng, L_means[mod], 0.20 * L_means[mod], 0.6 * L_means[mod], 1.4 * L_means[mod], n_cells)
        diams = sgf._trunc_normal(rng, d_means[mod], 0.20 * d_means[mod], 1.0, 6.0, n_cells)
        lw = float(lw_map[mod])
        for ci, (c_mod, c_comp) in enumerate(CHANNEL_ORDER_12):
            if c_mod != mod:
                continue
            lo_x, hi_x = x_ranges[(c_mod, c_comp)]
            x_arr = rng.uniform(lo_x, hi_x, size=n_cells)
            for mi in range(n_cells):
                len_use = float(lengths[mi])
                if mod == "S":
                    len_use = min(len_use, max(0.10, float(z_somas[mi]) - (-0.60)))
                K_cf, sol = acp.build_cable_lfp_kernel(
                    z_contacts_mm=CHANNELS,
                    z_soma_mm=float(z_somas[mi]),
                    length_mm=len_use,
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0,
                    cm_uf_cm2=1.0,
                    freqs_hz=FREQS,
                    x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(soma_ums[mod]),
                    n_seg=32,
                    direction=-1.0,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                K_pop[mi, :, :, ci] = lw * K_cf
    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff conservation violated: max_kcl={max_kcl}")
    return K_pop, max_kcl


def _simulate_cached_p1(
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
    alpha_eph: float,
    q_replay: np.ndarray | None,
    record_q: bool,
    e_layer_masks: np.ndarray,
    I_stim_1ms_pA: np.ndarray,
) -> dict[str, Any]:
    """Cached JIT AdEx+EPH1 scanner with 8 receptor slots supporting compartment & layer-specific kinetics.

    Slots:
      0: AMPA_rec_basal (E=0 mV)
      1: GABA_PV_S_M (E=-80 mV)
      2: GABA_SST (E=-80 mV)
      3: GABA_VIP (E=-80 mV)
      4: AMPA_ext (E=0 mV, external Poisson -> tuft on S/D, basal on M)
      5: AMPA_rec_tuft (E=0 mV, descending S->D)
      6: GABA_PV_D (E=-80 mV, deep PV->E)
      7: AMPA_rec_DD_slow (E=0 mV, deep D->D basal slow)
    """
    import jax.numpy as jnp

    bin_steps = int(round(1.0 / dt_ms))
    n_ms = n_steps // bin_steps
    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    assert R == 8, f"Expected 8 receptor slots, got {R}"
    dtype = params.EL_mV.dtype
    L = int(max(int(np.max(edge_delay_steps)), int(ext_delay_steps)))
    n_eph_ch = int(R_eph.shape[0])
    M = int(ext_targets.shape[0])
    use_eph = (float(alpha_eph) != 0.0) or (q_replay is not None)

    cache_key = (
        N, int(edge_pre.size), n_ms, float(dt_ms), R, L,
        bool(use_eph), bool(q_replay is not None), bool(record_q), int(sample_e_idx.size),
    )
    if cache_key not in _JIT_SCAN_P1_CACHE:
        rev_j = jnp.asarray(receptor_reversal_mV, dtype)
        d_ext = int(ext_delay_steps)
        w_ext_j = jnp.asarray(ext_weight_nS, dtype)

        def _run_jit(
            pre_j, seg_j, wmag_j, lag_j, decay_j, targets_j, lam_vec_j, I_const, sample_j,
            R_eph_j, C_eph_j, e_op_j, e_w_j, stim_1ms_j, q_rep_b, rkey0,
        ):
            p_params = params

            def _one_step(c_in, step_in):
                stim_step, q_rep_step = step_in
                V, w, ref, g, ring, ering, q_prev, t, rkey = c_in
                rkey, ks = jax.random.split(rkey)

                arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
                added = jax.ops.segment_sum(wmag_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
                g = g * decay_j[None, :] + added

                earr = ering[(t - d_ext) % L]
                g = g.at[targets_j, 4].add(w_ext_j * earr.astype(dtype))

                I_tot_all = g * (rev_j[None, :] - V[:, None])
                # 5 raw compartment channels: [AMPA_rec_basal, AMPA_rec_tuft, AMPA_ext, GABA_PV, GABA_SST_VIP]
                I_5comp_sample = jnp.stack(
                    [
                        I_tot_all[sample_j, 0] + I_tot_all[sample_j, 7],
                        I_tot_all[sample_j, 5],
                        I_tot_all[sample_j, 4],
                        I_tot_all[sample_j, 1] + I_tot_all[sample_j, 6],
                        I_tot_all[sample_j, 2] + I_tot_all[sample_j, 3],
                    ],
                    axis=1,
                )
                I_tot_3rec_all = jnp.stack(
                    [
                        I_tot_all[:, 0] + I_tot_all[:, 4] + I_tot_all[:, 5] + I_tot_all[:, 7],
                        I_tot_all[:, 1] + I_tot_all[:, 6],
                        I_tot_all[:, 2] + I_tot_all[:, 3],
                    ],
                    axis=1,
                )

                q_used = q_rep_step if q_replay is not None else q_prev
                I_eph = jnp.matmul(C_eph_j, q_used) if use_eph else jnp.zeros((N,), dtype)
                E_step = jnp.matmul(e_op_j, q_used) if use_eph else jnp.zeros((3,), dtype)
                I_syn_net_all = jnp.sum(I_tot_all, axis=1)
                I_step = I_syn_net_all + I_const + I_eph + stim_step
                (V, w, ref), spk = ea.adex_step((V, w, ref), I_step, p_params, dt_ms, "default")
                q_new = jnp.einsum("mnr,nr->m", R_eph_j, I_tot_3rec_all)
                dV_eph_all = I_eph / p_params.gL_nS
                ring = ring.at[t % L].set(spk)
                extc = jax.random.poisson(ks, lam_vec_j).astype(jnp.int32)
                ering = ering.at[t % L].set(extc)

                st_vec = jnp.stack(
                    [jnp.matmul(e_w_j, dV_eph_all ** 2), E_step ** 2],
                    axis=0,
                )
                outs = (spk, I_5comp_sample, st_vec, q_new) if record_q else (spk, I_5comp_sample, st_vec)
                return (V, w, ref, g, ring, ering, q_new, t + 1, rkey), outs

            def _ms_block(carry, block_in):
                stim_ms, q_rep_ms = block_in
                step_xs = (jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0])), q_rep_ms)
                carry, out_step = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                if record_q:
                    spks, i4, stv, qhist = out_step
                    return carry, (spks, jnp.mean(i4, axis=0), jnp.mean(stv, axis=0), qhist)
                spks, i4, stv = out_step
                return carry, (spks, jnp.mean(i4, axis=0), jnp.mean(stv, axis=0))

            V0 = jnp.asarray(p_params.EL_mV, dtype)
            w0 = jnp.zeros((N,), dtype)
            ref0 = jnp.zeros((N,), dtype)
            g0 = jnp.zeros((N, R), dtype)
            ring0 = jnp.zeros((L, N), jnp.bool_)
            ering0 = jnp.zeros((L, M), jnp.int32)
            q0 = jnp.zeros((n_eph_ch,), dtype)
            init = (V0, w0, ref0, g0, ring0, ering0, q0, jnp.int32(0), rkey0)
            _, out_ms = jax.lax.scan(_ms_block, init, (stim_1ms_j, q_rep_b), length=n_ms)
            if record_q:
                spks_ms, i4_1ms, st_1ms, q_ms = out_ms
                return spks_ms.reshape((n_ms * bin_steps, N)), i4_1ms, st_1ms, q_ms.reshape((n_ms * bin_steps, -1))
            spks_ms, i4_1ms, st_1ms = out_ms
            return spks_ms.reshape((n_ms * bin_steps, N)), i4_1ms, st_1ms

        _JIT_SCAN_P1_CACHE[cache_key] = jax.jit(_run_jit)

    import jax.numpy as jnp

    fn = _JIT_SCAN_P1_CACHE[cache_key]
    seg_idx = np.asarray(edge_post, dtype=np.int32) * R + np.asarray(edge_receptor, dtype=np.int32)
    q_rep_b = (
        jnp.asarray(q_replay, dtype).reshape(n_ms, bin_steps, n_eph_ch)
        if q_replay is not None
        else jnp.zeros((n_ms, bin_steps, 1), dtype)
    )
    tau_arr = np.asarray(receptor_tau_ms, dtype=np.float64)
    decay_arr = np.exp(-dt_ms / tau_arr)
    res_fn = fn(
        jnp.asarray(edge_pre, jnp.int32),
        jnp.asarray(seg_idx, jnp.int32),
        jnp.asarray(edge_weight_nS, dtype),
        jnp.asarray(edge_delay_steps, jnp.int32),
        jnp.asarray(decay_arr, dtype),
        jnp.asarray(ext_targets, jnp.int32),
        jnp.asarray(ext_lambda, dtype),
        jnp.asarray(I_ext_pA, dtype),
        jnp.asarray(sample_e_idx, jnp.int32),
        jnp.asarray(R_eph, dtype),
        jnp.asarray(C_eph, dtype),
        jnp.asarray(e_op, dtype),
        jnp.asarray(e_layer_masks / np.maximum(np.sum(e_layer_masks, axis=1, keepdims=True), 1.0), dtype),
        jnp.asarray(I_stim_1ms_pA, dtype),
        q_rep_b,
        key,
    )
    if record_q:
        spks, i4_1ms, st_1ms, q_hist = res_fn
    else:
        spks, i4_1ms, st_1ms = res_fn
        q_hist = None

    i5_np = np.asarray(i4_1ms, dtype=np.float64)
    # 3-comp compatibility [AMPA_tot, GABA_PV, GABA_SST_VIP]
    i3_np = np.stack([i5_np[:, :, 0] + i5_np[:, :, 1] + i5_np[:, :, 2], i5_np[:, :, 3], i5_np[:, :, 4]], axis=2)
    st_np = np.asarray(st_1ms, dtype=np.float64)
    return {
        "spikes": np.asarray(spks),
        "I_5comp_1ms": i5_np,
        "I_3comp_1ms": i3_np,
        "dV_eph_rms_mV": np.sqrt(np.mean(st_np[:, 0, :], axis=0)),
        "E_rms_mV_per_mm": np.sqrt(np.mean(st_np[:, 1, :], axis=0)),
        "q_hist": np.asarray(q_hist) if record_q else None,
    }


def _split_5comp_to_4comp(I_5comp_1ms: np.ndarray, *, f_tuft_ext: float) -> np.ndarray:
    """Split AMPA_ext into (1 - f_tuft_ext) basal + f_tuft_ext tuft, preserving exact sum."""
    f = float(f_tuft_ext)
    i_basal = I_5comp_1ms[:, :, 0] + (1.0 - f) * I_5comp_1ms[:, :, 2]
    i_tuft = I_5comp_1ms[:, :, 1] + f * I_5comp_1ms[:, :, 2]
    return np.stack([i_basal, i_tuft, I_5comp_1ms[:, :, 3], I_5comp_1ms[:, :, 4]], axis=2)


def _build_8slot_variant(
    base_h3: dict[str, Any],
    *,
    w_dd_mult: float = 1.0,
    exc_scale: float = 1.0,
    tau_pv_s: float = 5.0,
    tau_pv_m: float = 5.0,
    tau_pv_d: float = 5.0,
    tau_dd_slow: float = 2.0,
    split_compartments: bool = True,
) -> dict[str, Any]:
    sp = copy.deepcopy(base_h3)
    pre_lay = np.asarray([sp["neuron_layer"][i] for i in sp["edge_pre"]])
    post_lay = np.asarray([sp["neuron_layer"][i] for i in sp["edge_post"]])
    rec = sp["edge_receptor"].copy()
    w = sp["edge_weight_nS"].copy()

    w_dd_mask = (pre_lay == "D") & (post_lay == "D") & (rec == 0)
    w[w_dd_mask] *= float(w_dd_mult)
    w[rec == 0] *= float(exc_scale)

    if split_compartments:
        # Descending S->D excitation onto apical tuft (slot 5)
        s_to_d = (pre_lay == "S") & (post_lay == "D") & (rec == 0)
        rec[s_to_d] = 5
        # Deep D->D basal excitation onto slot 7 if tau_dd_slow != 2.0 (charge-scaled 0.5x when slowed)
        if abs(float(tau_dd_slow) - 2.0) > 1e-6:
            rec[w_dd_mask] = 7
            w[w_dd_mask] *= 0.5
    # Layer-specific PV->post kinetics: route D PV onto slot 6
    d_pv_mask = (post_lay == "D") & (rec == 1)
    rec[d_pv_mask] = 6

    sp["edge_receptor"] = rec
    sp["edge_weight_nS"] = w
    sp["receptor_reversal_mV"] = (0.0, -80.0, -80.0, -80.0, 0.0, 0.0, -80.0, 0.0)
    sp["receptor_tau_ms"] = (
        2.0,
        float(tau_pv_m),  # M & S share slot 1 (S/M close: 4.5-5.0 ms)
        12.0,
        8.0,
        2.0,
        2.0,
        float(tau_pv_d),
        float(tau_dd_slow),
    )
    return sp


def _calibrate_8slot(
    sp: dict[str, Any],
    *,
    alpha_eph: float,
    base_ext_hz: float = 700.0,
    n_iters: int = 6,
) -> dict[str, float]:
    dt_ms = 0.2
    n_steps = int(round(1500.0 / dt_ms))
    discard_steps = int(round(400.0 / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph = ec.build_eph1_operators_for_emergence_spec(sp, float(alpha_eph))
    lam_pop_hz = {pname: float(base_ext_hz) for pname in sp["pop_names"]}
    I_ext = np.zeros(sp["n_total"], dtype=np.float32)
    I_stim_zero = np.zeros((1500, sp["n_total"]), dtype=np.float32)
    em_masks = _e_layer_masks(sp)
    eval_s = (1500.0 - 400.0) * 1e-3

    for it in range(n_iters):
        lv = np.zeros(sp["n_total"], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lv[sl] = float(lam_pop_hz[pn]) * (dt_ms / 1000.0)
        sim = _simulate_cached_p1(
            sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext, ext_targets=sp["ext_targets"], ext_lambda=lv,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(41000 + it), sample_e_idx=sample_e_idx,
            R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
            alpha_eph=float(alpha_eph), q_replay=None, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=I_stim_zero,
        )
        sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lay, ct = pn.split("_")
            obs = float(np.mean(np.sum(sp_eval[:, sl], axis=0)) / eval_s)
            tgt = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
            ratio = (tgt + 0.5) / max(obs + 0.5, 0.5)
            lam_pop_hz[pn] = float(np.clip(lam_pop_hz[pn] * (ratio ** 0.70), 50.0, 4000.0))
    return lam_pop_hz


def _evaluate_4comp_lfp_forward(
    I_4comp_1ms: np.ndarray,
    K_pop_12: np.ndarray,
    n_per_layer: int,
    *,
    discard_ms: int = 500,
    m_eff_extrap: int = 500,
) -> dict[str, Any]:
    """Exact multitaper forward LFP for 4-compartment currents [T, 3*M, 4] and K_pop_12 [M, C, F, 12],
    including exact M_eff=500 coherent extrapolation P_m500 matching ec.evaluate_endogenous_lfp_forward.
    """
    M = int(n_per_layer)
    X = np.asarray(I_4comp_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 4)  # [W, T, L, M, 4]
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 4)

    lay_names = ("S", "M", "D")
    comp_names = ("AMPA_basal", "AMPA_tuft", "GABA_PV", "GABA_SST_VIP")
    K_lmr = np.zeros((3, M, CHANNELS.size, FREQS.size, 4), dtype=np.complex128)
    for ci, (lm, cm) in enumerate(CHANNEL_ORDER_12):
        K_lmr[lay_names.index(lm), :, :, :, comp_names.index(cm)] = K_pop_12[:, :, :, ci]

    Phi_cell = np.einsum("lmcfr,kflmr->klmcf", K_lmr, I_f)  # [K, 3, M, C, F]
    Phi_layer = np.mean(Phi_cell, axis=2)  # [K, 3, C, F]
    Phi_endog = np.sum(Phi_layer, axis=1)  # [K, C, F]
    P_endog = np.mean(np.abs(Phi_endog) ** 2, axis=0)
    P_by_layer = np.mean(np.abs(Phi_layer) ** 2, axis=0)  # [3, C, F]

    P_auto_layer = np.sum(np.mean(np.abs(Phi_cell) ** 2, axis=0), axis=1) / float(M ** 2)
    P_auto = np.sum(P_auto_layer, axis=0)
    P_cross_within = np.sum(P_by_layer - P_auto_layer, axis=0)
    P_cross_between = P_endog - np.sum(P_by_layer, axis=0)

    m_e = float(m_eff_extrap)
    P_m500 = (
        (float(M) / m_e) * P_auto
        + ((m_e - 1.0) / m_e) * (float(M) / float(M - 1)) * P_cross_within
        + P_cross_between
    )
    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    b_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    P_cross_tot = P_cross_within + P_cross_between
    return {
        "P_endog": P_endog,
        "P_m500": P_m500,
        "P_by_layer": P_by_layer,
        "cross_frac_ab": float(np.sum(P_cross_tot[:, b_ab]) / max(float(np.sum(P_endog[:, b_ab])), 1e-30)),
        "cross_frac_gm40": float(np.sum(P_cross_tot[:, b_gm]) / max(float(np.sum(P_endog[:, b_gm])), 1e-30)),
    }


def _eval_lfp_all_ops(
    sim: dict[str, Any],
    ops_3comp: dict[str, np.ndarray],
    K_comp_unweighted: np.ndarray,
    K_comp_chen2023: np.ndarray,
    discard_ms: int = 500,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for op_name, K_op in ops_3comp.items():
        lfp = ec.evaluate_endogenous_lfp_forward(
            sim["I_3comp_1ms"], K_op, CHANNEL_ORDER, 50, FREQS, discard_ms=int(discard_ms), m_eff_extrap=500
        )
        sc = _score_lfp_full_with_proto(lfp["P_endog"])
        out[op_name] = {k: float(v) for k, v in sc.items()}

    # Evaluate f_tuft_ext sweep on K_comp_chen2023 and primary f_tuft_ext=0.20 on both
    f_sweep: dict[str, Any] = {}
    for f_ext in (0.0, 0.20, 0.50, 1.00):
        i4_f = _split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=f_ext)
        lfp_f = _evaluate_4comp_lfp_forward(i4_f, K_comp_chen2023, 50, discard_ms=int(discard_ms))
        sc_f = _score_lfp_full_with_proto(lfp_f["P_endog"])
        f_sweep[f"f_{f_ext:.2f}"] = {k: float(v) for k, v in sc_f.items()}
    out["f_tuft_ext_sweep_chen2023"] = f_sweep

    i4_primary = _split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=0.20)
    i5_rec = sim["I_5comp_1ms"].copy()
    i5_rec[:, :, 2] = 0.0  # Pure recurrent + inhibitory currents (AMPA_ext = 0)
    i4_rec_only = _split_5comp_to_4comp(i5_rec, f_tuft_ext=0.20)
    for cname, K_c in (("P_comp_real_unweighted", K_comp_unweighted), ("P_comp_real_chen2023", K_comp_chen2023)):
        lfp_c = _evaluate_4comp_lfp_forward(i4_primary, K_c, 50, discard_ms=int(discard_ms))
        sc_c = _score_lfp_full_with_proto(lfp_c["P_endog"])
        sc_m500 = _score_lfp_full_with_proto(lfp_c["P_m500"])
        lfp_rec = _evaluate_4comp_lfp_forward(i4_rec_only, K_c, 50, discard_ms=int(discard_ms))
        sc_rec = _score_lfp_full_with_proto(lfp_rec["P_endog"])
        lfp_neg = _evaluate_4comp_lfp_forward(-i4_primary, K_c, 50, discard_ms=int(discard_ms))
        sign_flip_diff = float(np.max(np.abs(lfp_c["P_endog"] - lfp_neg["P_endog"])))
        idx_s = int(np.argmin(np.abs(CHANNELS - (-0.40))))
        idx_d = int(np.argmin(np.abs(CHANNELS - 0.30)))
        P_endog = np.maximum(lfp_c["P_endog"], 0.0)
        b_ab = (FREQS >= 10) & (FREQS <= 30)
        b_gm = (FREQS >= 40) & (FREQS <= 100)
        p_lay = lfp_c["P_by_layer"]
        out[cname] = {
            **{k: float(v) for k, v in sc_c.items()},
            "m500_r_ab": float(sc_m500["r_ab"]),
            "m500_r_gm40": float(sc_m500["r_gm40"]),
            "m500_ssim": float(sc_m500["sl_map_ssim_vs_proto"]),
            "rec_only_r_ab": float(sc_rec["r_ab"]),
            "rec_only_r_gm40": float(sc_rec["r_gm40"]),
            "rec_only_ssim": float(sc_rec["sl_map_ssim_vs_proto"]),
            "cross_frac_ab": float(lfp_c["cross_frac_ab"]),
            "cross_frac_gm40": float(lfp_c["cross_frac_gm40"]),
            "sign_flip_max_abs_diff": sign_flip_diff,
            "S_D_ab_ratio": float(P_endog[idx_d, b_ab].mean() / max(P_endog[idx_s, b_ab].mean(), 1e-30)),
            "layer_power_ab": [float(p_lay[li, :, b_ab].mean()) for li in range(3)],
            "layer_power_gm40": [float(p_lay[li, :, b_gm].mean()) for li in range(3)],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-LANSA: Unified Macaque Circuit & Graded Ephaptic Sweep")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[P1-LANSA] JAX backend: {jax.default_backend()}, jaxfne={getattr(jaxfne, '__version__', 'unknown')}", flush=True)

    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    r_a = float(p6["conductance_integral_ratio_R_A"])
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    dt_ms = 0.2
    duration_ms = 4000.0
    discard_ms = 500.0
    eval_s = (duration_ms - discard_ms) * 1e-3
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds_a = [0] if args.smoke else list(range(8))
    seeds_b = [0] if args.smoke else list(range(5))

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)

    # Historical operators P0, P2, P4 (preserving historical failures)
    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    assert float(pop_v1["max_kirchhoff_err"]) < 1e-12
    unit_w = {"S": 1.0, "M": 1.0, "D": 1.0}
    K_p2, kcl_p2 = _build_physiological_cable_operator(
        L_means={"S": 0.25, "M": 0.10, "D": 0.60},
        d_means={"S": 2.0, "M": 1.5, "D": 3.0},
        soma_ums={"S": 16.0, "M": 14.0, "D": 20.0},
        x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
        layer_weights=unit_w,
    )
    K_p4, kcl_p4 = _build_physiological_cable_operator(
        L_means={"S": 0.25, "M": 0.10, "D": 0.85},
        d_means={"S": 2.0, "M": 1.5, "D": 3.2},
        soma_ums={"S": 16.0, "M": 14.0, "D": 22.0},
        x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
        layer_weights=unit_w,
    )
    ops_3comp = {"P0": pop_v1["K_pop"], "P2": K_p2, "P4": K_p4}
    n_e_counts = {lay: float(spec_h3["pop_slices"][f"{lay}_E"].stop - spec_h3["pop_slices"][f"{lay}_E"].start) for lay in ("S", "M", "D")}
    mean_ne = float(np.mean(list(n_e_counts.values())))
    chen_w = {lay: n_e_counts[lay] / mean_ne for lay in ("S", "M", "D")}
    K_comp_unweighted, kcl_comp_u = _build_compartment_separated_cable_operator(
        L_means={"S": 0.35, "M": 0.12, "D": 0.85},
        d_means={"S": 2.0, "M": 1.5, "D": 3.2},
        soma_ums={"S": 16.0, "M": 14.0, "D": 22.0},
        layer_weights={"S": 1.0, "M": 1.0, "D": 1.0},
    )
    K_comp_chen2023, kcl_comp_c = _build_compartment_separated_cable_operator(
        L_means={"S": 0.35, "M": 0.12, "D": 0.85},
        d_means={"S": 2.0, "M": 1.5, "D": 3.2},
        soma_ums={"S": 16.0, "M": 14.0, "D": 22.0},
        layer_weights=chen_w,
    )
    kcl_comp = max(kcl_comp_u, kcl_comp_c)
    print(f"[P1-LANSA] Kirchhoff max errs: P0={pop_v1['max_kirchhoff_err']:.2e}, P2={kcl_p2:.2e}, P4={kcl_p4:.2e}, P_comp={kcl_comp:.2e} (Chen2023 w={chen_w})", flush=True)

    variants = {
        "U0_H3_Matched12_8": _build_8slot_variant(spec_h3, w_dd_mult=1.0, exc_scale=1.0, tau_pv_m=5.0, tau_pv_d=5.0, tau_dd_slow=2.0),
        "U1_A10_Conductance_Matched12_8": _build_8slot_variant(spec_h3, w_dd_mult=1.8, exc_scale=r_a, tau_pv_m=5.0, tau_pv_d=5.0, tau_dd_slow=2.0),
        "U2_LayerSpecific_Campagnola": _build_8slot_variant(spec_h3, w_dd_mult=1.8, exc_scale=r_a, tau_pv_m=4.5, tau_pv_d=7.5, tau_dd_slow=2.0),
        "U3_LayerSpecific_DeepSlowRec": _build_8slot_variant(spec_h3, w_dd_mult=1.8, exc_scale=r_a, tau_pv_m=4.5, tau_pv_d=7.5, tau_dd_slow=6.0),
    }

    stims_c8 = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)[0]
        for s in seeds_a
    ]

    part_a: dict[str, Any] = {}
    best_name = "U0_H3_Matched12_8"
    best_score = -1e9
    for vname, sp in variants.items():
        lam_pop = _calibrate_8slot(sp, alpha_eph=1.0)
        lv = np.zeros(sp["n_total"], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lv[sl] = float(lam_pop[pn]) * (dt_ms / 1000.0)
        delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
        sample_e_idx = np.concatenate([
            np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
            for lay in em.LAYERS
        ])
        em_masks = _e_layer_masks(sp)
        I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
        eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)

        per_seed = []
        max_curr_cons_err = 0.0
        for idx, s in enumerate(seeds_a):
            sim = _simulate_cached_p1(
                sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(50000 + s), sample_e_idx=sample_e_idx,
                R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
                alpha_eph=1.0, q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx],
            )
            cons_err = float(np.max(np.abs((sim["I_5comp_1ms"][:, :, 0] + sim["I_5comp_1ms"][:, :, 1] + sim["I_5comp_1ms"][:, :, 2]) - sim["I_3comp_1ms"][:, :, 0])))
            max_curr_cons_err = max(max_curr_cons_err, cons_err)

            sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            e_idx = np.concatenate([
                np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].stop, dtype=np.int64)
                for lay in em.LAYERS
            ])
            e_rate_hz = float(np.mean(np.sum(sp_eval[:, e_idx], axis=0)) / eval_s)
            if not np.isfinite(e_rate_hz) or e_rate_hz <= 0.0 or e_rate_hz > 50.0:
                raise RuntimeError(f"STOP rule triggered for {vname} seed={s}: e_rate={e_rate_hz}")

            met = _herrera_sl_map_and_metrics(sp_eval, sp, dt_ms=dt_ms)
            bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
            surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=70000 + s)
            lfp_ops = _eval_lfp_all_ops(sim, ops_3comp, K_comp_unweighted, K_comp_chen2023, discard_ms=int(discard_ms))
            per_seed.append({
                "seed": s,
                "mean_E_rate_hz": e_rate_hz,
                "raw_D_over_S_ab": float(met["D_over_S_ab_herrera"]),
                "raw_M_over_D_gm": float(met["M_over_D_gm50_80_herrera"]),
                **surr,
                "lfp": lfp_ops,
            })

        summary = {
            "mean_E_rate_hz": _mean_sem([r["mean_E_rate_hz"] for r in per_seed]),
            "rate_norm_D_over_S_ab": _mean_sem([r["rate_norm_D_over_S_ab"] for r in per_seed]),
            "rate_norm_M_over_D_gm": _mean_sem([r["rate_norm_M_over_D_gm"] for r in per_seed]),
            "jitter_norm_D_over_S_ab": _mean_sem([r["jitter_norm_D_over_S_ab"] for r in per_seed]),
            "band_specificity_crossover_poisson": _mean_sem([r["band_specificity_crossover_poisson"] for r in per_seed]),
            "max_basal_tuft_conservation_err": max_curr_cons_err,
            "lfp_summary": {
                opn: {
                    mkey: _mean_sem([r["lfp"][opn][mkey] for r in per_seed])
                    for mkey in (
                        ("r_ab", "r_gm40", "r_gm50", "sl_map_r_vs_proto", "sl_map_ssim_vs_proto")
                        if not opn.startswith("P_comp_real")
                        else ("r_ab", "r_gm40", "r_gm50", "sl_map_r_vs_proto", "sl_map_ssim_vs_proto", "m500_r_ab", "m500_r_gm40", "rec_only_r_ab", "rec_only_r_gm40")
                    )
                }
                for opn in ("P0", "P2", "P4", "P_comp_real_unweighted", "P_comp_real_chen2023")
            },
        }
        part_a[vname] = {"calibrated_lam_pop_hz": lam_pop, "summary": summary, "per_seed": per_seed}
        pc = summary["lfp_summary"]["P_comp_real_chen2023"]
        joint_sc = pc["r_ab"]["mean"] + pc["r_gm40"]["mean"] + 0.5 * (summary["band_specificity_crossover_poisson"]["mean"] - 1.0)
        if joint_sc > best_score:
            best_score = joint_sc
            best_name = vname
        print(
            f"  [Part A] {vname}: E={summary['mean_E_rate_hz']['mean']:.2f}Hz, "
            f"rn_D/S={summary['rate_norm_D_over_S_ab']['mean']:.3f}, xover={summary['band_specificity_crossover_poisson']['mean']:.3f} | "
            f"P4_ab={summary['lfp_summary']['P4']['r_ab']['mean']:+.3f} | "
            f"P_comp_chen(ab={pc['r_ab']['mean']:+.3f}, gm40={pc['r_gm40']['mean']:+.3f}, "
            f"m500={pc['m500_r_ab']['mean']:+.3f}/{pc['m500_r_gm40']['mean']:+.3f}, "
            f"rec={pc['rec_only_r_ab']['mean']:+.3f}/{pc['rec_only_r_gm40']['mean']:+.3f})",
            flush=True,
        )

    # Part B: Graded Ephaptic Sweeps (Acute vs Independently Calibrated) on best_name
    print(f"[P1-LANSA] Part B graded ephaptic sweep on {best_name} (alpha in [0, 0.25, 0.5, 0.75, 1.0])...", flush=True)
    sp_best = variants[best_name]
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    lam_alpha0 = _calibrate_8slot(sp_best, alpha_eph=0.0)

    def _run_eph_sweep(mode: str) -> dict[str, Any]:
        arms: dict[str, Any] = {}
        q_replay_a1_seeds: list[np.ndarray] = []
        base_spikes_seeds: list[np.ndarray] = []
        for a_val in alphas:
            lam_use = lam_alpha0 if mode == "acute_fixed_alpha0" else _calibrate_8slot(sp_best, alpha_eph=a_val)
            lv = np.zeros(sp_best["n_total"], dtype=np.float64)
            for pn, sl in sp_best["pop_slices"].items():
                lv[sl] = float(lam_use[pn]) * (dt_ms / 1000.0)
            delays = np.full(sp_best["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([
                np.arange(sp_best["pop_slices"][f"{lay}_E"].start, sp_best["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
                for lay in em.LAYERS
            ])
            em_masks = _e_layer_masks(sp_best)
            I_ext0 = np.zeros(sp_best["n_total"], dtype=np.float32)
            eph = ec.build_eph1_operators_for_emergence_spec(sp_best, a_val)

            rows = []
            for idx, s in enumerate(seeds_b):
                rec_q = (mode == "acute_fixed_alpha0" and abs(a_val - 1.0) < 1e-9)
                sim = _simulate_cached_p1(
                    sp_best["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp_best["edge_pre"], edge_post=sp_best["edge_post"],
                    edge_weight_nS=sp_best["edge_weight_nS"], edge_receptor=sp_best["edge_receptor"], edge_delay_steps=delays,
                    receptor_reversal_mV=sp_best["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_best["receptor_tau_ms"]),
                    I_ext_pA=I_ext0, ext_targets=sp_best["ext_targets"], ext_lambda=lv,
                    ext_weight_nS=float(sp_best["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                    key=jax.random.PRNGKey(60000 + s), sample_e_idx=sample_e_idx,
                    R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
                    alpha_eph=a_val, q_replay=None, record_q=rec_q, e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx],
                )
                if abs(a_val) < 1e-9:
                    base_spikes_seeds.append(sim["spikes"][discard_steps:])
                    vr = 0.0
                else:
                    vr = float(_van_rossum_distance(base_spikes_seeds[idx], sim["spikes"][discard_steps:], dt_ms=dt_ms, tau_ms=20.0))
                if rec_q and sim["q_hist"] is not None:
                    q_replay_a1_seeds.append(sim["q_hist"])
                sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
                bp = _layer_band_powers(sp_eval, sp_best, dt_ms=dt_ms)
                surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=71000 + s)
                lfp_c = _evaluate_4comp_lfp_forward(_split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=0.20), K_comp_chen2023, 50, discard_ms=int(discard_ms))
                sc_c = _score_lfp_full_with_proto(lfp_c["P_endog"])
                sc_m5 = _score_lfp_full_with_proto(lfp_c["P_m500"])
                rows.append({
                    "seed": s,
                    "E_rms_D_mV_mm": float(sim["E_rms_mV_per_mm"][2]),
                    "dV_rms_D_mV": float(sim["dV_eph_rms_mV"][2]),
                    "vr_norm_vs_alpha0": vr,
                    "rate_norm_D_over_S_ab": float(surr["rate_norm_D_over_S_ab"]),
                    "rate_norm_M_over_D_gm": float(surr["rate_norm_M_over_D_gm"]),
                    "crossover_poisson": float(surr["band_specificity_crossover_poisson"]),
                    "P_comp_real_r_ab": float(sc_c["r_ab"]),
                    "P_comp_real_r_gm40": float(sc_c["r_gm40"]),
                    "P_comp_real_m500_r_ab": float(sc_m5["r_ab"]),
                    "P_comp_real_m500_r_gm40": float(sc_m5["r_gm40"]),
                    "P_comp_real_ssim": float(sc_c["sl_map_ssim_vs_proto"]),
                })
            arms[f"alpha_{a_val:.2f}"] = {
                "alpha_eph": a_val,
                "summary": {k: _mean_sem([r[k] for r in rows]) for k in rows[0] if k != "seed"},
                "per_seed": rows,
            }

        # Holm-corrected paired sign-flip tests vs alpha=0.0 across nonzero alphas
        holm_contrasts: dict[str, Any] = {}
        base_rows = arms["alpha_0.00"]["per_seed"]
        for metric in ("rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "crossover_poisson", "P_comp_real_r_ab", "P_comp_real_r_gm40"):
            raw_p = []
            keys_m = []
            inf_m = {}
            for a_val in alphas[1:]:
                ak = f"alpha_{a_val:.2f}"
                deltas = [r[metric] - b[metric] for r, b in zip(arms[ak]["per_seed"], base_rows)]
                inf = _seed_inference(deltas)
                raw_p.append(inf["exact_sign_flip_p_two_sided"])
                keys_m.append(ak)
                inf_m[ak] = inf
            adj_p = _holm_adjust(raw_p)
            for ak, hp in zip(keys_m, adj_p):
                inf_m[ak]["p_holm"] = float(hp)
            holm_contrasts[metric] = inf_m
        arms["holm_contrasts_vs_alpha0"] = holm_contrasts

        # Matched phase-randomized surrogate at alpha=1.0 for acute mode
        if mode == "acute_fixed_alpha0" and q_replay_a1_seeds:
            lv = np.zeros(sp_best["n_total"], dtype=np.float64)
            for pn, sl in sp_best["pop_slices"].items():
                lv[sl] = float(lam_alpha0[pn]) * (dt_ms / 1000.0)
            delays = np.full(sp_best["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([
                np.arange(sp_best["pop_slices"][f"{lay}_E"].start, sp_best["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
                for lay in em.LAYERS
            ])
            em_masks = _e_layer_masks(sp_best)
            I_ext0 = np.zeros(sp_best["n_total"], dtype=np.float32)
            eph1 = ec.build_eph1_operators_for_emergence_spec(sp_best, 1.0)
            rows_s = []
            for idx, s in enumerate(seeds_b):
                q_s = _phase_randomize_q_surrogate(q_replay_a1_seeds[idx], 88000 + s)
                sim = _simulate_cached_p1(
                    sp_best["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp_best["edge_pre"], edge_post=sp_best["edge_post"],
                    edge_weight_nS=sp_best["edge_weight_nS"], edge_receptor=sp_best["edge_receptor"], edge_delay_steps=delays,
                    receptor_reversal_mV=sp_best["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_best["receptor_tau_ms"]),
                    I_ext_pA=I_ext0, ext_targets=sp_best["ext_targets"], ext_lambda=lv,
                    ext_weight_nS=float(sp_best["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                    key=jax.random.PRNGKey(60000 + s), sample_e_idx=sample_e_idx,
                    R_eph=eph1["R_eph"], C_eph=eph1["C_eph"], e_op=eph1["e_op"],
                    alpha_eph=1.0, q_replay=q_s, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx],
                )
                vr = float(_van_rossum_distance(base_spikes_seeds[idx], sim["spikes"][discard_steps:], dt_ms=dt_ms, tau_ms=20.0))
                sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
                bp = _layer_band_powers(sp_eval, sp_best, dt_ms=dt_ms)
                surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=71000 + s)
                lfp_c = _evaluate_4comp_lfp_forward(_split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=0.20), K_comp_chen2023, 50, discard_ms=int(discard_ms))
                sc_c = _score_lfp_full_with_proto(lfp_c["P_endog"])
                rows_s.append({
                    "seed": s,
                    "E_rms_D_mV_mm": float(sim["E_rms_mV_per_mm"][2]),
                    "dV_rms_D_mV": float(sim["dV_eph_rms_mV"][2]),
                    "vr_norm_vs_alpha0": vr,
                    "rate_norm_D_over_S_ab": float(surr["rate_norm_D_over_S_ab"]),
                    "rate_norm_M_over_D_gm": float(surr["rate_norm_M_over_D_gm"]),
                    "crossover_poisson": float(surr["band_specificity_crossover_poisson"]),
                    "P_comp_real_r_ab": float(sc_c["r_ab"]),
                    "P_comp_real_r_gm40": float(sc_c["r_gm40"]),
                    "P_comp_real_ssim": float(sc_c["sl_map_ssim_vs_proto"]),
                })
            arms["surrogate_alpha_1.00"] = {
                "alpha_eph": 1.0,
                "is_phase_randomized_surrogate": True,
                "summary": {k: _mean_sem([r[k] for r in rows_s]) for k in rows_s[0] if k != "seed"},
                "per_seed": rows_s,
            }
        return arms

    acute_arms = _run_eph_sweep("acute_fixed_alpha0")
    recal_arms = _run_eph_sweep("recalibrated_per_alpha")

    if args.smoke:
        print(f"[P1-LANSA] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    out = {
        "schema_version": "lansa_p1_unified_circuit_and_ephaptic_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "jax_backend": str(jax.default_backend()),
        "jaxfne_version": getattr(jaxfne, "__version__", "unknown"),
        "runtime_s": float(time.perf_counter() - t0),
        "kirchhoff_max_err": {
            "P0": float(pop_v1["max_kirchhoff_err"]),
            "P2": float(kcl_p2),
            "P4": float(kcl_p4),
            "P_comp_real": float(kcl_comp),
        },
        "part_a_unified_variants": part_a,
        "selected_unified_variant": best_name,
        "part_b_ephaptic_acute_fixed_alpha0": acute_arms,
        "part_b_ephaptic_recalibrated_per_alpha": recal_arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P1-LANSA] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
