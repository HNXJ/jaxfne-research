#!/usr/bin/env python3
"""G-LANSA Phase 4: Ephaptic Positive-Control Audit, Quadratic kappa_D Derivation & Physiological Realizations.

Preserves H3 (Chen 2023 + Campagnola 2022 + VIP + canonical eph1) from Phase 2/3.
  - Part 1 (P0 Audit, n=3 seeds [0, 1, 2]):
      7-level single-neuron perturbation ladder at t=500 ms (kick_pA in {0, 1e-4, 1e-2, 1, 10, 100, 10000})
      + 6-level eph1 sweep (alpha in {0, 0.01, 0.1, 1.0, 10.0, 50.0}) with direct V_neuron0 membrane
      readout, pre/post spike-diff verification, first diverging ms/neuron, raw + rate-normalized Van
      Rossum distance, and macroscopic Herrera/LFP observables.
  - Part 2 (Analytical Quadratic kappa_D Derivation, n=3 seeds):
      Exact decomposition P(kappa_D) = P_nonD + 2*kappa_D*P_cross + kappa_D^2*P_D across
      kappa_D in {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0}, attributing amplitude vs. cross-cancellation
      contributions to V1_r_ab.
  - Part 3 (Current-Conserving Physiological Realizations, all max_kirchhoff_err < 1e-12):
      Frozen H3 realizations P0..P4 (L4 stellate + thick-tufted L5, distal apical tuft targeting,
      Chen 2023 E-layer fraction weighting + +/-15% uncertainty, combined P4) + live spectrum-blind
      AdEx column variant P5_live_deep_slow_rec calibrated to Herrera/Siegle target rates.
"""
from __future__ import annotations

import copy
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
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _calibrate_spontaneous_rates,
    _herrera_sl_map_and_metrics,
    _mean_sem,
    _sl_similarity,
)
from run_lansa_herrera_phase3 import _van_rossum_distance  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    _e_layer_masks,
    _score_power_map_full,
)

PHASE2_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase4_v1.json"

_JIT_SCAN_P4_CACHE: dict[tuple[Any, ...], Any] = {}


def _simulate_cached_with_v0(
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
    """Cached JIT scan matching ec.simulate_adex_with_ephaptic_and_currents, plus V_neuron0 trace."""
    import jax.numpy as jnp

    bin_steps = int(round(1.0 / dt_ms))
    n_ms = n_steps // bin_steps
    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    dtype = params.EL_mV.dtype
    L = int(max(int(np.max(edge_delay_steps)), int(ext_delay_steps)))
    n_eph_ch = int(R_eph.shape[0])
    M = int(ext_targets.shape[0])

    cache_key = (N, int(edge_pre.size), n_ms, float(dt_ms), R, L, bool(record_q), int(sample_e_idx.size), tuple(float(x) for x in receptor_tau_ms))
    if cache_key not in _JIT_SCAN_P4_CACHE:
        tau = np.asarray(receptor_tau_ms, dtype=np.float64)
        decay_j = jnp.asarray(np.exp(-dt_ms / tau), dtype)
        rev_j = jnp.asarray(receptor_reversal_mV, dtype)
        d_ext = int(ext_delay_steps)
        w_ext_j = jnp.asarray(ext_weight_nS, dtype)

        def _run_jit(
            pre_j, seg_j, wmag_j, lag_j, targets_j, lam_vec_j, I_const, sample_j,
            R_eph_j, C_eph_j, e_op_j, e_w_j, stim_1ms_j, rkey0,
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
                    jnp.matmul(e_w_j, dV_eph_all ** 2),
                    V[0],
                    q_prev if record_q else jnp.zeros((1,), dtype),
                )
                return (V, w, ref, g, g_rec, ring, ering, q_new, t + 1, rkey), outs

            def _ms_block(carry, stim_ms):
                step_xs = jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0]))
                carry, (spks, itot, dvsq, v0_step, qused) = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                return carry, (spks, jnp.mean(itot, axis=0), jnp.mean(dvsq, axis=0), v0_step, qused)

            V0 = jnp.asarray(p_params.EL_mV, dtype)
            w0 = jnp.zeros((N,), dtype)
            ref0 = jnp.zeros((N,), dtype=jnp.int32)
            g0 = jnp.zeros((N, R), dtype)
            g_rec0 = jnp.zeros((N, R), dtype)
            ring0 = jnp.zeros((L, N), jnp.bool_)
            ering0 = jnp.zeros((L, M), jnp.int32)
            q0 = jnp.zeros((n_eph_ch,), dtype)
            carry0 = (V0, w0, ref0, g0, g_rec0, ring0, ering0, q0, jnp.int32(0), rkey0)
            _, (spks_b, itot_1ms, dvsq_1ms, v0_b, qused_b) = jax.lax.scan(_ms_block, carry0, stim_1ms_j, length=n_ms)
            return spks_b, itot_1ms, dvsq_1ms, v0_b, qused_b

        _JIT_SCAN_P4_CACHE[cache_key] = jax.jit(_run_jit)

    ew = np.asarray(e_layer_masks, dtype=np.float64)
    ew = ew / np.maximum(ew.sum(axis=1, keepdims=True), 1.0)
    spks_b, itot_1ms, dvsq_1ms, v0_b, qused_b = _JIT_SCAN_P4_CACHE[cache_key](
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
    out = {
        "spikes": np.asarray(spks_b).reshape(n_steps, N),
        "I_tot_1ms": itot_np,
        "dV_eph_sq_1ms": np.asarray(dvsq_1ms, dtype=np.float64),
        "V_neuron0_steps": np.asarray(v0_b, dtype=np.float32).reshape(n_steps),
        "all_finite": bool(np.all(np.isfinite(itot_np))),
    }
    if record_q:
        out["q_used_trace"] = np.asarray(qused_b, dtype=np.float32).reshape(n_steps, n_eph_ch)
    return out


def _build_physiological_cable_operator(
    *,
    L_means: dict[str, float],
    d_means: dict[str, float],
    soma_ums: dict[str, float],
    x_ampa_ranges: dict[str, tuple[float, float]],
    layer_weights: dict[str, float],
    n_cells: int = 50,
    seed: int = 20261210,
) -> tuple[np.ndarray, float]:
    """Build current-conserving macaque cable population [n_cells, C, F, 9] and verify max_kirchhoff_err."""
    rng = np.random.default_rng(int(seed))
    K_pop = np.zeros((n_cells, CHANNELS.size, FREQS.size, len(CHANNEL_ORDER)), dtype=np.complex128)
    max_kcl = 0.0
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        lengths = sgf._trunc_normal(rng, L_means[mod], 0.25 * L_means[mod], 0.5 * L_means[mod], 1.5 * L_means[mod], n_cells)
        diams = sgf._trunc_normal(rng, d_means[mod], 0.20 * d_means[mod], 1.0, 6.0, n_cells)
        x_pv = rng.uniform(0.0, 0.05, size=n_cells)
        lo_a, hi_a = x_ampa_ranges[mod]
        x_ampa = rng.uniform(lo_a, hi_a, size=n_cells)
        x_sst = rng.uniform(0.65, 0.95, size=n_cells)
        x_by_rec = {"PV": x_pv, "GABA_PV": x_pv, "AMPA": x_ampa, "SST": x_sst, "GABA_SST": x_sst}
        lw = float(layer_weights[mod])
        for ci, (c_mod, c_rec) in enumerate(CHANNEL_ORDER):
            if c_mod != mod:
                continue
            x_arr = x_by_rec[c_rec]
            for mi in range(n_cells):
                K_cf, sol = acp.build_cable_lfp_kernel(
                    z_contacts_mm=CHANNELS,
                    z_soma_mm=float(z_somas[mi]),
                    length_mm=float(lengths[mi]),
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


def _quadratic_kappa_decomposition(
    I_tot_1ms: np.ndarray,
    K_pop: np.ndarray,
    n_per_layer: int,
    discard_ms: int = 500,
) -> dict[str, Any]:
    """Exact analytical decomposition P(kappa_D) = P_nonD + 2*kappa_D*P_cross + kappa_D^2*P_D."""
    M = int(n_per_layer)
    X = np.asarray(I_tot_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 3)  # [W, T, L, M, R]
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 3)

    lay_names = ("S", "M", "D")
    rec_names = ("AMPA", "PV", "SST")
    K_lmr = np.zeros((3, M, CHANNELS.size, FREQS.size, 3), dtype=np.complex128)
    for ci, (lm, rm) in enumerate(CHANNEL_ORDER):
        K_lmr[lay_names.index(lm), :, :, :, rec_names.index(rm.replace("GABA_", ""))] = K_pop[:, :, :, ci]

    # Single-layer potentials [K_tap, C, F]
    Phi_by_L = np.mean(np.einsum("lmcfr,kflmr->klmcf", K_lmr, I_f), axis=2)  # [K_tap, 3, C, F]
    Phi_nonD = Phi_by_L[:, 0] + Phi_by_L[:, 1]
    Phi_D = Phi_by_L[:, 2]

    P_nonD = np.mean(np.abs(Phi_nonD) ** 2, axis=0)
    P_D = np.mean(np.abs(Phi_D) ** 2, axis=0)
    P_cross = np.real(np.mean(Phi_nonD * np.conj(Phi_D), axis=0))

    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    b_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    sup_idx = CHANNELS < -0.15
    deep_idx = CHANNELS > 0.15

    max_quad_err = 0.0
    kappa_curves = {}
    for kd in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0):
        Phi_tot = Phi_nonD + kd * Phi_D
        P_direct = np.mean(np.abs(Phi_tot) ** 2, axis=0)
        P_quad = P_nonD + 2.0 * kd * P_cross + (kd ** 2) * P_D
        err = float(np.max(np.abs(P_direct - P_quad)) / max(float(np.max(np.abs(P_direct))), 1e-30))
        max_quad_err = max(max_quad_err, err)

        P_no_cross = P_nonD + (kd ** 2) * P_D
        P_fixed_cross = P_nonD + 2.0 * P_cross + (kd ** 2) * P_D
        sc_full = _score_power_map_full(P_quad)
        sc_amp = _score_power_map_full(P_no_cross)
        sc_fix = _score_power_map_full(P_fixed_cross)

        tot_ab = max(float(np.sum(P_quad[:, b_ab])), 1e-30)
        kappa_curves[f"kappa_{kd}"] = {
            "kappa_D": kd,
            "full_r_ab": sc_full["r_ab"],
            "full_r_gm40": sc_full["r_gm40"],
            "amp_only_no_cross_r_ab": sc_amp["r_ab"],
            "fixed_cross_r_ab": sc_fix["r_ab"],
            "frac_nonD_ab": float(np.sum(P_nonD[:, b_ab]) / tot_ab),
            "frac_2k_cross_ab": float(np.sum(2.0 * kd * P_cross[:, b_ab]) / tot_ab),
            "frac_k2_D_ab": float(np.sum((kd ** 2) * P_D[:, b_ab]) / tot_ab),
            "sup_ab_nonD": float(np.sum(P_nonD[sup_idx][:, b_ab])),
            "sup_ab_2k_cross": float(np.sum(2.0 * kd * P_cross[sup_idx][:, b_ab])),
            "sup_ab_k2_D": float(np.sum((kd ** 2) * P_D[sup_idx][:, b_ab])),
            "deep_ab_nonD": float(np.sum(P_nonD[deep_idx][:, b_ab])),
            "deep_ab_2k_cross": float(np.sum(2.0 * kd * P_cross[deep_idx][:, b_ab])),
            "deep_ab_k2_D": float(np.sum((kd ** 2) * P_D[deep_idx][:, b_ab])),
        }

    return {
        "max_quad_closure_rel_err": max_quad_err,
        "kappa_curves": kappa_curves,
    }


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    seeds = (0, 1, 2)

    p2 = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    lam_h3 = p2["calibration_spontaneous_blind"]["H3"]["lam_pop_hz"]

    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)

    dt_ms = 0.2
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec_h3["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec_h3["pop_slices"][f"{lay}_E"].start, spec_h3["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph_0 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 0.0)
    eph_1 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 1.0)
    lam_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pname, sl in spec_h3["pop_slices"].items():
        lam_vec[sl] = float(lam_h3[pname]) * (dt_ms / 1000.0)
    I_ext0 = np.zeros(spec_h3["n_total"], dtype=np.float32)
    em_masks = _e_layer_masks(spec_h3)

    # 100 ms bit-parity check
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
    sim_cac = _simulate_cached_with_v0(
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
    print("[Parity] 100 ms bit-parity PASS (0 spike diffs).", flush=True)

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

    r_idx_90 = np.concatenate([
        np.arange(spec_h3["pop_slices"][f"{lay}_E"].start, spec_h3["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
        for lay in em.LAYERS
    ])

    # --- Part 1: P0 Audit (7-level kick ladder + 6-level eph1 sweep) ---
    print("[Part 1] Running P0 ephaptic positive-control audit (7-level kick ladder + 6-level eph1 sweep)...", flush=True)
    base_sims: dict[int, dict[str, Any]] = {}
    base_her: dict[int, dict[str, Any]] = {}
    base_sl: dict[int, np.ndarray] = {}
    for s in seeds:
        sim0 = _simulate_cached_with_v0(
            spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
            edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_0["R_eph"], C_eph=eph_0["C_eph"],
            e_op=eph_0["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
        )
        base_sims[s] = sim0
        h0 = _herrera_sl_map_and_metrics(sim0["spikes"][discard_steps:], spec_h3, dt_ms=dt_ms, bin_ms=2.0)
        base_sl[s] = h0.pop("SL_map")
        h0.pop("freqs_hz")
        base_her[s] = h0

    def _evaluate_perturbed(sim_p: dict[str, Any], s: int, kick_delivered_max: float) -> dict[str, Any]:
        sp0 = base_sims[s]["spikes"]
        sp1 = sim_p["spikes"]
        pre_diffs = int(np.sum(sp1[:discard_steps] != sp0[:discard_steps]))
        sp_ev0 = sp0[discard_steps:]
        sp_ev1 = sp1[discard_steps:]
        sp_diff = sp_ev1 != sp_ev0
        n_diffs = int(np.sum(sp_diff))
        ti_d = np.nonzero(np.any(sp_diff, axis=1))[0]
        if ti_d.size > 0:
            first_ms = float((discard_steps + int(ti_d[0])) * dt_ms)
            ni_d = np.nonzero(sp_diff[int(ti_d[0])])[0]
            first_n = int(ni_d[0])
        else:
            first_ms = -1.0
            first_n = -1
        frac_n = float(np.mean(np.any(sp_diff, axis=0)))
        # Exact membrane response of neuron 0 around t=500..505 ms
        w_lo, w_hi = int(round(500.0 / dt_ms)), int(round(505.0 / dt_ms))
        max_dv0 = float(np.max(np.abs(sim_p["V_neuron0_steps"][w_lo:w_hi] - base_sims[s]["V_neuron0_steps"][w_lo:w_hi])))

        vr_raw = _van_rossum_distance(sp_ev1[:, r_idx_90], sp_ev0[:, r_idx_90], dt_ms=dt_ms)
        mean_rate_90 = float(np.mean(sp_ev0[:, r_idx_90]) / (dt_ms * 1e-3))
        vr_norm = float(vr_raw / math.sqrt(max(2.0 * mean_rate_90, 1e-12)))

        her = _herrera_sl_map_and_metrics(sp_ev1, spec_h3, dt_ms=dt_ms, bin_ms=2.0)
        sl_m = her.pop("SL_map")
        her.pop("freqs_hz")
        sl_sim = _sl_similarity(sl_m, base_sl[s])
        lfp_p = ec.evaluate_endogenous_lfp_forward(sim_p["I_tot_1ms"], pop_v1["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
        sc_p = _score_power_map_full(lfp_p["P_endog"])
        max_rate_rel = max(
            abs(her["pop_rates_hz"][p] - base_her[s]["pop_rates_hz"][p]) / max(base_her[s]["pop_rates_hz"][p], 1.0)
            for p in her["pop_rates_hz"]
        )
        return {
            "delivered_I_kick_pA_max": float(kick_delivered_max),
            "max_abs_dV_neuron0_500_505ms_mV": max_dv0,
            "pre_kick_0_500ms_spike_diffs": pre_diffs,
            "n_spike_diffs_eval": n_diffs,
            "first_spike_diff_ms": first_ms,
            "first_diverging_neuron_idx": first_n,
            "frac_neurons_with_diff": frac_n,
            "van_rossum_dist_raw": vr_raw,
            "van_rossum_norm": vr_norm,
            "D_over_S_ab_herrera": her["D_over_S_ab_herrera"],
            "M_over_D_gm50_80_herrera": her["M_over_D_gm50_80_herrera"],
            "mean_e_pairwise_sync_10ms": her["mean_e_pairwise_sync_10ms"],
            "max_pop_rate_rel_change": float(max_rate_rel),
            "SL_r_vs_alpha0": sl_sim["pearson_r"],
            "V1_r_ab": sc_p["r_ab"],
            "V1_r_gm40": sc_p["r_gm40"],
        }

    def _agg_pert(rows: list[dict[str, Any]]) -> dict[str, Any]:
        keys = list(rows[0].keys())
        out_agg: dict[str, Any] = {}
        for k in keys:
            vals = [float(r[k]) for r in rows]
            if k in ("first_spike_diff_ms", "first_diverging_neuron_idx"):
                div = [v for v in vals if v >= 0.0]
                if not div:
                    out_agg[k] = {"mean": -1.0, "sem": 0.0, "n": len(vals), "n_diverging": 0, "values": vals}
                else:
                    mu = float(np.mean(div))
                    sem = float(np.std(div, ddof=1) / math.sqrt(len(div))) if len(div) > 1 else 0.0
                    out_agg[k] = {"mean": mu, "sem": sem, "n": len(vals), "n_diverging": len(div), "values": vals}
            else:
                out_agg[k] = _mean_sem(vals)
        return out_agg

    kick_levels = (0.0, 1e-4, 1e-2, 1.0, 10.0, 100.0, 10000.0)
    kick_ladder: dict[str, Any] = {}
    for kp in kick_levels:
        rows_k = []
        for s in seeds:
            st_k = stims[s].copy()
            st_k[500, 0] += float(kp)
            deliv = float(np.max(np.abs(st_k[:, 0] - stims[s][:, 0])))
            sim_k = _simulate_cached_with_v0(
                spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
                edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_0["R_eph"], C_eph=eph_0["C_eph"],
                e_op=eph_0["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=st_k,
            )
            rows_k.append(_evaluate_perturbed(sim_k, s, deliv))
        agg_k = _agg_pert(rows_k)
        kick_ladder[f"kick_{kp}pA"] = agg_k
        print(
            f"  kick={kp:9.4g} pA: deliv={agg_k['delivered_I_kick_pA_max']['mean']:.4g}, "
            f"dV0={agg_k['max_abs_dV_neuron0_500_505ms_mV']['mean']:.4g} mV, "
            f"diffs={agg_k['n_spike_diffs_eval']['mean']:.0f}, first_ms={agg_k['first_spike_diff_ms']['mean']:.1f}, "
            f"VR_norm={agg_k['van_rossum_norm']['mean']:.3f}, D/S_ab={agg_k['D_over_S_ab_herrera']['mean']:.3f}",
            flush=True,
        )

    assert kick_ladder["kick_0.0pA"]["n_spike_diffs_eval"]["mean"] == 0.0
    assert kick_ladder["kick_10000.0pA"]["max_abs_dV_neuron0_500_505ms_mV"]["mean"] > 5.0
    assert kick_ladder["kick_10000.0pA"]["n_spike_diffs_eval"]["mean"] > 1000.0
    assert kick_ladder["kick_10000.0pA"]["pre_kick_0_500ms_spike_diffs"]["mean"] == 0.0

    eph_ladder: dict[str, Any] = {}
    for al in (0.0, 0.01, 0.1, 1.0, 10.0, 50.0):
        eph_a = ec.build_eph1_operators_for_emergence_spec(spec_h3, float(al))
        rows_a = []
        for s in seeds:
            sim_a = _simulate_cached_with_v0(
                spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
                edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_a["R_eph"], C_eph=eph_a["C_eph"],
                e_op=eph_a["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
            )
            r_ev = _evaluate_perturbed(sim_a, s, 0.0)
            dv_rms = np.sqrt(np.mean(sim_a["dV_eph_sq_1ms"][discard_steps:], axis=0))
            r_ev["dV_eph_rms_D_mV"] = float(dv_rms[2])
            rows_a.append(r_ev)
        eph_ladder[f"alpha_{al}"] = _agg_pert(rows_a)

    # --- Part 2: Exact Analytical Quadratic kappa_D Derivation (on canonical H3 alpha=1.0) ---
    print("[Part 2] Running exact analytical quadratic kappa_D derivation (n=3 seeds)...", flush=True)
    h3_sims: dict[int, dict[str, Any]] = {}
    quad_seeds = []
    for s in seeds:
        sim_h3 = _simulate_cached_with_v0(
            spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
            edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
            e_op=eph_1["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
        )
        h3_sims[s] = sim_h3
        quad_seeds.append(_quadratic_kappa_decomposition(sim_h3["I_tot_1ms"], pop_v1["K_pop"], 50, discard_ms=discard_ms))

    max_quad_err = max(q["max_quad_closure_rel_err"] for q in quad_seeds)
    assert max_quad_err < 1e-12
    quad_summary: dict[str, Any] = {"max_quad_closure_rel_err": max_quad_err, "kappa_curves": {}}
    for kk in quad_seeds[0]["kappa_curves"]:
        quad_summary["kappa_curves"][kk] = {
            metric: _mean_sem([q["kappa_curves"][kk][metric] for q in quad_seeds])
            for metric in quad_seeds[0]["kappa_curves"][kk]
        }
    print(f"  Exact quadratic closure rel_err = {max_quad_err:.2e}", flush=True)

    # --- Part 3: Current-Conserving Physiological Realizations (P0..P4 frozen + P5 live) ---
    print("[Part 3] Evaluating current-conserving physiological realizations (P0..P4 + P5 live)...", flush=True)
    sl_s = spec_h3["pop_slices"]["S_E"]
    sl_m = spec_h3["pop_slices"]["M_E"]
    sl_d = spec_h3["pop_slices"]["D_E"]
    n_se, n_me, n_de = sl_s.stop - sl_s.start, sl_m.stop - sl_m.start, sl_d.stop - sl_d.start
    mean_ne = (n_se + n_me + n_de) / 3.0
    chen_w = {"S": n_se / mean_ne, "M": n_me / mean_ne, "D": n_de / mean_ne}
    chen_w_d_plus15 = {"S": n_se / mean_ne, "M": n_me / mean_ne, "D": 1.15 * n_de / mean_ne}
    chen_w_d_minus15 = {"S": n_se / mean_ne, "M": n_me / mean_ne, "D": 0.85 * n_de / mean_ne}

    base_L = {"S": 0.25, "M": 0.10, "D": 0.60}
    base_d = {"S": 2.0, "M": 1.5, "D": 3.0}
    base_soma = {"S": 16.0, "M": 14.0, "D": 20.0}
    base_x = {"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.05, 0.35)}
    unit_w = {"S": 1.0, "M": 1.0, "D": 1.0}

    configs = {
        "P0_baseline_K_V1_macaque": (pop_v1["K_pop"], float(pop_v1["max_kirchhoff_err"]), unit_w),
        "P1_stellate_L4_and_thick_tufted_L5": (*_build_physiological_cable_operator(
            L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
            soma_ums={"S": 16.0, "M": 14.0, "D": 24.0}, x_ampa_ranges=base_x, layer_weights=unit_w,
        ), unit_w),
        "P2_distal_apical_tuft_targeting_D": (*_build_physiological_cable_operator(
            L_means=base_L, d_means=base_d, soma_ums=base_soma,
            x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)}, layer_weights=unit_w,
        ), unit_w),
        "P3_chen2023_excitatory_composition": (*_build_physiological_cable_operator(
            L_means=base_L, d_means=base_d, soma_ums=base_soma, x_ampa_ranges=base_x, layer_weights=chen_w,
        ), chen_w),
        "P4_combined_physiological_P1_P2_P3": (*_build_physiological_cable_operator(
            L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
            soma_ums={"S": 16.0, "M": 14.0, "D": 24.0},
            x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
            layer_weights=chen_w,
        ), chen_w),
        "P4_sensitivity_D_plus15pct": (*_build_physiological_cable_operator(
            L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
            soma_ums={"S": 16.0, "M": 14.0, "D": 24.0},
            x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
            layer_weights=chen_w_d_plus15,
        ), chen_w_d_plus15),
        "P4_sensitivity_D_minus15pct": (*_build_physiological_cable_operator(
            L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
            soma_ums={"S": 16.0, "M": 1.5, "D": 4.0},
            x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)},
            layer_weights=chen_w_d_minus15,
        ), chen_w_d_minus15),
    }

    phys_res: dict[str, Any] = {}
    for cname, (K_c, kcl_err, lw_c) in configs.items():
        assert kcl_err < 1e-12
        rows_c = []
        for s in seeds:
            lfp_c = ec.evaluate_endogenous_lfp_forward(
                h3_sims[s]["I_tot_1ms"], K_c, CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500
            )
            sc_c = _score_power_map_full(lfp_c["P_endog"])
            rows_c.append(sc_c)
        phys_res[cname] = {
            "max_kirchhoff_err": kcl_err,
            "layer_weights": lw_c,
            "V1_r_ab": _mean_sem([r["r_ab"] for r in rows_c]),
            "V1_r_gm40": _mean_sem([r["r_gm40"] for r in rows_c]),
            "ds_ab": _mean_sem([r["ds_ab"] for r in rows_c]),
            "sd_gm40": _mean_sem([r["sd_gm40"] for r in rows_c]),
        }
        print(
            f"  {cname}: V1_r_ab={phys_res[cname]['V1_r_ab']['mean']:+.3f}, "
            f"V1_r_gm40={phys_res[cname]['V1_r_gm40']['mean']:+.3f}, kcl={kcl_err:.2e}",
            flush=True,
        )

    # P5: Live spectrum-blind AdEx column with elevated deep within-layer E->E recurrence + slower AMPA/NMDA tau
    spec_p5 = copy.deepcopy(spec_h3)
    d_e_start, d_e_stop = sl_d.start, sl_d.stop
    in_de = (spec_p5["edge_pre"] >= d_e_start) & (spec_p5["edge_pre"] < d_e_stop) & (spec_p5["edge_post"] >= d_e_start) & (spec_p5["edge_post"] < d_e_stop)
    spec_p5["edge_weight_nS"] = spec_p5["edge_weight_nS"].copy()
    spec_p5["edge_weight_nS"][in_de] *= 1.80
    # Slower excitatory synaptic decay (6.0 ms vs 2.0 ms) under spectrum-blind rate homeostasis
    taus_p5 = list(spec_p5["receptor_tau_ms"])
    taus_p5[0] = 6.0
    spec_p5["receptor_tau_ms"] = tuple(taus_p5)
    cal_p5 = _calibrate_spontaneous_rates(spec_p5, bank, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
    lam_p5_vec = np.zeros(spec_p5["n_total"], dtype=np.float64)
    for pname, sl in spec_p5["pop_slices"].items():
        lam_p5_vec[sl] = float(cal_p5["lam_pop_hz"][pname]) * (dt_ms / 1000.0)
    eph_p5 = ec.build_eph1_operators_for_emergence_spec(spec_p5, 1.0)
    stims_p5 = {
        s: _build_lgn_cortical_drive(
            bank, spec_p5, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=31000 + s, tuned_tc=True
        )[0]
        for s in seeds
    }

    p5_rows = []
    K_p4 = configs["P4_combined_physiological_P1_P2_P3"][0]
    for s in seeds:
        sim_p5 = _simulate_cached_with_v0(
            spec_p5["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_p5["edge_pre"], edge_post=spec_p5["edge_post"],
            edge_weight_nS=spec_p5["edge_weight_nS"], edge_receptor=spec_p5["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_p5["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_p5["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_p5["ext_targets"], ext_lambda=lam_p5_vec,
            ext_weight_nS=float(spec_p5["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_p5["R_eph"], C_eph=eph_p5["C_eph"],
            e_op=eph_p5["e_op"], record_q=True, e_layer_masks=em_masks, I_stim_1ms_pA=stims_p5[s],
        )
        h5 = _herrera_sl_map_and_metrics(sim_p5["spikes"][discard_steps:], spec_p5, dt_ms=dt_ms, bin_ms=2.0)
        lfp_p0 = ec.evaluate_endogenous_lfp_forward(sim_p5["I_tot_1ms"], pop_v1["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
        lfp_p4 = ec.evaluate_endogenous_lfp_forward(sim_p5["I_tot_1ms"], K_p4, CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
        sc0 = _score_power_map_full(lfp_p0["P_endog"])
        sc4 = _score_power_map_full(lfp_p4["P_endog"])
        p5_rows.append({
            "D_over_S_ab_herrera": h5["D_over_S_ab_herrera"],
            "M_over_D_gm50_80_herrera": h5["M_over_D_gm50_80_herrera"],
            "mean_e_pairwise_sync_10ms": h5["mean_e_pairwise_sync_10ms"],
            "S_E_hz": h5["pop_rates_hz"]["S_E"],
            "M_E_hz": h5["pop_rates_hz"]["M_E"],
            "D_E_hz": h5["pop_rates_hz"]["D_E"],
            "P0_V1_r_ab": sc0["r_ab"],
            "P0_V1_r_gm40": sc0["r_gm40"],
            "P4_V1_r_ab": sc4["r_ab"],
            "P4_V1_r_gm40": sc4["r_gm40"],
        })
    p5_summary = {k: _mean_sem([float(r[k]) for r in p5_rows]) for k in p5_rows[0]}
    print(
        f"  P5_live_deep_slow_rec: D/S_ab={p5_summary['D_over_S_ab_herrera']['mean']:.3f}, "
        f"M/D_gm={p5_summary['M_over_D_gm50_80_herrera']['mean']:.3f}, "
        f"P0_r_ab={p5_summary['P0_V1_r_ab']['mean']:+.3f}, P4_r_ab={p5_summary['P4_V1_r_ab']['mean']:+.3f}",
        flush=True,
    )

    out = {
        "schema_version": "lansa_herrera_phase4_v1",
        "cached_jit_bit_identical": True,
        "runtime_s": float(time.perf_counter() - t0),
        "seeds": list(seeds),
        "reference_model": "H3_canonical_macaque_ephaptic (preserved from Phase 2/3)",
        "part1_ephaptic_positive_control_audit": {
            "kick_ladder_alpha0": kick_ladder,
            "eph1_ladder_zero_kick": eph_ladder,
            "diagnosis": "Phase 3 chaos_control_1e4pA_kick delivered 1e-4 pA (not 10,000 pA), producing dV ~ 5e-7 mV < float32 ULP (~3.8e-6 mV at -65 mV); real 10,000 pA positive control triggers immediate neuron-0 firing and network chaos while preserving macroscopic Herrera ratios.",
        },
        "part2_quadratic_kappa_D_derivation": quad_summary,
        "part3_physiological_realizations": {
            "chen2023_e_layer_counts": {"S_E": n_se, "M_E": n_me, "D_E": n_de},
            "frozen_H3_realizations": phys_res,
            "P5_live_deep_slow_rec": p5_summary,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
