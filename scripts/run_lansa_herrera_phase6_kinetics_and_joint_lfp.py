#!/usr/bin/env python3
"""G-LANSA Phase 6: 2x2 AMPA Kinetics vs. Conductance, P2-on-P5 Joint LFP, VIP/Polarity Audit & Matched Ephaptic Surrogate.

Runs on GPU JAX (/home/hamm/.venvs/jax/bin/python), outputting:
  results/lansa_divergence/lansa_herrera_phase6_kinetics_and_joint_v1.json
"""
from __future__ import annotations

import argparse
import copy
import itertools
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
)
from run_lansa_herrera_phase3 import _van_rossum_distance  # noqa: E402
from run_lansa_herrera_phase4 import _build_physiological_cable_operator  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    _e_layer_masks,
    _score_power_map_full,
)

PHASE2_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
_JIT_SCAN_P6_CACHE: dict[tuple[Any, ...], Any] = {}


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    dz = mu / max(sd, 1e-12)
    t_stat, t_p = stats.ttest_1samp(arr, 0.0) if n > 1 else (0.0, 1.0)
    abs_obs = abs(mu)
    n_ext = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= abs_obs - 1e-15:
            n_ext += 1
    return {
        "n_seeds": n,
        "per_seed_deltas": [float(x) for x in arr],
        "mean": mu,
        "sem": float(sem),
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": float(n_ext / (2 ** n)),
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def _simulate_cached_p6(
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
    """Cached JIT AdEx+EPH1 scanner with clean 5-slot routing:

    Receptors:
      0: AMPA_rec (E_rev = 0 mV)
      1: GABA_PV  (E_rev = -80 mV)
      2: GABA_SST (E_rev = -80 mV)
      3: GABA_VIP (E_rev = -80 mV) -> routed to inhibitory dendritic GABA (never AMPA!)
      4: AMPA_ext (E_rev = 0 mV, dedicated external Poisson AMPA slot)
    """
    import jax.numpy as jnp

    bin_steps = int(round(1.0 / dt_ms))
    n_ms = n_steps // bin_steps
    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    assert R == 5, f"Expected 5 receptor slots, got {R}"
    dtype = params.EL_mV.dtype
    L = int(max(int(np.max(edge_delay_steps)), int(ext_delay_steps)))
    n_eph_ch = int(R_eph.shape[0])
    M = int(ext_targets.shape[0])
    use_eph = (float(alpha_eph) != 0.0) or (q_replay is not None)

    cache_key = (
        N,
        int(edge_pre.size),
        n_ms,
        float(dt_ms),
        R,
        L,
        bool(use_eph),
        bool(q_replay is not None),
        bool(record_q),
        int(sample_e_idx.size),
    )
    if cache_key not in _JIT_SCAN_P6_CACHE:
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
                V, w, ref, g, g_rec, ring, ering, q_prev, t, rkey = c_in
                rkey, ks = jax.random.split(rkey)

                arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
                added = jax.ops.segment_sum(wmag_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
                g_rec = g_rec * decay_j[None, :] + added
                g = g * decay_j[None, :] + added

                earr = ering[(t - d_ext) % L]
                g = g.at[targets_j, 4].add(w_ext_j * earr.astype(dtype))

                I_tot_all = g * (rev_j[None, :] - V[:, None])
                # Clean 3-channel open-field currents: [AMPA_tot, GABA_PV, GABA_SST + GABA_VIP]
                I_tot_sample = jnp.stack(
                    [
                        I_tot_all[sample_j, 0] + I_tot_all[sample_j, 4],
                        I_tot_all[sample_j, 1],
                        I_tot_all[sample_j, 2] + I_tot_all[sample_j, 3],
                    ],
                    axis=1,
                )
                I_tot_3rec_all = jnp.stack(
                    [
                        I_tot_all[:, 0] + I_tot_all[:, 4],
                        I_tot_all[:, 1],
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

                stats_6x3 = jnp.stack(
                    [
                        jnp.matmul(e_w_j, dV_eph_all ** 2),
                        E_step ** 2,
                        jnp.matmul(e_w_j, g_rec[:, 0]),
                        jnp.matmul(e_w_j, I_tot_all[:, 0]),
                        jnp.matmul(e_w_j, jnp.abs(I_tot_all[:, 3])),
                        jnp.matmul(e_w_j, jnp.sum(jnp.abs(I_tot_all), axis=1)),
                    ],
                    axis=0,
                )
                if record_q:
                    outs = (spk, I_tot_sample, stats_6x3, q_new)
                else:
                    outs = (spk, I_tot_sample, stats_6x3)
                return (V, w, ref, g, g_rec, ring, ering, q_new, t + 1, rkey), outs

            def _ms_block(carry, block_in):
                stim_ms, q_rep_ms = block_in
                step_xs = (
                    jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0])),
                    q_rep_ms,
                )
                carry, out_step = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                if record_q:
                    spks, itot, st63, qhist = out_step
                    return carry, (spks, jnp.mean(itot, axis=0), jnp.mean(st63, axis=0), qhist)
                spks, itot, st63 = out_step
                return carry, (spks, jnp.mean(itot, axis=0), jnp.mean(st63, axis=0))

            V0 = jnp.asarray(p_params.EL_mV, dtype)
            w0 = jnp.zeros((N,), dtype)
            ref0 = jnp.zeros((N,), dtype)
            g0 = jnp.zeros((N, R), dtype)
            g_rec0 = jnp.zeros((N, R), dtype)
            ring0 = jnp.zeros((L, N), jnp.bool_)
            ering0 = jnp.zeros((L, M), jnp.int32)
            q0 = jnp.zeros((n_eph_ch,), dtype)
            init = (V0, w0, ref0, g0, g_rec0, ring0, ering0, q0, jnp.int32(0), rkey0)
            _, out_ms = jax.lax.scan(_ms_block, init, (stim_1ms_j, q_rep_b), length=n_ms)
            if record_q:
                spks_ms, itot_1ms, st63_1ms, q_ms = out_ms
                return spks_ms.reshape((n_ms * bin_steps, N)), itot_1ms, st63_1ms, q_ms.reshape((n_ms * bin_steps, -1))
            spks_ms, itot_1ms, st63_1ms = out_ms
            return spks_ms.reshape((n_ms * bin_steps, N)), itot_1ms, st63_1ms

        _JIT_SCAN_P6_CACHE[cache_key] = jax.jit(_run_jit)

    import jax.numpy as jnp

    fn = _JIT_SCAN_P6_CACHE[cache_key]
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
        spks, itot_1ms, st63_1ms, q_hist = res_fn
    else:
        spks, itot_1ms, st63_1ms = res_fn
        q_hist = None
    st63_np = np.asarray(st63_1ms)  # (n_ms, 6, 3)
    return {
        "spikes": np.asarray(spks),
        "I_tot_1ms": np.asarray(itot_1ms),
        "stats_6x3_1ms": st63_np,
        "dV_eph_rms_mV": np.sqrt(np.mean(st63_np[:, 0, :], axis=0)),
        "E_rms_mV_per_mm": np.sqrt(np.mean(st63_np[:, 1, :], axis=0)),
        "abs_I_syn_tot_1ms_pA": st63_np[:, 5, :],
        "q_hist": np.asarray(q_hist) if record_q else None,
    }


def _with_5th_ext_slot(spec: dict[str, Any], tau_ext_ms: float = 2.0) -> dict[str, Any]:
    sp = copy.deepcopy(spec)
    sp["receptor_reversal_mV"] = tuple(list(sp["receptor_reversal_mV"]) + [0.0])
    sp["receptor_tau_ms"] = tuple(list(sp["receptor_tau_ms"]) + [float(tau_ext_ms)])
    return sp


def _calibrate_spontaneous_rates_p6(
    spec: dict[str, Any],
    *,
    alpha_eph: float,
    base_ext_hz: float = 700.0,
    n_iters: int = 6,
) -> dict[str, Any]:
    dt_ms = 0.2
    n_steps = int(round(1500.0 / dt_ms))
    discard_steps = int(round(400.0 / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
        for lay in em.LAYERS
    ])
    eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))
    lam_pop_hz = {pname: float(base_ext_hz) for pname in spec["pop_names"]}
    I_ext = np.zeros(spec["n_total"], dtype=np.float32)
    I_stim_zero = np.zeros((1500, spec["n_total"]), dtype=np.float32)
    hist_err: list[float] = []

    for it in range(n_iters):
        t_it = time.perf_counter()
        lam_vec = np.zeros(spec["n_total"], dtype=np.float64)
        for pname, sl in spec["pop_slices"].items():
            lam_vec[sl] = lam_pop_hz[pname] * (dt_ms / 1000.0)
        sim = _simulate_cached_p6(
            spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
            edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
            I_ext_pA=I_ext, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(7100 + it),
            sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
            e_op=eph["e_op"], alpha_eph=float(alpha_eph), q_replay=None, record_q=False,
            e_layer_masks=_e_layer_masks(spec), I_stim_1ms_pA=I_stim_zero,
        )
        sp = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
        eval_s = (sp.shape[0] * dt_ms) * 1e-3
        rel_errs = []
        for pname, sl in spec["pop_slices"].items():
            lay, ct = pname.split("_")
            tgt = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
            obs = float(sp[:, sl].sum() / max(eval_s * (sl.stop - sl.start), 1e-12))
            err = (tgt - obs) / max(tgt, 1.0)
            rel_errs.append(abs(err))
            lam_pop_hz[pname] = float(np.clip(lam_pop_hz[pname] * (1.0 + 0.35 * np.clip(err, -0.6, 0.8)), 150.0, 2200.0))
        hist_err.append(float(np.mean(rel_errs)))
        print(f"    cal iter {it + 1}/{n_iters}: err={hist_err[-1]:.3f} ({time.perf_counter() - t_it:.2f}s)", flush=True)

    return {"lam_pop_hz": lam_pop_hz, "mean_rel_rate_err_by_iter": hist_err}


def _phase_randomize_q_surrogate(q_hist: np.ndarray, seed: int) -> np.ndarray:
    """FFT phase-randomize each channel independently, preserving exact RMS, PSD, and autocorrelation."""
    rng = np.random.default_rng(int(seed))
    q = np.asarray(q_hist, dtype=np.float64)
    n_t, n_ch = q.shape
    out = np.zeros_like(q)
    for c in range(n_ch):
        xc = q[:, c]
        mu = float(np.mean(xc))
        xf = np.fft.rfft(xc - mu)
        mag = np.abs(xf)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=xf.shape[0])
        phases[0] = 0.0
        if n_t % 2 == 0:
            phases[-1] = 0.0
        xf_rand = mag * np.exp(1j * phases)
        out[:, c] = mu + np.fft.irfft(xf_rand, n=n_t)
    return out.astype(np.float32)


def _polarity_vs_power_gradient_diagnostic(
    I_tot_1ms: np.ndarray,
    K_pop: np.ndarray,
    n_per_layer: int,
    discard_ms: int,
) -> dict[str, Any]:
    """Verify |-V(w)|^2 == |V(w)|^2 and separate signed V(t) polarity from spatial power gradient."""
    M = int(n_per_layer)
    X = np.asarray(I_tot_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 3)
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 3)

    rec_names = ("AMPA", "PV", "SST")
    lay_names = ("S", "M", "D")
    ch_map = {
        (lm, rm.replace("GABA_", "")): ci
        for ci, (lm, rm) in enumerate(CHANNEL_ORDER)
    }
    n_c, n_f = K_pop.shape[1], K_pop.shape[2]
    K_lmr = np.zeros((3, M, n_c, n_f, 3), dtype=np.complex128)
    for li, lm in enumerate(lay_names):
        for ri, rm in enumerate(rec_names):
            K_lmr[li, :, :, :, ri] = K_pop[:, :, :, ch_map[(lm, rm)]]

    Phi_endog = np.sum(np.mean(np.einsum("lmcfr,kflmr->klmcf", K_lmr, I_f), axis=2), axis=1)  # [K_tap, C, F]
    P_pos = np.mean(np.abs(Phi_endog) ** 2, axis=0)
    P_neg = np.mean(np.abs(-Phi_endog) ** 2, axis=0)
    sign_flip_power_max_diff = float(np.max(np.abs(P_pos - P_neg)))

    # Signed time-domain potential across contacts from full 150-Hz rfft reconstruction
    Phi_full = np.zeros((n_win, n_c, 501), dtype=np.complex128)
    Phi_win0 = np.sum(np.mean(np.einsum("lmcfr,wflmr->wlmcf", K_lmr, np.fft.rfft(X_w, axis=1)[:, 1:151, :, :, :]), axis=2), axis=1)
    Phi_full[:, :, 1:151] = Phi_win0
    V_t = np.fft.irfft(Phi_full, n=1000, axis=2).reshape(-1, n_c)  # [T, C]
    corr_s_d = float(np.corrcoef(V_t[:, 0], V_t[:, -1])[0, 1])

    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    ab_by_contact = np.mean(P_pos[:, b_ab], axis=1)
    n_c_third = n_c // 3
    p_ab_s = float(np.mean(ab_by_contact[:n_c_third]))
    p_ab_m = float(np.mean(ab_by_contact[n_c_third : 2 * n_c_third]))
    p_ab_d = float(np.mean(ab_by_contact[2 * n_c_third :]))
    return {
        "sign_flip_power_invariance_max_abs_diff": sign_flip_power_max_diff,
        "signed_corr_V_superficial_vs_deep": corr_s_d,
        "alpha_beta_power_S_M_D": [p_ab_s, p_ab_m, p_ab_d],
        "deep_over_superficial_ab_power": float(p_ab_d / max(p_ab_s, 1e-30)),
        "middle_over_deep_ab_power": float(p_ab_m / max(p_ab_d, 1e-30)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="G-LANSA Phase 6 Runner")
    parser.add_argument("--smoke", action="store_true", help="Quick 500ms compile+run smoke test without saving OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"JAX backend: {jax.default_backend()}", flush=True)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    dt_ms = 0.2
    duration_s = 4.0
    n_steps = int(round(duration_s * 1000.0 / dt_ms))
    discard_ms = 500
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds8 = list(range(8))
    seeds3 = [0, 1, 2]

    # Build canonical H3 spec + 5th dedicated external AMPA slot
    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3_4slot = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)
    spec_h3 = _with_5th_ext_slot(spec_h3_4slot, tau_ext_ms=2.0)
    delays = np.full(spec_h3["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec_h3["pop_slices"][f"{lay}_E"].start, spec_h3["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(spec_h3)
    I_ext0 = np.zeros(spec_h3["n_total"], dtype=np.float32)

    # VIP -> E routing audit
    is_e_post = np.array([ct == "E" for ct in spec_h3["neuron_ctype"]], dtype=bool)
    vip_edges_total = int(np.sum(spec_h3["edge_receptor"] == 3))
    vip_edges_onto_e = int(np.sum((spec_h3["edge_receptor"] == 3) & is_e_post[spec_h3["edge_post"]]))
    print(f"[VIP Audit] Total VIP edges={vip_edges_total}, VIP->E edges={vip_edges_onto_e}", flush=True)

    if args.smoke:
        t_sm = time.perf_counter()
        eph_sm = ec.build_eph1_operators_for_emergence_spec(spec_h3, 1.0)
        lam_sm = np.full(spec_h3["n_total"], 700.0 * (dt_ms / 1000.0), dtype=np.float64)
        stim_sm = np.zeros((500, spec_h3["n_total"]), dtype=np.float32)
        sim_sm = _simulate_cached_p6(
            spec_h3["params"], n_steps=2500, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
            edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_sm,
            ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800),
            sample_e_idx=sample_e_idx, R_eph=eph_sm["R_eph"], C_eph=eph_sm["C_eph"],
            e_op=eph_sm["e_op"], alpha_eph=1.0, q_replay=None, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=stim_sm,
        )
        print(f"SMOKE PASS in {time.perf_counter() - t_sm:.2f}s (spikes={int(sim_sm['spikes'].sum())})", flush=True)
        return

    # Operators P0, P1, P2, P4 (all Kirchhoff-conserving)
    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    assert float(pop_v1["max_kirchhoff_err"]) < 1e-12
    sl_s, sl_m, sl_d = spec_h3["pop_slices"]["S_E"], spec_h3["pop_slices"]["M_E"], spec_h3["pop_slices"]["D_E"]
    n_se, n_me, n_de = sl_s.stop - sl_s.start, sl_m.stop - sl_m.start, sl_d.stop - sl_d.start
    mean_ne = (n_se + n_me + n_de) / 3.0
    chen_w = {"S": n_se / mean_ne, "M": n_me / mean_ne, "D": n_de / mean_ne}
    unit_w = {"S": 1.0, "M": 1.0, "D": 1.0}
    base_L = {"S": 0.25, "M": 0.10, "D": 0.60}
    base_d = {"S": 2.0, "M": 1.5, "D": 3.0}
    base_soma = {"S": 16.0, "M": 14.0, "D": 20.0}
    base_x = {"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.05, 0.35)}

    K_p1, kcl_p1 = _build_physiological_cable_operator(
        L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
        soma_ums={"S": 16.0, "M": 14.0, "D": 24.0}, x_ampa_ranges=base_x, layer_weights=unit_w,
    )
    K_p2, kcl_p2 = _build_physiological_cable_operator(
        L_means=base_L, d_means=base_d, soma_ums=base_soma,
        x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)}, layer_weights=unit_w,
    )
    K_p4, kcl_p4 = _build_physiological_cable_operator(
        L_means={"S": 0.25, "M": 0.10, "D": 1.00}, d_means={"S": 2.0, "M": 1.5, "D": 4.0},
        soma_ums={"S": 16.0, "M": 14.0, "D": 24.0},
        x_ampa_ranges={"S": (0.05, 0.35), "M": (0.05, 0.35), "D": (0.55, 0.85)}, layer_weights=chen_w,
    )
    assert max(float(pop_v1["max_kirchhoff_err"]), kcl_p1, kcl_p2, kcl_p4) < 1e-12
    operators = {
        "P0": pop_v1["K_pop"],
        "P1": K_p1,
        "P2": K_p2,
        "P4": K_p4,
    }

    # Exact discrete conductance-integral ratio R_A for tau=6ms vs tau=2ms at dt=0.2ms
    r_area = float((1.0 - math.exp(-dt_ms / 2.0)) / (1.0 - math.exp(-dt_ms / 6.0)))
    w_area_pres = float(1.0 / r_area)
    print(f"[Conductance-Area] R_A={r_area:.6f}, area-preserving w6/w2={w_area_pres:.6f}", flush=True)

    d_e_start, d_e_stop = sl_d.start, sl_d.stop
    in_de = (spec_h3["edge_pre"] >= d_e_start) & (spec_h3["edge_pre"] < d_e_stop) & (spec_h3["edge_post"] >= d_e_start) & (spec_h3["edge_post"] < d_e_stop)
    is_ampa_rec = spec_h3["edge_receptor"] == 0

    def _build_arm_spec_p6(w_dd_scale: float, tau_rec_ms: float, rec_w_scale: float, tau_ext_ms: float) -> dict[str, Any]:
        sp = _with_5th_ext_slot(spec_h3_4slot, tau_ext_ms=tau_ext_ms)
        sp["edge_weight_nS"] = sp["edge_weight_nS"].copy()
        sp["edge_weight_nS"][in_de] *= float(w_dd_scale)
        sp["edge_weight_nS"][is_ampa_rec] *= float(rec_w_scale)
        taus = list(sp["receptor_tau_ms"])
        taus[0] = float(tau_rec_ms)
        taus[4] = float(tau_ext_ms)
        sp["receptor_tau_ms"] = tuple(taus)
        return sp

    arm_defs = [
        ("A00_Baseline_tau2_w1", 1.8, 2.0, 1.0, 2.0),
        ("A01_KineticsOnly_tau6_w0p3445", 1.8, 6.0, w_area_pres, 2.0),
        ("A10_ConductanceOnly_tau2_w2p903", 1.8, 2.0, r_area, 2.0),
        ("A11_Compound_tau6_w1", 1.8, 6.0, 1.0, 2.0),
        ("Ref_H3_Baseline_WDD1", 1.0, 2.0, 1.0, 2.0),
        ("Ref_P5_ColWide_Exact", 1.8, 6.0, 1.0, 6.0),
    ]

    stims = {
        s: _build_lgn_cortical_drive(
            bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=31000 + s, tuned_tc=True
        )[0]
        for s in seeds8
    }

    arms_out: dict[str, Any] = {}
    for arm_name, wdd, trec, wrec, text in arm_defs:
        print(f"  [Arm {arm_name}] calibrating...", flush=True)
        sp_a = _build_arm_spec_p6(wdd, trec, wrec, text)
        cal_a = _calibrate_spontaneous_rates_p6(sp_a, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
        print(f"  [Arm {arm_name}] calibration done, running 8 seeds...", flush=True)
        lam_hz = cal_a["lam_pop_hz"]
        lam_vec = np.zeros(sp_a["n_total"], dtype=np.float64)
        for pname, sl in sp_a["pop_slices"].items():
            lam_vec[sl] = float(lam_hz[pname]) * (dt_ms / 1000.0)
        eph_a = ec.build_eph1_operators_for_emergence_spec(sp_a, 1.0)
        arm_delays = np.full(sp_a["edge_pre"].size, ext_delay_steps, dtype=np.int32)

        seed_rows = []
        p4_pol_rows = []
        for s in seeds8:
            sim_a = _simulate_cached_p6(
                sp_a["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp_a["edge_pre"], edge_post=sp_a["edge_post"],
                edge_weight_nS=sp_a["edge_weight_nS"], edge_receptor=sp_a["edge_receptor"], edge_delay_steps=arm_delays,
                receptor_reversal_mV=sp_a["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_a["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp_a["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(sp_a["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_a["R_eph"], C_eph=eph_a["C_eph"],
                e_op=eph_a["e_op"], alpha_eph=1.0, q_replay=None, record_q=False,
                e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
            )
            ha = _herrera_sl_map_and_metrics(sim_a["spikes"][discard_steps:], sp_a, dt_ms=dt_ms, bin_ms=2.0)

            st63 = sim_a["stats_6x3_1ms"][discard_ms:]  # (T, 6, 3)
            gar = st63[:, 2, :]
            iar = st63[:, 3, :]
            ivip = st63[:, 4, :]
            isyn = st63[:, 5, :]

            row: dict[str, Any] = {
                "D_over_S_ab_herrera": ha["D_over_S_ab_herrera"],
                "M_over_D_gm50_80_herrera": ha["M_over_D_gm50_80_herrera"],
                "mean_e_pairwise_sync_10ms": ha["mean_e_pairwise_sync_10ms"],
                "S_E_hz": ha["pop_rates_hz"]["S_E"],
                "M_E_hz": ha["pop_rates_hz"]["M_E"],
                "D_E_hz": ha["pop_rates_hz"]["D_E"],
                "M_PV_hz": ha["pop_rates_hz"]["M_PV"],
                "mean_g_ampa_rec_nS_S": float(np.mean(gar[:, 0])),
                "mean_g_ampa_rec_nS_M": float(np.mean(gar[:, 1])),
                "mean_g_ampa_rec_nS_D": float(np.mean(gar[:, 2])),
                "mean_g_ampa_rec_nS_all": float(np.mean(gar)),
                "mean_I_ampa_rec_pA_S": float(np.mean(iar[:, 0])),
                "mean_I_ampa_rec_pA_M": float(np.mean(iar[:, 1])),
                "mean_I_ampa_rec_pA_D": float(np.mean(iar[:, 2])),
                "mean_I_ampa_rec_pA_all": float(np.mean(iar)),
                "vip_to_e_frac_abs_syn": float(np.mean(ivip) / max(float(np.mean(isyn)), 1e-12)),
            }
            for op_name, K_op in operators.items():
                lfp = ec.evaluate_endogenous_lfp_forward(sim_a["I_tot_1ms"], K_op, CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
                sc = _score_power_map_full(lfp["P_endog"])
                row[f"{op_name}_r_ab"] = sc["r_ab"]
                row[f"{op_name}_r_gm40"] = sc["r_gm40"]
                row[f"{op_name}_joint_ge05"] = float((sc["r_ab"] >= 0.5) and (sc["r_gm40"] >= 0.5))
            seed_rows.append(row)

            if arm_name in ("Ref_H3_Baseline_WDD1", "Ref_P5_ColWide_Exact"):
                p4_pol_rows.append(_polarity_vs_power_gradient_diagnostic(sim_a["I_tot_1ms"], K_p4, 50, discard_ms))

        summary_a = {k: _mean_sem([float(r[k]) for r in seed_rows]) for k in seed_rows[0]}
        arm_entry: dict[str, Any] = {
            "w_dd_scale": wdd,
            "tau_ampa_rec_ms": trec,
            "rec_weight_scale": wrec,
            "tau_ampa_ext_ms": text,
            "relative_integrated_conductance": float(wrec * ((1.0 - math.exp(-dt_ms / 2.0)) / (1.0 - math.exp(-dt_ms / trec)))),
            "calibrated_lam_pop_hz": {k: float(v) for k, v in lam_hz.items()},
            "metrics": summary_a,
        }
        if p4_pol_rows:
            arm_entry["P4_polarity_vs_gradient_diag"] = {
                "sign_flip_power_invariance_max_abs_diff": float(max(r["sign_flip_power_invariance_max_abs_diff"] for r in p4_pol_rows)),
                "signed_corr_V_superficial_vs_deep": _mean_sem([r["signed_corr_V_superficial_vs_deep"] for r in p4_pol_rows]),
                "deep_over_superficial_ab_power": _mean_sem([r["deep_over_superficial_ab_power"] for r in p4_pol_rows]),
                "middle_over_deep_ab_power": _mean_sem([r["middle_over_deep_ab_power"] for r in p4_pol_rows]),
            }
        arms_out[arm_name] = arm_entry
        print(
            f"  {arm_name}: D/S={summary_a['D_over_S_ab_herrera']['mean']:.3f}, "
            f"P0_ab={summary_a['P0_r_ab']['mean']:+.3f}, P2_ab={summary_a['P2_r_ab']['mean']:+.3f}, "
            f"P2_gm={summary_a['P2_r_gm40']['mean']:+.3f}, <g_rec>={summary_a['mean_g_ampa_rec_nS_all']['mean']:.3f}nS",
            flush=True,
        )

    # Exact 8-seed 2x2 contrasts (kinetics vs integrated conductance)
    contrasts = {}
    for met in (
        "P0_r_ab", "P0_r_gm40", "P2_r_ab", "P2_r_gm40",
        "D_over_S_ab_herrera", "M_over_D_gm50_80_herrera",
        "mean_g_ampa_rec_nS_all", "mean_I_ampa_rec_pA_all",
    ):
        a00 = arms_out["A00_Baseline_tau2_w1"]["metrics"][met]["values"]
        a01 = arms_out["A01_KineticsOnly_tau6_w0p3445"]["metrics"][met]["values"]
        a10 = arms_out["A10_ConductanceOnly_tau2_w2p903"]["metrics"][met]["values"]
        a11 = arms_out["A11_Compound_tau6_w1"]["metrics"][met]["values"]
        contrasts[met] = {
            "main_effect_kinetics_tau6_vs_tau2": _seed_inference([0.5 * (b - a) + 0.5 * (d - c) for a, b, c, d in zip(a00, a01, a10, a11)]),
            "main_effect_conductance_2p903x": _seed_inference([0.5 * (c - a) + 0.5 * (d - b) for a, b, c, d in zip(a00, a01, a10, a11)]),
            "interaction_kinetics_x_conductance": _seed_inference([(d - c) - (b - a) for a, b, c, d in zip(a00, a01, a10, a11)]),
            "A01_kinetics_only_minus_A00": _seed_inference([b - a for a, b in zip(a00, a01)]),
            "A10_conductance_only_minus_A00": _seed_inference([c - a for a, c in zip(a00, a10)]),
            "A11_compound_minus_A00": _seed_inference([d - a for a, d in zip(a00, a11)]),
        }

    # Physical ephaptic calibration + matched surrogate perturbation control (n=3 seeds on Ref_H3_Baseline_WDD1)
    print("[Ephaptic Calibration & Surrogate] Running n=3 seeds...", flush=True)
    lam_h3 = arms_out["Ref_H3_Baseline_WDD1"]["calibrated_lam_pop_hz"]
    lam_h3_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pname, sl in spec_h3["pop_slices"].items():
        lam_h3_vec[sl] = float(lam_h3[pname]) * (dt_ms / 1000.0)
    eph_0 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 0.0)
    eph_1 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 1.0)

    eph_calib: dict[str, Any] = {}
    q_endog_by_seed: dict[int, np.ndarray] = {}
    sp_a0_by_seed: dict[int, np.ndarray] = {}
    sp_a1_by_seed: dict[int, np.ndarray] = {}

    for al in (0.0, 0.25, 0.5, 0.75, 1.0, 10.0, 50.0):
        eph_al = ec.build_eph1_operators_for_emergence_spec(spec_h3, float(al))
        rows_al = []
        for s in seeds3:
            sim_al = _simulate_cached_p6(
                spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
                edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_h3_vec,
                ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_al["R_eph"], C_eph=eph_al["C_eph"],
                e_op=eph_al["e_op"], alpha_eph=float(al), q_replay=None, record_q=(al == 1.0),
                e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
            )
            if al == 0.0:
                sp_a0_by_seed[s] = sim_al["spikes"]
            if al == 1.0:
                sp_a1_by_seed[s] = sim_al["spikes"]
                q_endog_by_seed[s] = sim_al["q_hist"]
            ha = _herrera_sl_map_and_metrics(sim_al["spikes"][discard_steps:], spec_h3, dt_ms=dt_ms, bin_ms=2.0)
            lfp0 = ec.evaluate_endogenous_lfp_forward(sim_al["I_tot_1ms"], pop_v1["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
            sc0 = _score_power_map_full(lfp0["P_endog"])
            rows_al.append({
                "E_rms_S_mV_per_mm": float(sim_al["E_rms_mV_per_mm"][0]),
                "E_rms_M_mV_per_mm": float(sim_al["E_rms_mV_per_mm"][1]),
                "E_rms_D_mV_per_mm": float(sim_al["E_rms_mV_per_mm"][2]),
                "dV_eph_rms_D_mV": float(sim_al["dV_eph_rms_mV"][2]),
                "D_over_S_ab_herrera": ha["D_over_S_ab_herrera"],
                "M_over_D_gm50_80_herrera": ha["M_over_D_gm50_80_herrera"],
                "P0_r_ab": sc0["r_ab"],
                "P0_r_gm40": sc0["r_gm40"],
            })
        eph_calib[f"alpha_{al}"] = {k: _mean_sem([r[k] for r in rows_al]) for k in rows_al[0]}

    # Matched surrogate field replay (alpha=1.0 amplitude & PSD, phase-randomized)
    surr_rows = []
    endog_vs_a0_rows = []
    for s in seeds3:
        q_surr = _phase_randomize_q_surrogate(q_endog_by_seed[s], seed=55000 + s)
        sim_sr = _simulate_cached_p6(
            spec_h3["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec_h3["edge_pre"], edge_post=spec_h3["edge_post"],
            edge_weight_nS=spec_h3["edge_weight_nS"], edge_receptor=spec_h3["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=spec_h3["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h3["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=spec_h3["ext_targets"], ext_lambda=lam_h3_vec,
            ext_weight_nS=float(spec_h3["ext_weight_nS"]), ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9800 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
            e_op=eph_1["e_op"], alpha_eph=1.0, q_replay=q_surr, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=stims[s],
        )
        ha_sr = _herrera_sl_map_and_metrics(sim_sr["spikes"][discard_steps:], spec_h3, dt_ms=dt_ms, bin_ms=2.0)
        lfp_sr = ec.evaluate_endogenous_lfp_forward(sim_sr["I_tot_1ms"], pop_v1["K_pop"], CHANNEL_ORDER, 50, FREQS, discard_ms=discard_ms, m_eff_extrap=500)
        sc_sr = _score_power_map_full(lfp_sr["P_endog"])

        sp0 = sp_a0_by_seed[s][discard_steps:]
        sp1 = sp_a1_by_seed[s][discard_steps:]
        spsr = sim_sr["spikes"][discard_steps:]
        vr_endog = _van_rossum_distance(sp0, sp1, dt_ms=dt_ms)
        vr_surr = _van_rossum_distance(sp0, spsr, dt_ms=dt_ms)
        endog_vs_a0_rows.append({
            "n_spike_diffs_vs_alpha0": float(np.sum(sp0 != sp1)),
            "van_rossum_norm_vs_alpha0": float(vr_endog),
        })
        surr_rows.append({
            "n_spike_diffs_vs_alpha0": float(np.sum(sp0 != spsr)),
            "van_rossum_norm_vs_alpha0": float(vr_surr),
            "D_over_S_ab_herrera": ha_sr["D_over_S_ab_herrera"],
            "M_over_D_gm50_80_herrera": ha_sr["M_over_D_gm50_80_herrera"],
            "P0_r_ab": sc_sr["r_ab"],
            "P0_r_gm40": sc_sr["r_gm40"],
            "dV_eph_rms_D_mV": float(sim_sr["dV_eph_rms_mV"][2]),
        })

    # Extract L4 isolation absolute layer powers from sealed Phase 2 JSON
    p2_data = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    h3_p2_seeds = p2_data["moduleA_hypotheses"]["H3_canonical_macaque_ephaptic"]["per_seed"]
    l4_iso_seeds = p2_data["moduleE_l4_and_swaps"]["l4_isolated_M"]["per_seed"]
    l4_abs_power = {
        "H3_intact_ab_power_S_M_D": _mean_sem_vec([r["ab_power_by_layer"] for r in h3_p2_seeds]) if False else {
            "S": _mean_sem([r["ab_power_by_layer"][0] for r in h3_p2_seeds]),
            "M": _mean_sem([r["ab_power_by_layer"][1] for r in h3_p2_seeds]),
            "D": _mean_sem([r["ab_power_by_layer"][2] for r in h3_p2_seeds]),
        },
        "H3_intact_gm50_80_power_S_M_D": {
            "S": _mean_sem([r["gm50_80_power_by_layer"][0] for r in h3_p2_seeds]),
            "M": _mean_sem([r["gm50_80_power_by_layer"][1] for r in h3_p2_seeds]),
            "D": _mean_sem([r["gm50_80_power_by_layer"][2] for r in h3_p2_seeds]),
        },
        "l4_isolated_ab_power_S_M_D": {
            "S": _mean_sem([r["ab_power_by_layer"][0] for r in l4_iso_seeds]),
            "M": _mean_sem([r["ab_power_by_layer"][1] for r in l4_iso_seeds]),
            "D": _mean_sem([r["ab_power_by_layer"][2] for r in l4_iso_seeds]),
        },
        "l4_isolated_gm50_80_power_S_M_D": {
            "S": _mean_sem([r["gm50_80_power_by_layer"][0] for r in l4_iso_seeds]),
            "M": _mean_sem([r["gm50_80_power_by_layer"][1] for r in l4_iso_seeds]),
            "D": _mean_sem([r["gm50_80_power_by_layer"][2] for r in l4_iso_seeds]),
        },
    }

    out = {
        "schema_version": "lansa_herrera_phase6_kinetics_and_joint_v1",
        "max_kirchhoff_err": max(float(pop_v1["max_kirchhoff_err"]), kcl_p1, kcl_p2, kcl_p4),
        "runtime_s": float(time.perf_counter() - t0),
        "seeds_8": seeds8,
        "seeds_3": seeds3,
        "vip_routing_audit": {
            "total_neuronal_populations": 12,
            "open_field_e_synaptic_dimensions": 9,
            "explanation": "12 neuronal populations (S/M/D x E/PV/SST/VIP); VIP interneurons are closed-field, while VIP->E inhibitory synapses (E_rev=-80 mV, tau=8 ms) are routed to the open-field E inhibitory dendritic GABA channel (never AMPA).",
            "vip_edges_total": vip_edges_total,
            "vip_edges_onto_e": vip_edges_onto_e,
        },
        "conductance_integral_ratio_R_A": r_area,
        "area_preserving_weight_ratio_w6_over_w2": w_area_pres,
        "arms": arms_out,
        "factorial_contrasts_8seed": contrasts,
        "ephaptic_physical_calibration_3seed": eph_calib,
        "matched_ephaptic_surrogate_3seed": {
            "endogenous_alpha1_vs_alpha0": {k: _mean_sem([r[k] for r in endog_vs_a0_rows]) for k in endog_vs_a0_rows[0]},
            "phase_randomized_surrogate_vs_alpha0": {k: _mean_sem([r[k] for r in surr_rows]) for k in surr_rows[0]},
        },
        "l4_isolation_absolute_band_powers_phase2": l4_abs_power,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
