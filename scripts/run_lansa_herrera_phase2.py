#!/usr/bin/env python3
"""G-LANSA Phase 2: Herrera-Aligned Macaque-Ephaptic Reconstruction & Deep alpha/beta Dissection.

Executes Modules A-H under strict spectrum-blind constraints (H0..H3, zero spectral
optimization, n=3 seeds [0, 1, 2] for primary hypotheses, L4 manipulations, and eph1):
  - Module A: 4 spectrum-blind hypotheses (H0_untrained_async, H1_like_to_like_tuned,
              H2_physiologic_rec_balance, H3_canonical_macaque_ephaptic), n=3 seeds.
  - Module B: Herrera Fig 1 & Suppl Fig 1 on H3: spontaneous (n=3), all 8 grating dirs
              (0..315 deg), natural-scene 1/f^2 pink-noise drift (n=3), LGN gamma null,
              and compact SL maps + 500 ms spike rasters for visualization.
  - Module C: Herrera Fig 2 & Suppl Fig 4 on H3: 6-point Contrast & 6-point TF sweeps.
  - Module D: Herrera Fig 3 & Suppl Fig 5-6 on H3: whole-column (PV, SST, VIP) and
              7 layer-specific silencing conditions (S_PV, M_PV, D_PV, S_SST, M_SST, D_SST, S_VIP).
  - Module E: Herrera Fig 4 & Fig 5 on H3 (n=3): L4 isolated, L4 silenced, L4 PV<->SST
              kinetic swap, and L4<->D synaptic weight swap.
  - Module F: Canonical eph1 ablations on H3 (n=3): alpha_eph in {0.0, 1.0, 20.0} with
              C_eph_max_abs > 0 guard and mV polarization.
  - Module G: 3-point finite-size scaling on H3: N in {1350, 2700, 4050}.
  - Module H: Quantitative Herrera (2026) reference comparison table & unstructured
              operator singular-value diagnostic (NOT a complete Nyquist certificate).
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
from jomission.visual import (  # noqa: E402
    build_lgn_filter_bank,
    generate_grating_frames,
    generate_lgn_rates,
    generate_lgn_spikes,
    lgn_population_spectrum,
)
from run_lansa_realizability_audit_and_spiking_transfer import (  # noqa: E402
    CHANNEL_ORDER,
    CHANNELS,
    FREQS,
    _e_layer_masks,
    _score_power_map_full,
)

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"

_JIT_SCAN_CACHE: dict[tuple[Any, ...], Any] = {}


def _simulate_cached(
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
    """Cached JIT wrapper around the exact ec.simulate_adex_with_ephaptic_and_currents scan."""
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

                I_tot_all = g * (rev_j[None, :] - V[:, None])
                if R == 4:
                    I_tot_sample = jnp.stack(
                        [I_tot_all[sample_j, 0] + I_tot_all[sample_j, 3], I_tot_all[sample_j, 1], I_tot_all[sample_j, 2]],
                        axis=1,
                    )
                    I_tot_3rec_all = jnp.stack(
                        [I_tot_all[:, 0] + I_tot_all[:, 3], I_tot_all[:, 1], I_tot_all[:, 2]],
                        axis=1,
                    )
                else:
                    I_tot_sample = I_tot_all[sample_j, :]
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
                    q_prev if record_q else jnp.zeros((1,), dtype),
                )
                return (V, w, ref, g, g_rec, ring, ering, q_new, t + 1, rkey), outs

            def _ms_block(carry, stim_ms):
                step_xs = jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0]))
                carry, (spks, itot, dvsq, qused) = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                return carry, (spks, jnp.mean(itot, axis=0), jnp.mean(dvsq, axis=0), qused)

            V0 = jnp.asarray(p_params.EL_mV, dtype)
            w0 = jnp.zeros((N,), dtype)
            ref0 = jnp.zeros((N,), jnp.int32)
            g0 = jnp.zeros((N, R), dtype)
            g_rec0 = jnp.zeros((N, R), dtype)
            ring0 = jnp.zeros((L, N), jnp.bool_)
            ering0 = jnp.zeros((L, M), jnp.int32)
            q0 = jnp.zeros((n_eph_ch,), dtype)
            carry0 = (V0, w0, ref0, g0, g_rec0, ring0, ering0, q0, jnp.int32(0), rkey0)
            _, (spks_b, itot_1ms, dvsq_1ms, qused_b) = jax.lax.scan(_ms_block, carry0, stim_1ms_j, length=n_ms)
            return spks_b, itot_1ms, dvsq_1ms, qused_b

        _JIT_SCAN_CACHE[cache_key] = jax.jit(_run_jit)

    ew = np.asarray(e_layer_masks, dtype=np.float64)
    ew = ew / np.maximum(ew.sum(axis=1, keepdims=True), 1.0)
    spks_b, itot_1ms, dvsq_1ms, qused_b = _JIT_SCAN_CACHE[cache_key](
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
        "all_finite": bool(np.all(np.isfinite(itot_np))),
    }
    if record_q:
        out["q_used_trace"] = np.asarray(qused_b, dtype=np.float32).reshape(n_steps, n_eph_ch)
    return out


def _mean_sem(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mu, "sem": sem, "n": n, "values": [float(x) for x in arr]}


def _herrera_sl_map_and_metrics(
    spikes_eval: np.ndarray,
    spec: dict[str, Any],
    *,
    dt_ms: float = 0.2,
    bin_ms: float = 2.0,
) -> dict[str, Any]:
    """Compute Herrera et al. (2026) exact Welch (bin=2ms, nperseg=500, scaling='spectrum') SL map."""
    step = int(round(bin_ms / dt_ms))
    n_bins = spikes_eval.shape[0] // step
    sp_b = spikes_eval[: n_bins * step].reshape(n_bins, step, spikes_eval.shape[1]).sum(axis=1)
    fs = 1000.0 / bin_ms
    nperseg = min(500, n_bins)

    layer_psds = []
    fw_ref: np.ndarray | None = None
    for lay in em.LAYERS:
        idx = [i for i, l in enumerate(spec["neuron_layer"]) if l == lay]
        rate_ts = sp_b[:, idx].sum(axis=1) / (bin_ms * 1e-3)
        fw, psd = signal.welch(rate_ts - np.mean(rate_ts), fs=fs, nperseg=nperseg, scaling="spectrum")
        fw_ref = fw
        layer_psds.append(psd)
    assert fw_ref is not None
    P_raw = np.asarray(layer_psds, dtype=np.float64)
    f_mask = (fw_ref >= 1.0) & (fw_ref <= 150.0)
    f_sub = fw_ref[f_mask]
    P_sub = P_raw[:, f_mask]
    SL_map = P_sub / np.maximum(np.max(P_sub, axis=0, keepdims=True), 1e-30)

    ab_m = (f_sub >= 10.0) & (f_sub <= 30.0)
    gm_m = (f_sub >= 50.0) & (f_sub <= 80.0)
    gm40_m = (f_sub >= 40.0) & (f_sub <= 100.0)

    eval_s = (n_bins * bin_ms) * 1e-3
    pop_rates = {}
    for pname, sl in spec["pop_slices"].items():
        n_p = sl.stop - sl.start
        pop_rates[pname] = float(spikes_eval[:, sl].sum() / max(eval_s * n_p, 1e-12))

    # Mean pairwise spike-count correlation across sampled E neurons (10 ms bins)
    bin10 = max(1, int(round(10.0 / bin_ms)))
    n_b10 = sp_b.shape[0] // bin10
    e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
        for lay in em.LAYERS
    ])
    c_mat = sp_b[: n_b10 * bin10, e_idx].reshape(n_b10, bin10, e_idx.size).sum(axis=1).astype(np.float64)
    stds = np.std(c_mat, axis=0)
    valid = stds > 1e-12
    if int(np.sum(valid)) >= 4:
        cc = np.corrcoef(c_mat[:, valid].T)
        tri = cc[np.triu_indices(cc.shape[0], k=1)]
        mean_sync = float(np.nanmean(tri))
    else:
        mean_sync = 0.0

    return {
        "pop_rates_hz": pop_rates,
        "mean_e_pairwise_sync_10ms": mean_sync,
        "SL_map": SL_map,
        "freqs_hz": f_sub,
        "ab_power_by_layer": [float(np.mean(P_sub[i, ab_m])) for i in range(3)],
        "gm50_80_power_by_layer": [float(np.mean(P_sub[i, gm_m])) for i in range(3)],
        "gm40_100_power_by_layer": [float(np.mean(P_sub[i, gm40_m])) for i in range(3)],
        "D_over_S_ab_herrera": float(np.mean(P_sub[2, ab_m]) / max(float(np.mean(P_sub[0, ab_m])), 1e-30)),
        "M_over_D_gm50_80_herrera": float(np.mean(P_sub[1, gm_m]) / max(float(np.mean(P_sub[2, gm_m])), 1e-30)),
        "S_over_D_gm50_80_herrera": float(np.mean(P_sub[0, gm_m]) / max(float(np.mean(P_sub[2, gm_m])), 1e-30)),
    }


def _sl_similarity(sl_a: np.ndarray, sl_b: np.ndarray) -> dict[str, float]:
    a = sl_a.ravel()
    b = sl_b.ravel()
    r = float(np.corrcoef(a, b)[0, 1])
    mu_a, mu_b = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a)), float(np.var(b))
    cov = float(np.mean((a - mu_a) * (b - mu_b)))
    c1, c2 = 1e-4, 9e-4
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return {"pearson_r": r, "ssim": float(ssim)}


def _assign_orientation_and_tuning(
    spec: dict[str, Any],
    *,
    like_to_like: bool,
    rec_balance: bool,
) -> dict[str, Any]:
    """Return a modified copy of spec with optional like-to-like orientation tuning and physiological E/I balance."""
    out = dict(spec)
    n_tot = int(spec["n_total"])
    theta_deg = np.zeros(n_tot, dtype=np.float64)
    for pname, sl in spec["pop_slices"].items():
        cnt = sl.stop - sl.start
        theta_deg[sl] = np.linspace(0.0, 180.0, cnt, endpoint=False)
    out["neuron_theta_deg"] = theta_deg

    w = spec["edge_weight_nS"].copy().astype(np.float64)
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    rec = spec["edge_receptor"]
    nlay = spec["neuron_layer"]

    if like_to_like:
        is_e_edge = rec == 0
        dth = np.deg2rad(theta_deg[pre[is_e_edge]] - theta_deg[post[is_e_edge]])
        mod = 1.0 + 0.60 * np.cos(2.0 * dth)
        w[is_e_edge] = w[is_e_edge] * mod

    if rec_balance:
        # Boost recurrent E and I weights toward physiological g_rec / g_ext ~ 0.20 (from ~0.013 baseline)
        is_e_edge = rec == 0
        w[is_e_edge] *= 2.8
        w[~is_e_edge] *= 2.4
        # Mild deep recurrent E->E reinforcement within physiological range
        is_deep_ee = is_e_edge & np.array([nlay[int(u)] == "D" and nlay[int(v)] == "D" for u, v in zip(pre, post)])
        w[is_deep_ee] *= 1.35

    out["edge_weight_nS"] = w.astype(np.float32)
    return out


def _generate_natural_scene_frames(
    bank: Any,
    *,
    duration_ms: float,
    contrast_rms: float = 0.8,
    drift_deg_per_s: float = 50.0,
    seed: int = 101,
) -> np.ndarray:
    """Generate broadband 1/f^2 natural-scene proxy drifting across the LGN pixel grid."""
    rng = np.random.default_rng(seed)
    n_pix_side = int(round(math.sqrt(bank.grid_x_deg.size)))
    # Build tileable 64x64 1/f^2 pink-noise texture on 30x30 deg
    N_tex = 64
    white = rng.standard_normal((N_tex, N_tex))
    F = np.fft.fft2(white)
    fx = np.fft.fftfreq(N_tex)[:, None]
    fy = np.fft.fftfreq(N_tex)[None, :]
    r_f = np.sqrt(fx ** 2 + fy ** 2)
    amp = np.where(r_f > 0.0, 1.0 / np.maximum(r_f, 1.0 / N_tex), 0.0)
    tex = np.real(np.fft.ifft2(F * amp))
    tex = (tex - np.mean(tex)) / max(float(np.std(tex)), 1e-12) * contrast_rms

    n_t = int(round(duration_ms / bank.dt_ms))
    t_s = np.arange(n_t, dtype=np.float64) * (bank.dt_ms * 1e-3)
    field_deg = float(np.max(bank.grid_x_deg) - np.min(bank.grid_x_deg))
    # Map pixel grid coordinates into texture coordinates with continuous drift
    gx = bank.grid_x_deg - np.min(bank.grid_x_deg)
    gy = bank.grid_y_deg - np.min(bank.grid_y_deg)
    frames = np.zeros((n_t, bank.grid_x_deg.size), dtype=np.float64)
    for ti, ts in enumerate(t_s):
        x_shift = (gx + drift_deg_per_s * ts) % field_deg
        ix = np.clip(np.round((x_shift / field_deg) * (N_tex - 1)).astype(int), 0, N_tex - 1)
        iy = np.clip(np.round((gy / field_deg) * (N_tex - 1)).astype(int), 0, N_tex - 1)
        frames[ti] = tex[iy, ix]
    return frames


def _build_lgn_cortical_drive(
    bank: Any,
    spec: dict[str, Any],
    *,
    duration_ms: float,
    theta_deg: float,
    contrast: float,
    tf_hz: float,
    seed: int,
    tuned_tc: bool = False,
    natural_scene: bool = False,
) -> tuple[np.ndarray, float]:
    """Generate LGN spike-rate drive -> (n_ms, N) thalamocortical current + LGN gamma null ratio."""
    if natural_scene:
        frames = _generate_natural_scene_frames(bank, duration_ms=duration_ms, contrast_rms=contrast, seed=seed + 505)
    else:
        frames = generate_grating_frames(
            bank, duration_ms=duration_ms, theta_deg=theta_deg, contrast=contrast, sf_cpd=0.04, tf_hz=tf_hz
        )
    lgn_rates = generate_lgn_rates(bank, frames)
    rng = np.random.default_rng(seed)
    lgn_sp = generate_lgn_spikes(lgn_rates, bank.dt_ms, rng)
    fw_l, psd_l = lgn_population_spectrum(lgn_sp, bin_ms=2.0, dt_ms=bank.dt_ms)
    gm_l = (fw_l >= 50.0) & (fw_l <= 80.0)
    low_l = (fw_l >= 8.0) & (fw_l <= 30.0)
    lgn_gamma_ratio = float(np.max(psd_l[gm_l]) / max(float(np.mean(psd_l[low_l])), 1e-12))

    tc_gain = {"S": 0.45, "M": 1.00, "D": 0.60}
    n_lgn = lgn_rates.shape[1]
    n_tot = int(spec["n_total"])
    W_tc = np.zeros((n_lgn, n_tot), dtype=np.float64)

    if not tuned_tc:
        rng_w = np.random.default_rng(202612 + n_tot)
        for j in range(n_tot):
            chosen = rng_w.choice(n_lgn, size=6, replace=False)
            lay = spec["neuron_layer"][j]
            W_tc[chosen, j] = (tc_gain[lay] * 4.0) / 6.0
    else:
        # Orientation-selective Gabor receptive fields over LGN unit retinotopic centers
        ntheta = spec["neuron_theta_deg"]
        ux = bank.unit_x_deg
        uy = bank.unit_y_deg
        utype = np.array(bank.unit_type)
        sf_rad = 2.0 * math.pi * 0.04
        sig_rf = 5.0
        for j in range(n_tot):
            th = math.radians(float(ntheta[j]))
            proj = math.cos(th) * ux + math.sin(th) * uy
            gabor = np.cos(sf_rad * proj) * np.exp(-(ux ** 2 + uy ** 2) / (2.0 * sig_rf ** 2))
            # sON aligns with +gabor, sOFF/tOFF align with -gabor
            signed_rf = np.where(utype == "sON", gabor, -gabor)
            w_j = np.maximum(0.0, signed_rf)
            s = float(np.sum(w_j))
            if s > 1e-12:
                w_j /= s
            lay = spec["neuron_layer"][j]
            W_tc[:, j] = w_j * (tc_gain[lay] * 4.5)

    I_stim_1ms = (lgn_rates - bank.r_base_hz) @ W_tc
    return I_stim_1ms.astype(np.float32), lgn_gamma_ratio


def _calibrate_spontaneous_rates(
    spec: dict[str, Any],
    bank: Any,
    *,
    alpha_eph: float,
    base_ext_hz: float = 700.0,
    n_iters: int = 6,
) -> dict[str, Any]:
    """Spectrum-blind physiological rate-homeostasis calibration on short 1.5s spontaneous runs."""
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
    if alpha_eph > 0.0 and float(np.max(np.abs(eph["C_eph"]))) <= 0.0:
        raise RuntimeError(f"Expected C_eph > 0 at alpha={alpha_eph}")

    lam_pop_hz = {pname: float(base_ext_hz) for pname in spec["pop_names"]}
    I_ext = np.zeros(spec["n_total"], dtype=np.float32)
    I_stim_zero = np.zeros((1500, spec["n_total"]), dtype=np.float32)
    hist_err: list[float] = []

    for it in range(n_iters):
        lam_vec = np.zeros(spec["n_total"], dtype=np.float64)
        for pname, sl in spec["pop_slices"].items():
            lam_vec[sl] = lam_pop_hz[pname] * (dt_ms / 1000.0)
        sim = _simulate_cached(
            spec["params"],
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=spec["edge_pre"],
            edge_post=spec["edge_post"],
            edge_weight_nS=spec["edge_weight_nS"],
            edge_receptor=spec["edge_receptor"],
            edge_delay_steps=delays,
            receptor_reversal_mV=spec["receptor_reversal_mV"],
            receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
            I_ext_pA=I_ext,
            ext_targets=spec["ext_targets"],
            ext_lambda=lam_vec,
            ext_weight_nS=float(spec["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(7100 + it),
            sample_e_idx=sample_e_idx,
            R_eph=eph["R_eph"],
            C_eph=eph["C_eph"],
            e_op=eph["e_op"],
            record_q=False,
            e_layer_masks=_e_layer_masks(spec),
            I_stim_1ms_pA=I_stim_zero,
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
            # Damped proportional update (spectrum-blind: uses only mean firing rate)
            lam_pop_hz[pname] = float(np.clip(lam_pop_hz[pname] * (1.0 + 0.35 * np.clip(err, -0.6, 0.8)), 150.0, 2200.0))
        hist_err.append(float(np.mean(rel_errs)))

    return {"lam_pop_hz": lam_pop_hz, "mean_rel_rate_err_by_iter": hist_err}


def _compute_g_rec_over_g_ext(
    spec: dict[str, Any],
    pop_rates_hz: dict[str, float],
    lam_pop_hz: dict[str, float],
) -> dict[str, float]:
    """Compute realized mean recurrent excitatory conductance / external excitatory conductance by layer."""
    tau_ampa_s = float(spec["receptor_tau_ms"][0]) * 1e-3
    w_ext = float(spec["ext_weight_nS"])
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    rec = spec["edge_receptor"]
    w = spec["edge_weight_nS"]

    r_neuron = np.zeros(spec["n_total"], dtype=np.float64)
    lam_neuron = np.zeros(spec["n_total"], dtype=np.float64)
    for pname, sl in spec["pop_slices"].items():
        r_neuron[sl] = pop_rates_hz[pname]
        lam_neuron[sl] = lam_pop_hz[pname]

    is_e = rec == 0
    g_rec_in = np.zeros(spec["n_total"], dtype=np.float64)
    np.add.at(g_rec_in, post[is_e], w[is_e] * r_neuron[pre[is_e]] * tau_ampa_s)
    g_ext_in = lam_neuron * w_ext * tau_ampa_s

    out = {}
    for lay in em.LAYERS:
        sl = spec["pop_slices"][f"{lay}_E"]
        out[lay] = float(np.mean(g_rec_in[sl]) / max(float(np.mean(g_ext_in[sl])), 1e-12))
    out["mean_all_layers"] = float(np.mean(list(out.values())))
    return out


def _run_condition(
    spec: dict[str, Any],
    pop_data: dict[str, Any],
    bank: Any,
    *,
    lam_pop_hz: dict[str, float] | None = None,
    tuned_tc: bool = False,
    natural_scene: bool = False,
    theta_deg: float = 0.0,
    contrast: float = 0.8,
    tf_hz: float = 2.0,
    alpha_eph: float = 1.0,
    silence_ctype: str | None = None,
    silence_pop: str | None = None,
    isolate_layer: str | None = None,
    silence_layer: str | None = None,
    swap_l4_pv_sst_tau: bool = False,
    swap_l4_d_weights: bool = False,
    seed: int = 0,
    duration_s: float = 4.0,
    discard_ms: int = 500,
    capture_raster: bool = False,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any] | None]:
    dt_ms = 0.2
    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    n_per_layer = 50
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + n_per_layer, dtype=np.int32)
        for lay in em.LAYERS
    ])

    eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))
    c_max = float(np.max(np.abs(eph["C_eph"])))
    if alpha_eph > 0.0 and c_max <= 0.0:
        raise RuntimeError(f"Expected C_eph > 0 at alpha={alpha_eph}")

    I_stim_1ms, lgn_gamma_ratio = _build_lgn_cortical_drive(
        bank,
        spec,
        duration_ms=duration_s * 1000.0,
        theta_deg=theta_deg,
        contrast=contrast,
        tf_hz=tf_hz,
        seed=31000 + seed,
        tuned_tc=tuned_tc,
        natural_scene=natural_scene,
    )

    I_ext = np.zeros(spec["n_total"], dtype=np.float32)
    lam_vec = np.zeros(spec["n_total"], dtype=np.float64)
    lam_used = lam_pop_hz if lam_pop_hz is not None else {p: 1150.0 for p in spec["pop_names"]}
    for pname, sl in spec["pop_slices"].items():
        lam_vec[sl] = float(lam_used[pname]) * (dt_ms / 1000.0)

    if silence_ctype is not None:
        for lay in em.LAYERS:
            sl = spec["pop_slices"][f"{lay}_{silence_ctype}"]
            I_ext[sl] = -2000.0
            lam_vec[sl] = 0.0
    if silence_pop is not None:
        sl = spec["pop_slices"][silence_pop]
        I_ext[sl] = -2000.0
        lam_vec[sl] = 0.0
    if isolate_layer is not None:
        for lay in em.LAYERS:
            if lay != isolate_layer:
                idx = [i for i, l in enumerate(spec["neuron_layer"]) if l == lay]
                I_ext[idx] = -2000.0
                lam_vec[idx] = 0.0
    if silence_layer is not None:
        idx = [i for i, l in enumerate(spec["neuron_layer"]) if l == silence_layer]
        I_ext[idx] = -2000.0
        lam_vec[idx] = 0.0

    rec_tau = tuple(spec["receptor_tau_ms"])
    edge_rec = spec["edge_receptor"].copy()
    edge_w = spec["edge_weight_nS"].copy()
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    nlay = spec["neuron_layer"]

    if swap_l4_pv_sst_tau:
        for ei in range(edge_rec.size):
            if nlay[int(pre[ei])] == "M" and nlay[int(post[ei])] == "M":
                if edge_rec[ei] == 1:
                    edge_rec[ei] = 2
                elif edge_rec[ei] == 2:
                    edge_rec[ei] = 1

    if swap_l4_d_weights:
        m_e = np.array([nlay[int(u)] == "M" and nlay[int(v)] == "M" and edge_rec[ei] == 0 for ei, (u, v) in enumerate(zip(pre, post))])
        d_e = np.array([nlay[int(u)] == "D" and nlay[int(v)] == "D" and edge_rec[ei] == 0 for ei, (u, v) in enumerate(zip(pre, post))])
        if np.any(m_e) and np.any(d_e):
            mu_m = float(np.mean(edge_w[m_e]))
            mu_d = float(np.mean(edge_w[d_e]))
            edge_w[m_e] *= mu_d / max(mu_m, 1e-12)
            edge_w[d_e] *= mu_m / max(mu_d, 1e-12)

    sim = _simulate_cached(
        spec["params"],
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=pre,
        edge_post=post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=rec_tau,
        I_ext_pA=I_ext,
        ext_targets=spec["ext_targets"],
        ext_lambda=lam_vec,
        ext_weight_nS=float(spec["ext_weight_nS"]),
        ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(9800 + seed),
        sample_e_idx=sample_e_idx,
        R_eph=eph["R_eph"],
        C_eph=eph["C_eph"],
        e_op=eph["e_op"],
        record_q=True,
        e_layer_masks=_e_layer_masks(spec),
        I_stim_1ms_pA=I_stim_1ms,
    )
    sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.int32)
    her = _herrera_sl_map_and_metrics(sp_eval, spec, dt_ms=dt_ms, bin_ms=2.0)
    SL_map = her.pop("SL_map")
    freqs_hz = her.pop("freqs_hz")

    lfp_res = ec.evaluate_endogenous_lfp_forward(
        sim["I_tot_1ms"], pop_data["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=discard_ms, m_eff_extrap=500
    )
    sc = _score_power_map_full(lfp_res["P_endog"])

    q_tr = np.asarray(sim["q_used_trace"], dtype=np.float64)[discard_steps:]
    E_peak = np.max(np.abs(q_tr @ np.asarray(eph["e_op"], dtype=np.float64).T), axis=0)
    dV_rms = np.sqrt(np.mean(sim["dV_eph_sq_1ms"][discard_ms:], axis=0))
    dV_peak = float(alpha_eph) * eph1.K_EPH_MM["E"] * E_peak

    g_ratios = _compute_g_rec_over_g_ext(spec, her["pop_rates_hz"], lam_used)

    raster_payload = None
    if capture_raster:
        # Capture 500 ms window (2500 steps) across 90 sampled E neurons (30 per layer)
        r_idx = np.concatenate([
            np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 30, dtype=np.int32)
            for lay in em.LAYERS
        ])
        sp_win = sp_eval[:2500, r_idx]
        ti, ni = np.nonzero(sp_win)
        raster_payload = {
            "t_ms": [round(float(t) * dt_ms, 1) for t in ti],
            "neuron_slot": [int(n) for n in ni],
            "sl_freqs_hz": [round(float(f), 2) for f in freqs_hz],
            "sl_map_3xf": [[round(float(v), 4) for v in row] for row in SL_map],
        }

    out = {
        "all_finite": bool(sim["all_finite"]),
        "C_eph_max_abs": c_max,
        "lgn_gamma_peak_ratio": lgn_gamma_ratio,
        "g_rec_over_g_ext_by_layer": g_ratios,
        "V1_r_ab": sc["r_ab"],
        "V1_r_gm40": sc["r_gm40"],
        "V1_ds_ab": sc["ds_ab"],
        "V1_sd_gm40": sc["sd_gm40"],
        "dV_eph_rms_mV": [float(v) for v in dV_rms],
        "dV_eph_peak_mV": [float(v) for v in dV_peak],
        **her,
    }
    return out, SL_map, raster_payload


def _aggregate_seeds(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "D_over_S_ab_herrera",
        "M_over_D_gm50_80_herrera",
        "S_over_D_gm50_80_herrera",
        "mean_e_pairwise_sync_10ms",
        "V1_r_ab",
        "V1_r_gm40",
        "lgn_gamma_peak_ratio",
    )
    summary = {k: _mean_sem([float(r[k]) for r in seed_runs]) for k in keys}
    summary["g_rec_over_g_ext_mean"] = _mean_sem([float(r["g_rec_over_g_ext_by_layer"]["mean_all_layers"]) for r in seed_runs])
    summary["g_rec_over_g_ext_D"] = _mean_sem([float(r["g_rec_over_g_ext_by_layer"]["D"]) for r in seed_runs])
    summary["dV_eph_rms_D_mV"] = _mean_sem([float(r["dV_eph_rms_mV"][2]) for r in seed_runs])
    summary["pop_rates_mean_hz"] = {
        pname: float(np.mean([r["pop_rates_hz"][pname] for r in seed_runs]))
        for pname in seed_runs[0]["pop_rates_hz"]
    }
    summary["all_finite"] = all(bool(r["all_finite"]) for r in seed_runs)
    return {"per_seed": seed_runs, "summary": summary}


def _unstructured_sv_diagnostic(spec: dict[str, Any]) -> dict[str, Any]:
    """Compute effective population connectivity singular-value margin (NOT a complete Nyquist certificate)."""
    pops = spec["pop_names"]
    n_p = len(pops)
    p_idx = {p: i for i, p in enumerate(pops)}
    W_eff = np.zeros((n_p, n_p), dtype=np.float64)
    pre = spec["edge_pre"]
    post = spec["edge_post"]
    w = spec["edge_weight_nS"]
    rec = spec["edge_receptor"]
    nlay = spec["neuron_layer"]
    nct = spec["neuron_ctype"]
    tau_s = [float(t) * 1e-3 for t in spec["receptor_tau_ms"]]
    # Effective static gain scale (~0.015 nS^-1 in physiological operating range)
    for ei in range(w.size):
        p_pre = f"{nlay[int(pre[ei])]}_{nct[int(pre[ei])]}"
        p_post = f"{nlay[int(post[ei])]}_{nct[int(post[ei])]}"
        sgn = 1.0 if int(rec[ei]) == 0 else -1.0
        W_eff[p_idx[p_post], p_idx[p_pre]] += sgn * float(w[ei]) * tau_s[int(rec[ei])]
    for j, p_pre in enumerate(pops):
        n_post_arr = np.array([spec["pop_slices"][p].stop - spec["pop_slices"][p].start for p in pops], dtype=np.float64)
        W_eff[:, j] = (W_eff[:, j] / np.maximum(n_post_arr, 1.0)) * 2.5  # modest susceptibility factor
    svs = np.linalg.svd(np.eye(n_p) - W_eff, compute_uv=False)
    eigs = np.linalg.eigvals(W_eff)
    return {
        "min_sv_margin": float(np.min(svs)),
        "spectral_radius_static": float(np.max(np.abs(eigs))),
        "is_complete_nyquist_certificate": False,
        "qualification": "Unstructured DC singular-value margin of effective population matrix only; NOT a complete frequency-domain Nyquist stability certificate.",
    }


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    seeds = (0, 1, 2)
    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h0 = _assign_orientation_and_tuning(base_spec, like_to_like=False, rec_balance=False)
    spec_h1 = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=False)
    spec_h2 = _assign_orientation_and_tuning(base_spec, like_to_like=False, rec_balance=True)
    spec_h3 = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)

    print("[Parity] Verifying 100 ms bit-parity of _simulate_cached vs ec.simulate_adex_with_ephaptic_and_currents...", flush=True)
    _dt_p = 0.2
    _n_p = 500
    _ed_p = int(round(em.DELAY_MS / _dt_p))
    _del_p = np.full(spec_h0["edge_pre"].size, _ed_p, dtype=np.int32)
    _se_p = np.concatenate([
        np.arange(spec_h0["pop_slices"][f"{lay}_E"].start, spec_h0["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    _eph_p = ec.build_eph1_operators_for_emergence_spec(spec_h0, 1.0)
    _lam_p = np.full(spec_h0["n_total"], 1150.0 * (_dt_p / 1000.0), dtype=np.float64)
    _iext_p = np.zeros(spec_h0["n_total"], dtype=np.float32)
    _istim_p = np.zeros((100, spec_h0["n_total"]), dtype=np.float32)
    _em_p = _e_layer_masks(spec_h0)
    _sim_ref = ec.simulate_adex_with_ephaptic_and_currents(
        spec_h0["params"], n_steps=_n_p, dt_ms=_dt_p, edge_pre=spec_h0["edge_pre"], edge_post=spec_h0["edge_post"],
        edge_weight_nS=spec_h0["edge_weight_nS"], edge_receptor=spec_h0["edge_receptor"], edge_delay_steps=_del_p,
        receptor_reversal_mV=spec_h0["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h0["receptor_tau_ms"]),
        I_ext_pA=_iext_p, ext_targets=spec_h0["ext_targets"], ext_lambda=_lam_p,
        ext_weight_nS=float(spec_h0["ext_weight_nS"]), ext_delay_steps=_ed_p, key=jax.random.PRNGKey(123),
        sample_e_idx=_se_p, shared_ext_frac=0.0, R_eph=_eph_p["R_eph"], C_eph=_eph_p["C_eph"],
        e_op=_eph_p["e_op"], alpha_eph=1.0, q_replay=None, record_q=True, e_layer_masks=_em_p, I_stim_1ms_pA=_istim_p,
    )
    _sim_cac = _simulate_cached(
        spec_h0["params"], n_steps=_n_p, dt_ms=_dt_p, edge_pre=spec_h0["edge_pre"], edge_post=spec_h0["edge_post"],
        edge_weight_nS=spec_h0["edge_weight_nS"], edge_receptor=spec_h0["edge_receptor"], edge_delay_steps=_del_p,
        receptor_reversal_mV=spec_h0["receptor_reversal_mV"], receptor_tau_ms=tuple(spec_h0["receptor_tau_ms"]),
        I_ext_pA=_iext_p, ext_targets=spec_h0["ext_targets"], ext_lambda=_lam_p,
        ext_weight_nS=float(spec_h0["ext_weight_nS"]), ext_delay_steps=_ed_p, key=jax.random.PRNGKey(123),
        sample_e_idx=_se_p, R_eph=_eph_p["R_eph"], C_eph=_eph_p["C_eph"],
        e_op=_eph_p["e_op"], record_q=True, e_layer_masks=_em_p, I_stim_1ms_pA=_istim_p,
    )
    if not np.array_equal(_sim_ref["spikes"], _sim_cac["spikes"]):
        raise RuntimeError("Cached JIT spikes do not match ec.simulate_adex_with_ephaptic_and_currents!")
    print("  100 ms bit-parity PASS (0 spike diffs).", flush=True)

    print("[Calib] Spectrum-blind spontaneous rate homeostasis for H2 and H3 (6 iters, gray screen)...", flush=True)
    cal_h2 = _calibrate_spontaneous_rates(spec_h2, bank, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
    cal_h3 = _calibrate_spontaneous_rates(spec_h3, bank, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
    lam_h2 = cal_h2["lam_pop_hz"]
    lam_h3 = cal_h3["lam_pop_hz"]

    print("[Module A] 4 Spectrum-Blind Hypotheses (H0..H3, n=3 seeds)...", flush=True)
    hyp_configs = [
        ("H0_untrained_async", spec_h0, None, False),
        ("H1_like_to_like_tuned", spec_h1, None, True),
        ("H2_physiologic_rec_balance", spec_h2, lam_h2, False),
        ("H3_canonical_macaque_ephaptic", spec_h3, lam_h3, True),
    ]
    mod_a: dict[str, Any] = {}
    h3_deg0_runs: list[tuple[dict[str, Any], np.ndarray, dict[str, Any] | None]] = []
    for hname, hspec, hlam, htuned in hyp_configs:
        runs = []
        for s in seeds:
            cap = (hname == "H3_canonical_macaque_ephaptic" and s == 0)
            res, sl, rast = _run_condition(
                hspec, pop_v1, bank, lam_pop_hz=hlam, tuned_tc=htuned, theta_deg=0.0, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, seed=s, capture_raster=cap
            )
            runs.append(res)
            if hname == "H3_canonical_macaque_ephaptic":
                h3_deg0_runs.append((res, sl, rast))
        mod_a[hname] = _aggregate_seeds(runs)
        sm = mod_a[hname]["summary"]
        print(
            f"  {hname}: D/S_ab={sm['D_over_S_ab_herrera']['mean']:.3f}+-{sm['D_over_S_ab_herrera']['sem']:.3f}, "
            f"M/D_gm={sm['M_over_D_gm50_80_herrera']['mean']:.3f}, sync={sm['mean_e_pairwise_sync_10ms']['mean']:.4f}, "
            f"g_rec/ext={sm['g_rec_over_g_ext_mean']['mean']:.3f}",
            flush=True,
        )

    print("[Module B] Full Herrera Fig 1 on H3: Spont (n=3), 8 grating dirs, Natural scenes (n=3)...", flush=True)
    spont_runs, sl_spont_list, spont_rast = [], [], None
    for s in seeds:
        res_sp, sl_sp, rast_sp = _run_condition(
            spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=0.0, alpha_eph=1.0, seed=s, capture_raster=(s == 0)
        )
        spont_runs.append(res_sp)
        sl_spont_list.append(sl_sp)
        if s == 0:
            spont_rast = rast_sp

    grating_8dirs: dict[str, Any] = {}
    sl_dirs = []
    for d in (0, 45, 90, 135, 180, 225, 270, 315):
        if d == 0:
            res_d, sl_d, _ = h3_deg0_runs[0]
        else:
            res_d, sl_d, _ = _run_condition(
                spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, theta_deg=float(d), contrast=0.8, tf_hz=2.0, alpha_eph=1.0, seed=0
            )
        grating_8dirs[f"deg_{d}"] = res_d
        sl_dirs.append(sl_d)

    nat_runs, sl_nat_list = [], []
    for s in seeds:
        res_n, sl_n, _ = _run_condition(
            spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, natural_scene=True, contrast=0.8, alpha_eph=1.0, seed=s
        )
        nat_runs.append(res_n)
        sl_nat_list.append(sl_n)

    sl_spont_mean = np.mean(sl_spont_list, axis=0)
    sl_grat_mean = np.mean(sl_dirs, axis=0)
    sl_nat_mean = np.mean(sl_nat_list, axis=0)
    mod_b = {
        "spontaneous": _aggregate_seeds(spont_runs),
        "drifting_gratings_8dirs_seed0": grating_8dirs,
        "drifting_grating_deg0_3seeds": mod_a["H3_canonical_macaque_ephaptic"],
        "natural_scenes": _aggregate_seeds(nat_runs),
        "sl_similarity_spont_vs_gratings": _sl_similarity(sl_spont_mean, sl_grat_mean),
        "sl_similarity_spont_vs_natural": _sl_similarity(sl_spont_mean, sl_nat_mean),
        "sl_similarity_gratings_vs_natural": _sl_similarity(sl_grat_mean, sl_nat_mean),
        "rasters_and_sl_maps_seed0": {
            "spontaneous": spont_rast,
            "grating_deg0": h3_deg0_runs[0][2],
        },
    }

    print("[Module C] Full 6-point Contrast & 6-point TF sweeps on H3 (seed 0)...", flush=True)
    contrast_sweep = {}
    for c in (0.05, 0.10, 0.20, 0.40, 0.60, 0.80):
        if c == 0.80:
            contrast_sweep["c_0.8"] = h3_deg0_runs[0][0]
        else:
            contrast_sweep[f"c_{c}"] = _run_condition(
                spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=c, tf_hz=2.0, alpha_eph=1.0, seed=0
            )[0]
    tf_sweep = {}
    for tf in (1.0, 2.0, 4.0, 8.0, 15.0, 30.0):
        if tf == 2.0:
            tf_sweep["tf_2"] = h3_deg0_runs[0][0]
        else:
            tf_sweep[f"tf_{int(tf)}"] = _run_condition(
                spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=0.8, tf_hz=tf, alpha_eph=1.0, seed=0
            )[0]

    print("[Module D] Whole-column & 7 layer-specific silencing on H3 (seed 0)...", flush=True)
    sil_col = {
        f"silence_{ct}": _run_condition(
            spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, silence_ctype=ct, seed=0
        )[0]
        for ct in ("PV", "SST", "VIP")
    }
    sil_layer = {
        f"silence_{pop}": _run_condition(
            spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, silence_pop=pop, seed=0
        )[0]
        for pop in ("S_PV", "M_PV", "D_PV", "S_SST", "M_SST", "D_SST", "S_VIP")
    }

    print("[Module E] L4 isolation/silencing & synaptic swaps on H3 (n=3 seeds)...", flush=True)
    mod_e = {}
    for ename, kw in (
        ("l4_isolated_M", {"isolate_layer": "M"}),
        ("l4_silenced_M", {"silence_layer": "M"}),
        ("l4_pv_sst_tau_swap", {"swap_l4_pv_sst_tau": True}),
        ("l4_d_synaptic_weight_swap", {"swap_l4_d_weights": True}),
    ):
        runs_e = [
            _run_condition(spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, seed=s, **kw)[0]
            for s in seeds
        ]
        mod_e[ename] = _aggregate_seeds(runs_e)

    print("[Module F] Canonical eph1 ablations (alpha in {0, 1, 20}, n=3 seeds)...", flush=True)
    mod_f: dict[str, Any] = {}
    for a in (0.0, 1.0, 20.0):
        if a == 1.0:
            runs_f = [h3_deg0_runs[i][0] for i in range(len(seeds))]
        else:
            runs_f = [
                _run_condition(spec_h3, pop_v1, bank, lam_pop_hz=lam_h3, tuned_tc=True, contrast=0.8, tf_hz=2.0, alpha_eph=a, seed=s)[0]
                for s in seeds
            ]
        mod_f[f"alpha_{int(a)}"] = _aggregate_seeds(runs_f)

    print("[Module G] 3-point finite-size scaling on H3 (N=1350, 2700, 4050)...", flush=True)
    mod_g: dict[str, Any] = {"N_1350": h3_deg0_runs[0][0]}
    for n_tot in (2700, 4050):
        b_n = em.build_independent_column_spec(include_vip=True, n_total=n_tot, seed=0)
        sp_n = _assign_orientation_and_tuning(b_n, like_to_like=True, rec_balance=True)
        cal_n = _calibrate_spontaneous_rates(sp_n, bank, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
        res_n, _, _ = _run_condition(
            sp_n, pop_v1, bank, lam_pop_hz=cal_n["lam_pop_hz"], tuned_tc=True, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, seed=0
        )
        res_n["mean_in_degree"] = float(sp_n["edge_pre"].size / n_tot)
        mod_g[f"N_{n_tot}"] = res_n
    mod_g["N_1350"]["mean_in_degree"] = float(spec_h3["edge_pre"].size / 1350.0)

    print("[Module H] Quantitative Herrera reference comparison & SV diagnostic...", flush=True)
    h0_sm = mod_a["H0_untrained_async"]["summary"]
    h3_sm = mod_a["H3_canonical_macaque_ephaptic"]["summary"]
    herrera_comp = {
        "reference": "Herrera et al. (2026) bioRxiv 10.64898/2026.11.04.763717",
        "metrics": {
            "L23_E_rate_hz": {"herrera_approx": "~1.5-4.0 Hz", "H0": h0_sm["pop_rates_mean_hz"]["S_E"], "H3": h3_sm["pop_rates_mean_hz"]["S_E"]},
            "L4_E_rate_hz": {"herrera_approx": "~3.0-6.0 Hz", "H0": h0_sm["pop_rates_mean_hz"]["M_E"], "H3": h3_sm["pop_rates_mean_hz"]["M_E"]},
            "L56_E_rate_hz": {"herrera_approx": "~4.0-8.0 Hz", "H0": h0_sm["pop_rates_mean_hz"]["D_E"], "H3": h3_sm["pop_rates_mean_hz"]["D_E"]},
            "L4_PV_rate_hz": {"herrera_approx": "~12-25 Hz", "H0": h0_sm["pop_rates_mean_hz"]["M_PV"], "H3": h3_sm["pop_rates_mean_hz"]["M_PV"]},
            "mean_e_pairwise_sync_10ms": {"herrera_approx": ">0.002 (weakly correlated)", "H0": h0_sm["mean_e_pairwise_sync_10ms"]["mean"], "H3": h3_sm["mean_e_pairwise_sync_10ms"]["mean"]},
            "D_over_S_ab_10_30Hz": {"herrera_target": ">1.0 (deep alpha/beta > superficial)", "H0": h0_sm["D_over_S_ab_herrera"]["mean"], "H3": h3_sm["D_over_S_ab_herrera"]["mean"]},
            "M_over_D_gm50_80Hz": {"herrera_target": ">1.0 (L4/superficial gamma > deep)", "H0": h0_sm["M_over_D_gm50_80_herrera"]["mean"], "H3": h3_sm["M_over_D_gm50_80_herrera"]["mean"]},
            "lgn_gamma_peak_ratio": {"herrera_target": "~1.0-3.0 (no cortical 50-80 Hz resonance)", "H0": h0_sm["lgn_gamma_peak_ratio"]["mean"], "H3": h3_sm["lgn_gamma_peak_ratio"]["mean"]},
            "spont_vs_grating_SL_r": {"herrera_target": "high positive (preserved motif)", "H3": mod_b["sl_similarity_spont_vs_gratings"]["pearson_r"]},
            "spont_vs_grating_SL_ssim": {"herrera_target": "high positive (preserved motif)", "H3": mod_b["sl_similarity_spont_vs_gratings"]["ssim"]},
        },
        "unstructured_sv_diagnostic_H3": _unstructured_sv_diagnostic(spec_h3),
    }

    out = {
        "schema_version": "lansa_herrera_phase2_v1",
        "cached_jit_bit_identical": True,
        "runtime_s": float(time.perf_counter() - t0),
        "seeds": list(seeds),
        "n_total_canonical": 1350,
        "calibration_spontaneous_blind": {
            "H2": cal_h2,
            "H3": cal_h3,
        },
        "moduleA_hypotheses": mod_a,
        "moduleB_spont_gratings_natural": mod_b,
        "moduleC_contrast_and_tf": {"contrast_sweep": contrast_sweep, "tf_sweep": tf_sweep},
        "moduleD_silencing": {"whole_column": sil_col, "layer_specific": sil_layer},
        "moduleE_l4_and_swaps": mod_e,
        "moduleF_ephaptic_ablations": mod_f,
        "moduleG_finite_size_scaling": mod_g,
        "moduleH_herrera_comparison_and_sv": herrera_comp,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
