#!/usr/bin/env python3
"""G-LANSA Phase 1: Herrera-Aligned Macaque-Ephaptic Cortical Reconstruction & Extension.

Reconstructs Herrera et al. (2026) principal & supplementary protocols in a smaller
Chen 2023 + Campagnola 2022 macaque-oriented AdEx column with VIP interneurons (N=1,350)
and canonical endogenous EPH-1 ephaptic coupling (alpha=1.0), driven by biophysical
LGN moving-grating filters (jomission/visual/lgn_filters.py):
  1. Fig 1 & Suppl Fig 1: Spontaneous (gray) vs. Drifting Gratings (0, 45, 90, 135 deg) + LGN null
  2. Fig 2 & Suppl Fig 4: Contrast (0.05, 0.20, 0.80) & Temporal Frequency (2, 8, 15 Hz) sweeps
  3. Fig 3 & Suppl Fig 5-6: Selective PV, SST, and VIP silencing
  4. Fig 4: Isolated L4 (M) vs. L4-silenced column
  5. Fig 5 & Ephaptic Ablation: L4 tau_PV <-> tau_SST swap + alpha_eph in {0.0, 1.0, 20.0}
  6. Finite-size scaling audit: N=1,350 vs. N=2,700 (1/K-scaled)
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_reconstruction_v1.json"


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
        rate_ts = sp_b[:, idx].sum(axis=1) / (bin_ms * 1e-3)  # unnormalized spikes/s
        fw, psd = signal.welch(rate_ts - np.mean(rate_ts), fs=fs, nperseg=nperseg, scaling="spectrum")
        fw_ref = fw
        layer_psds.append(psd)
    assert fw_ref is not None
    P_raw = np.asarray(layer_psds, dtype=np.float64)  # (3, n_f) in (spikes/s)^2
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


def _build_lgn_cortical_drive(
    bank: Any,
    spec: dict[str, Any],
    *,
    duration_ms: float,
    theta_deg: float,
    contrast: float,
    tf_hz: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Generate LGN spike-rate drive -> (n_ms, N) thalamocortical current + LGN gamma null ratio."""
    frames = generate_grating_frames(
        bank, duration_ms=duration_ms, theta_deg=theta_deg, contrast=contrast, sf_cpd=0.04, tf_hz=tf_hz
    )
    lgn_rates = generate_lgn_rates(bank, frames)  # (n_ms, n_lgn)
    rng = np.random.default_rng(seed)
    lgn_sp = generate_lgn_spikes(lgn_rates, bank.dt_ms, rng)
    fw_l, psd_l = lgn_population_spectrum(lgn_sp, bin_ms=2.0, dt_ms=bank.dt_ms)
    gm_l = (fw_l >= 50.0) & (fw_l <= 80.0)
    low_l = (fw_l >= 8.0) & (fw_l <= 30.0)
    lgn_gamma_ratio = float(np.max(psd_l[gm_l]) / max(float(np.mean(psd_l[low_l])), 1e-12))

    # Map LGN units onto cortical neurons with laminar TC weights (L4/M=1.0, S=0.45, D=0.60)
    tc_gain = {"S": 0.45, "M": 1.00, "D": 0.60}
    n_lgn = lgn_rates.shape[1]
    n_tot = spec["n_total"]
    W_tc = np.zeros((n_lgn, n_tot), dtype=np.float64)
    rng_w = np.random.default_rng(202612 + n_tot)
    for j in range(n_tot):
        chosen = rng_w.choice(n_lgn, size=6, replace=False)
        lay = spec["neuron_layer"][j]
        W_tc[chosen, j] = (tc_gain[lay] * 4.0) / 6.0  # pA per Hz of LGN drive
    # Subtract gray baseline so spontaneous adds ~0 net DC shift while contrast adds positive/modulated drive
    I_stim_1ms = (lgn_rates - bank.r_base_hz) @ W_tc
    return I_stim_1ms.astype(np.float32), lgn_gamma_ratio


def _run_condition(
    spec: dict[str, Any],
    pop_data: dict[str, Any],
    bank: Any,
    *,
    theta_deg: float = 0.0,
    contrast: float = 0.8,
    tf_hz: float = 2.0,
    alpha_eph: float = 1.0,
    silence_ctype: str | None = None,
    isolate_layer: str | None = None,
    silence_layer: str | None = None,
    swap_l4_pv_sst_tau: bool = False,
    seed: int = 0,
    duration_s: float = 4.0,
    discard_ms: int = 500,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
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
        bank, spec, duration_ms=duration_s * 1000.0, theta_deg=theta_deg, contrast=contrast, tf_hz=tf_hz, seed=31000 + seed
    )

    I_ext = np.zeros(spec["n_total"], dtype=np.float32)
    lam_vec = np.full(spec["n_total"], 1150.0 * (dt_ms / 1000.0), dtype=np.float64)
    if silence_ctype is not None:
        for lay in em.LAYERS:
            sl = spec["pop_slices"][f"{lay}_{silence_ctype}"]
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
    if swap_l4_pv_sst_tau:
        pre = spec["edge_pre"]
        post = spec["edge_post"]
        nlay = spec["neuron_layer"]
        for ei in range(edge_rec.size):
            if nlay[int(pre[ei])] == "M" and nlay[int(post[ei])] == "M":
                if edge_rec[ei] == 1:
                    edge_rec[ei] = 2
                elif edge_rec[ei] == 2:
                    edge_rec[ei] = 1

    sim = ec.simulate_adex_with_ephaptic_and_currents(
        spec["params"],
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=spec["edge_weight_nS"],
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
        shared_ext_frac=0.0,
        R_eph=eph["R_eph"],
        C_eph=eph["C_eph"],
        e_op=eph["e_op"],
        alpha_eph=float(alpha_eph),
        q_replay=None,
        record_q=True,
        e_layer_masks=_e_layer_masks(spec),
        I_stim_1ms_pA=I_stim_1ms,
    )
    sp_eval = sim["spikes"][discard_steps:]
    her = _herrera_sl_map_and_metrics(sp_eval, spec, dt_ms=dt_ms, bin_ms=2.0)
    SL_map = her.pop("SL_map")

    lfp_res = ec.evaluate_endogenous_lfp_forward(
        sim["I_tot_1ms"], pop_data["K_pop"], CHANNEL_ORDER, n_per_layer, FREQS, discard_ms=discard_ms, m_eff_extrap=500
    )
    sc = _score_power_map_full(lfp_res["P_endog"])

    q_tr = np.asarray(sim["q_used_trace"], dtype=np.float64)[discard_steps:]
    E_peak = np.max(np.abs(q_tr @ np.asarray(eph["e_op"], dtype=np.float64).T), axis=0)
    dV_rms = np.sqrt(np.mean(sim["dV_eph_sq_1ms"][discard_ms:], axis=0))
    dV_peak = float(alpha_eph) * eph1.K_EPH_MM["E"] * E_peak

    out = {
        "all_finite": bool(sim["all_finite"]),
        "C_eph_max_abs": c_max,
        "lgn_gamma_peak_ratio": lgn_gamma_ratio,
        "V1_r_ab": sc["r_ab"],
        "V1_r_gm40": sc["r_gm40"],
        "V1_ds_ab": sc["ds_ab"],
        "V1_sd_gm40": sc["sd_gm40"],
        "dV_eph_rms_mV": [float(v) for v in dV_rms],
        "dV_eph_peak_mV": [float(v) for v in dV_peak],
        **her,
    }
    return out, SL_map, sp_eval


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()}")
    t0 = time.perf_counter()
    pop_v1 = sgf.draw_heterogeneous_macaque_population("V1_macaque", CHANNELS, FREQS, CHANNEL_ORDER, n_cells=50, seed=20261210)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)

    print("[Module 1] Spontaneous vs. Drifting Gratings (0, 45, 90, 135 deg) + LGN null...", flush=True)
    spont, sl_spont, _ = _run_condition(spec, pop_v1, bank, contrast=0.0, alpha_eph=1.0, seed=0)
    grating_dirs = {}
    sl_dirs = []
    for d in (0.0, 45.0, 90.0, 135.0):
        res_d, sl_d, sp_d = _run_condition(spec, pop_v1, bank, theta_deg=d, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, seed=0)
        grating_dirs[f"deg_{int(d)}"] = res_d
        sl_dirs.append(sl_d)
        if d == 0.0:
            sp_deg0 = sp_d
    sl_grating_mean = np.mean(sl_dirs, axis=0)
    spont_vs_grat = _sl_similarity(sl_spont, sl_grating_mean)
    print(f"  Spont vs Grating SL: r={spont_vs_grat['pearson_r']:.3f}, SSIM={spont_vs_grat['ssim']:.3f}, LGN_gm_ratio={grating_dirs['deg_0']['lgn_gamma_peak_ratio']:.2f}", flush=True)

    print("[Module 2] Contrast (0.05, 0.20, 0.80) & TF (2, 8, 15 Hz) sweeps...", flush=True)
    contrast_sweep = {f"c_{c}": _run_condition(spec, pop_v1, bank, contrast=c, tf_hz=2.0, alpha_eph=1.0, seed=0)[0] for c in (0.05, 0.20, 0.80)}
    tf_sweep = {f"tf_{int(tf)}": _run_condition(spec, pop_v1, bank, contrast=0.80, tf_hz=tf, alpha_eph=1.0, seed=0)[0] for tf in (2.0, 8.0, 15.0)}

    print("[Module 3] Inhibitory subclass silencing (PV, SST, VIP)...", flush=True)
    silencing = {
        f"silence_{ct}": _run_condition(spec, pop_v1, bank, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, silence_ctype=ct, seed=0)[0]
        for ct in ("PV", "SST", "VIP")
    }

    print("[Module 4] L4 (M) isolation vs. M-silenced column...", flush=True)
    l4_isolated, _, _ = _run_condition(spec, pop_v1, bank, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, isolate_layer="M", seed=0)
    l4_silenced, _, _ = _run_condition(spec, pop_v1, bank, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, silence_layer="M", seed=0)

    print("[Module 5] L4 PV<->SST kinetic swap & canonical ephaptic sweep (0, 1, 20)...", flush=True)
    l4_swap, _, _ = _run_condition(spec, pop_v1, bank, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, swap_l4_pv_sst_tau=True, seed=0)
    eph_sweep = {}
    sp_eph0 = None
    for a in (0.0, 1.0, 20.0):
        res_e, _, sp_e = _run_condition(spec, pop_v1, bank, contrast=0.8, tf_hz=2.0, alpha_eph=a, seed=0)
        if a == 0.0:
            sp_eph0 = sp_e
        assert sp_eph0 is not None
        res_e["n_spike_diffs_vs_alpha0"] = int(np.sum(sp_e != sp_eph0))
        eph_sweep[f"alpha_{int(a)}"] = res_e

    print("[Module 6] Finite-size scaling audit (N=1350 vs N=2700)...", flush=True)
    spec_2700 = em.build_independent_column_spec(include_vip=True, n_total=2700, seed=0)
    res_2700, _, _ = _run_condition(spec_2700, pop_v1, bank, contrast=0.8, tf_hz=2.0, alpha_eph=1.0, seed=0)

    res = {
        "schema_version": "lansa_herrera_reconstruction_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "n_total_canonical": 1350,
        "species_transfer_qualification": (
            "Chen 2023 macaque laminar cell-type fractions + Campagnola 2022 mouse multipatch synaptic kinetics + "
            "canonical EPH-1 ephaptic coupling (alpha=1.0) at reduced scale N=1,350 vs. Herrera 67,000."
        ),
        "module1_spont_vs_gratings_and_lgn": {
            "spontaneous": spont,
            "drifting_gratings": grating_dirs,
            "spont_vs_grating_sl_similarity": spont_vs_grat,
        },
        "module2_contrast_and_tf_sweeps": {
            "contrast_sweep": contrast_sweep,
            "tf_sweep": tf_sweep,
        },
        "module3_inhibitory_silencing": silencing,
        "module4_l4_isolation_and_silencing": {
            "l4_isolated_M": l4_isolated,
            "l4_silenced_M": l4_silenced,
        },
        "module5_kinetic_swap_and_ephaptic_sweep": {
            "l4_pv_sst_tau_swap": l4_swap,
            "ephaptic_sweep": eph_sweep,
        },
        "module6_finite_size_scaling": {
            "N1350_deg0": grating_dirs["deg_0"],
            "N2700_deg0": res_2700,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
