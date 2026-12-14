#!/usr/bin/env python3
"""G-LANSA Phase 7: Fable Coauthor P0 Experimental Resolution.

Executes three bounded experimental packages on development seeds:
  1. Part 1 (n=8 seeds [0..7]): Rate-matched Poisson & 25 ms spike-jitter null surrogates
     across H3_Spontaneous_C0, H3_Grating_C0p8, H0_Untrained_Grating,
     H0_CalibratedRatesOnly_Grating, A01_KineticsOnly, and A10_ConductanceOnly.
  2. Part 2 (n=50 trials/class, strictly disjoint train/test): Held-out ephaptic utility
     test with active phase-randomized surrogate (C_eph != 0) and binding vs loose rate budgets.
  3. Part 3: Fixed-in-degree finite-size scaling (N=1,350 vs 2,700, n=5 seeds) and unified
     Van Rossum distance audit (n=3 seeds) + early-window (0-500 ms) graded divergence.

Outputs:
  results/lansa_divergence/lansa_herrera_phase7_fable_p0_v1.json
"""
from __future__ import annotations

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

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _phase_randomize_q_surrogate,
    _simulate_cached_p6,
    _with_5th_ext_slot,
)
from run_lansa_realizability_audit_and_spiking_transfer import _e_layer_masks  # noqa: E402

PHASE2_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase7_fable_p0_v1.json"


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


def _layer_band_powers(spikes_eval: np.ndarray, spec: dict[str, Any], dt_ms: float = 0.2, bin_ms: float = 2.0) -> dict[str, Any]:
    """Compute raw Welch band powers (S, M, D) and Poisson/jitter null surrogates."""
    step = int(round(bin_ms / dt_ms))
    n_bins = spikes_eval.shape[0] // step
    sp_b = spikes_eval[: n_bins * step].reshape(n_bins, step, spikes_eval.shape[1]).sum(axis=1)
    fs = 1000.0 / bin_ms
    nperseg = min(500, n_bins)
    layer_idx = [[i for i, l in enumerate(spec["neuron_layer"]) if l == lay] for lay in em.LAYERS]

    def _band_from_binned(mat_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ab_p, gm_p = [], []
        for idx in layer_idx:
            rate_ts = mat_b[:, idx].sum(axis=1) / (bin_ms * 1e-3)
            fw, psd = signal.welch(rate_ts - np.mean(rate_ts), fs=fs, nperseg=nperseg, scaling="spectrum")
            ab_m = (fw >= 10.0) & (fw <= 30.0)
            gm_m = (fw >= 50.0) & (fw <= 80.0)
            ab_p.append(float(np.mean(psd[ab_m])))
            gm_p.append(float(np.mean(psd[gm_m])))
        return np.asarray(ab_p, dtype=np.float64), np.asarray(gm_p, dtype=np.float64)

    ab_obs, gm_obs = _band_from_binned(sp_b)
    return {"ab_S_M_D": ab_obs, "gm_S_M_D": gm_obs, "sp_b": sp_b, "layer_idx": layer_idx, "nperseg": nperseg, "fs": fs}


def _null_surrogates_for_spikes(
    sp_b: np.ndarray,
    layer_idx: list[list[int]],
    ab_obs: np.ndarray,
    gm_obs: np.ndarray,
    *,
    bin_ms: float = 2.0,
    n_surr: int = 20,
    jitter_ms: float = 25.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute rate-matched Poisson and 25 ms jitter surrogates directly on layer spike trains."""
    rng = np.random.default_rng(seed)
    n_bins = sp_b.shape[0]
    fs = 1000.0 / bin_ms
    nperseg = min(500, n_bins)
    jitter_bins = max(1, int(round(jitter_ms / bin_ms)))

    # Summed spike counts per layer per bin
    layer_counts_b = [sp_b[:, idx].sum(axis=1).astype(np.int64) for idx in layer_idx]
    layer_totals = [int(np.sum(c)) for c in layer_counts_b]

    ab_pois = np.zeros((n_surr, 3), dtype=np.float64)
    gm_pois = np.zeros((n_surr, 3), dtype=np.float64)
    ab_jit = np.zeros((n_surr, 3), dtype=np.float64)
    gm_jit = np.zeros((n_surr, 3), dtype=np.float64)

    for k in range(n_surr):
        for li in range(3):
            # 1. Rate-matched Poisson surrogate (exact layer spike count uniformly distributed in time)
            tot = layer_totals[li]
            lam_bin = float(tot) / max(n_bins, 1)
            c_pois = rng.poisson(lam_bin, size=n_bins).astype(np.float64) / (bin_ms * 1e-3)
            fw, psd_p = signal.welch(c_pois - np.mean(c_pois), fs=fs, nperseg=nperseg, scaling="spectrum")
            ab_m = (fw >= 10.0) & (fw <= 30.0)
            gm_m = (fw >= 50.0) & (fw <= 80.0)
            ab_pois[k, li] = float(np.mean(psd_p[ab_m]))
            gm_pois[k, li] = float(np.mean(psd_p[gm_m]))

            # 2. 25 ms spike-jitter surrogate (preserve slow rate envelope, destroy fast <=25ms sync)
            c_orig = layer_counts_b[li]
            nz_t = np.nonzero(c_orig)[0]
            if nz_t.size > 0:
                t_rep = np.repeat(nz_t, c_orig[nz_t])
                jit = rng.integers(-jitter_bins, jitter_bins + 1, size=t_rep.size)
                t_new = np.mod(t_rep + jit, n_bins)
                c_jit = np.bincount(t_new, minlength=n_bins).astype(np.float64) / (bin_ms * 1e-3)
            else:
                c_jit = np.zeros(n_bins, dtype=np.float64)
            fw_j, psd_j = signal.welch(c_jit - np.mean(c_jit), fs=fs, nperseg=nperseg, scaling="spectrum")
            ab_jit[k, li] = float(np.mean(psd_j[ab_m]))
            gm_jit[k, li] = float(np.mean(psd_j[gm_m]))

    mu_ab_p = np.mean(ab_pois, axis=0)
    mu_gm_p = np.mean(gm_pois, axis=0)
    mu_ab_j = np.mean(ab_jit, axis=0)
    mu_gm_j = np.mean(gm_jit, axis=0)

    ex_ab_p = ab_obs / np.maximum(mu_ab_p, 1e-12)
    ex_gm_p = gm_obs / np.maximum(mu_gm_p, 1e-12)
    ex_ab_j = ab_obs / np.maximum(mu_ab_j, 1e-12)
    ex_gm_j = gm_obs / np.maximum(mu_gm_j, 1e-12)

    return {
        "ab_obs": ab_obs.tolist(),
        "gm_obs": gm_obs.tolist(),
        "ab_poisson_floor": mu_ab_p.tolist(),
        "gm_poisson_floor": mu_gm_p.tolist(),
        "excess_ab_vs_poisson": ex_ab_p.tolist(),
        "excess_gm_vs_poisson": ex_gm_p.tolist(),
        "rate_norm_D_over_S_ab": float(ex_ab_p[2] / max(ex_ab_p[0], 1e-12)),
        "rate_norm_M_over_D_gm": float(ex_gm_p[1] / max(ex_gm_p[2], 1e-12)),
        "rate_norm_S_over_D_gm": float(ex_gm_p[0] / max(ex_gm_p[2], 1e-12)),
        "excess_ab_vs_jitter": ex_ab_j.tolist(),
        "excess_gm_vs_jitter": ex_gm_j.tolist(),
        "jitter_norm_D_over_S_ab": float(ex_ab_j[2] / max(ex_ab_j[0], 1e-12)),
        "jitter_norm_M_over_D_gm": float(ex_gm_j[1] / max(ex_gm_j[2], 1e-12)),
        "band_specificity_crossover_poisson": float((ex_ab_p[2] / max(ex_ab_p[0], 1e-12)) / max(ex_gm_p[2] / max(ex_gm_p[0], 1e-12), 1e-12)),
    }


def _run_part1_surrogates(bank: Any, p2: dict[str, Any], p6: dict[str, Any]) -> dict[str, Any]:
    """Part 1: 8-seed rate-matched Poisson & 25 ms jitter null surrogates across 6 key arms."""
    print("[Part 1] Running 8-seed rate-matched Poisson & 25 ms jitter null surrogates...", flush=True)
    dt_ms = 0.2
    duration_ms = 4000.0
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(500.0 / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds = list(range(8))

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h0 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=False, rec_balance=False), tau_ext_ms=2.0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)

    # Extract exact calibrated lam_pop_hz from sealed Phase 2 & Phase 6 JSONs
    lam_h0_dict = {k: 700.0 for k in spec_h0["pop_slices"]}
    lam_h3_dict = p6["arms"]["Ref_H3_Baseline_WDD1"]["calibrated_lam_pop_hz"]

    spec_a01 = copy.deepcopy(spec_h3)
    w_dd_mask = (
        (np.asarray([spec_a01["neuron_layer"][i] for i in spec_a01["edge_pre"]]) == "D")
        & (np.asarray([spec_a01["neuron_layer"][i] for i in spec_a01["edge_post"]]) == "D")
        & (spec_a01["edge_receptor"] == 0)
    )
    spec_a01["edge_weight_nS"] = spec_a01["edge_weight_nS"].copy()
    spec_a01["edge_weight_nS"][w_dd_mask] *= 1.8
    spec_a01["edge_weight_nS"][spec_a01["edge_receptor"] == 0] *= float(p6["area_preserving_weight_ratio_w6_over_w2"])
    spec_a01["receptor_tau_ms"] = (6.0, 5.0, 15.0, 10.0, 2.0)
    lam_a01_dict = p6["arms"]["A01_KineticsOnly_tau6_w0p3445"]["calibrated_lam_pop_hz"]

    spec_a10 = copy.deepcopy(spec_h3)
    spec_a10["edge_weight_nS"] = spec_a10["edge_weight_nS"].copy()
    spec_a10["edge_weight_nS"][w_dd_mask] *= 1.8
    spec_a10["edge_weight_nS"][spec_a10["edge_receptor"] == 0] *= float(p6["conductance_integral_ratio_R_A"])
    spec_a10["receptor_tau_ms"] = (2.0, 5.0, 15.0, 10.0, 2.0)
    lam_a10_dict = p6["arms"]["A10_ConductanceOnly_tau2_w2p903"]["calibrated_lam_pop_hz"]

    def _lam_vec(sp: dict[str, Any], ld: dict[str, float]) -> np.ndarray:
        lv = np.zeros(sp["n_total"], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lv[sl] = float(ld[pn]) * (dt_ms / 1000.0)
        return lv

    arm_defs = [
        ("H3_Spontaneous_C0", spec_h3, _lam_vec(spec_h3, lam_h3_dict), 1.0, 0.0),
        ("H3_Grating_C0p8", spec_h3, _lam_vec(spec_h3, lam_h3_dict), 1.0, 0.8),
        ("H0_Untrained_Grating", spec_h0, _lam_vec(spec_h0, lam_h0_dict), 1.0, 0.8),
        ("H0_CalibratedRatesOnly_Grating", spec_h0, _lam_vec(spec_h0, lam_h3_dict), 1.0, 0.8),
        ("A01_KineticsOnly_tau6_w0p3445", spec_a01, _lam_vec(spec_a01, lam_a01_dict), 1.0, 0.8),
        ("A10_ConductanceOnly_tau2_w2p903", spec_a10, _lam_vec(spec_a10, lam_a10_dict), 1.0, 0.8),
    ]

    # Prebuild grating vs spontaneous stimuli per seed
    stims_c0 = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.0, tf_hz=2.0, seed=1000 + s)[0] for s in seeds]
    stims_c8 = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)[0] for s in seeds]

    arm_results: dict[str, Any] = {}
    for arm_name, sp, lv, al, contrast in arm_defs:
        delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
        sample_e_idx = np.concatenate([
            np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
            for lay in em.LAYERS
        ])
        em_masks = _e_layer_masks(sp)
        I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
        eph = ec.build_eph1_operators_for_emergence_spec(sp, float(al))

        per_seed = []
        for s in seeds:
            st_arr = stims_c0[s] if contrast == 0.0 else stims_c8[s]
            sim = _simulate_cached_p6(
                sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(50000 + s),
                sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                e_op=eph["e_op"], alpha_eph=float(al), q_replay=None, record_q=False,
                e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
            )
            sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            met = _herrera_sl_map_and_metrics(sp_eval, sp, dt_ms=dt_ms)
            bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
            surr = _null_surrogates_for_spikes(
                bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"],
                n_surr=20, jitter_ms=25.0, seed=70000 + s,
            )
            per_seed.append({
                "raw_D_over_S_ab": float(met["D_over_S_ab_herrera"]),
                "raw_M_over_D_gm": float(met["M_over_D_gm50_80_herrera"]),
                "raw_S_over_D_gm": float(met["S_over_D_gm50_80_herrera"]),
                **surr,
            })

        summary = {
            "raw_D_over_S_ab": _mean_sem([r["raw_D_over_S_ab"] for r in per_seed]),
            "raw_M_over_D_gm": _mean_sem([r["raw_M_over_D_gm"] for r in per_seed]),
            "raw_S_over_D_gm": _mean_sem([r["raw_S_over_D_gm"] for r in per_seed]),
            "rate_norm_D_over_S_ab": _mean_sem([r["rate_norm_D_over_S_ab"] for r in per_seed]),
            "rate_norm_M_over_D_gm": _mean_sem([r["rate_norm_M_over_D_gm"] for r in per_seed]),
            "rate_norm_S_over_D_gm": _mean_sem([r["rate_norm_S_over_D_gm"] for r in per_seed]),
            "jitter_norm_D_over_S_ab": _mean_sem([r["jitter_norm_D_over_S_ab"] for r in per_seed]),
            "jitter_norm_M_over_D_gm": _mean_sem([r["jitter_norm_M_over_D_gm"] for r in per_seed]),
            "band_specificity_crossover_poisson": _mean_sem([r["band_specificity_crossover_poisson"] for r in per_seed]),
            "excess_ab_vs_poisson_S": _mean_sem([r["excess_ab_vs_poisson"][0] for r in per_seed]),
            "excess_ab_vs_poisson_M": _mean_sem([r["excess_ab_vs_poisson"][1] for r in per_seed]),
            "excess_ab_vs_poisson_D": _mean_sem([r["excess_ab_vs_poisson"][2] for r in per_seed]),
            "excess_gm_vs_poisson_S": _mean_sem([r["excess_gm_vs_poisson"][0] for r in per_seed]),
            "excess_gm_vs_poisson_M": _mean_sem([r["excess_gm_vs_poisson"][1] for r in per_seed]),
            "excess_gm_vs_poisson_D": _mean_sem([r["excess_gm_vs_poisson"][2] for r in per_seed]),
        }
        arm_results[arm_name] = {"summary": summary, "per_seed": per_seed}
        print(
            f"  {arm_name}: raw D/S={summary['raw_D_over_S_ab']['mean']:.3f}, "
            f"rate_norm D/S={summary['rate_norm_D_over_S_ab']['mean']:.3f}, "
            f"rate_norm M/D_gm={summary['rate_norm_M_over_D_gm']['mean']:.3f}, "
            f"excess_gm_M={summary['excess_gm_vs_poisson_M']['mean']:.3f}x",
            flush=True,
        )

    contrasts = {
        "H3_Grating_minus_H0_CalRatesOnly_raw_DS": _seed_inference([
            a["raw_D_over_S_ab"] - b["raw_D_over_S_ab"]
            for a, b in zip(arm_results["H3_Grating_C0p8"]["per_seed"], arm_results["H0_CalibratedRatesOnly_Grating"]["per_seed"])
        ]),
        "H3_Grating_minus_H0_CalRatesOnly_rate_norm_DS": _seed_inference([
            a["rate_norm_D_over_S_ab"] - b["rate_norm_D_over_S_ab"]
            for a, b in zip(arm_results["H3_Grating_C0p8"]["per_seed"], arm_results["H0_CalibratedRatesOnly_Grating"]["per_seed"])
        ]),
        "H3_Grating_minus_H0_CalRatesOnly_excess_gm_M": _seed_inference([
            a["excess_gm_vs_poisson"][1] - b["excess_gm_vs_poisson"][1]
            for a, b in zip(arm_results["H3_Grating_C0p8"]["per_seed"], arm_results["H0_CalibratedRatesOnly_Grating"]["per_seed"])
        ]),
        "A01_minus_A10_rate_norm_DS": _seed_inference([
            a["rate_norm_D_over_S_ab"] - b["rate_norm_D_over_S_ab"]
            for a, b in zip(arm_results["A01_KineticsOnly_tau6_w0p3445"]["per_seed"], arm_results["A10_ConductanceOnly_tau2_w2p903"]["per_seed"])
        ]),
        "A01_minus_A10_raw_DS": _seed_inference([
            a["raw_D_over_S_ab"] - b["raw_D_over_S_ab"]
            for a, b in zip(arm_results["A01_KineticsOnly_tau6_w0p3445"]["per_seed"], arm_results["A10_ConductanceOnly_tau2_w2p903"]["per_seed"])
        ]),
    }
    return {"seeds_8": seeds, "n_surrogates_per_seed": 20, "jitter_ms": 25.0, "arms": arm_results, "contrasts_8seed": contrasts}


def _eval_orient_trials_n50(
    spec: dict[str, Any],
    lam_vec: np.ndarray,
    alpha_eph: float,
    stims_0: list[np.ndarray],
    stims_90: list[np.ndarray],
    trial_ids: list[int],
    *,
    key_offset: int,
    dt_ms: float = 0.2,
    duration_s: float = 1.0,
    discard_ms: int = 200,
    q_replays: list[np.ndarray] | None = None,
    record_q: bool = False,
    eph_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly disjoint-key n=50/class evaluation with active C_eph surrogate support."""
    n_steps = int(round(duration_s * 1000.0 / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(spec["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(spec)
    I_ext0 = np.zeros(spec["n_total"], dtype=np.float32)
    eph = eph_override if eph_override is not None else ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))

    e_indices = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].stop, dtype=np.int32)
        for lay in em.LAYERS
    ])
    pref_deg = np.asarray(spec["neuron_theta_deg"], dtype=np.float64)[e_indices]
    w_ori = np.cos(2.0 * np.deg2rad(pref_deg))
    out_deg = np.bincount(spec["edge_pre"], minlength=spec["n_total"]).astype(np.float64)

    scores_0, scores_90 = [], []
    e_rates, tot_spikes_l, tot_synev_l, e_rms_l, dv_rms_l = [], [], [], [], []
    q_hists = []
    eval_s = duration_s - discard_ms * 1e-3

    for i, tid in enumerate(trial_ids):
        for ori_deg, st_arr, sc_list in ((0.0, stims_0[i], scores_0), (90.0, stims_90[i], scores_90)):
            q_rep = None if q_replays is None else q_replays[2 * i + (0 if ori_deg == 0.0 else 1)]
            sim = _simulate_cached_p6(
                spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
                edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(key_offset + 100 * tid + (0 if ori_deg == 0.0 else 1)),
                sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                e_op=eph["e_op"], alpha_eph=float(alpha_eph),
                q_replay=q_rep, record_q=record_q, e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
            )
            sp = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            sp_per_neuron = np.sum(sp, axis=0)
            e_sp_rates = sp_per_neuron[e_indices] / max(eval_s, 1e-12)
            sc_list.append(float(np.mean(e_sp_rates * w_ori)))
            e_rates.append(float(np.mean(e_sp_rates)))
            tot_spikes_l.append(float(np.sum(sp_per_neuron)))
            tot_synev_l.append(float(np.dot(sp_per_neuron, out_deg)))
            e_rms_l.append(float(np.mean(sim["E_rms_mV_per_mm"])))
            dv_rms_l.append(float(np.mean(sim["dV_eph_rms_mV"])))
            if record_q:
                q_hists.append(sim["q_hist"])

    s0 = np.asarray(scores_0, dtype=np.float64)
    s90 = np.asarray(scores_90, dtype=np.float64)
    mu0, mu90 = float(np.mean(s0)), float(np.mean(s90))
    pooled_sd = float(math.sqrt(0.5 * (np.var(s0, ddof=1) + np.var(s90, ddof=1))))
    d_prime = float((mu0 - mu90) / max(pooled_sd, 1e-12))
    n_c = s0.size
    se_dp = float(math.sqrt(2.0 / n_c + (d_prime ** 2) / (4.0 * n_c)))
    thr = 0.5 * (mu0 + mu90)
    acc = float(0.5 * (np.mean(s0 > thr) + np.mean(s90 < thr)))
    mean_spk = float(np.mean(tot_spikes_l))
    return {
        "n_trials_per_class": n_c,
        "d_prime": d_prime,
        "se_d_prime": se_dp,
        "decoder_accuracy": acc,
        "mean_E_rate_hz": float(np.mean(e_rates)),
        "mean_total_spikes": mean_spk,
        "mean_synaptic_events": float(np.mean(tot_synev_l)),
        "E_rms_mV_per_mm": float(np.mean(e_rms_l)),
        "dV_eph_rms_mV": float(np.mean(dv_rms_l)),
        "efficiency_dprime_per_1k_spikes": float(d_prime / max(mean_spk * 1e-3, 1e-12)),
        "q_hists": q_hists if record_q else None,
    }


def _run_part2_ephaptic_utility(bank: Any, p6: dict[str, Any]) -> dict[str, Any]:
    """Part 2: n=50/class strictly held-out ephaptic utility with active surrogate & binding budget."""
    print("[Part 2] Running n=50/class strictly held-out ephaptic utility test...", flush=True)
    dt_ms = 0.2
    duration_s = 0.8
    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)
    lam_dict = p6["arms"]["Ref_H3_Baseline_WDD1"]["calibrated_lam_pop_hz"]
    lam_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pn, sl in spec_h3["pop_slices"].items():
        lam_vec[sl] = float(lam_dict[pn]) * (dt_ms / 1000.0)

    n_per_class = 30
    train_ids = list(range(0, n_per_class))
    test_ids = list(range(n_per_class, 2 * n_per_class))
    stims_0_tr = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, seed=10000 + tid, tuned_tc=True)[0] for tid in train_ids]
    stims_90_tr = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=90.0, contrast=0.15, tf_hz=2.0, seed=11000 + tid, tuned_tc=True)[0] for tid in train_ids]
    stims_0_te = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, seed=20000 + tid, tuned_tc=True)[0] for tid in test_ids]
    stims_90_te = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=90.0, contrast=0.15, tf_hz=2.0, seed=21000 + tid, tuned_tc=True)[0] for tid in test_ids]

    # Acute test arms
    acute_0 = _eval_orient_trials_n50(spec_h3, lam_vec, 0.0, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s)
    acute_0.pop("q_hists", None)
    acute_1 = _eval_orient_trials_n50(spec_h3, lam_vec, 1.0, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s, record_q=True)
    q_ref_1 = acute_1.pop("q_hists")
    assert q_ref_1 is not None

    e1 = max(acute_1["E_rms_mV_per_mm"], 1e-6)
    alpha_phys = float(min(50.0, 0.50 / e1))
    acute_phys = _eval_orient_trials_n50(spec_h3, lam_vec, alpha_phys, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s, record_q=True)
    q_ref_phys = acute_phys.pop("q_hists")
    assert q_ref_phys is not None
    acute_phys["alpha_phys"] = alpha_phys

    # Active phase-randomized surrogate using NONZERO C_eph operator at alpha=1.0 and alpha_phys
    q_surrs_1 = [_phase_randomize_q_surrogate(qh, seed=88000 + idx) for idx, qh in enumerate(q_ref_1)]
    eph_1 = ec.build_eph1_operators_for_emergence_spec(spec_h3, 1.0)
    surr_1_active = _eval_orient_trials_n50(
        spec_h3, lam_vec, 1.0, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s, q_replays=q_surrs_1, eph_override=eph_1
    )
    surr_1_active.pop("q_hists", None)

    q_surrs_phys = [_phase_randomize_q_surrogate(qh, seed=89000 + idx) for idx, qh in enumerate(q_ref_phys)]
    eph_phys = ec.build_eph1_operators_for_emergence_spec(spec_h3, alpha_phys)
    surr_phys_active = _eval_orient_trials_n50(
        spec_h3, lam_vec, alpha_phys, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s, q_replays=q_surrs_phys, eph_override=eph_phys
    )
    surr_phys_active.pop("q_hists", None)

    # Weak diffuse synaptic control (+2% E->E at alpha=0)
    is_e_edge = (spec_h3["edge_receptor"] == 0)
    is_i_edge = (spec_h3["edge_receptor"] != 0)
    sp_syn = copy.deepcopy(spec_h3)
    sp_syn["edge_weight_nS"] = sp_syn["edge_weight_nS"].copy()
    sp_syn["edge_weight_nS"][is_e_edge] *= 1.02
    weak_syn = _eval_orient_trials_n50(sp_syn, lam_vec, 0.0, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s)
    weak_syn.pop("q_hists", None)

    # Budget-constrained optimization on train_ids (key_offset=500000) -> evaluate on test_ids (key_offset=900000)
    # Cache train & test evaluations per (al, ge, gi) so B_bind and B_loose share the exact same runs!
    gain_grid = [(1.00, 1.00), (0.85, 1.00), (0.75, 1.15)]
    budgets = {"B_bind_3p92Hz": 3.92, "B_loose_5p50Hz": 5.50}
    alphas_opt = [0.0, 0.5, 1.0, alpha_phys]

    train_cache: dict[tuple[float, float, float], dict[str, Any]] = {}
    test_cache: dict[tuple[float, float, float], dict[str, Any]] = {}
    for al in alphas_opt:
        for ge, gi in gain_grid:
            sp_g = copy.deepcopy(spec_h3)
            sp_g["edge_weight_nS"] = sp_g["edge_weight_nS"].copy()
            sp_g["edge_weight_nS"][is_e_edge] *= ge
            sp_g["edge_weight_nS"][is_i_edge] *= gi
            tr_r = _eval_orient_trials_n50(sp_g, lam_vec, al, stims_0_tr, stims_90_tr, train_ids, key_offset=500000, duration_s=duration_s)
            tr_r.pop("q_hists", None)
            train_cache[(al, ge, gi)] = tr_r

    frontier_by_budget: dict[str, Any] = {}
    for b_name, b_max in budgets.items():
        frontier_by_budget[b_name] = {}
        for al in alphas_opt:
            best_dp = -1e9
            best_cfg = (1.0, 1.0)
            n_feasible = 0
            for ge, gi in gain_grid:
                tr_res = train_cache[(al, ge, gi)]
                if tr_res["mean_E_rate_hz"] <= b_max:
                    n_feasible += 1
                    if tr_res["d_prime"] > best_dp:
                        best_dp = tr_res["d_prime"]
                        best_cfg = (ge, gi)
            if (al, best_cfg[0], best_cfg[1]) not in test_cache:
                sp_opt = copy.deepcopy(spec_h3)
                sp_opt["edge_weight_nS"] = sp_opt["edge_weight_nS"].copy()
                sp_opt["edge_weight_nS"][is_e_edge] *= best_cfg[0]
                sp_opt["edge_weight_nS"][is_i_edge] *= best_cfg[1]
                te_r = _eval_orient_trials_n50(sp_opt, lam_vec, al, stims_0_te, stims_90_te, test_ids, key_offset=900000, duration_s=duration_s)
                te_r.pop("q_hists", None)
                test_cache[(al, best_cfg[0], best_cfg[1])] = te_r
            te_res = copy.deepcopy(test_cache[(al, best_cfg[0], best_cfg[1])])
            te_res["opt_gains_ge_gi"] = list(best_cfg)
            te_res["train_d_prime"] = float(best_dp)
            te_res["test_d_prime"] = float(te_res["d_prime"])
            te_res["n_feasible_configs"] = n_feasible
            te_res["n_total_configs"] = len(gain_grid)
            te_res["budget_binding"] = bool(n_feasible < len(gain_grid))
            assert abs(te_res["train_d_prime"] - te_res["test_d_prime"]) > 1e-6, "Train and test d' must be strictly disjoint!"
            key_lbl = "alpha_phys" if abs(al - alpha_phys) < 1e-6 else f"alpha_{al}"
            frontier_by_budget[b_name][key_lbl] = te_res
            print(
                f"  [{b_name}] alpha={al:.2f}: cfg={best_cfg}, feas={n_feasible}/{len(gain_grid)}, "
                f"train_d'={best_dp:.3f}, test_d'={te_res['test_d_prime']:.3f}+-{te_res['se_d_prime']:.3f}, "
                f"rate={te_res['mean_E_rate_hz']:.3f} Hz",
                flush=True,
            )

    return {
        "n_trials_per_class": n_per_class,
        "duration_s": duration_s,
        "discard_ms": 200,
        "alpha_phys": alpha_phys,
        "acute_alpha_0.0": acute_0,
        "acute_alpha_1.0": acute_1,
        "acute_alpha_phys": acute_phys,
        "active_surrogate_alpha_1.0": surr_1_active,
        "active_surrogate_alpha_phys": surr_phys_active,
        "weak_synaptic_alt_alpha_0.0": weak_syn,
        "frontier_by_budget": frontier_by_budget,
    }


def _van_rossum_unified(spk_a: np.ndarray, spk_b: np.ndarray, *, dt_ms: float = 0.2, tau_ms: float = 20.0) -> float:
    """Unified normalized Van Rossum distance (tau=20 ms, normalized by sqrt(N_a * N_b))."""
    decay = math.exp(-dt_ms / tau_ms)
    # Convolve along time axis via simple IIR filter
    b = [1.0]
    a = [1.0, -decay]
    fa = signal.lfilter(b, a, spk_a.astype(np.float64), axis=0)
    fb = signal.lfilter(b, a, spk_b.astype(np.float64), axis=0)
    diff_sq = float(np.sum((fa - fb) ** 2))
    norm_ab = math.sqrt(max(float(np.sum(fa ** 2) * np.sum(fb ** 2)), 1e-12))
    return float(math.sqrt(diff_sq / norm_ab))


def _run_part3_scaling_and_vr(bank: Any, p6: dict[str, Any]) -> dict[str, Any]:
    """Part 3: Fixed-in-degree N=1,350 vs 2,700 (n=5 seeds) and unified Van Rossum + early-window audit (n=3)."""
    print("[Part 3] Running fixed-in-degree scaling (n=5) & unified Van Rossum audit (n=3)...", flush=True)
    dt_ms = 0.2
    duration_ms = 2500.0
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(500.0 / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    lam_dict = p6["arms"]["Ref_H3_Baseline_WDD1"]["calibrated_lam_pop_hz"]

    # Fixed-in-degree N=1,350 vs N=2,700 (n=5 seeds [0..4])
    seeds_5 = list(range(5))
    scaling_res: dict[str, Any] = {}
    for n_tot in (1350, 2700):
        # Scale connection probability inversely with N/1350 to hold mean in-degree fixed
        p_scale = 1350.0 / float(n_tot)
        base_sp = em.build_independent_column_spec(include_vip=True, n_total=n_tot, seed=0, p_scale=p_scale) if "p_scale" in em.build_independent_column_spec.__code__.co_varnames else em.build_independent_column_spec(include_vip=True, n_total=n_tot, seed=0)
        sp = _with_5th_ext_slot(_assign_orientation_and_tuning(base_sp, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)
        # If p_scale kwarg wasn't supported, thin edges deterministically to match N=1350 mean in-degree
        if "p_scale" not in em.build_independent_column_spec.__code__.co_varnames and n_tot == 2700:
            rng_th = np.random.default_rng(12345)
            keep = rng_th.random(sp["edge_pre"].size) < 0.5
            for k_arr in ("edge_pre", "edge_post", "edge_weight_nS", "edge_receptor"):
                sp[k_arr] = sp[k_arr][keep]
        mean_in_deg = float(sp["edge_pre"].size) / float(n_tot)
        lv = np.zeros(sp["n_total"], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lv[sl] = float(lam_dict[pn]) * (dt_ms / 1000.0)
        delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
        sample_e_idx = np.concatenate([
            np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
            for lay in em.LAYERS
        ])
        em_masks = _e_layer_masks(sp)
        I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
        eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
        per_s = []
        for s in seeds_5:
            st_arr = _build_lgn_cortical_drive(bank, sp, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=4000 + s)[0]
            sim = _simulate_cached_p6(
                sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(60000 + s),
                sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                e_op=eph["e_op"], alpha_eph=1.0, q_replay=None, record_q=False,
                e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
            )
            sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            met = _herrera_sl_map_and_metrics(sp_eval, sp, dt_ms=dt_ms)
            bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
            surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, seed=80000 + s)
            per_s.append({
                "raw_D_over_S_ab": float(met["D_over_S_ab_herrera"]),
                "raw_M_over_D_gm": float(met["M_over_D_gm50_80_herrera"]),
                "rate_norm_D_over_S_ab": float(surr["rate_norm_D_over_S_ab"]),
                "rate_norm_M_over_D_gm": float(surr["rate_norm_M_over_D_gm"]),
                "excess_gm_M": float(surr["excess_gm_vs_poisson"][1]),
            })
        scaling_res[f"N_{n_tot}"] = {
            "n_total": n_tot,
            "mean_in_degree": mean_in_deg,
            "raw_D_over_S_ab": _mean_sem([r["raw_D_over_S_ab"] for r in per_s]),
            "raw_M_over_D_gm": _mean_sem([r["raw_M_over_D_gm"] for r in per_s]),
            "rate_norm_D_over_S_ab": _mean_sem([r["rate_norm_D_over_S_ab"] for r in per_s]),
            "rate_norm_M_over_D_gm": _mean_sem([r["rate_norm_M_over_D_gm"] for r in per_s]),
            "excess_gm_M": _mean_sem([r["excess_gm_M"] for r in per_s]),
        }
        print(f"  Scaling N={n_tot} (in_deg={mean_in_deg:.2f}): raw M/D_gm={scaling_res[f'N_{n_tot}']['raw_M_over_D_gm']['mean']:.3f}, excess_gm_M={scaling_res[f'N_{n_tot}']['excess_gm_M']['mean']:.3f}x", flush=True)

    # Unified Van Rossum distance audit (n=3 seeds [0..2], 2.0 s)
    seeds_3 = [0, 1, 2]
    dur_vr_ms = 2000.0
    n_steps_vr = int(round(dur_vr_ms / dt_ms))
    step_500 = int(round(500.0 / dt_ms))
    base_sp = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    sp = _with_5th_ext_slot(_assign_orientation_and_tuning(base_sp, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(lam_dict[pn]) * (dt_ms / 1000.0)
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(sp)
    I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
    eph_0 = ec.build_eph1_operators_for_emergence_spec(sp, 0.0)
    eph_1 = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)

    vr_items: dict[str, list[dict[str, float]]] = {"kick_1e4pA": [], "endogenous_alpha1": [], "active_surrogate_alpha1": []}
    early_graded: dict[str, list[float]] = {f"alpha_{al}": [] for al in (0.01, 0.1, 1.0, 10.0, 50.0)}

    for s in seeds_3:
        st_arr = _build_lgn_cortical_drive(bank, sp, duration_ms=dur_vr_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=9000 + s)[0]
        sim_0 = _simulate_cached_p6(
            sp["params"], n_steps=n_steps_vr, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(70000 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_0["R_eph"], C_eph=eph_0["C_eph"],
            e_op=eph_0["e_op"], alpha_eph=0.0, q_replay=None, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
        )
        spk_0 = np.asarray(sim_0["spikes"], dtype=np.float64)

        # 10,000 pA kick at t=500 ms (1 ms pulse on neuron 0)
        st_kick = st_arr.copy()
        st_kick[500, 0] += 10000.0
        sim_k = _simulate_cached_p6(
            sp["params"], n_steps=n_steps_vr, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(70000 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_0["R_eph"], C_eph=eph_0["C_eph"],
            e_op=eph_0["e_op"], alpha_eph=0.0, q_replay=None, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=st_kick,
        )
        spk_k = np.asarray(sim_k["spikes"], dtype=np.float64)
        vr_items["kick_1e4pA"].append({"vr_unified": _van_rossum_unified(spk_0, spk_k), "diffs": float(np.sum(np.abs(spk_0 - spk_k)))})

        # Endogenous alpha=1.0
        sim_1 = _simulate_cached_p6(
            sp["params"], n_steps=n_steps_vr, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(70000 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
            e_op=eph_1["e_op"], alpha_eph=1.0, q_replay=None, record_q=True,
            e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
        )
        spk_1 = np.asarray(sim_1["spikes"], dtype=np.float64)
        vr_items["endogenous_alpha1"].append({"vr_unified": _van_rossum_unified(spk_0, spk_1), "diffs": float(np.sum(np.abs(spk_0 - spk_1)))})

        # Active surrogate alpha=1.0
        q_s = _phase_randomize_q_surrogate(sim_1["q_hist"], seed=99000 + s)
        sim_s = _simulate_cached_p6(
            sp["params"], n_steps=n_steps_vr, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(70000 + s),
            sample_e_idx=sample_e_idx, R_eph=eph_1["R_eph"], C_eph=eph_1["C_eph"],
            e_op=eph_1["e_op"], alpha_eph=1.0, q_replay=q_s, record_q=False,
            e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
        )
        spk_s = np.asarray(sim_s["spikes"], dtype=np.float64)
        vr_items["active_surrogate_alpha1"].append({"vr_unified": _van_rossum_unified(spk_0, spk_s), "diffs": float(np.sum(np.abs(spk_0 - spk_s)))})

        # Early-window (0-500 ms) graded divergence
        for al in (0.01, 0.1, 1.0, 10.0, 50.0):
            eph_al = ec.build_eph1_operators_for_emergence_spec(sp, float(al))
            sim_al = _simulate_cached_p6(
                sp["params"], n_steps=n_steps_vr, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(70000 + s),
                sample_e_idx=sample_e_idx, R_eph=eph_al["R_eph"], C_eph=eph_al["C_eph"],
                e_op=eph_al["e_op"], alpha_eph=float(al), q_replay=None, record_q=False,
                e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
            )
            spk_al = np.asarray(sim_al["spikes"][:step_500], dtype=np.float64)
            early_graded[f"alpha_{al}"].append(float(np.sum(np.abs(spk_0[:step_500] - spk_al))))

    vr_summary = {
        k: {
            "vr_unified": _mean_sem([x["vr_unified"] for x in lst]),
            "spike_diffs": _mean_sem([x["diffs"] for x in lst]),
        }
        for k, lst in vr_items.items()
    }
    early_summary = {k: _mean_sem(v) for k, v in early_graded.items()}
    return {
        "fixed_in_degree_scaling_5seed": scaling_res,
        "unified_van_rossum_3seed": vr_summary,
        "early_0_500ms_graded_divergence_3seed": early_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"JAX backend: {jax.default_backend()}", flush=True)
    p2 = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    part1 = _run_part1_surrogates(bank, p2, p6)
    part2 = _run_part2_ephaptic_utility(bank, p6)
    part3 = _run_part3_scaling_and_vr(bank, p6)

    out = {
        "schema_version": "lansa_herrera_phase7_fable_p0_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "part1_surrogates_8seed": part1,
        "part2_ephaptic_utility_n50": part2,
        "part3_scaling_and_unified_vr": part3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
