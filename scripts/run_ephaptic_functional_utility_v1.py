#!/usr/bin/env python3
"""Prospective Ephaptic Functional-Utility Lineage (Priority 10 / Section 4).

Tests whether endogenous ephaptic coupling (alpha_eph in {0, 0.25, 0.5, 0.75, 1.0} + alpha_phys)
improves attainable low-contrast (C=0.15) orientation discrimination (0 deg vs 90 deg) under a
matched biological resource budget B (mean_E_rate <= 5.5 Hz): J*(alpha, B) vs J*(0, B),
alongside acute sweep, matched phase-randomized field surrogate, and matched weak diffuse synaptic control.

Runs on GPU JAX (/home/hamm/.venvs/jax/bin/python), outputting:
  results/lansa_divergence/ephaptic_functional_utility_v1.json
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
    _mean_sem,
)
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _calibrate_spontaneous_rates_p6,
    _phase_randomize_q_surrogate,
    _simulate_cached_p6,
    _with_5th_ext_slot,
)
from run_lansa_realizability_audit_and_spiking_transfer import _e_layer_masks  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_divergence" / "ephaptic_functional_utility_v1.json"


def _eval_orient_trials(
    spec: dict[str, Any],
    lam_vec: np.ndarray,
    alpha_eph: float,
    stims_0: list[np.ndarray],
    stims_90: list[np.ndarray],
    seeds: list[int],
    *,
    dt_ms: float = 0.2,
    duration_s: float = 1.0,
    discard_ms: int = 200,
    q_replays: list[np.ndarray] | None = None,
    record_q: bool = False,
) -> dict[str, Any]:
    """Evaluate 0 vs 90 deg low-contrast orientation discrimination (n_seeds x 2 trials)."""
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
    eph = ec.build_eph1_operators_for_emergence_spec(spec, float(alpha_eph))

    # Build excitatory orientation-preference readout vector (cos(2*theta)) on all E neurons
    e_indices = np.concatenate([
        np.arange(spec["pop_slices"][f"{lay}_E"].start, spec["pop_slices"][f"{lay}_E"].stop, dtype=np.int32)
        for lay in em.LAYERS
    ])
    pref_deg = np.asarray(spec["neuron_theta_deg"], dtype=np.float64)[e_indices]
    w_ori = np.cos(2.0 * np.deg2rad(pref_deg))

    # Precompute out-degree per neuron for synaptic-event accounting
    out_deg = np.bincount(spec["edge_pre"], minlength=spec["n_total"]).astype(np.float64)

    scores_0, scores_90 = [], []
    e_rates, tot_spikes_l, tot_synev_l, mean_isyn_l = [], [], [], []
    e_rms_l, dv_rms_l = [], []
    q_hists = []

    eval_s = duration_s - discard_ms * 1e-3
    for i, s in enumerate(seeds):
        for ori_deg, st_arr, sc_list in ((0.0, stims_0[i], scores_0), (90.0, stims_90[i], scores_90)):
            q_rep = None if q_replays is None else q_replays[2 * i + (0 if ori_deg == 0.0 else 1)]
            sim = _simulate_cached_p6(
                spec["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
                edge_weight_nS=spec["edge_weight_nS"], edge_receptor=spec["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=spec["receptor_reversal_mV"], receptor_tau_ms=tuple(spec["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=spec["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(spec["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(42000 + 100 * s + (0 if ori_deg == 0.0 else 1)),
                sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                e_op=eph["e_op"], alpha_eph=float(alpha_eph if q_rep is None else 1.0),
                q_replay=q_rep, record_q=record_q, e_layer_masks=em_masks, I_stim_1ms_pA=st_arr,
            )
            sp = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            sp_per_neuron = np.sum(sp, axis=0)
            e_sp_rates = sp_per_neuron[e_indices] / max(eval_s, 1e-12)
            sc_list.append(float(np.mean(e_sp_rates * w_ori)))
            e_rates.append(float(np.mean(e_sp_rates)))
            tot_spikes_l.append(float(np.sum(sp_per_neuron)))
            tot_synev_l.append(float(np.dot(sp_per_neuron, out_deg)))
            mean_isyn_l.append(float(np.mean(sim["abs_I_syn_tot_1ms_pA"][discard_ms:])))
            e_rms_l.append(float(np.mean(sim["E_rms_mV_per_mm"])))
            dv_rms_l.append(float(np.mean(sim["dV_eph_rms_mV"])))
            if record_q:
                q_hists.append(sim["q_hist"])

    s0 = np.asarray(scores_0, dtype=np.float64)
    s90 = np.asarray(scores_90, dtype=np.float64)
    mu0, mu90 = float(np.mean(s0)), float(np.mean(s90))
    pooled_sd = float(math.sqrt(0.5 * (np.var(s0, ddof=1) + np.var(s90, ddof=1)))) if s0.size > 1 else 1e-12
    d_prime = float((mu0 - mu90) / max(pooled_sd, 1e-12))
    thr = 0.5 * (mu0 + mu90)
    acc = float(0.5 * (np.mean(s0 > thr) + np.mean(s90 < thr)))
    mean_spk = float(np.mean(tot_spikes_l))
    mean_synev = float(np.mean(tot_synev_l))

    return {
        "d_prime": d_prime,
        "decoder_accuracy": acc,
        "mean_E_rate_hz": float(np.mean(e_rates)),
        "mean_total_spikes": mean_spk,
        "mean_synaptic_events": mean_synev,
        "mean_abs_I_syn_pA": float(np.mean(mean_isyn_l)),
        "E_rms_mV_per_mm": float(np.mean(e_rms_l)),
        "dV_eph_rms_mV": float(np.mean(dv_rms_l)),
        "efficiency_dprime_per_1k_spikes": float(d_prime / max(mean_spk * 1e-3, 1e-12)),
        "efficiency_dprime_per_1M_synev": float(d_prime / max(mean_synev * 1e-6, 1e-12)),
        "q_hists": q_hists if record_q else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"JAX backend: {jax.default_backend()}", flush=True)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    dt_ms = 0.2
    duration_s = 1.0
    seeds = list(range(5))  # n = 5 seeds [0..4]

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3_4slot = _assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True)
    spec_h3 = _with_5th_ext_slot(spec_h3_4slot, tau_ext_ms=2.0)

    cal_h3 = _calibrate_spontaneous_rates_p6(spec_h3, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
    lam_h3_vec = np.zeros(spec_h3["n_total"], dtype=np.float64)
    for pname, sl in spec_h3["pop_slices"].items():
        lam_h3_vec[sl] = float(cal_h3["lam_pop_hz"][pname]) * (dt_ms / 1000.0)

    # Low-contrast (C=0.15) orientation discrimination stimuli (0 vs 90 deg)
    stims_0_train = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, seed=32000 + s, tuned_tc=True)[0]
        for s in seeds
    ]
    stims_90_train = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=90.0, contrast=0.15, tf_hz=2.0, seed=32500 + s, tuned_tc=True)[0]
        for s in seeds
    ]
    stims_0_test = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=0.0, contrast=0.15, tf_hz=2.0, seed=33000 + s, tuned_tc=True)[0]
        for s in seeds
    ]
    stims_90_test = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_s * 1000.0, theta_deg=90.0, contrast=0.15, tf_hz=2.0, seed=33500 + s, tuned_tc=True)[0]
        for s in seeds
    ]

    # 1. Acute ephaptic ablation & graded sweep on fixed H3
    print("[1] Acute ephaptic sweep across alpha in {0, 0.25, 0.5, 0.75, 1.0}...", flush=True)
    acute_sweep: dict[str, Any] = {}
    q_ref_1 = None
    for al in (0.0, 0.25, 0.5, 0.75, 1.0):
        res_al = _eval_orient_trials(
            spec_h3, lam_h3_vec, al, stims_0_test, stims_90_test, seeds, record_q=(al == 1.0)
        )
        if al == 1.0:
            q_ref_1 = res_al.pop("q_hists")
        else:
            res_al.pop("q_hists", None)
        acute_sweep[f"alpha_{al}"] = res_al
        print(
            f"  acute alpha={al:.2f}: d'={res_al['d_prime']:.3f}, acc={res_al['decoder_accuracy']:.3f}, "
            f"E_rms={res_al['E_rms_mV_per_mm']:.4f} mV/mm, rate={res_al['mean_E_rate_hz']:.2f} Hz",
            flush=True,
        )

    # Physiologically calibrated field reference (~0.5 mV/mm)
    e1 = max(acute_sweep["alpha_1.0"]["E_rms_mV_per_mm"], 1e-6)
    alpha_phys = float(min(50.0, 0.50 / e1))
    res_phys = _eval_orient_trials(spec_h3, lam_h3_vec, alpha_phys, stims_0_test, stims_90_test, seeds)
    res_phys.pop("q_hists", None)
    res_phys["alpha_phys"] = alpha_phys
    print(f"  acute alpha_phys={alpha_phys:.2f} (target ~0.5 mV/mm): d'={res_phys['d_prime']:.3f}, E_rms={res_phys['E_rms_mV_per_mm']:.4f} mV/mm", flush=True)

    # 2. Independent budget-constrained optimization J*(alpha, B) at each alpha in {0, 0.25, 0.5, 0.75, 1.0}
    print("[2] Independent budget-constrained optimization (mean_E_rate <= 5.5 Hz)...", flush=True)
    is_e_edge = (spec_h3["edge_receptor"] == 0)
    is_i_edge = (spec_h3["edge_receptor"] != 0)
    gain_grid = [(1.00, 1.00), (0.85, 1.00), (1.15, 1.00), (1.00, 0.85), (1.00, 1.15)]
    budget_rate_max = 5.5

    opt_frontier: dict[str, Any] = {}
    for al in (0.0, 0.25, 0.5, 0.75, 1.0):
        best_dp = -1e9
        best_cfg = (1.0, 1.0)
        best_train = None
        for ge, gi in gain_grid:
            sp_g = copy.deepcopy(spec_h3)
            sp_g["edge_weight_nS"] = sp_g["edge_weight_nS"].copy()
            sp_g["edge_weight_nS"][is_e_edge] *= ge
            sp_g["edge_weight_nS"][is_i_edge] *= gi
            tr_res = _eval_orient_trials(sp_g, lam_h3_vec, al, stims_0_train, stims_90_train, seeds)
            if tr_res["mean_E_rate_hz"] <= budget_rate_max and tr_res["d_prime"] > best_dp:
                best_dp = tr_res["d_prime"]
                best_cfg = (ge, gi)
                best_train = tr_res
        # Evaluate best_cfg on held-out test trials
        sp_opt = copy.deepcopy(spec_h3)
        sp_opt["edge_weight_nS"] = sp_opt["edge_weight_nS"].copy()
        sp_opt["edge_weight_nS"][is_e_edge] *= best_cfg[0]
        sp_opt["edge_weight_nS"][is_i_edge] *= best_cfg[1]
        te_res = _eval_orient_trials(sp_opt, lam_h3_vec, al, stims_0_test, stims_90_test, seeds)
        te_res.pop("q_hists", None)
        te_res["opt_gains_ge_gi"] = list(best_cfg)
        te_res["train_d_prime"] = float(best_dp)
        opt_frontier[f"alpha_{al}"] = te_res
        print(
            f"  opt J*(alpha={al:.2f}, B): gains={best_cfg}, test_d'={te_res['d_prime']:.3f}, "
            f"acc={te_res['decoder_accuracy']:.3f}, rate={te_res['mean_E_rate_hz']:.2f} Hz, eff={te_res['efficiency_dprime_per_1k_spikes']:.4f}",
            flush=True,
        )

    # 3. Matched unstructured perturbation control (phase-randomized q_surrogate at alpha=0)
    assert q_ref_1 is not None
    q_surrs = [_phase_randomize_q_surrogate(qh, seed=88000 + idx) for idx, qh in enumerate(q_ref_1)]
    surr_res = _eval_orient_trials(
        spec_h3, lam_h3_vec, 0.0, stims_0_test, stims_90_test, seeds, q_replays=q_surrs
    )
    surr_res.pop("q_hists", None)

    # 4. Matched weak diffuse synaptic alternative (add tiny uniform E->E diffuse weight matching ephaptic RMS without field)
    sp_syn = copy.deepcopy(spec_h3)
    sp_syn["edge_weight_nS"] = sp_syn["edge_weight_nS"].copy()
    sp_syn["edge_weight_nS"][is_e_edge] *= 1.02  # weak 2% global recurrent synaptic boost at alpha=0
    syn_res = _eval_orient_trials(sp_syn, lam_h3_vec, 0.0, stims_0_test, stims_90_test, seeds)
    syn_res.pop("q_hists", None)

    j0 = opt_frontier["alpha_0.0"]["d_prime"]
    delta_j_star = {
        f"alpha_{al}": float(opt_frontier[f"alpha_{al}"]["d_prime"] - j0)
        for al in (0.25, 0.5, 0.75, 1.0)
    }

    out = {
        "schema_version": "ephaptic_functional_utility_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "seeds": seeds,
        "task": "low_contrast_C0.15_0_vs_90_deg_orientation_discrimination",
        "budget_constraint": {"max_mean_E_rate_hz": budget_rate_max},
        "acute_sweep": acute_sweep,
        "acute_alpha_phys_0p5mVmm": res_phys,
        "independent_opt_J_star_frontier": opt_frontier,
        "delta_J_star_vs_alpha0": delta_j_star,
        "matched_unstructured_surrogate_control": surr_res,
        "matched_weak_synaptic_alternative": syn_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
