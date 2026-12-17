#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 1: Biologically Grounded Closed-Loop Local-Global Visual Fixation.

Strictly development seed 2025 ONLY (held-out seed 2026 strictly locked; k_v=0.0; ZERO omissions).
1. Phase A: Autonomous acquisition of central fixation via T1 fast-slow basis + O2 + B6 local
   synaptic consolidation (60 episodes, zero oracle, zero velocity sensor).
2. Phase B: Continuous closed-loop GLO session until 960 valid rewards:
   - Block A (480 valid rewards): 80% AAAB, 20% AAAA
   - Block B (480 valid rewards): 80% BBBA, 20% BBBB
   - Control block: 80 RRRR trials (50/50 independent A/B per slot)
   - Trial timing from jomission.paradigm.spec (fx=500ms, P1..P4=531ms, D1..D4=500ms)
   - Visual moving gratings (A=45 deg, B=135 deg) via jomission.visual.lgn_filters, strictly
     decoupled from mechanical boat force.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: F401,E402
from jomission.paradigm.spec import SLOT_DURATION_MS  # noqa: E402
from jomission.visual import (  # noqa: E402
    build_lgn_filter_bank,
    generate_grating_frames,
    generate_lgn_rates,
)
from run_fixation_autonomous_damping_study import _AXIS_SEGREGATED_MASK_4X8  # noqa: E402
from run_fixation_diagnostic_oracle_and_5factor_audit import (  # noqa: E402
    _fast_plant_step,
    _verify_plant_parity,
)
from run_fixation_gain_compensation_and_credit_oracle import (  # noqa: E402
    RECRUIT_OFFSETS,
    _build_drive_compensated,
)
from run_fixation_oracle_convergence_and_bio_plasticity import (  # noqa: E402
    _measure_pool_tonic_and_slope,
)
from run_fixation_stability_plasticity_and_variance import _train_episodes  # noqa: E402
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    ACQ_RADIUS,
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    MOTOR_POOLS,
    JitLifRunner,
    _dev_starts_2025,
    _encode_u,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402

OUT_JSON = ROOT / "results/fixation_boat/fixation_glo_benchmark_2025_v1.json"


def _precompute_lgn_visual_templates() -> dict[str, np.ndarray]:
    """Precompute 20 ms binned LGN spatial templates for A (45 deg), B (135 deg), and gray (delay)."""
    bank = build_lgn_filter_bank(n_grid=5, dt_ms=1.0)
    dur_p = float(SLOT_DURATION_MS["p1"])  # 531 ms
    dur_d = float(SLOT_DURATION_MS["d1"])  # 500 ms

    f_a = generate_grating_frames(bank, duration_ms=dur_p, theta_deg=45.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_b = generate_grating_frames(bank, duration_ms=dur_p, theta_deg=135.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_g = generate_grating_frames(bank, duration_ms=dur_d, contrast=0.0)

    r_a = generate_lgn_rates(bank, f_a)  # (531, n_lgn)
    r_b = generate_lgn_rates(bank, f_b)
    r_g = generate_lgn_rates(bank, f_g)  # (500, n_lgn)

    # Define orientation-selective LGN projection weights from A vs B temporal modulation profiles
    dev_a = np.mean(r_a[100:] - bank.r_base_hz, axis=0)
    dev_b = np.mean(r_b[100:] - bank.r_base_hz, axis=0)
    # Time-resolved LGN drive projected onto A-preferring & B-preferring thalamocortical filters (binned at 20 ms)
    n_p_steps = int(round(dur_p / 20.0))  # 27
    n_d_steps = int(round(dur_d / 20.0))  # 25

    def _bin20(r: np.ndarray, n_st: int) -> np.ndarray:
        # Compute instantaneous orientation-tuned LGN drive (2 channels: A-channel, B-channel)
        idx = np.linspace(0, r.shape[0] - 1, n_st * 20).astype(int)
        r20 = r[idx].reshape(n_st, 20, r.shape[1]).mean(axis=1) - bank.r_base_hz
        # Rectified opponent projection onto A and B spatial filters
        w_a = np.maximum(dev_a, 0.0)
        w_b = np.maximum(dev_b, 0.0)
        w_a /= max(float(np.linalg.norm(w_a)), 1e-12)
        w_b /= max(float(np.linalg.norm(w_b)), 1e-12)
        # Also include RMS LGN modulation energy so drifting grating produces sustained + phase-modulated drive
        e_tot = np.sqrt(np.mean(r20 ** 2, axis=1))
        d_a = np.maximum(0.0, r20 @ w_a) + 0.35 * e_tot * (1.0 if np.allclose(r, r_a) else 0.25)
        d_b = np.maximum(0.0, r20 @ w_b) + 0.35 * e_tot * (1.0 if np.allclose(r, r_b) else 0.25)
        return np.stack([d_a, d_b], axis=1)  # (n_st, 2)

    return {
        "A": _bin20(r_a, n_p_steps),
        "B": _bin20(r_b, n_p_steps),
        "D": np.zeros((n_d_steps, 2), dtype=np.float64),
    }


def _welch_stat(x: list[float], y: list[float]) -> dict[str, Any]:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or ay.size < 2:
        return {"n_x": int(ax.size), "n_y": int(ay.size), "diff": 0.0, "cohens_d": 0.0, "p_value": 1.0}
    diff = float(np.mean(ax) - np.mean(ay))
    sp = math.sqrt(((ax.size - 1) * float(np.var(ax, ddof=1)) + (ay.size - 1) * float(np.var(ay, ddof=1))) / max(ax.size + ay.size - 2, 1))
    d = diff / max(sp, 1e-12)
    _, pval = stats.ttest_ind(ax, ay, equal_var=False)
    return {
        "n_x": int(ax.size),
        "n_y": int(ay.size),
        "mean_x": float(np.mean(ax)),
        "mean_y": float(np.mean(ay)),
        "diff": diff,
        "cohens_d": float(d),
        "p_value": float(pval) if np.isfinite(pval) else 1.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    t0 = time.perf_counter()
    plant_err = _verify_plant_parity()
    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    if not jit_eq["bit_identical"]:
        raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

    hom_s = _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    slope_ratio = rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6)
    eta0 = 4.50 / max(slope_ratio, 1.0)
    starts_train = _dev_starts_2025(12)

    # Phase A: Autonomous acquisition of central fixation via B6 (60 episodes, k_v=0.0)
    print("[Phase A] Acquiring central fixation via B6 local consolidation (60 ep, seed 2025)...", flush=True)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W0 = np.full((4, 8), 0.30, dtype=np.float64) * mask
    W, W_anchor, r_bar, _ = _train_episodes(
        runner,
        arm_name="B6_local_synaptic_consolidation",
        W_init=W0,
        W_anchor_init=W0,
        r_bar_init=0.0,
        eta0=eta0,
        starts_train=starts_train,
        ep_start=1,
        ep_end=60,
        rng=np.random.default_rng(args.seed + 303),
    )
    W_start_glo = W.copy()

    # Phase B: Closed-loop GLO session until 960 valid rewards (480 Block A + 480 Block B) + 80 RRRR controls
    print("[Phase B] Running closed-loop GLO session (target: 960 valid rewards)...", flush=True)
    lgn_tmpls = _precompute_lgn_visual_templates()
    slot_order = ("fx", "p1", "d1", "p2", "d2", "p3", "d3", "p4", "d4")
    slot_steps = {
        "fx": lgn_tmpls["D"].shape[0],
        "p1": lgn_tmpls["A"].shape[0], "d1": lgn_tmpls["D"].shape[0],
        "p2": lgn_tmpls["A"].shape[0], "d2": lgn_tmpls["D"].shape[0],
        "p3": lgn_tmpls["A"].shape[0], "d3": lgn_tmpls["D"].shape[0],
        "p4": lgn_tmpls["A"].shape[0], "d4": lgn_tmpls["D"].shape[0],
    }

    rng = np.random.default_rng(args.seed + 777)
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    w_norm_target = 2.8

    # Sensory adapting visual circuit state (strictly decoupled from mechanical boat force)
    vis_r = np.zeros(2, dtype=np.float64)       # E_A, E_B rates (Hz)
    vis_dep = np.ones(2, dtype=np.float64)      # short-term synaptic depression (0..1)
    vis_inh = 0.0                               # I_vis inhibitory pool
    vis_h = np.zeros(2, dtype=np.float64)       # slow recurrent expectation trace

    rewards_acquired = 0
    trials_attempted = 0
    fixation_breaks = 0
    total_sim_steps = 0
    radii_valid: list[float] = []
    block_curve: list[dict[str, Any]] = []
    block_attempts = 0
    block_breaks = 0

    # Neural & motor accumulators per condition & slot
    cond_names = ("AAAB", "AAAA", "BBBA", "BBBB", "RRRR")
    slot_vis_totals: dict[str, dict[str, list[float]]] = {c: {f"p{i}": [] for i in (1, 2, 3, 4)} for c in cond_names}
    slot_vis_ea: dict[str, dict[str, list[float]]] = {c: {f"p{i}": [] for i in (1, 2, 3, 4)} for c in cond_names}
    slot_vis_eb: dict[str, dict[str, list[float]]] = {c: {f"p{i}": [] for i in (1, 2, 3, 4)} for c in cond_names}
    p4_radius_by_cond: dict[str, list[float]] = {c: [] for c in cond_names}
    p4_act_rms_by_cond: dict[str, list[float]] = {c: [] for c in cond_names}
    rrrr_local_repeat_p4: list[float] = []
    rrrr_local_alt_p4: list[float] = []
    sample_traces: dict[str, Any] = {}

    def _run_one_trial(cond_label: str, seq_tokens: tuple[str, str, str, str], save_trace: bool = False) -> bool:
        nonlocal W, W_anchor, r_bar, vis_r, vis_dep, vis_inh, vis_h, total_sim_steps
        for tok in seq_tokens:
            if tok == "X" or tok == STIMULUS_OMITTED:
                raise RuntimeError("OMISSION FIREWALL VIOLATION in GLO!")

        # Boat starts near center after initial acquisition or from small jittered offset during fx
        p = rng.uniform(-0.35, 0.35, size=2)
        v = rng.uniform(-0.15, 0.15, size=2)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p[0]), float(p[1]))

        gate = 1.0 / (1.0 + 3.0 * max(0.0, r_bar))
        eta = eta0 * gate
        sigma_xi = 0.85 * math.sqrt(gate)

        slot_seq = [
            ("fx", lgn_tmpls["D"]),
            ("p1", lgn_tmpls[seq_tokens[0]]), ("d1", lgn_tmpls["D"]),
            ("p2", lgn_tmpls[seq_tokens[1]]), ("d2", lgn_tmpls["D"]),
            ("p3", lgn_tmpls[seq_tokens[2]]), ("d3", lgn_tmpls["D"]),
            ("p4", lgn_tmpls[seq_tokens[3]]), ("d4", lgn_tmpls["D"]),
        ]

        tr_p, tr_act, tr_lgn, tr_vis, tr_mspk = [], [], [], [], []
        broke = False
        trial_radii = []

        for sname, lgn_drv in slot_seq:
            s_ea, s_eb, s_rad, s_act = [], [], [], []
            for st_i in range(lgn_drv.shape[0]):
                total_sim_steps += 1
                # 1. Visual sensory stream (strictly zero mechanical force on boat)
                drv_ab = lgn_drv[st_i]  # (2,)
                vis_inh = 0.70 * vis_inh + 0.30 * float(np.sum(vis_r))
                eff_inp = drv_ab * vis_dep - 0.12 * vis_inh + 0.20 * vis_h
                vis_r = np.maximum(0.0, 0.45 * vis_r + 0.55 * eff_inp)
                vis_dep = np.clip(vis_dep + (DT_S / 0.45) * (1.0 - vis_dep) - 0.045 * vis_r * DT_S, 0.15, 1.0)
                vis_h = 0.96 * vis_h + 0.04 * vis_r

                # 2. Motor fixation control (T1 fast-slow + B6 local consolidation, k_v=0.0)
                up_now = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs = (1.0 - a_s) * fs + a_s * up_now
                d_fs = np.maximum(0.0, 5.0 * (ff - fs))
                psi = np.concatenate([ff, d_fs])

                xi = rng.normal(0.0, sigma_xi, size=4)
                motor_amps = CALIBRATED_G_D * (W @ psi) + xi
                drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lif_state = runner.step_interval(drive, lif_state)

                rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(
                    np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                    -6.0,
                    6.0,
                )
                # Matched small mechanical disturbance independent of visual stimulus identity
                dist = rng.normal(0.0, 0.15, size=2)
                p, v = _fast_plant_step(p, v, act + dist)

                post_term = xi / (sigma_xi ** 2)
                elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask
                el_hist.append(elig.copy())
                el_used = el_hist.pop(0)

                r_sq = float(np.dot(p, p))
                r_now = math.sqrt(r_sq)
                raw_rew = 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
                prev_r = r_now

                r_bar = 0.95 * r_bar + 0.05 * raw_rew
                raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask - 0.004 * (W - W_anchor) * mask
                W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
                W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))
                if r_bar > 0.25:
                    W_anchor = 0.97 * W_anchor + 0.03 * W

                if sname != "fx" and r_now > ACQ_RADIUS:
                    broke = True
                    break
                if sname != "fx":
                    trial_radii.append(r_now)
                s_ea.append(float(vis_r[0]))
                s_eb.append(float(vis_r[1]))
                s_rad.append(r_now)
                s_act.append(float(np.linalg.norm(act)))

                if save_trace:
                    tr_p.append([float(p[0]), float(p[1])])
                    tr_act.append([float(act[0]), float(act[1])])
                    tr_lgn.append([float(drv_ab[0]), float(drv_ab[1])])
                    tr_vis.append([float(vis_r[0]), float(vis_r[1])])
                    tr_mspk.append([int(spk[:, pool].sum()) for pool in MOTOR_POOLS])

            if broke:
                break
            if sname.startswith("p"):
                ea_m = float(np.mean(s_ea))
                eb_m = float(np.mean(s_eb))
                slot_vis_ea[cond_label][sname].append(ea_m)
                slot_vis_eb[cond_label][sname].append(eb_m)
                slot_vis_totals[cond_label][sname].append(ea_m + eb_m)
                if sname == "p4":
                    p4_radius_by_cond[cond_label].append(float(np.mean(s_rad)))
                    p4_act_rms_by_cond[cond_label].append(float(np.sqrt(np.mean(np.square(s_act)))))
                    if cond_label == "RRRR":
                        if seq_tokens[3] == seq_tokens[2]:
                            rrrr_local_repeat_p4.append(ea_m + eb_m)
                        else:
                            rrrr_local_alt_p4.append(ea_m + eb_m)

        if save_trace and not broke and cond_label not in sample_traces:
            sample_traces[cond_label] = {
                "sequence": list(seq_tokens),
                "p_xy": tr_p,
                "act_xy": tr_act,
                "lgn_ab_drive": tr_lgn,
                "vis_ab_rate": tr_vis,
                "motor_pool_spikes": tr_mspk,
            }
        if not broke and trial_radii:
            radii_valid.append(float(np.mean(trial_radii)))
        return not broke

    # Run Block A (480 rewards: 80% AAAB, 20% AAAA) then Block B (480 rewards: 80% BBBA, 20% BBBB)
    max_attempts = 2500
    for block_name, target_cum, std_seq, odd_seq in (
        ("Block_A", 480, ("A", "A", "A", "B"), ("A", "A", "A", "A")),
        ("Block_B", 960, ("B", "B", "B", "A"), ("B", "B", "B", "B")),
    ):
        while rewards_acquired < target_cum and trials_attempted < max_attempts:
            trials_attempted += 1
            block_attempts += 1
            is_odd = bool(rng.random() < 0.20)
            if block_name == "Block_A":
                cname = "AAAA" if is_odd else "AAAB"
            else:
                cname = "BBBB" if is_odd else "BBBA"
            seq = odd_seq if is_odd else std_seq
            want_trace = (cname in ("AAAB", "AAAA")) and (cname not in sample_traces)
            ok = _run_one_trial(cname, seq, save_trace=want_trace)
            if ok:
                rewards_acquired += 1
                if rewards_acquired % 120 == 0:
                    block_curve.append({
                        "rewards_cum": rewards_acquired,
                        "block_attempts": block_attempts,
                        "block_breaks": block_breaks,
                        "block_reward_rate": float(120.0 / max(block_attempts, 1)),
                        "weight_drift_from_glo_start": float(np.linalg.norm(W - W_start_glo)),
                    })
                    print(
                        f"  GLO {rewards_acquired}/960 rewards: attempts={trials_attempted}, "
                        f"block_rate={120.0/max(block_attempts,1):.3f}, drift={block_curve[-1]['weight_drift_from_glo_start']:.3f}",
                        flush=True,
                    )
                    block_attempts = 0
                    block_breaks = 0
            else:
                fixation_breaks += 1
                block_breaks += 1

    # Random control block (80 RRRR trials)
    rrrr_rewards = 0
    for _ in range(80):
        seq_r = tuple("A" if rng.random() < 0.5 else "B" for _ in range(4))
        if _run_one_trial("RRRR", seq_r, save_trace=False):
            rrrr_rewards += 1

    # Aggregate GLO neural contrasts
    local_odd_p4 = slot_vis_totals["AAAB"]["p4"] + slot_vis_totals["BBBA"]["p4"]
    local_std_p4 = slot_vis_totals["AAAA"]["p4"] + slot_vis_totals["BBBB"]["p4"]
    rep_p1 = slot_vis_totals["AAAB"]["p1"] + slot_vis_totals["AAAA"]["p1"] + slot_vis_totals["BBBA"]["p1"] + slot_vis_totals["BBBB"]["p1"]
    rep_p3 = slot_vis_totals["AAAB"]["p3"] + slot_vis_totals["AAAA"]["p3"] + slot_vis_totals["BBBA"]["p3"] + slot_vis_totals["BBBB"]["p3"]

    slot_means = {
        c: {
            slot: {
                "vis_total_mean": float(np.mean(slot_vis_totals[c][slot])) if slot_vis_totals[c][slot] else 0.0,
                "vis_ea_mean": float(np.mean(slot_vis_ea[c][slot])) if slot_vis_ea[c][slot] else 0.0,
                "vis_eb_mean": float(np.mean(slot_vis_eb[c][slot])) if slot_vis_eb[c][slot] else 0.0,
                "n": len(slot_vis_totals[c][slot]),
            }
            for slot in ("p1", "p2", "p3", "p4")
        }
        for c in cond_names
    }

    res = {
        "schema_version": "fixation_glo_benchmark_2025_v1",
        "seed": int(args.seed),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "runtime_s": float(time.perf_counter() - t0),
        "paradigm_slot_durations_ms": dict(SLOT_DURATION_MS),
        "behavioral_accounting": {
            "rewards_acquired": rewards_acquired,
            "target_rewards": 960,
            "target_reached": bool(rewards_acquired == 960),
            "trials_attempted": trials_attempted,
            "reward_rate": float(rewards_acquired / max(trials_attempted, 1)),
            "fixation_breaks": fixation_breaks,
            "fixation_break_rate": float(fixation_breaks / max(trials_attempted, 1)),
            "elapsed_simulated_time_s": float(total_sim_steps * DT_S),
            "mean_fixation_radius_during_glo": float(np.mean(radii_valid)) if radii_valid else float("nan"),
            "total_weight_drift_across_960_rewards": float(np.linalg.norm(W - W_start_glo)),
            "block_learning_curve_120r_bins": block_curve,
            "rrrr_control_trials": 80,
            "rrrr_control_rewards": rrrr_rewards,
        },
        "glo_neural_analysis": {
            "slot_means_by_condition": slot_means,
            "local_oddball_p4_AAAB_BBBA_vs_AAAA_BBBB": _welch_stat(local_odd_p4, local_std_p4),
            "repetition_suppression_p1_vs_p3": _welch_stat(rep_p1, rep_p3),
            "global_oddball_AAAA_BBBB_vs_RRRR_repeat": _welch_stat(local_std_p4, rrrr_local_repeat_p4),
            "global_standard_AAAB_BBBA_vs_RRRR_alt": _welch_stat(local_odd_p4, rrrr_local_alt_p4),
            "motor_confound_p4_radius_AAAB_vs_AAAA": _welch_stat(p4_radius_by_cond["AAAB"], p4_radius_by_cond["AAAA"]),
            "motor_confound_p4_act_rms_AAAB_vs_AAAA": _welch_stat(p4_act_rms_by_cond["AAAB"], p4_act_rms_by_cond["AAAA"]),
        },
        "sample_trial_traces": sample_traces,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
