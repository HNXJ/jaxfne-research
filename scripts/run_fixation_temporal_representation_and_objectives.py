#!/usr/bin/env python3
"""Fixation Phase 2 (seed 2025 ONLY; k_v=0.0; seed 2026 strictly locked):
1. Biological temporal velocity representations from position-only 4-ch u_p(t) (T0..T3)
   + constructive fast-slow synaptic filter control on JitLifRunner at k_v=0.0
2. Valley-free shaped objectives (O1..O3) on 5x5 (w_p, w_d) plane separating objective misalignment
   from credit-assignment failure
3. Small 3-arm discriminating local biological readout learning test (B0..B2, ZERO oracle, ZERO velocity sensor)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_autonomous_damping_study import (  # noqa: E402
    _AXIS_SEGREGATED_MASK_4X8,
    _u_vec_8,
)
from run_fixation_diagnostic_oracle_and_5factor_audit import (  # noqa: E402
    _fast_plant_step,
    _make_grid_W,
    _spearman,
    _verify_plant_parity,
)
from run_fixation_gain_compensation_and_credit_oracle import (  # noqa: E402
    RECRUIT_OFFSETS,
    _build_drive_compensated,
)
from run_fixation_oracle_convergence_and_bio_plasticity import (  # noqa: E402
    _measure_pool_tonic_and_slope,
)
from run_fixation_stage1_dev_qualification import (  # noqa: E402
    ACQ_RADIUS,
    ACTIVE_STEPS,
    BETA,
    CALIBRATED_G_D,
    DT_S,
    F0_DECODER,
    ITI_STEPS,
    MOTOR_POOLS,
    N,
    JitLifRunner,
    _dev_starts_2025,
    _encode_u,
    _motor_rates,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_timescale_factorial import QU, QV, QX  # noqa: E402

OUT_JSON = ROOT / "results/fixation_boat/stage1_temporal_representation_and_objectives_2025.json"


def _fit_ridge_r2(
    feats: list[tuple[int, np.ndarray]],
    targets: list[tuple[int, np.ndarray]],
    lam: float = 1e-2,
) -> float:
    X_tr = np.asarray([f for s, f in feats if s < 10], dtype=np.float64)
    Y_tr = np.asarray([y for s, y in targets if s < 10], dtype=np.float64)
    X_te = np.asarray([f for s, f in feats if s >= 10], dtype=np.float64)
    Y_te = np.asarray([y for s, y in targets if s >= 10], dtype=np.float64)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr_n = (X_tr - mu_x) / sd_x
    Xte_n = (X_te - mu_x) / sd_x
    d = Xtr_n.shape[1]
    B = np.linalg.solve(Xtr_n.T @ Xtr_n + lam * np.eye(d), Xtr_n.T @ Y_tr)
    pred = Xte_n @ B
    ss_res = float(np.sum((Y_te - pred) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _eval_fast_slow_controller(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    starts: list[np.ndarray],
    n_intervals: int,
    pool_offsets: np.ndarray,
    tau_fast: float = 0.020,
    tau_slow: float = 0.100,
    gain_diff: float = 5.0,
) -> dict[str, float]:
    """Evaluate a position-only fast-slow synaptic filter controller on JitLifRunner at k_v=0."""
    a_f = DT_S / tau_fast
    a_s = DT_S / tau_slow
    n_s = len(starts)
    j_vals, o2_vals, o3_vals, occs = [], [], [], []
    n_acq, n_sust = 0, 0

    for p0 in starts:
        p = np.asarray(p0, dtype=np.float64).copy()
        v = np.zeros(2, dtype=np.float64)
        lif_state = None
        f_fast = _encode_u(p, case="case2", available=True).copy()
        f_slow = f_fast.copy()
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt, n_comp, in_fix = 0, 0, 0, 0
        ever_acq = False
        j_ep, o2_ep, o3_ep = 0.0, 0.0, 0.0
        prev_r = math.hypot(float(p[0]), float(p[1]))
        prev_v_lyap = 0.5 * float(np.dot(p, p))

        for _ in range(n_intervals):
            avail = trial_state != "ITI"
            up_now = _encode_u(p, case="case2", available=avail)
            f_fast = (1.0 - a_f) * f_fast + a_f * up_now
            f_slow = (1.0 - a_s) * f_slow + a_s * up_now
            # Biophysical fast-slow difference basis (positive rectified transient, zero velocity sensor!)
            d_fs = np.maximum(0.0, gain_diff * (f_fast - f_slow)) if avail else np.zeros(4, dtype=np.float64)
            psi = np.concatenate([f_fast if avail else np.zeros(4, dtype=np.float64), d_fs])
            motor_amps = CALIBRATED_G_D * (W @ psi)
            drive = _build_drive_compensated(motor_amps, p, avail, pool_offsets=pool_offsets, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
            p, v = _fast_plant_step(p, v, act)

            r_sq = float(np.dot(p, p))
            r_now = math.sqrt(r_sq)
            j_ep += DT_S * (QX * r_sq + QV * float(np.dot(v, v)) + QU * float(np.dot(act, act)))
            o2_ep += 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
            v_lyap = 0.5 * r_sq + 0.5 * 0.15 * float(np.dot(v, v))
            o3_ep += ((prev_v_lyap - v_lyap) / DT_S) / 5.0 + (1.5 if r_now <= ACQ_RADIUS else 0.0)
            prev_r = r_now
            prev_v_lyap = v_lyap

            if r_now <= ACQ_RADIUS:
                in_fix += 1
            if trial_state == "ACQUISITION":
                if r_now <= ACQ_RADIUS:
                    ever_acq = True
                    trial_state = "ACTIVE"
                    act_cnt = 1
            elif trial_state == "ACTIVE":
                if r_now > ACQ_RADIUS:
                    trial_state = "ACQUISITION"
                    act_cnt = 0
                else:
                    act_cnt += 1
                    if act_cnt >= ACTIVE_STEPS:
                        n_comp += 1
                        trial_state = "ITI"
                        iti_cnt = 0
            else:
                iti_cnt += 1
                if iti_cnt >= ITI_STEPS:
                    trial_state = "ACQUISITION"

        n_acq += int(ever_acq)
        n_sust += int(n_comp >= 1)
        j_vals.append(j_ep)
        o2_vals.append(o2_ep / float(n_intervals))
        o3_vals.append(o3_ep / float(n_intervals))
        occs.append(float(in_fix / max(n_intervals, 1)))

    return {
        "normative_J_mean": float(np.mean(j_vals)),
        "shaped_O2_mean": float(np.mean(o2_vals)),
        "lyap_dwell_O3_mean": float(np.mean(o3_vals)),
        "acquisition_rate": float(n_acq / n_s),
        "sustained_fixation_rate": float(n_sust / n_s),
        "mean_occupancy": float(np.mean(occs)),
    }


def _part1_temporal_representations(runner: JitLifRunner, seed: int) -> dict[str, Any]:
    """Compare T0..T3 velocity & position decoding from position-only 4-ch u_p(t), plus T1 control."""
    starts_20 = _dev_starts_2025(n_starts=20, radius=5.0)
    rng = np.random.default_rng(seed + 1100)
    W_pos = _make_grid_W(0.80, 0.0)

    # T1 parameters
    af, a_s = DT_S / 0.020, DT_S / 0.100
    # T2 adaptive LIF relay bank (4 adapting + 4 non-adapting channels)
    a_adapt = DT_S / 0.120
    # T3 heterogeneous recurrent LIF reservoir (100 neurons, tau_s in {10, 40, 120} ms)
    n_res = 100
    tau_res = np.array([0.010] * 34 + [0.040] * 33 + [0.120] * 33, dtype=np.float64)
    a_res = DT_S / tau_res
    W_res_in = rng.normal(0.0, 0.6, size=(n_res, 4))
    W_res_rec = rng.normal(0.0, 0.25 / math.sqrt(n_res), size=(n_res, n_res))
    np.fill_diagonal(W_res_rec, 0.0)

    f_t0, f_t1, f_t2, f_t3 = [], [], [], []
    v_tgts, p_tgts = [], []

    for s_idx, p0 in enumerate(starts_20):
        p = np.asarray(p0, dtype=np.float64).copy()
        v = rng.uniform(-2.0, 2.0, size=2)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        w_ad = np.zeros(4, dtype=np.float64)
        res_state = np.zeros(n_res, dtype=np.float64)

        for t_idx in range(150):
            up_now = _encode_u(p, case="case2", available=True)
            # T1: fast-slow synaptic filters
            ff = (1.0 - af) * ff + af * up_now
            fs = (1.0 - a_s) * fs + a_s * up_now
            # T2: adaptive LIF-like relay (current minus slow adaptation current, rectified)
            r_nonad = np.maximum(0.0, up_now - 0.1)
            r_adapt = np.maximum(0.0, up_now - 0.75 * w_ad)
            w_ad = (1.0 - a_adapt) * w_ad + a_adapt * r_adapt
            # T3: heterogeneous recurrent rate/LIF reservoir
            pre_drive = W_res_in @ up_now + W_res_rec @ np.tanh(res_state)
            res_state = (1.0 - a_res) * res_state + a_res * np.maximum(0.0, pre_drive)

            # T0: 100-neuron LIF driven by position-only W_pos
            u8 = _u_vec_8(p, v, available=True)
            motor_amps = CALIBRATED_G_D * (W_pos @ u8) + rng.normal(0.0, 0.4, size=4)
            drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            r_lif = spk.sum(axis=0).astype(np.float64) / (5.0 * DT_S)

            if t_idx >= 10:
                f_t0.append((s_idx, r_lif))
                f_t1.append((s_idx, np.concatenate([ff, fs])))
                f_t2.append((s_idx, np.concatenate([r_nonad, r_adapt])))
                f_t3.append((s_idx, res_state.copy()))
                v_tgts.append((s_idx, v.copy()))
                p_tgts.append((s_idx, p.copy()))

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
            p, v = _fast_plant_step(p, v, act)

    decoding = {}
    for name, feats in (
        ("T0_memoryless_LIF", f_t0),
        ("T1_fast_slow_syn_filters", f_t1),
        ("T2_adaptive_LIF_relay", f_t2),
        ("T3_heterog_recurrent_LIF", f_t3),
    ):
        decoding[name] = {
            "R2_v_test": _fit_ridge_r2(feats, v_tgts),
            "R2_p_test": _fit_ridge_r2(feats, p_tgts),
            "n_features": int(feats[0][1].shape[0]),
        }

    # Constructive controllability of T1 fast-slow synaptic filter controller on JitLifRunner at k_v = 0.0
    W_t1_ctrl = _make_grid_W(1.05, 0.65)
    t1_ctrl = _eval_fast_slow_controller(
        runner, W=W_t1_ctrl, starts=starts_20, n_intervals=400, pool_offsets=RECRUIT_OFFSETS
    )
    return {
        "decoding_from_position_only": decoding,
        "constructive_T1_fast_slow_control_kv0": t1_ctrl,
    }


def _part2_valley_free_objectives(runner: JitLifRunner) -> dict[str, Any]:
    starts_8 = _dev_starts_2025(n_starts=8, radius=5.0)
    wp_grid = [0.0, 0.35, 0.70, 1.05, 1.40]
    wd_grid = [0.0, 0.30, 0.65, 1.00, 1.35]
    cells = []
    for wp in wp_grid:
        for wd in wd_grid:
            W = _make_grid_W(wp, wd)
            ev = _eval_fast_slow_controller(
                runner, W=W, starts=starts_8, n_intervals=180, pool_offsets=RECRUIT_OFFSETS
            )
            cells.append({"w_p": wp, "w_d": wd, **ev})

    sust = [c["sustained_fixation_rate"] for c in cells]
    o1 = [c["normative_J_mean"] for c in cells]
    o2 = [c["shaped_O2_mean"] for c in cells]
    o3 = [c["lyap_dwell_O3_mean"] for c in cells]
    zero_c = next(c for c in cells if c["w_p"] == 0.0 and c["w_d"] == 0.0)
    ridge_c = [c for c in cells if c["w_p"] >= 0.70 and c["w_d"] == 0.0]
    basin_c = [c for c in cells if c["w_p"] >= 0.70 and c["w_d"] >= 0.65]

    return {
        "wp_grid": wp_grid,
        "wd_grid": wd_grid,
        "spearman_O1_J_vs_sust": _spearman(o1, sust),
        "spearman_O2_shaped_vs_sust": _spearman(o2, sust),
        "spearman_O3_lyap_dwell_vs_sust": _spearman(o3, sust),
        "zero_gain_cell": zero_c,
        "ridge_mean_O2": float(np.mean([c["shaped_O2_mean"] for c in ridge_c])),
        "basin_mean_O2": float(np.mean([c["shaped_O2_mean"] for c in basin_c])),
        "valley_eliminated_O2": bool(float(np.mean([c["shaped_O2_mean"] for c in basin_c])) > zero_c["shaped_O2_mean"] and float(np.mean([c["shaped_O2_mean"] for c in ridge_c])) > zero_c["shaped_O2_mean"]),
        "grid_cells": cells,
    }


def _run_discriminating_bio_arm(
    runner: JitLifRunner,
    *,
    arm_name: str,
    use_shaped_obj: bool,
    use_node_pert: bool,
    slope_ratio: float,
    tonic_rec_hz: float,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    seed: int = 2025,
    n_episodes: int = 60,
) -> dict[str, Any]:
    """Strictly local biological learning on fast-slow position-only basis (ZERO oracle, ZERO velocity sensor)."""
    rng = np.random.default_rng(seed + 303)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = np.full((4, 8), 0.30, dtype=np.float64) * mask
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    eta = 4.50 / max(slope_ratio, 1.0)
    sigma_xi0 = 0.85
    w_norm_target = 2.8
    r_bar = 0.0
    rate_bar = np.full(4, tonic_rec_hz, dtype=np.float64)
    eval_ep40: dict[str, Any] = {}

    for ep in range(1, n_episodes + 1):
        p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
        v = rng.uniform(-2.0, 2.0, size=2)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p[0]), float(p[1]))
        prev_v_lyap = 0.5 * float(np.dot(p, p)) + 0.5 * 0.15 * float(np.dot(v, v))

        for _ in range(150):
            up_now = _encode_u(p, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs = (1.0 - a_s) * fs + a_s * up_now
            d_fs = np.maximum(0.0, 5.0 * (ff - fs))
            psi = np.concatenate([ff, d_fs])

            xi = rng.normal(0.0, sigma_xi0, size=4)
            motor_amps = CALIBRATED_G_D * (W @ psi) + xi
            drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
            p, v = _fast_plant_step(p, v, act)

            rates_post = _motor_rates(spk)
            rate_bar = 0.90 * rate_bar + 0.10 * rates_post
            post_term = (xi / (sigma_xi0 ** 2)) if use_node_pert else ((rates_post - rate_bar) / 15.0)
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)

            r_sq = float(np.dot(p, p))
            r_now = math.sqrt(r_sq)
            if use_shaped_obj:
                raw_rew = 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
            else:
                v_lyap = 0.5 * r_sq + 0.5 * 0.15 * float(np.dot(v, v))
                raw_rew = ((prev_v_lyap - v_lyap) / DT_S) / 5.0
                prev_v_lyap = v_lyap
            prev_r = r_now

            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))

        if ep == 40:
            eval_ep40 = _eval_fast_slow_controller(runner, W=W, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)

    eval_ep60 = _eval_fast_slow_controller(runner, W=W, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)
    return {
        "arm_name": arm_name,
        "use_shaped_obj": use_shaped_obj,
        "use_node_pert": use_node_pert,
        "ep40_eval": eval_ep40,
        "ep60_eval": eval_ep60,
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

    print("[Part 1] Evaluating temporal representations T0..T3 & constructive T1 control...", flush=True)
    part1 = _part1_temporal_representations(runner, seed=args.seed)
    for k, v in part1["decoding_from_position_only"].items():
        print(f"  {k}: R2_v={v['R2_v_test']:.3f}, R2_p={v['R2_p_test']:.3f}", flush=True)
    print(f"  T1 constructive sust={part1['constructive_T1_fast_slow_control_kv0']['sustained_fixation_rate']:.2f}", flush=True)

    print("[Part 2] Evaluating valley-free objectives (O1..O3) on 5x5 grid...", flush=True)
    part2 = _part2_valley_free_objectives(runner)
    print(f"  rho(O1,sust)={part2['spearman_O1_J_vs_sust']:.3f}, rho(O2,sust)={part2['spearman_O2_shaped_vs_sust']:.3f}, rho(O3,sust)={part2['spearman_O3_lyap_dwell_vs_sust']:.3f}, valley_elim={part2['valley_eliminated_O2']}", flush=True)

    print("[Part 3] Running 3-arm discriminating biological readout learning test (B0..B2)...", flush=True)
    hom_s = _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    slope_ratio = rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6)
    tonic_rec = rec_st["tonic_rate_hz"]
    starts_train = _dev_starts_2025(12)
    starts_eval = _dev_starts_2025(n_starts=20, radius=5.0)
    part3 = {}
    for arm_name, sh_obj, np_rule in (
        ("B0_legacy_obj_fast_slow", False, False),
        ("B1_shaped_obj_fast_slow", True, False),
        ("B2_shaped_obj_local_node_pert", True, True),
    ):
        part3[arm_name] = _run_discriminating_bio_arm(
            runner,
            arm_name=arm_name,
            use_shaped_obj=sh_obj,
            use_node_pert=np_rule,
            slope_ratio=slope_ratio,
            tonic_rec_hz=tonic_rec,
            starts_train=starts_train,
            starts_eval=starts_eval,
            seed=args.seed,
            n_episodes=60,
        )
        e60 = part3[arm_name]["ep60_eval"]
        print(f"  {arm_name}: ep60 sust={e60['sustained_fixation_rate']:.2f}, acq={e60['acquisition_rate']:.2f}, J={e60['normative_J_mean']:.1f}, O2={e60['shaped_O2_mean']:.2f}", flush=True)

    res = {
        "schema_version": "fixation_temporal_representation_and_objectives_2025_v1",
        "seed": int(args.seed),
        "held_out_seed_2026_untouched": True,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "runtime_s": float(time.perf_counter() - t0),
        "part1_temporal_representations": part1,
        "part2_valley_free_objectives": part2,
        "part3_discriminating_bio_readout_arms": part3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
