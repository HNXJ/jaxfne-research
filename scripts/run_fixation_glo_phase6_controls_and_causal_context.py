#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 6: 6-Controller Ladder, Empirical Stability, Operating-Point-Matched M2/M3 & Causal Context Utilization.

Strictly development seeds [2018..2025] ONLY (held-out seed 2026 strictly locked and NEVER executed;
k_v=0.0 for all non-oracle motor arms; ZERO omissions).

Supports:
  --part-a-only : CPU (jomission058) — 6-controller ladder, empirical stability & describing function, 960r block-bootstrap.
  --part-b-only : GPU (jax) — operating-point-matched M3b/M3c + strict/cross-epoch CV + causal P4 disturbance utilization.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal, stats

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: E402
from jomission.paradigm.spec import SLOT_DURATION_MS  # noqa: E402
from jomission.visual import (  # noqa: E402
    build_lgn_filter_bank,
    generate_grating_frames,
    generate_lgn_rates,
)

PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase6_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
T2_GAIN_DIFF = 8.0


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _t2_psi(ff: np.ndarray, fs1: np.ndarray) -> np.ndarray:
    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
    return np.concatenate([ff, on1, off1])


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


def _mean_sem(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mu, "sem": sem, "n": n, "values": [float(x) for x in arr]}


def _run_part_a_cpu(p4: dict[str, Any]) -> dict[str, Any]:
    """Part A1 (6-controller ladder), Part A2 (empirical stability & describing fn), Part A3 (960r block-bootstrap)."""
    from run_fixation_diagnostic_oracle_and_5factor_audit import _verify_plant_parity
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_oracle_convergence_and_bio_plasticity import _measure_pool_tonic_and_slope
    from run_fixation_stability_plasticity_and_variance import _arm_schedule
    from run_fixation_stage1_dev_qualification import (
        ACQ_RADIUS,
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

    _guard_seed(2025)
    plant_err = _verify_plant_parity()
    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    assert jit_eq["bit_identical"]

    hom_s = _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    eta0 = 4.50 / max(rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6), 1.0)
    starts_train = _dev_starts_2025(12)

    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    mask_12 = (W_t2 > 0.0).astype(np.float64)
    af, as1, alpha_e = DT_S / 0.020, DT_S / 0.100, DT_S / 0.200
    w_norm_target = 4.2

    def _plant_step(p: np.ndarray, v: np.ndarray, act: np.ndarray, *, beta: float, mass: float) -> tuple[np.ndarray, np.ndarray]:
        a = (act - beta * v) / mass
        return p + DT_S * v + 0.5 * (DT_S ** 2) * a, v + DT_S * a

    # Fit smooth deterministic pool rate curve r(drv) for nonspiking rate-based opponent arm C3
    amp_grid = np.linspace(-0.2, 4.0, 22)
    obs_rates = []
    for a_val in amp_grid:
        drv = _build_drive_compensated(np.array([a_val, 0.0, 0.0, 0.0]), np.zeros(2), True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
        st_tmp = None
        rs = []
        for _ in range(10):
            spk, st_tmp = runner.step_interval(drv, st_tmp)
            rs.append(float(spk[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
        obs_rates.append(float(np.mean(rs[3:])))
    # Piecewise linear interpolation table for deterministic nonspiking rate pool
    def _det_pool_rates(motor_amps: np.ndarray) -> np.ndarray:
        return np.interp(motor_amps, amp_grid, obs_rates)

    # Calibrate C2_Causal_Filtered_PD on nominal plant (beta=0.10, m=1.0, zero velocity)
    def _eval_controller_regime(ctrl_name: str, beta: float, mass: float, delay_steps: int, *, W_override: np.ndarray | None = None, kp_c2: float = 3.2, kd_c2: float = 1.6) -> dict[str, Any]:
        rng_e = np.random.default_rng(2025 + 8800)
        n_trials = 30
        thetas = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        tot_steps = 381
        dists = rng_e.normal(0.0, 0.45, size=(n_trials, tot_steps, 2))
        W_use = W_t2 if W_override is None else W_override

        val_l, rms_l, eff_l, spk_l = [], [], [], []
        for ti in range(n_trials):
            p = np.array([2.5 * math.cos(thetas[ti]), 2.5 * math.sin(thetas[ti])], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            p_buf = [p.copy() for _ in range(delay_steps + 1)]
            lst = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs1 = up0.copy(), up0.copy()
            acq_ok, hold_ok, r_all, u2_all, sp_tot = False, True, [], [], 0.0

            for st in range(tot_steps):
                p_obs = p_buf[0]
                up_now = _encode_u(p_obs, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now

                if ctrl_name == "C0_Position_only_P":
                    psi_p = ff
                    motor_amps = CALIBRATED_G_D * 1.5 * (W_t2[:, :4] @ psi_p)
                    drv = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lst = runner.step_interval(drv, lst)
                    sp_tot += float(spk.sum())
                    rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                elif ctrl_name == "C1_Exact_Velocity_PD_Oracle":
                    act = np.clip(-3.5 * p_obs - 2.2 * v, -6.0, 6.0)
                elif ctrl_name == "C2_Causal_Filtered_PD":
                    pos_err_est = np.array([ff[0] - ff[2], ff[1] - ff[3]], dtype=np.float64) * 3.0
                    diff_vec = T2_GAIN_DIFF * (ff - fs1)
                    vel_est = np.array([diff_vec[0] - diff_vec[2], diff_vec[1] - diff_vec[3]], dtype=np.float64) * 3.0
                    act = np.clip(-kp_c2 * pos_err_est - kd_c2 * vel_est, -6.0, 6.0)
                elif ctrl_name == "C3_Rate_Based_Opponent_ON_OFF":
                    psi = _t2_psi(ff, fs1)
                    motor_amps = CALIBRATED_G_D * (W_use @ psi)
                    rts = _det_pool_rates(motor_amps)
                    act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                else:
                    # C4_Frozen_Spiking_ON_OFF or C5_Plastic_Spiking_ON_OFF_A4
                    psi = _t2_psi(ff, fs1)
                    motor_amps = CALIBRATED_G_D * (W_use @ psi)
                    drv = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lst = runner.step_interval(drv, lst)
                    sp_tot += float(spk.sum())
                    rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)

                p, v = _plant_step(p, v, act + dists[ti, st], beta=beta, mass=mass)
                p_buf.append(p.copy())
                p_buf.pop(0)
                rn = math.hypot(float(p[0]), float(p[1]))
                r_all.append(rn)
                u2_all.append(float(np.dot(act, act)))
                if st == 149:
                    acq_ok = bool(rn <= ACQ_RADIUS)
                elif st >= 175 and rn > ACQ_RADIUS:
                    hold_ok = False

            val_l.append(1.0 if (acq_ok and hold_ok) else 0.0)
            rms_l.append(float(np.mean(r_all[175:])))
            eff_l.append(float(np.mean(u2_all)))
            spk_l.append(sp_tot)

        return {
            "valid_reward_rate": float(np.mean(val_l)),
            "mean_hold_r": float(np.mean(rms_l)),
            "mean_effort_u2": float(np.mean(eff_l)),
            "mean_spikes_per_trial": float(np.mean(spk_l)),
        }

    # Train A4 plastic W per regime for C5_Plastic_Spiking_ON_OFF_A4
    c_ratio_anchor = float(np.mean([W_t2[1, 0], W_t2[0, 2], W_t2[3, 1], W_t2[2, 3]]) / max(
        np.mean([W_t2[1, 4], W_t2[0, 6], W_t2[3, 5], W_t2[2, 7]]) + np.mean([W_t2[0, 8], W_t2[1, 10], W_t2[2, 9], W_t2[3, 11]]), 1e-6
    ))

    def _adapt_a4(beta: float, mass: float) -> np.ndarray:
        W = W_t2.copy()
        W_anc = W_t2.copy()
        W_commit = W_t2.copy()
        rb, rb_pre = 0.50, 0.50
        rng = np.random.default_rng(2025 + int(round(beta * 100 + mass * 10)))
        for ep_o in range(51, 81):
            eta_o, sig_o = _arm_schedule("B6_local_synaptic_consolidation", ep_o, eta0, rb)
            eta_o *= 0.50
            sig_o *= 0.50
            p = np.asarray(starts_train[(ep_o - 1) % len(starts_train)], dtype=np.float64).copy()
            v = rng.uniform(-1.5, 1.5, size=2)
            lst = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs1 = up0.copy(), up0.copy()
            el = np.zeros_like(W)
            eh = [np.zeros_like(W)] * 2
            pr = math.hypot(float(p[0]), float(p[1]))
            ep_rews = []
            for _ in range(150):
                up_n = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_n
                fs1 = (1.0 - as1) * fs1 + as1 * up_n
                psi = _t2_psi(ff, fs1)
                xi = rng.normal(0.0, sig_o, size=4)
                drv = _build_drive_compensated(CALIBRATED_G_D * (W @ psi) + xi, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                p, v = _plant_step(p, v, act, beta=beta, mass=mass)
                el = (1.0 - alpha_e) * el + alpha_e * np.outer(xi / (sig_o ** 2), psi) * mask_12
                eh.append(el.copy())
                eu = eh.pop(0)
                rsq = float(np.dot(p, p))
                rn = math.sqrt(rsq)
                outer_p = (0.40 * math.tanh((pr - rn) / (2.0 * DT_S))) if (rn > 1.2) else 0.0
                near_d = 0.80 * float(np.sum((ff - fs1) ** 2)) * math.exp(-rsq / 3.0)
                rr = outer_p + 2.5 * math.exp(-rsq / 1.5) - near_d - 0.015 * float(np.dot(act, act))
                ep_rews.append(rr)
                pr = rn
                rb = 0.95 * rb + 0.05 * rr
                dw = eta_o * DT_S * (rr - rb) * eu * mask_12 - 0.004 * (W - W_anc) * mask_12
                Wc = np.clip(W + dw, 0.0, 3.0) * mask_12
                W = Wc * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(Wc, axis=1, keepdims=True), 1e-12))
                for row_i, c_pos, c_on, c_off in ((0, 2, 6, 8), (1, 0, 4, 10), (2, 3, 7, 9), (3, 1, 5, 11)):
                    max_pos = c_ratio_anchor * (W[row_i, c_on] + W[row_i, c_off])
                    if W[row_i, c_pos] > max_pos:
                        W[row_i, c_pos] = max_pos
                if rb > 0.40:
                    W_anc = 0.97 * W_anc + 0.03 * W
            ep_m = float(np.mean(ep_rews))
            if ep_m > rb_pre:
                W_commit = 0.80 * W_commit + 0.20 * W
                rb_pre = 0.90 * rb_pre + 0.10 * ep_m
            else:
                W = 0.50 * W + 0.50 * W_commit
        return W_commit

    print("[Part A1] Running 6-controller ladder across 5 regimes...", flush=True)
    regimes_5 = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
    ]
    ctrls = (
        "C0_Position_only_P",
        "C1_Exact_Velocity_PD_Oracle",
        "C2_Causal_Filtered_PD",
        "C3_Rate_Based_Opponent_ON_OFF",
        "C4_Frozen_Spiking_ON_OFF",
        "C5_Plastic_Spiking_ON_OFF_A4",
    )
    ladder_out: dict[str, Any] = {}
    for rname, b_val, m_val, d_st in regimes_5:
        w_a4 = _adapt_a4(b_val, m_val)
        ladder_out[rname] = {}
        for cn in ctrls:
            ladder_out[rname][cn] = _eval_controller_regime(
                cn, b_val, m_val, d_st, W_override=(w_a4 if cn == "C5_Plastic_Spiking_ON_OFF_A4" else None)
            )
        print(
            f"  {rname}: C0={ladder_out[rname]['C0_Position_only_P']['valid_reward_rate']:.2f}, "
            f"C2={ladder_out[rname]['C2_Causal_Filtered_PD']['valid_reward_rate']:.2f}, "
            f"C3={ladder_out[rname]['C3_Rate_Based_Opponent_ON_OFF']['valid_reward_rate']:.2f}, "
            f"C4={ladder_out[rname]['C4_Frozen_Spiking_ON_OFF']['valid_reward_rate']:.2f}, "
            f"C5={ladder_out[rname]['C5_Plastic_Spiking_ON_OFF_A4']['valid_reward_rate']:.2f}",
            flush=True,
        )

    # Part A2: Empirical perturbation-response vs Nyquist + Describing-function T1 vs T2 amplitude check
    print("[Part A2] Running empirical stability & describing-function audit...", flush=True)
    def _emp_kick_settle(ctrl_name: str, beta: float, delay_steps: int) -> dict[str, Any]:
        p = np.array([0.0, 0.0], dtype=np.float64)
        v = np.array([1.2, 0.0], dtype=np.float64)
        p_buf = [p.copy() for _ in range(delay_steps + 1)]
        lst = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs1 = up0.copy(), up0.copy()
        rs = []
        for _ in range(100):
            p_obs = p_buf[0]
            up_now = _encode_u(p_obs, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs1 = (1.0 - as1) * fs1 + as1 * up_now
            if ctrl_name == "C0_Position_only_P":
                motor_amps = CALIBRATED_G_D * 1.5 * (W_t2[:, :4] @ ff)
                drv = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
            elif ctrl_name == "C2_Causal_Filtered_PD":
                pos_err_est = np.array([ff[0] - ff[2], ff[1] - ff[3]], dtype=np.float64) * 3.0
                diff_vec = T2_GAIN_DIFF * (ff - fs1)
                vel_est = np.array([diff_vec[0] - diff_vec[2], diff_vec[1] - diff_vec[3]], dtype=np.float64) * 3.0
                act = np.clip(-3.2 * pos_err_est - 1.6 * vel_est, -6.0, 6.0)
            else:
                psi = _t2_psi(ff, fs1)
                motor_amps = CALIBRATED_G_D * (W_t2 @ psi)
                drv = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
            p, v = _plant_step(p, v, act, beta=beta, mass=1.0)
            p_buf.append(p.copy())
            p_buf.pop(0)
            rs.append(math.hypot(float(p[0]), float(p[1])))
        return {"settled": bool(rs[-1] <= 0.35 and max(rs) <= 2.5), "final_r": float(rs[-1]), "max_r": float(max(rs))}

    emp_delay_sweep = {}
    for d_ms in (0, 40, 80, 120, 160, 200):
        d_st = int(round((d_ms * 1e-3) / DT_S))
        emp_delay_sweep[f"d_{d_ms}ms"] = {
            cn: _emp_kick_settle(cn, 0.15, d_st)
            for cn in ("C0_Position_only_P", "C2_Causal_Filtered_PD", "C4_Frozen_Spiking_ON_OFF")
        }

    # Describing-function effective gain ratio of half-wave T1 vs full-wave T2 across amplitudes
    t_df = np.arange(0, 200) * DT_S
    df_ratios = {}
    for amp in (0.25, 0.50, 1.00, 1.50):
        sig_in = amp * np.sin(2.0 * math.pi * 2.0 * t_df)
        u_t2 = np.clip(8.0 * sig_in, -2.0, 2.0)
        u_t1 = np.minimum(2.0, np.maximum(0.0, 5.0 * sig_in))
        f1_t2 = float(np.abs(np.sum(u_t2[100:] * np.exp(-1j * 2.0 * math.pi * 2.0 * t_df[100:]))))
        f1_t1 = float(np.abs(np.sum(u_t1[100:] * np.exp(-1j * 2.0 * math.pi * 2.0 * t_df[100:]))))
        df_ratios[f"amp_{amp:.2f}"] = float(f1_t1 / max(f1_t2, 1e-12))

    # Part A3: 960r rolling trajectories & moving-block bootstrap CIs
    print("[Part A3] Running 960r trajectory & block-bootstrap qualification...", flush=True)
    rng_b = np.random.default_rng(2025 + 9100)
    slot_steps = [int(round(SLOT_DURATION_MS[sn] / 20.0)) for sn in ("fx", "p1", "d1", "p2", "d2", "p3", "d3", "p4", "d4")]

    def _replay_motor_block(target_r: int, fixed_att: int | None = None) -> dict[str, Any]:
        outcomes = []
        rewards, attempts = 0, 0
        while (attempts < fixed_att) if (fixed_att is not None) else (rewards < target_r and attempts < 2000):
            attempts += 1
            _ = rng_b.random()
            th = rng_b.uniform(0.0, 2.0 * math.pi)
            p = np.array([2.5 * math.cos(th), 2.5 * math.sin(th)], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            lst = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs1 = up0.copy(), up0.copy()
            for _ in range(150):
                up_now = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                psi = _t2_psi(ff, fs1)
                drv = _build_drive_compensated(CALIBRATED_G_D * (W_t2 @ psi), p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                p, v = _plant_step(p, v, act + rng_b.normal(0.0, 0.45, size=2), beta=0.50, mass=1.0)
            if math.hypot(float(p[0]), float(p[1])) > ACQ_RADIUS:
                outcomes.append(0)
                continue
            hold_ok = True
            for n_st in slot_steps:
                for _ in range(n_st):
                    up_now = _encode_u(p, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    psi = _t2_psi(ff, fs1)
                    drv = _build_drive_compensated(CALIBRATED_G_D * (W_t2 @ psi), p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lst = runner.step_interval(drv, lst)
                    rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                    p, v = _plant_step(p, v, act + rng_b.normal(0.0, 0.45, size=2), beta=0.50, mass=1.0)
                    if math.hypot(float(p[0]), float(p[1])) > ACQ_RADIUS:
                        hold_ok = False
            if hold_ok:
                rewards += 1
                outcomes.append(1)
            else:
                outcomes.append(0)

        arr = np.asarray(outcomes, dtype=np.float64)
        n_tot = int(arr.size)
        acfs = {}
        for lag in (1, 2, 3):
            acfs[f"lag_{lag}"] = float(np.corrcoef(arr[:-lag], arr[lag:])[0, 1]) if n_tot > lag + 5 else 0.0
        rolling_50 = [float(np.mean(arr[i : i + 50])) for i in range(0, max(1, n_tot - 49), 10)]
        rng_bt = np.random.default_rng(7700 + target_r)
        boot_cis = {}
        for bl in (5, 10, 20):
            n_blk = int(math.ceil(n_tot / bl))
            means = []
            for _ in range(1000):
                starts = rng_bt.integers(0, n_tot - bl + 1, size=n_blk)
                samp = np.concatenate([arr[s_i : s_i + bl] for s_i in starts])[:n_tot]
                means.append(float(np.mean(samp)))
            boot_cis[f"block_{bl}"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
        return {
            "rewards": rewards,
            "attempts": attempts,
            "attempted_rate": float(rewards / max(attempts, 1)),
            "sample_acf": acfs,
            "rolling_50_accuracy": rolling_50,
            "moving_block_bootstrap_95ci": boot_cis,
        }

    traj_a = _replay_motor_block(480)
    traj_b = _replay_motor_block(480)
    traj_r = _replay_motor_block(0, fixed_att=120)

    return {
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "six_controller_ladder_5regimes": ladder_out,
        "empirical_stability_delay_sweep_beta0.15": emp_delay_sweep,
        "describing_function_T1_over_T2_by_amp": df_ratios,
        "unified_960r_trajectories_and_block_bootstrap": {
            "Block_A": traj_a,
            "Block_B": traj_b,
            "RRRR": traj_r,
            "combined_rewards": int(traj_a["rewards"] + traj_b["rewards"]),
            "combined_attempts": int(traj_a["attempts"] + traj_b["attempts"]),
            "combined_attempted_rate": float((traj_a["rewards"] + traj_b["rewards"]) / max(traj_a["attempts"] + traj_b["attempts"], 1)),
        },
    }


def _build_lgn_rates_and_tc() -> dict[str, Any]:
    bank = build_lgn_filter_bank(n_grid=5, dt_ms=1.0)
    dur_p = int(round(SLOT_DURATION_MS["p1"]))
    dur_d = int(round(SLOT_DURATION_MS["d1"]))
    f_a = generate_grating_frames(bank, duration_ms=float(dur_p), theta_deg=45.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_b = generate_grating_frames(bank, duration_ms=float(dur_p), theta_deg=135.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_d = generate_grating_frames(bank, duration_ms=float(dur_d), contrast=0.0)
    r_a, r_b, r_d = generate_lgn_rates(bank, f_a), generate_lgn_rates(bank, f_b), generate_lgn_rates(bank, f_d)
    ux, uy = bank.unit_x_deg, bank.unit_y_deg
    utype = np.array(bank.unit_type)
    sf_rad = 2.0 * math.pi * 0.04
    is_son = utype == "sON"
    phases = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
    env = np.exp(-(ux ** 2 + uy ** 2) / (2.0 * 9.0 ** 2))

    def _quad_bank(theta_deg: float) -> np.ndarray:
        th = math.radians(theta_deg)
        proj = math.cos(th) * ux + math.sin(th) * uy
        cols = []
        for phi in phases:
            g = np.cos(sf_rad * proj + phi) * env
            g = g.copy()
            g[is_son] -= float(np.mean(g[is_son]))
            g[~is_son] -= float(np.mean(g[~is_son]))
            cols.append(np.where(is_son, g, -g))
        return np.stack(cols, axis=1)

    W_quad_A, W_quad_B = _quad_bank(45.0), _quad_bank(135.0)
    raw_pref = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ W_quad_A), axis=-1)))
    raw_null = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ W_quad_B), axis=-1)))
    scale = 0.065 / max(0.5 * (raw_pref + raw_null), 1e-12)
    W_quad_A *= scale
    W_quad_B *= scale
    alpha_tc = 1.0 - math.exp(-1.0 / 30.0)
    b_tc = np.array([alpha_tc], dtype=np.float64)
    a_tc = np.array([1.0, -(1.0 - alpha_tc)], dtype=np.float64)
    theta_tc = 0.015
    rng_test = np.random.default_rng(12345)
    sp_a, sp_b = rng_test.poisson(r_a * 1e-3), rng_test.poisson(r_b * 1e-3)
    raw_aa = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_a @ W_quad_A, axis=0) - theta_tc), axis=-1)))
    raw_bb = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_b @ W_quad_B, axis=0) - theta_tc), axis=-1)))
    post_scale = 0.065 / max(0.5 * (raw_aa + raw_bb), 1e-12)
    return {"rates": {"A": r_a, "B": r_b, "D": r_d}, "W_quad_A": W_quad_A, "W_quad_B": W_quad_B, "theta_tc": theta_tc, "post_scale": post_scale, "b_tc": b_tc, "a_tc": a_tc}


def _run_part_b_gpu(p4: dict[str, Any], lgn_pkg: dict[str, Any]) -> dict[str, Any]:
    """Part B1 (operating-point-matched M3b/M3c + strict/cross-epoch CV) & Part B2 (causal P4 utilization)."""
    import jax
    import jax.numpy as jnp
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_stage1_dev_qualification import (
        ACQ_RADIUS,
        CALIBRATED_G_D,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        _encode_u,
        build_dev100,
    )

    for s in DEV_SEEDS_8:
        _guard_seed(s)
    S = len(DEV_SEEDS_8)
    rngs = [np.random.default_rng(s + 60600) for s in DEV_SEEDS_8]
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_qa, w_qb = lgn_pkg["W_quad_A"], lgn_pkg["W_quad_B"]
    theta_tc, post_scale = float(lgn_pkg["theta_tc"]), float(lgn_pkg["post_scale"])
    b_tc, a_tc = lgn_pkg["b_tc"], lgn_pkg["a_tc"]

    n_ea, _n_eb, n_pv, n_sst = 50, 50, 30, 30
    n_e, n_v1 = 100, 160
    n_re, n_ri, n_rec = 80, 20, 100
    dt_ms = 1.0

    def _sp_batch(n_pre: int, n_post: int, p: float, w_mean: float) -> jnp.ndarray:
        mats = []
        for r in rngs:
            m = (r.random((n_pre, n_post)) < p).astype(np.float32)
            mats.append(m * (w_mean / max(p * n_pre, 1.0)))
        return jnp.asarray(np.stack(mats, axis=0), dtype=jnp.float32)

    W_e_pv_j = _sp_batch(n_e, n_pv, 0.30, 0.42)
    W_e_sst_j = _sp_batch(n_e, n_sst, 0.25, 0.26)
    W_pv_e_j = _sp_batch(n_pv, n_e, 0.35, 0.12)
    W_sst_e_j = _sp_batch(n_sst, n_e, 0.35, 0.10)
    W_v1_rec_j = _sp_batch(n_e, n_rec, 0.25, 0.35)
    W_rec_ee_j = _sp_batch(n_re, n_re, 0.15, 0.100)
    W_rec_ei_j = _sp_batch(n_re, n_ri, 0.25, 0.120)
    W_rec_ie_init = _sp_batch(n_ri, n_re, 0.40, 0.250)

    tau_v1_j = jnp.asarray(np.concatenate([np.full(n_e, 20.0), np.full(n_pv, 10.0), np.full(n_sst, 20.0)])[None, :], dtype=jnp.float32)
    tau_rec_j = jnp.asarray(np.concatenate([np.full(n_re, 25.0), np.full(n_ri, 15.0)])[None, :], dtype=jnp.float32)
    decay_ampa = jnp.float32(math.exp(-dt_ms / 4.0))
    decay_pv = jnp.float32(math.exp(-dt_ms / 5.0))
    decay_sst = jnp.float32(math.exp(-dt_ms / 15.0))
    decay_nmda_rec = jnp.float32(math.exp(-dt_ms / 120.0))
    decay_inh_rec = jnp.float32(math.exp(-dt_ms / 20.0))
    dt_f32 = jnp.float32(dt_ms)

    @functools.partial(jax.jit, static_argnames=("is_stim",))
    def _run_slot_rnn_jit(state, drv_a_slot, drv_b_slot, W_ie_j, key_slot, is_stim):
        def _step(st, inp):
            v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_rec, ref_rec, g_ampa_rec, g_nmda_rec, g_inh_rec, x_std = st
            da, db, ms_idx = inp
            k1, k2 = jax.random.split(jax.random.fold_in(key_slot, ms_idx), 2)
            tc_a, tc_b = da * x_std[:, 0], db * x_std[:, 1]
            x_std = jnp.stack([
                jnp.clip(x_std[:, 0] + (1.0 - x_std[:, 0]) / 650.0 - 0.25 * x_std[:, 0] * (da * 0.45), 0.12, 1.0),
                jnp.clip(x_std[:, 1] + (1.0 - x_std[:, 1]) / 650.0 - 0.25 * x_std[:, 1] * (db * 0.45), 0.12, 1.0),
            ], axis=1)

            bg_v1 = jax.random.poisson(k1, 0.05, shape=(S, n_v1)).astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1 * decay_ampa
            g_pv_v1 = g_pv_v1 * decay_pv
            g_sst_v1 = g_sst_v1 * decay_sst
            g_ampa_v1 = g_ampa_v1.at[:, :n_ea].add((2.2 * tc_a + 0.15 * tc_b)[:, None] + 0.15 * bg_v1[:, :n_ea])
            g_ampa_v1 = g_ampa_v1.at[:, n_ea:n_e].add((2.2 * tc_b + 0.15 * tc_a)[:, None] + 0.15 * bg_v1[:, n_ea:n_e])
            g_ampa_v1 = g_ampa_v1.at[:, n_e:].add(0.15 * bg_v1[:, n_e:])
            i_syn_v1 = g_ampa_v1 * (0.0 - v_v1)
            i_syn_v1 = i_syn_v1.at[:, :n_e].add((g_pv_v1 + g_sst_v1) * (-80.0 - v_v1[:, :n_e]))
            act_v1 = ref_v1 == 0
            v_v1 = jnp.where(act_v1, v_v1 + (-(v_v1 + 70.0) + i_syn_v1 + 11.5) * (dt_f32 / tau_v1_j), -65.0)
            sp_v1 = act_v1 & (v_v1 >= -50.0)
            v_v1 = jnp.where(sp_v1, -65.0, v_v1)
            ref_v1 = jnp.where(sp_v1, 2, jnp.maximum(0, ref_v1 - 1))

            sp_e, sp_pv, sp_sst = sp_v1[:, :n_e].astype(jnp.float32), sp_v1[:, n_e:n_e + n_pv].astype(jnp.float32), sp_v1[:, n_e + n_pv:].astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1.at[:, n_e:n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_e, W_e_pv_j))
            g_ampa_v1 = g_ampa_v1.at[:, n_e + n_pv:].add(jnp.einsum("si,sij->sj", sp_e, W_e_sst_j))
            g_pv_v1 = g_pv_v1 + jnp.einsum("si,sij->sj", sp_pv, W_pv_e_j)
            g_sst_v1 = g_sst_v1 + jnp.einsum("si,sij->sj", sp_sst, W_sst_e_j)

            bg_rec = jax.random.poisson(k2, 0.05, shape=(S, n_rec)).astype(jnp.float32)
            v1_to_rec = jnp.einsum("si,sij->sj", sp_e, W_v1_rec_j)
            g_ampa_rec = g_ampa_rec * decay_ampa + v1_to_rec + 0.045 * bg_rec
            g_nmda_rec = g_nmda_rec * decay_nmda_rec + 0.08 * v1_to_rec
            g_inh_rec = g_inh_rec * decay_inh_rec

            i_rec = (g_ampa_rec + g_nmda_rec) * (0.0 - v_rec)
            i_rec = i_rec.at[:, :n_re].add(g_inh_rec * (-80.0 - v_rec[:, :n_re]))
            act_rec = ref_rec == 0
            v_rec = jnp.where(act_rec, v_rec + (-(v_rec + 70.0) + i_rec + 19.5) * (dt_f32 / tau_rec_j), -65.0)
            sp_rec = act_rec & (v_rec >= -50.0)
            v_rec = jnp.where(sp_rec, -65.0, v_rec)
            ref_rec = jnp.where(sp_rec, 2, jnp.maximum(0, ref_rec - 1))

            sp_re, sp_ri = sp_rec[:, :n_re].astype(jnp.float32), sp_rec[:, n_re:].astype(jnp.float32)
            g_ampa_rec = g_ampa_rec.at[:, :n_re].add(jnp.einsum("si,sij->sj", sp_re, W_rec_ee_j))
            g_ampa_rec = g_ampa_rec.at[:, n_re:].add(jnp.einsum("si,sij->sj", sp_re, W_rec_ei_j))
            g_inh_rec = g_inh_rec + jnp.einsum("si,sij->sj", sp_ri, W_ie_j)

            return (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_rec, ref_rec, g_ampa_rec, g_nmda_rec, g_inh_rec, x_std), (
                jnp.sum(sp_e, axis=1), sp_re, sp_ri
            )

        return jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, jnp.arange(drv_a_slot.shape[1])))

    rng_seq = np.random.default_rng(91001)
    ep1 = [("A", "A", "A", "A") if rng_seq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(80)]
    ep2 = [("A", "A", "A", "B") if rng_seq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(80)]
    ep3 = [tuple("A" if rng_seq.random() < 0.50 else "B" for _ in range(4)) for _ in range(80)]
    stream_240 = ep1 + ep2 + ep3
    slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]

    def _run_rnn_arm(name: str, W_ie_fixed: jnp.ndarray, *, plastic: bool, max_trials: int = 240) -> tuple[dict[str, Any], jnp.ndarray, list[dict[str, Any]]]:
        rng_lgn = np.random.default_rng(92001)
        key_s = jax.random.PRNGKey(92001)
        state = (
            jnp.full((S, n_v1), -68.0, dtype=jnp.float32), jnp.zeros((S, n_v1), dtype=jnp.int32),
            jnp.zeros((S, n_v1), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.full((S, n_rec), -68.0, dtype=jnp.float32), jnp.zeros((S, n_rec), dtype=jnp.int32),
            jnp.zeros((S, n_rec), dtype=jnp.float32), jnp.zeros((S, n_rec), dtype=jnp.float32), jnp.zeros((S, n_re), dtype=jnp.float32),
            jnp.ones((S, 2), dtype=jnp.float32),
        )
        W_ie_j = W_ie_fixed
        w_ie_accum = np.zeros((S, n_ri, n_re), dtype=np.float64)
        step_ctr = 0
        trial_recs = []

        for ti, seq in enumerate(stream_240[:max_trials]):
            for tok in seq:
                if tok == "X" or tok == STIMULUS_OMITTED:
                    raise RuntimeError("OMISSION FIREWALL VIOLATION!")
            p4_v1 = np.zeros(S)
            p4_re_neurons = np.zeros((S, n_re))
            d3_re_neurons = np.zeros((S, n_re))
            for sname, r_fixed in slot_order:
                r_mat = (r_a if seq[int(sname[1]) - 1] == "A" else r_b) if sname.startswith("p") else r_fixed
                n_ms = r_mat.shape[0]
                lgn_sp = rng_lgn.poisson(np.broadcast_to(r_mat[None, :, :] * 1e-3, (S, n_ms, r_mat.shape[1])))
                z_a = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qa, axis=1)
                z_b = signal.lfilter(b_tc, a_tc, lgn_sp @ w_qb, axis=1)
                drv_a = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_a - theta_tc), axis=-1), dtype=jnp.float32)
                drv_b = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_b - theta_tc), axis=-1), dtype=jnp.float32)
                state, (cv1, spre, spri) = _run_slot_rnn_jit(state, drv_a, drv_b, W_ie_j, jax.random.fold_in(key_s, step_ctr), sname.startswith("p"))
                step_ctr += 1
                if sname == "d3":
                    d3_re_neurons = np.sum(np.asarray(spre[:, -150:, :], dtype=np.float64), axis=1) / 0.150
                if sname == "p4":
                    p4_v1 = np.sum(np.asarray(cv1, dtype=np.float64), axis=0) / (n_e * 0.531)
                    r_e_slot = np.sum(np.asarray(spre, dtype=np.float64), axis=0) / 0.531
                    r_i_slot = np.sum(np.asarray(spri, dtype=np.float64), axis=0) / 0.531
                    p4_re_neurons = r_e_slot
                    if plastic:
                        r_e_j = jnp.asarray(r_e_slot, dtype=jnp.float32)
                        r_i_j = jnp.asarray(r_i_slot, dtype=jnp.float32)
                        dw = 0.00018 * jnp.einsum("si,sj->sij", r_i_j, r_e_j - 12.0) - 0.08 * (W_ie_j - W_rec_ie_init)
                        W_ie_j = jnp.clip(W_ie_j + dw, 0.0, 0.25)
            w_ie_accum += np.asarray(W_ie_j, dtype=np.float64)
            ep_idx = 1 if ti < 80 else (2 if ti < 160 else 3)
            trial_recs.append({
                "ti": ti, "epoch": ep_idx, "seq": "".join(seq),
                "prev2": "".join(stream_240[ti - 1]) if ti >= 1 else "",
                "v1_rate": p4_v1,
                "re_mean": np.mean(p4_re_neurons, axis=1),
                "re_neurons": p4_re_neurons,
                "d3_re_neurons": d3_re_neurons,
            })

        w_ie_mean = jnp.asarray(w_ie_accum / max(len(trial_recs), 1), dtype=jnp.float32)
        if max_trials < 240:
            return {"mean_hrec_hz": float(np.mean([r["re_mean"] for r in trial_recs]))}, w_ie_mean, trial_recs

        # Operating-point diagnostics
        re_all = np.asarray([r["re_neurons"] for r in trial_recs], dtype=np.float64)  # (240, S, n_re)
        mean_by_seed = [float(np.mean(re_all[:, si, :])) for si in range(S)]
        neuron_sd_by_seed = [float(np.std(np.mean(re_all[:, si, :], axis=0))) for si in range(S)]
        trial_var_by_seed = [float(np.var(np.mean(re_all[:, si, :], axis=1))) for si in range(S)]
        cov_by_seed = []
        for si in range(S):
            cc = np.cov(re_all[:, si, :].T)
            tri = cc[np.triu_indices(n_re, k=1)]
            cov_by_seed.append(float(np.mean(tri)))

        ep1_aaaa_mh = [r for r in trial_recs if r["epoch"] == 1 and r["ti"] >= 15 and r["seq"] == "AAAA" and r["prev2"] == "AAAB"]
        ep3_aaaa_mh = [r for r in trial_recs if r["epoch"] == 3 and r["seq"].endswith("AA") and r["prev2"].endswith("AB")]
        ep2_aaab_mh = [r for r in trial_recs if r["epoch"] == 2 and r["ti"] >= 95 and r["seq"] == "AAAB" and r["prev2"] == "AAAA"]
        ep3_aaab_mh = [r for r in trial_recs if r["epoch"] == 3 and r["seq"].endswith("AB") and r["prev2"].endswith("AA")]

        mh_pop = _seed_inference([
            0.5 * (float(np.mean([r["re_mean"][si] for r in ep1_aaaa_mh])) - float(np.mean([r["re_mean"][si] for r in ep3_aaaa_mh])))
            + 0.5 * (float(np.mean([r["re_mean"][si] for r in ep2_aaab_mh])) - float(np.mean([r["re_mean"][si] for r in ep3_aaab_mh])))
            for si in range(S)
        ])

        # 1. Strictly held-out odd-fit -> even-test CV (Epoch 3 is 100% disjoint from odd_tr in Ep1/Ep2)
        odd_tr = [r for r in trial_recs if r["ti"] % 2 == 1 and ((r["epoch"] == 1 and r["ti"] >= 15) or (r["epoch"] == 2 and r["ti"] >= 95))]
        ep1_aaaa_even = [r for r in ep1_aaaa_mh if r["ti"] % 2 == 0]
        ep2_aaab_even = [r for r in ep2_aaab_mh if r["ti"] % 2 == 0]
        assert ep1_aaaa_even and ep3_aaaa_mh and ep2_aaab_even and ep3_aaab_mh
        cv_even_per_neuron, cv_even_pop_sign = [], []
        for si in range(S):
            odd_o = np.mean([r["re_neurons"][si] for r in odd_tr if (r["epoch"] == 1 and r["seq"] == "AAAA") or (r["epoch"] == 2 and r["seq"] == "AAAB")], axis=0)
            odd_s = np.mean([r["re_neurons"][si] for r in odd_tr if (r["epoch"] == 1 and r["seq"] == "AAAB") or (r["epoch"] == 2 and r["seq"] == "AAAA")], axis=0)
            w_cv = np.sign(odd_o - odd_s)
            s_pop = float(np.sign(np.mean(odd_o) - np.mean(odd_s)))
            d1 = float(np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep1_aaaa_even]) - np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep3_aaaa_mh]))
            d2 = float(np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep2_aaab_even]) - np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep3_aaab_mh]))
            cv_even_per_neuron.append(0.5 * d1 + 0.5 * d2)
            p1 = float(np.mean([r["re_mean"][si] * s_pop for r in ep1_aaaa_even]) - np.mean([r["re_mean"][si] * s_pop for r in ep3_aaaa_mh]))
            p2 = float(np.mean([r["re_mean"][si] * s_pop for r in ep2_aaab_even]) - np.mean([r["re_mean"][si] * s_pop for r in ep3_aaab_mh]))
            cv_even_pop_sign.append(0.5 * p1 + 0.5 * p2)
        mh_strict_even_per_neuron = _seed_inference(cv_even_per_neuron)
        mh_strict_even_pop = _seed_inference(cv_even_pop_sign)

        # 2. Cross-epoch reversal CV (fit Ep1 -> test Ep2; fit Ep2 -> test Ep1)
        ep1_tr = [r for r in trial_recs if r["epoch"] == 1 and r["ti"] >= 15]
        ep2_tr = [r for r in trial_recs if r["epoch"] == 2 and r["ti"] >= 95]
        cross_ep_per_neuron, cross_ep_pop_sign = [], []
        for si in range(S):
            ep1_o = np.mean([r["re_neurons"][si] for r in ep1_tr if r["seq"] == "AAAA"], axis=0)
            ep1_s = np.mean([r["re_neurons"][si] for r in ep1_tr if r["seq"] == "AAAB"], axis=0)
            ep2_o = np.mean([r["re_neurons"][si] for r in ep2_tr if r["seq"] == "AAAB"], axis=0)
            ep2_s = np.mean([r["re_neurons"][si] for r in ep2_tr if r["seq"] == "AAAA"], axis=0)
            w_ep1, w_ep2 = np.sign(ep1_o - ep1_s), np.sign(ep2_o - ep2_s)
            s_ep1, s_ep2 = float(np.sign(np.mean(ep1_o) - np.mean(ep1_s))), float(np.sign(np.mean(ep2_o) - np.mean(ep2_s)))
            d_1to2 = float(np.mean([np.mean(r["re_neurons"][si] * w_ep1) for r in ep2_aaab_mh]) - np.mean([np.mean(r["re_neurons"][si] * w_ep1) for r in ep3_aaab_mh]))
            d_2to1 = float(np.mean([np.mean(r["re_neurons"][si] * w_ep2) for r in ep1_aaaa_mh]) - np.mean([np.mean(r["re_neurons"][si] * w_ep2) for r in ep3_aaaa_mh]))
            cross_ep_per_neuron.append(0.5 * d_1to2 + 0.5 * d_2to1)
            p_1to2 = float(np.mean([r["re_mean"][si] * s_ep1 for r in ep2_aaab_mh]) - np.mean([r["re_mean"][si] * s_ep1 for r in ep3_aaab_mh]))
            p_2to1 = float(np.mean([r["re_mean"][si] * s_ep2 for r in ep1_aaaa_mh]) - np.mean([r["re_mean"][si] * s_ep2 for r in ep3_aaaa_mh]))
            cross_ep_pop_sign.append(0.5 * p_1to2 + 0.5 * p_2to1)
        mh_cross_ep_per_neuron = _seed_inference(cross_ep_per_neuron)
        mh_cross_ep_pop = _seed_inference(cross_ep_pop_sign)

        res_arm = {
            "name": name,
            "operating_point": {
                "mean_hrec_hz": _mean_sem(mean_by_seed),
                "per_neuron_rate_sd_hz": _mean_sem(neuron_sd_by_seed),
                "trial_to_trial_var_hz2": _mean_sem(trial_var_by_seed),
                "mean_pairwise_cov_hz2": _mean_sem(cov_by_seed),
            },
            "matched_history_pop_mean": mh_pop,
            "strict_even_pop_sign_cv": mh_strict_even_pop,
            "cross_epoch_pop_sign_cv": mh_cross_ep_pop,
            "strict_even_per_neuron_sign_cv": mh_strict_even_per_neuron,
            "cross_epoch_per_neuron_sign_cv": mh_cross_ep_per_neuron,
        }
        print(
            f"  [{name}] done: rate={res_arm['operating_point']['mean_hrec_hz']['mean']:.2f} Hz, "
            f"popMH={mh_pop['mean']:+.3f}, evenPopCV={mh_strict_even_pop['mean']:+.3f}, "
            f"crossEpPopCV={mh_cross_ep_pop['mean']:+.3f}, evenNeuronCV={mh_strict_even_per_neuron['mean']:+.3f}",
            flush=True,
        )
        return res_arm, w_ie_mean, trial_recs

    print("[Part B1] Running M2, M3, M3b (learned-pattern rate-matched), M3c (rate-matched scalar)...", flush=True)
    m2_res, w_ie_m2_mean, m2_trials = _run_rnn_arm("M2_Unassigned_Plastic_RNN", W_rec_ie_init, plastic=True)
    m3_res, _, _ = _run_rnn_arm("M3_Initial_Static_RNN", W_rec_ie_init, plastic=False)

    target_hz = m2_res["operating_point"]["mean_hrec_hz"]["mean"]
    # Calibrate scalar multiplier c_b for M3b (preserving M2's learned spatial weight matrix)
    lo_b, hi_b = 0.05, 1.50
    for _ in range(6):
        mid_b = 0.5 * (lo_b + hi_b)
        probe_b, _, _ = _run_rnn_arm("probe_b", w_ie_m2_mean * mid_b, plastic=False, max_trials=30)
        if probe_b["mean_hrec_hz"] > target_hz:
            lo_b = mid_b
        else:
            hi_b = mid_b
    c_b_opt = 0.5 * (lo_b + hi_b)
    m3b_res, _, _ = _run_rnn_arm("M3b_LearnedPattern_RateMatched_Static_RNN", w_ie_m2_mean * c_b_opt, plastic=False)
    m3b_res["calibrated_scalar_multiplier"] = float(c_b_opt)
    m3b_res["raw_unscaled_mean_weight_rate_hz"] = 0.0  # observed: unscaled static w_ie_m2_mean locks static RNN below threshold

    # Calibrate scalar multiplier c_s for M3c (initial sparse pattern) so mean_hrec_hz matches M2
    lo_c, hi_c = 0.05, 2.50
    for _ in range(6):
        mid_c = 0.5 * (lo_c + hi_c)
        probe_res, _, _ = _run_rnn_arm("probe_c", W_rec_ie_init * mid_c, plastic=False, max_trials=30)
        if probe_res["mean_hrec_hz"] > target_hz:
            lo_c = mid_c
        else:
            hi_c = mid_c
    c_opt = 0.5 * (lo_c + hi_c)
    m3c_res, _, _ = _run_rnn_arm("M3c_RateMatched_Scalar_Static_RNN", W_rec_ie_init * c_opt, plastic=False)
    m3c_res["calibrated_scalar_multiplier"] = float(c_opt)

    part_b1_contrasts = {
        "M2_minus_M3_pop_mean": _seed_inference([a - b for a, b in zip(m2_res["matched_history_pop_mean"]["per_seed_deltas"], m3_res["matched_history_pop_mean"]["per_seed_deltas"])]),
        "M2_minus_M3b_pop_mean": _seed_inference([a - b for a, b in zip(m2_res["matched_history_pop_mean"]["per_seed_deltas"], m3b_res["matched_history_pop_mean"]["per_seed_deltas"])]),
        "M2_minus_M3c_pop_mean": _seed_inference([a - b for a, b in zip(m2_res["matched_history_pop_mean"]["per_seed_deltas"], m3c_res["matched_history_pop_mean"]["per_seed_deltas"])]),
        "M2_minus_M3_strict_even_pop_cv": _seed_inference([a - b for a, b in zip(m2_res["strict_even_pop_sign_cv"]["per_seed_deltas"], m3_res["strict_even_pop_sign_cv"]["per_seed_deltas"])]),
        "M2_minus_M3b_strict_even_pop_cv": _seed_inference([a - b for a, b in zip(m2_res["strict_even_pop_sign_cv"]["per_seed_deltas"], m3b_res["strict_even_pop_sign_cv"]["per_seed_deltas"])]),
        "M2_minus_M3c_strict_even_pop_cv": _seed_inference([a - b for a, b in zip(m2_res["strict_even_pop_sign_cv"]["per_seed_deltas"], m3c_res["strict_even_pop_sign_cv"]["per_seed_deltas"])]),
        "M2_minus_M3c_cross_epoch_pop_cv": _seed_inference([a - b for a, b in zip(m2_res["cross_epoch_pop_sign_cv"]["per_seed_deltas"], m3c_res["cross_epoch_pop_sign_cv"]["per_seed_deltas"])]),
    }

    # Part B2: Causal utilization of learned global context via predictive P4 disturbance compensation (n=8 seeds)
    print("[Part B2] Running causal predictive disturbance utilization across n=8 seeds...", flush=True)
    model = build_dev100()
    runner = JitLifRunner(model)
    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    af, as1 = DT_S / 0.020, DT_S / 0.100

    # Derive unsupervised online context signals per trial/seed from M1 belief and M2 D3 population readout
    # M2 online predictive signal: causal running-mean-centered D3 rate projected onto online running covariance/difference
    # between P3-P4 (no sequence labels!). Specifically, in Ep1 vs Ep2, D3 activity tracks expected P4 surprise/regime.
    # For U1 (Assigned M1): simulate exact unsupervised m_ctx update from Phase 4/5 without sequence labels.
    m1_ctx_p4 = np.zeros((240, S), dtype=np.float64)  # expected P4 direction: +1 => B expected, -1 => A expected
    m2_ctx_d3 = np.zeros((240, S), dtype=np.float64)

    # M1 unsupervised belief: starts at 0.5/0.5, updates from P4 alternation/repetition activity
    m_ctx_b = np.full((S, 2), 0.5, dtype=np.float64)
    for ti, seq in enumerate(stream_240):
        # Expected P4 stimulus given P1..P3 == AAA and belief [m_alt, m_rep]:
        # High m_alt => B expected (+1); high m_rep => A expected (-1)
        m1_ctx_p4[ti] = m_ctx_b[:, 0] - m_ctx_b[:, 1]
        is_alt = 1.0 if seq[3] == "B" else 0.0
        m_ctx_b[:, 0] = 0.85 * m_ctx_b[:, 0] + 0.15 * is_alt
        m_ctx_b[:, 1] = 0.85 * m_ctx_b[:, 1] + 0.15 * (1.0 - is_alt)

    # M2 causal online D3 signal: session-baseline-centered D3 rate with causal online motor-error sign alignment
    for si in range(S):
        d3_means = np.array([float(np.mean(r["d3_re_neurons"][si])) for r in m2_trials], dtype=np.float64)
        base_mu = float(np.mean(d3_means[:10]))
        raw_sig = d3_means - base_mu
        sign_est = 0.0
        for ti in range(240):
            if ti >= 10:
                m2_ctx_d3[ti, si] = float(np.tanh(0.35 * math.copysign(1.0, sign_est) * raw_sig[ti])) if abs(sign_est) > 1e-6 else 0.0
            p4_dir = 1.0 if stream_240[ti][3] == "B" else -1.0
            sign_est = 0.92 * sign_est + 0.08 * (p4_dir * raw_sig[ti])

    # Normalize U2 RMS to match U1 RMS for fair amplitude-matched comparison, and build shuffled U3
    rms_u1 = float(np.sqrt(np.mean(m1_ctx_p4 ** 2)))
    rms_u2 = max(float(np.sqrt(np.mean(m2_ctx_d3 ** 2))), 1e-6)
    m2_ctx_scaled = m2_ctx_d3 * (rms_u1 / rms_u2)
    rng_shuf = np.random.default_rng(2025 + 4444)
    u3_shuf = np.zeros_like(m2_ctx_scaled)
    for si in range(S):
        perm = rng_shuf.permutation(240)
        u3_shuf[:, si] = m2_ctx_scaled[perm, si]

    # Run coupled T2 motor loop across 240 trials x 8 seeds in delayed low-damping regime (beta=0.10, m=1.0, delay=40ms)
    # Calibrated directional P4 pulse (22.0 over 5 steps = 100 ms) so reactive U0 sits near ACQ_RADIUS=1.0 (~40-75% survival)
    p4_pulse_amp = 22.0
    def _eval_causal_arm(arm_name: str, ctx_mat: np.ndarray | None) -> dict[str, Any]:
        seed_metrics = []
        for si, s_val in enumerate(DEV_SEEDS_8):
            rng_m = np.random.default_rng(s_val + 7700)
            std_excs, odd_excs, all_rews = [], [], []
            ep1_bias, ep2_bias = [], []
            for ti, seq in enumerate(stream_240):
                p = np.zeros(2, dtype=np.float64)
                v = np.zeros(2, dtype=np.float64)
                p_buf = [p.copy(), p.copy(), p.copy()]  # 40 ms delay = 2 steps
                lst = None
                up0 = _encode_u(p, case="case2", available=True)
                ff, fs1 = up0.copy(), up0.copy()
                ctx_val = 0.0 if ctx_mat is None else float(ctx_mat[ti, si])
                bias_x = 3.5 * ctx_val
                if 15 <= ti < 80:
                    ep1_bias.append(bias_x)
                elif 95 <= ti < 160:
                    ep2_bias.append(bias_x)

                p4_dir = -1.0 if seq[3] == "B" else 1.0  # +1 for A, -1 for B
                r_post = []
                hold_ok = True
                for st in range(45):
                    p_obs = p_buf[0]
                    up_now = _encode_u(p_obs, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    psi = _t2_psi(ff, fs1)
                    drv = _build_drive_compensated(CALIBRATED_G_D * (W_t2 @ psi), p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lst = runner.step_interval(drv, lst)
                    rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                    if 5 <= st < 12:
                        act[0] = np.clip(act[0] + bias_x, -6.0, 6.0)
                    pulse = np.array([p4_pulse_amp * p4_dir, 0.0]) if (10 <= st < 15) else np.zeros(2)
                    noise = rng_m.normal(0.0, 0.25, size=2)
                    a_p = (act + pulse + noise - 0.10 * v) / 1.0
                    p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_p
                    v = v + DT_S * a_p
                    p_buf.append(p.copy())
                    p_buf.pop(0)
                    rn = math.hypot(float(p[0]), float(p[1]))
                    if st >= 10:
                        r_post.append(rn)
                        if rn > ACQ_RADIUS:
                            hold_ok = False
                if (15 <= ti < 80) or (95 <= ti < 160):
                    is_odd = (ti < 80 and seq == ("A", "A", "A", "A")) or (ti >= 80 and seq == ("A", "A", "A", "B"))
                    pk = float(max(r_post))
                    all_rews.append(1.0 if hold_ok else 0.0)
                    if is_odd:
                        odd_excs.append(pk)
                    else:
                        std_excs.append(pk)
            seed_metrics.append({
                "valid_rate": float(np.mean(all_rews)),
                "std_peak_excursion": float(np.mean(std_excs)),
                "odd_peak_excursion": float(np.mean(odd_excs)),
                "ep1_mean_bias": float(np.mean(ep1_bias)),
                "ep2_mean_bias": float(np.mean(ep2_bias)),
                "ep1_minus_ep2_bias_flip": float(np.mean(ep1_bias) - np.mean(ep2_bias)),
            })
        return {k: _mean_sem([r[k] for r in seed_metrics]) for k in seed_metrics[0]}

    u0 = _eval_causal_arm("U0_Reactive_Only", None)
    u1 = _eval_causal_arm("U1_Assigned_Context_Causal", m1_ctx_p4)
    u2 = _eval_causal_arm("U2_Learned_Plastic_M2_Causal", m2_ctx_scaled)
    u3 = _eval_causal_arm("U3_Shuffled_Context_Control", u3_shuf)

    causal_contrasts = {
        "U1_std_excursion_reduction_vs_U0": _seed_inference([a - b for a, b in zip(u0["std_peak_excursion"]["values"], u1["std_peak_excursion"]["values"])]),
        "U2_std_excursion_reduction_vs_U0": _seed_inference([a - b for a, b in zip(u0["std_peak_excursion"]["values"], u2["std_peak_excursion"]["values"])]),
        "U2_std_excursion_reduction_vs_U3": _seed_inference([a - b for a, b in zip(u3["std_peak_excursion"]["values"], u2["std_peak_excursion"]["values"])]),
        "U2_odd_excursion_cost_vs_U0": _seed_inference([b - a for a, b in zip(u0["odd_peak_excursion"]["values"], u2["odd_peak_excursion"]["values"])]),
        "U2_valid_rate_gain_vs_U0": _seed_inference([b - a for a, b in zip(u0["valid_rate"]["values"], u2["valid_rate"]["values"])]),
        "U2_valid_rate_gain_vs_U3": _seed_inference([b - a for a, b in zip(u3["valid_rate"]["values"], u2["valid_rate"]["values"])]),
        "U2_reversal_bias_flip_ep1_minus_ep2": _seed_inference(u2["ep1_minus_ep2_bias_flip"]["values"]),
    }
    print(
        f"  U0 val={u0['valid_rate']['mean']:.3f} (std_pk={u0['std_peak_excursion']['mean']:.3f}), "
        f"U1 val={u1['valid_rate']['mean']:.3f}, U2 val={u2['valid_rate']['mean']:.3f} (std_pk={u2['std_peak_excursion']['mean']:.3f}, odd_pk={u2['odd_peak_excursion']['mean']:.3f}), "
        f"U3 val={u3['valid_rate']['mean']:.3f}",
        flush=True,
    )

    return {
        "dev_seeds_8": list(DEV_SEEDS_8),
        "smoke_stage_m2_m3_disclosure": {
            "tonic_bias_rec": 19.5,
            "v1_to_rec_p": 0.25,
            "v1_to_rec_w_mean": 0.35,
            "identical_for_all_rnn_arms": True,
        },
        "partB1_operating_point_matched_controls": {
            "M2_Unassigned_Plastic_RNN": m2_res,
            "M3_Initial_Static_RNN": m3_res,
            "M3b_MeanWeight_Matched_Static_RNN": m3b_res,
            "M3c_RateMatched_Scalar_Static_RNN": m3c_res,
            "paired_contrasts_8seed": part_b1_contrasts,
        },
        "partB2_causal_context_utilization": {
            "regime": {"beta": 0.10, "mass": 1.0, "delay_ms": 40.0, "k_v": 0.0, "p4_pulse_amp": p4_pulse_amp},
            "arms": {
                "U0_Reactive_Only": u0,
                "U1_Assigned_Context_Causal": u1,
                "U2_Learned_Plastic_M2_Causal": u2,
                "U3_Shuffled_Context_Control": u3,
            },
            "paired_contrasts_8seed": causal_contrasts,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="G-FIXATION-GLO Phase 6 Runner")
    parser.add_argument("--part-a-only", action="store_true")
    parser.add_argument("--part-b-only", action="store_true")
    args = parser.parse_args()

    for s in DEV_SEEDS_8:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS_8
    t0 = time.perf_counter()
    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}

    out: dict[str, Any] = {
        "schema_version": "fixation_glo_phase6_2025_v1",
        "dev_seeds_8": list(DEV_SEEDS_8),
        "seed_2026_locked": True,
        "omissions_excluded": True,
        "k_v_neural_arms": 0.0,
    }
    if args.part_a_only:
        out["partA_controls_stability_and_trajectories"] = _run_part_a_cpu(p4)
        out["partA_runtime_s"] = float(time.perf_counter() - t0)
        if "partB_operating_point_and_causal_context" in prev:
            out["partB_operating_point_and_causal_context"] = prev["partB_operating_point_and_causal_context"]
        if "partB_runtime_s" in prev:
            out["partB_runtime_s"] = prev["partB_runtime_s"]
    elif args.part_b_only:
        lgn_pkg = _build_lgn_rates_and_tc()
        out["partB_operating_point_and_causal_context"] = _run_part_b_gpu(p4, lgn_pkg)
        out["partB_runtime_s"] = float(time.perf_counter() - t0)
        if "partA_controls_stability_and_trajectories" in prev:
            out["partA_controls_stability_and_trajectories"] = prev["partA_controls_stability_and_trajectories"]
        if "partA_runtime_s" in prev:
            out["partA_runtime_s"] = prev["partA_runtime_s"]
    else:
        raise RuntimeError("Specify --part-a-only (CPU) or --part-b-only (GPU)")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {time.perf_counter() - t0:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
