#!/usr/bin/env python3
"""Fixation Priorities 1 & 2 (seed 2025 ONLY; k_v=0.0; seed 2026 strictly locked):
1. Empirical verification of Var(Delta w) proportional to eta^2 / sigma_xi^2 on the actual
   local node-perturbation learning rule across {const_eta, eta_prop_sigma, eta_prop_sigma_sq}.
2. Stability-plasticity trade-off comparing B4_annealed_eta, B6_local_synaptic_consolidation,
   and B7_coordinated_eta_sigma_sq across 5 post-acquisition interventions (ep=61..100):
   unchanged env, transient disturbance, persistent plant perturbation, increased sensory noise,
   and changed initial conditions.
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

ROOT = Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_autonomous_damping_study import _AXIS_SEGREGATED_MASK_4X8  # noqa: E402
from run_fixation_diagnostic_oracle_and_5factor_audit import _verify_plant_parity  # noqa: E402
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
    JitLifRunner,
    _dev_starts_2025,
    _encode_u,
    build_dev100,
    verify_jit_equivalence,
)
from run_fixation_stage1_mechanistic_dissection import _guard_seed  # noqa: E402
from run_fixation_timescale_factorial import QU, QV, QX  # noqa: E402

OUT_JSON = ROOT / "results/fixation_boat/stage1_stability_plasticity_and_variance_2025.json"


def _plant_step_custom(
    p: np.ndarray,
    v: np.ndarray,
    act: np.ndarray,
    *,
    beta: float = BETA,
    act_gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """2D planar plant step with configurable damping beta and motor gain."""
    a = act_gain * act - beta * v
    v_next = v + DT_S * a
    p_next = p + DT_S * v + 0.5 * (DT_S ** 2) * a
    return p_next, v_next


def _eval_controller_env(
    runner: JitLifRunner,
    *,
    W: np.ndarray,
    starts: list[np.ndarray],
    n_intervals: int,
    pool_offsets: np.ndarray,
    beta: float = BETA,
    act_gain: float = 1.0,
    sens_noise_sd: float = 0.0,
    init_vels: list[np.ndarray] | None = None,
    seed_noise: int = 8800,
) -> dict[str, float]:
    """Evaluate T1 fast-slow controller under configurable plant/noise/ICs at k_v=0."""
    rng_n = np.random.default_rng(seed_noise)
    a_f = DT_S / 0.020
    a_s = DT_S / 0.100
    n_s = len(starts)
    j_vals, o2_vals, occs = [], [], []
    n_acq, n_sust = 0, 0

    for si, p0 in enumerate(starts):
        p = np.asarray(p0, dtype=np.float64).copy()
        v = np.asarray(init_vels[si], dtype=np.float64).copy() if init_vels is not None else np.zeros(2, dtype=np.float64)
        lif_state = None
        p_obs0 = p + (rng_n.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
        f_fast = _encode_u(p_obs0, case="case2", available=True).copy()
        f_slow = f_fast.copy()
        trial_state = "ACQUISITION"
        iti_cnt, act_cnt, n_comp, in_fix = 0, 0, 0, 0
        ever_acq = False
        j_ep, o2_ep = 0.0, 0.0
        prev_r = math.hypot(float(p[0]), float(p[1]))

        for _ in range(n_intervals):
            avail = trial_state != "ITI"
            p_obs = p + (rng_n.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
            up_now = _encode_u(p_obs, case="case2", available=avail)
            f_fast = (1.0 - a_f) * f_fast + a_f * up_now
            f_slow = (1.0 - a_s) * f_slow + a_s * up_now
            d_fs = np.maximum(0.0, 5.0 * (f_fast - f_slow)) if avail else np.zeros(4, dtype=np.float64)
            psi = np.concatenate([f_fast if avail else np.zeros(4, dtype=np.float64), d_fs])
            motor_amps = CALIBRATED_G_D * (W @ psi)
            drive = _build_drive_compensated(motor_amps, p_obs, avail, pool_offsets=pool_offsets, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                -6.0,
                6.0,
            )
            p, v = _plant_step_custom(p, v, act, beta=beta, act_gain=act_gain)

            r_sq = float(np.dot(p, p))
            r_now = math.sqrt(r_sq)
            j_ep += DT_S * (QX * r_sq + QV * float(np.dot(v, v)) + QU * float(np.dot(act, act)))
            o2_ep += 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
            prev_r = r_now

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
        occs.append(float(in_fix / max(n_intervals, 1)))

    return {
        "normative_J_mean": float(np.mean(j_vals)),
        "shaped_O2_mean": float(np.mean(o2_vals)),
        "acquisition_rate": float(n_acq / n_s),
        "sustained_fixation_rate": float(n_sust / n_s),
        "mean_occupancy": float(np.mean(occs)),
    }


def _arm_schedule(arm_name: str, ep: int, eta0: float, r_bar: float) -> tuple[float, float]:
    if arm_name == "B4_annealed_eta":
        return eta0 / (1.0 + (ep / 25.0) ** 2), 0.85
    if arm_name == "B6_local_synaptic_consolidation":
        gate = 1.0 / (1.0 + 3.0 * max(0.0, r_bar))
        return eta0 * gate, 0.85 * math.sqrt(gate)
    if arm_name == "B7_coordinated_eta_sigma_sq":
        sig = max(0.20, 0.85 * math.exp(-ep / 40.0))
        return eta0 * ((sig / 0.85) ** 2), sig
    raise ValueError(f"Unknown arm_name={arm_name!r}")


def _train_episodes(
    runner: JitLifRunner,
    *,
    arm_name: str,
    W_init: np.ndarray,
    W_anchor_init: np.ndarray,
    r_bar_init: float,
    eta0: float,
    starts_train: list[np.ndarray],
    ep_start: int,
    ep_end: int,
    rng: np.random.Generator,
    beta: float = BETA,
    act_gain: float = 1.0,
    sens_noise_sd: float = 0.0,
    kick_ep_end: int = 0,
    init_vel_scale: float = 2.0,
    init_vels: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run closed-loop biological plasticity episodes and return final (W, W_anchor, r_bar, drift)."""
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = W_init.copy()
    W_anchor = W_anchor_init.copy()
    r_bar = float(r_bar_init)
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    w_norm_target = 2.8

    for ep in range(ep_start, ep_end + 1):
        eta, sigma_xi = _arm_schedule(arm_name, ep, eta0, r_bar)
        p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
        if init_vels is not None:
            v = np.asarray(init_vels[(ep - 1) % len(init_vels)], dtype=np.float64).copy()
        else:
            v = rng.uniform(-init_vel_scale, init_vel_scale, size=2)
        lif_state = None
        p_obs0 = p + (rng.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
        up0 = _encode_u(p_obs0, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p_obs0[0]), float(p_obs0[1]))

        for step_i in range(150):
            if ep <= kick_ep_end and step_i == 60:
                v = v + np.array([3.0, -3.0], dtype=np.float64)
            p_obs = p + (rng.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
            up_now = _encode_u(p_obs, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs = (1.0 - a_s) * fs + a_s * up_now
            d_fs = np.maximum(0.0, 5.0 * (ff - fs))
            psi = np.concatenate([ff, d_fs])

            xi = rng.normal(0.0, sigma_xi, size=4)
            motor_amps = CALIBRATED_G_D * (W @ psi) + xi
            drive = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)

            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                -6.0,
                6.0,
            )
            p, v = _plant_step_custom(p, v, act, beta=beta, act_gain=act_gain)

            post_term = xi / (sigma_xi ** 2)
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)

            p_obs_next = p + (rng.normal(0.0, sens_noise_sd, size=2) if sens_noise_sd > 0.0 else 0.0)
            r_sq = float(np.dot(p_obs_next, p_obs_next))
            r_now = math.sqrt(r_sq)
            raw_rew = 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
            prev_r = r_now

            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
            if arm_name == "B6_local_synaptic_consolidation":
                raw_dw = raw_dw - 0.004 * (W - W_anchor) * mask
            W_clip = np.clip(W + raw_dw, 0.0, 3.0) * mask
            W = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))
            if arm_name == "B6_local_synaptic_consolidation" and r_bar > 0.25:
                W_anchor = 0.97 * W_anchor + 0.03 * W

    return W, W_anchor, r_bar, float(np.linalg.norm(W - W_init))


def _part1_variance_law_verification(
    runner: JitLifRunner,
    *,
    W_ref: np.ndarray,
    eta0: float,
    starts_train: list[np.ndarray],
) -> dict[str, Any]:
    """Measure Var(raw_dw) and Var(eff_dw) on frozen W_ref across sigma_xi and 3 schedules."""
    mask = _AXIS_SEGREGATED_MASK_4X8
    mask_idx = mask > 0.5
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    w_norm_target = 2.8
    sigma_grid = [0.85, 0.425, 0.2125]
    schedules = ("const_eta", "eta_prop_sigma", "eta_prop_sigma_sq")
    out: dict[str, Any] = {"sigma_grid": sigma_grid, "schedules": {}}

    for sched in schedules:
        rows = []
        for sig in sigma_grid:
            if sched == "const_eta":
                eta = eta0
            elif sched == "eta_prop_sigma":
                eta = eta0 * (sig / 0.85)
            else:
                eta = eta0 * ((sig / 0.85) ** 2)

            rng = np.random.default_rng(2025 + 900)
            r_bar = 0.0
            raw_dws, eff_dws = [], []
            rew_vars, psi_sq_means = [], []

            for ep in range(1, 9):
                p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
                v = rng.uniform(-2.0, 2.0, size=2)
                lif_state = None
                up0 = _encode_u(p, case="case2", available=True)
                ff, fs = up0.copy(), up0.copy()
                elig = np.zeros_like(W_ref)
                el_hist = [np.zeros_like(W_ref)] * 2
                prev_r = math.hypot(float(p[0]), float(p[1]))

                for _ in range(150):
                    up_now = _encode_u(p, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs = (1.0 - a_s) * fs + a_s * up_now
                    d_fs = np.maximum(0.0, 5.0 * (ff - fs))
                    psi = np.concatenate([ff, d_fs])
                    psi_sq_means.append(float(np.mean(psi ** 2)))

                    xi = rng.normal(0.0, sig, size=4)
                    motor_amps = CALIBRATED_G_D * (W_ref @ psi) + xi
                    drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lif_state = runner.step_interval(drive, lif_state)

                    rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(
                        np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                        -6.0,
                        6.0,
                    )
                    p, v = _plant_step_custom(p, v, act)
                    post_term = xi / (sig ** 2)
                    elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask
                    el_hist.append(elig.copy())
                    el_used = el_hist.pop(0)

                    r_sq = float(np.dot(p, p))
                    r_now = math.sqrt(r_sq)
                    raw_rew = 0.5 * ((prev_r - r_now) / DT_S) + 2.0 * math.exp(-r_sq / 2.0) - 0.02 * float(np.dot(act, act))
                    prev_r = r_now
                    r_bar = 0.95 * r_bar + 0.05 * raw_rew
                    rew_vars.append(raw_rew - r_bar)

                    raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask
                    W_clip = np.clip(W_ref + raw_dw, 0.0, 3.0) * mask
                    W_next = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))
                    eff_dw = W_next - W_ref
                    raw_dws.append(raw_dw[mask_idx])
                    eff_dws.append(eff_dw[mask_idx])

            raw_arr = np.asarray(raw_dws, dtype=np.float64)
            eff_arr = np.asarray(eff_dws, dtype=np.float64)
            var_raw = float(np.mean(np.var(raw_arr, axis=0)))
            var_eff = float(np.mean(np.var(eff_arr, axis=0)))
            sig_r_sq = float(np.var(np.asarray(rew_vars, dtype=np.float64)))
            psi_sq = float(np.mean(psi_sq_means))
            # Analytical variance prediction under stationary uncorrelated eligibility increments:
            var_theo = float((eta ** 2) * (DT_S ** 2) * sig_r_sq * (alpha_e / (2.0 - alpha_e)) * (psi_sq / (sig ** 2)))
            rows.append({
                "sigma_xi": float(sig),
                "eta": float(eta),
                "var_raw_dw": var_raw,
                "var_eff_dw": var_eff,
                "var_theoretical_approx": var_theo,
            })

        log_s = np.log([r["sigma_xi"] for r in rows])
        log_vr = np.log([max(r["var_raw_dw"], 1e-30) for r in rows])
        log_ve = np.log([max(r["var_eff_dw"], 1e-30) for r in rows])
        slope_raw = float(np.polyfit(log_s, log_vr, 1)[0])
        slope_eff = float(np.polyfit(log_s, log_ve, 1)[0])
        out["schedules"][sched] = {
            "rows": rows,
            "empirical_loglog_slope_raw": slope_raw,
            "empirical_loglog_slope_eff": slope_eff,
        }
        print(f"  [Part 1] {sched}: loglog_slope(raw)={slope_raw:+.3f}, loglog_slope(eff)={slope_eff:+.3f}", flush=True)

    return out


def _part2_stability_plasticity(
    runner: JitLifRunner,
    *,
    eta0: float,
    starts_train: list[np.ndarray],
    starts_eval: list[np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Compare B4, B6, B7 across 5 post-acquisition interventions (ep=61..100)."""
    mask = _AXIS_SEGREGATED_MASK_4X8
    starts_ood = [
        np.array([7.0 * math.cos(2.0 * math.pi * i / 20.0 + math.pi / 20.0), 7.0 * math.sin(2.0 * math.pi * i / 20.0 + math.pi / 20.0)], dtype=np.float64)
        for i in range(20)
    ]
    vels_ood = [
        np.array([1.5 if i % 2 == 0 else -1.5, -1.5 if i % 2 == 0 else 1.5], dtype=np.float64)
        for i in range(20)
    ]

    results: dict[str, Any] = {}
    for arm_name in ("B4_annealed_eta", "B6_local_synaptic_consolidation", "B7_coordinated_eta_sigma_sq"):
        print(f"  [Part 2] Training {arm_name} ep=1..60...", flush=True)
        rng0 = np.random.default_rng(seed + 303)
        W0 = np.full((4, 8), 0.30, dtype=np.float64) * mask
        W_60, W_anc_60, r_bar_60, _ = _train_episodes(
            runner,
            arm_name=arm_name,
            W_init=W0,
            W_anchor_init=W0,
            r_bar_init=0.0,
            eta0=eta0,
            starts_train=starts_train,
            ep_start=1,
            ep_end=60,
            rng=rng0,
        )
        ep60_nom = _eval_controller_env(runner, W=W_60, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)
        ep60_pert = _eval_controller_env(runner, W=W_60, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, beta=0.25, act_gain=0.55)
        ep60_ood = _eval_controller_env(runner, W=W_60, starts=starts_ood, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, init_vels=vels_ood)

        branches: dict[str, Any] = {}

        # E1: Unchanged environment
        W1, _, _, d1 = _train_episodes(
            runner, arm_name=arm_name, W_init=W_60, W_anchor_init=W_anc_60, r_bar_init=r_bar_60,
            eta0=eta0, starts_train=starts_train, ep_start=61, ep_end=100, rng=np.random.default_rng(seed + 401),
        )
        branches["E1_unchanged_env"] = {
            "ep60_eval": ep60_nom,
            "ep100_eval": _eval_controller_env(runner, W=W1, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS),
            "post_acq_weight_drift": d1,
        }

        # E2: Transient disturbance (kick ep=61..70, nominal ep=71..100)
        W2a, Wa2a, rb2a, d2a = _train_episodes(
            runner, arm_name=arm_name, W_init=W_60, W_anchor_init=W_anc_60, r_bar_init=r_bar_60,
            eta0=eta0, starts_train=starts_train, ep_start=61, ep_end=70, rng=np.random.default_rng(seed + 402), kick_ep_end=70,
        )
        e2_ep70 = _eval_controller_env(runner, W=W2a, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS)
        W2b, _, _, d2b = _train_episodes(
            runner, arm_name=arm_name, W_init=W2a, W_anchor_init=Wa2a, r_bar_init=rb2a,
            eta0=eta0, starts_train=starts_train, ep_start=71, ep_end=100, rng=np.random.default_rng(seed + 403),
        )
        branches["E2_transient_disturbance"] = {
            "ep70_post_kick_eval": e2_ep70,
            "ep100_recovery_eval": _eval_controller_env(runner, W=W2b, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS),
            "post_acq_weight_drift": float(np.linalg.norm(W2b - W_60)),
        }

        # E3: Persistent plant perturbation (act_gain=0.55, beta=0.25)
        W3, _, _, d3 = _train_episodes(
            runner, arm_name=arm_name, W_init=W_60, W_anchor_init=W_anc_60, r_bar_init=r_bar_60,
            eta0=eta0, starts_train=starts_train, ep_start=61, ep_end=100, rng=np.random.default_rng(seed + 404),
            beta=0.25, act_gain=0.55,
        )
        branches["E3_persistent_plant_perturbation"] = {
            "ep60_zero_shot_perturbed": ep60_pert,
            "ep100_perturbed_eval": _eval_controller_env(runner, W=W3, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, beta=0.25, act_gain=0.55),
            "post_acq_weight_drift": d3,
        }

        # E4: Increased sensory noise (sigma_sens = 0.35)
        W4, _, _, d4 = _train_episodes(
            runner, arm_name=arm_name, W_init=W_60, W_anchor_init=W_anc_60, r_bar_init=r_bar_60,
            eta0=eta0, starts_train=starts_train, ep_start=61, ep_end=100, rng=np.random.default_rng(seed + 405),
            sens_noise_sd=0.35,
        )
        branches["E4_increased_sensory_noise"] = {
            "ep100_clean_eval": _eval_controller_env(runner, W=W4, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS),
            "ep100_noisy_eval": _eval_controller_env(runner, W=W4, starts=starts_eval, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, sens_noise_sd=0.35),
            "post_acq_weight_drift": d4,
        }

        # E5: Changed initial conditions (OOD r=7.0, rotated, nonzero v0)
        W5, _, _, d5 = _train_episodes(
            runner, arm_name=arm_name, W_init=W_60, W_anchor_init=W_anc_60, r_bar_init=r_bar_60,
            eta0=eta0, starts_train=starts_ood, ep_start=61, ep_end=100, rng=np.random.default_rng(seed + 406),
            init_vels=vels_ood,
        )
        branches["E5_changed_initial_conditions"] = {
            "ep60_zero_shot_ood": ep60_ood,
            "ep100_ood_eval": _eval_controller_env(runner, W=W5, starts=starts_ood, n_intervals=400, pool_offsets=RECRUIT_OFFSETS, init_vels=vels_ood),
            "post_acq_weight_drift": d5,
        }

        results[arm_name] = {
            "ep60_nominal_eval": ep60_nom,
            "branches": branches,
        }
        print(
            f"    {arm_name}: E1={branches['E1_unchanged_env']['ep100_eval']['sustained_fixation_rate']:.2f}, "
            f"E2={branches['E2_transient_disturbance']['ep100_recovery_eval']['sustained_fixation_rate']:.2f}, "
            f"E3={branches['E3_persistent_plant_perturbation']['ep100_perturbed_eval']['sustained_fixation_rate']:.2f} "
            f"(zs={ep60_pert['sustained_fixation_rate']:.2f}), "
            f"E4_clean={branches['E4_increased_sensory_noise']['ep100_clean_eval']['sustained_fixation_rate']:.2f}, "
            f"E5_ood={branches['E5_changed_initial_conditions']['ep100_ood_eval']['sustained_fixation_rate']:.2f} "
            f"(zs={ep60_ood['sustained_fixation_rate']:.2f})",
            flush=True,
        )
    return results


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
    starts_eval = _dev_starts_2025(n_starts=20, radius=5.0)

    # Train B6 to ep=50 for Part 1 variance law verification
    mask = _AXIS_SEGREGATED_MASK_4X8
    W0 = np.full((4, 8), 0.30, dtype=np.float64) * mask
    W_50, _, _, _ = _train_episodes(
        runner, arm_name="B6_local_synaptic_consolidation", W_init=W0, W_anchor_init=W0,
        r_bar_init=0.0, eta0=eta0, starts_train=starts_train, ep_start=1, ep_end=50,
        rng=np.random.default_rng(args.seed + 303),
    )

    print("[Part 1] Verifying exploration-plasticity variance law on actual learning rule...", flush=True)
    part1 = _part1_variance_law_verification(runner, W_ref=W_50, eta0=eta0, starts_train=starts_train)

    print("[Part 2] Running stability-plasticity trade-off across 5 post-acquisition interventions...", flush=True)
    part2 = _part2_stability_plasticity(runner, eta0=eta0, starts_train=starts_train, starts_eval=starts_eval, seed=args.seed)

    res = {
        "schema_version": "fixation_stability_plasticity_and_variance_2025_v1",
        "seed": int(args.seed),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "k_v": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "eta0": float(eta0),
        "runtime_s": float(time.perf_counter() - t0),
        "part1_variance_law_verification": part1,
        "part2_stability_plasticity_interventions": part2,
        "frozen_confirmatory_spec_proposal": {
            "seed_2026_executed": False,
            "requires_owner_authorization": True,
            "basis": "T1 fast-slow position-only (tau_f=20ms, tau_s=100ms, g_diff=5.0, k_v=0.0)",
            "objective": "O2 valley-free radial-progress + Gaussian dwell",
            "candidate_arms": ["B4_annealed_eta", "B6_local_synaptic_consolidation", "B7_coordinated_eta_sigma_sq"],
            "acceptance_criteria": {
                "acquisition_sustained_fixation_min": 0.85,
                "post_acq_retention_min": 0.85,
                "ood_generalization_min": 0.70,
            },
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE in {res['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
