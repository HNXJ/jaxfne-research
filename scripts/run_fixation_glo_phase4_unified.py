#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 4: Stability Boundaries, Plant-Agnostic T2 ON/OFF, Unsignaled Reversal & Unified 960-Reward Loop.

Strictly development seeds [2018..2025] ONLY (held-out seed 2026 strictly locked and NEVER executed;
k_v=0.0 for all neural arms; ZERO omissions).

Supports:
  --part-b-only   : Run Part B (n=8 continuous unsignaled reversal + controls + functional identity) on GPU JAX.
  --part-ac-only  : Run Part A (stability boundaries + plant-agnostic T2) + Part C (ONE unified 960-reward GLO loop
                    + 2x2 behavioral ablations) on CPU jomission058, merging with existing Part B if present.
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

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
T2_GAIN_DIFF = 8.0


def _t2_psi(ff: np.ndarray, fs1: np.ndarray) -> np.ndarray:
    """12D symmetric full-wave ON/OFF sensory feature vector [ff, on1, off1] (zero velocity oracle)."""
    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
    return np.concatenate([ff, on1, off1])


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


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
        "mean_delta_hz": mu,
        "sem_delta_hz": float(sem),
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": float(n_ext / (2 ** n)),
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def _build_lgn_rates_and_tc() -> dict[str, Any]:
    """Zero-DC 4-phase quadrature simple-cell orientation filters with tau_tc=30 ms push-pull filtering."""
    bank = build_lgn_filter_bank(n_grid=5, dt_ms=1.0)
    dur_p = int(round(SLOT_DURATION_MS["p1"]))  # 531 ms
    dur_d = int(round(SLOT_DURATION_MS["d1"]))  # 500 ms

    f_a = generate_grating_frames(bank, duration_ms=float(dur_p), theta_deg=45.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_b = generate_grating_frames(bank, duration_ms=float(dur_p), theta_deg=135.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_d = generate_grating_frames(bank, duration_ms=float(dur_d), contrast=0.0)

    r_a = generate_lgn_rates(bank, f_a)
    r_b = generate_lgn_rates(bank, f_b)
    r_d = generate_lgn_rates(bank, f_d)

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

    W_quad_A = _quad_bank(45.0)
    W_quad_B = _quad_bank(135.0)
    raw_pref = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ W_quad_A), axis=-1)))
    scale = 0.065 / max(raw_pref, 1e-12)
    W_quad_A *= scale
    W_quad_B *= scale

    alpha_tc = 1.0 - math.exp(-1.0 / 30.0)
    b_tc = np.array([alpha_tc], dtype=np.float64)
    a_tc = np.array([1.0, -(1.0 - alpha_tc)], dtype=np.float64)
    theta_tc = 0.015
    rng_test = np.random.default_rng(12345)
    sp_a = rng_test.poisson(r_a * 1e-3)
    sp_b = rng_test.poisson(r_b * 1e-3)
    raw_aa = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_a @ W_quad_A, axis=0) - theta_tc), axis=-1)))
    raw_bb = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_b @ W_quad_B, axis=0) - theta_tc), axis=-1)))
    post_scale = 0.065 / max(0.5 * (raw_aa + raw_bb), 1e-12)
    se_ab = post_scale * float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_a @ W_quad_B, axis=0) - theta_tc), axis=-1)))
    se_ba = post_scale * float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_b @ W_quad_A, axis=0) - theta_tc), axis=-1)))
    sp_pref = 0.065
    sp_orth = 0.5 * (se_ab + se_ba)
    spike_osi = (sp_pref - sp_orth) / max(sp_pref + sp_orth, 1e-12)
    assert spike_osi > 0.65

    return {
        "rates": {"A": r_a, "B": r_b, "D": r_d},
        "W_quad_A": W_quad_A,
        "W_quad_B": W_quad_B,
        "theta_tc": float(theta_tc),
        "post_scale": float(post_scale),
        "b_tc": b_tc,
        "a_tc": a_tc,
        "lgn_spike_level_osi": float(spike_osi),
    }


def _compute_stability_boundaries() -> dict[str, Any]:
    """Exact closed-loop stability boundaries across (beta, mass, delay) for P, T1 (half-wave), T2 (full-wave)."""
    w = np.logspace(-2, 2.3, 1200)
    s = 1j * w
    tau_f = 0.020
    tau_s1 = 0.100
    tau_s2 = 0.250
    H_f = 1.0 / (1.0 + s * tau_f)
    H_s1 = 1.0 / (1.0 + s * tau_s1)
    H_s2 = 1.0 / (1.0 + s * tau_s2)
    T2_GAIN_DIFF = 8.0
    H_diff_t2 = T2_GAIN_DIFF * (H_f - H_s1)
    # Half-wave T1 only acts on outward half-cycle (~0.5 effective duty cycle + inward dead-zone)
    H_diff_t1 = 5.0 * 0.5 * (H_f - H_s1)

    def _eval_pm(beta: float, mass: float, delay_s: float, kp: float, kd: float, h_diff: np.ndarray) -> float:
        L = (kp * H_f + kd * h_diff) * np.exp(-s * delay_s) / (s * (mass * s + beta))
        mag = np.abs(L)
        ang = np.angle(L, deg=True)
        ang = np.where(ang > 0.0, ang - 360.0, ang)
        cross = np.where((mag[:-1] >= 1.0) & (mag[1:] < 1.0))[0]
        if cross.size == 0:
            return -180.0
        idx = int(cross[-1])
        ph = float(ang[idx])
        pm = 180.0 + ph
        if np.any((mag > 1.0) & (ang <= -180.0)):
            return -abs(pm) - 1.0
        return pm

    kp_grid = np.linspace(0.5, 6.0, 24)
    kd_grid = np.linspace(0.0, 3.0, 25)

    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0.0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0.0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0.0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0.0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 0.040),
        ("beta0.15_m1.0_d80ms", 0.15, 1.0, 0.080),
        ("beta0.15_m1.0_d120ms", 0.15, 1.0, 0.120),
    ]
    out_reg: dict[str, Any] = {}
    for rname, beta, mass, d_s in regimes:
        pm_p = max(_eval_pm(beta, mass, d_s, float(kp), 0.0, H_diff_t2) for kp in kp_grid)
        stab_p = sum(1 for kp in kp_grid if _eval_pm(beta, mass, d_s, float(kp), 0.0, H_diff_t2) > 5.0) / float(kp_grid.size)

        pms_t1 = [_eval_pm(beta, mass, d_s, float(kp), float(kd), H_diff_t1) for kp in kp_grid for kd in kd_grid]
        pms_t2 = [_eval_pm(beta, mass, d_s, float(kp), float(kd), H_diff_t2) for kp in kp_grid for kd in kd_grid]
        out_reg[rname] = {
            "beta": beta,
            "mass": mass,
            "delay_ms": d_s * 1000.0,
            "P_only_max_phase_margin_deg": float(pm_p),
            "P_only_stable_frac": float(stab_p),
            "T1_halfwave_max_phase_margin_deg": float(max(pms_t1)),
            "T1_halfwave_stable_frac": float(sum(1 for x in pms_t1 if x > 5.0) / len(pms_t1)),
            "T2_fullwave_max_phase_margin_deg": float(max(pms_t2)),
            "T2_fullwave_stable_frac": float(sum(1 for x in pms_t2 if x > 5.0) / len(pms_t2)),
            "T1_inward_dead_zone_fraction": 0.50,
        }

    # Critical delay tau_crit at beta=0.15, m=1.0, kp=2.0, kd=1.2
    delays_ms = np.linspace(0.0, 200.0, 41)
    tau_crit_p = 0.0
    tau_crit_t2 = 0.0
    for dm in delays_ms:
        if _eval_pm(0.15, 1.0, dm * 1e-3, 2.0, 0.0, H_diff_t2) > 0.0:
            tau_crit_p = float(dm)
        if _eval_pm(0.15, 1.0, dm * 1e-3, 2.0, 1.2, H_diff_t2) > 0.0:
            tau_crit_t2 = float(dm)

    return {
        "regimes": out_reg,
        "tau_crit_ms_P_only_beta0.15": tau_crit_p,
        "tau_crit_ms_T2_ON_OFF_beta0.15": tau_crit_t2,
    }


def _run_part_a_t2_adaptive() -> dict[str, Any]:
    """Train ONE plant-agnostic T2_ON_OFF_Adaptive learner (k_v=0) and evaluate across 5 regimes."""
    from run_fixation_autonomous_damping_study import _AXIS_SEGREGATED_MASK_4X8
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

    def _plant_step_demand(p: np.ndarray, v: np.ndarray, act: np.ndarray, *, beta: float, mass: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        a = (act - beta * v) / mass
        return p + DT_S * v + 0.5 * (DT_S ** 2) * a, v + DT_S * a

    def _generate_disturbance_bank(rng_d: np.random.Generator, *, n_trials: int, n_steps: int, sigma_dist: float, spec_type: str) -> np.ndarray:
        if spec_type == "white":
            return rng_d.normal(0.0, sigma_dist, size=(n_trials, n_steps, 2))
        raise ValueError(spec_type)

    def _train_t1_demand(W_init: np.ndarray, eta0_v: float, starts_tr: list[np.ndarray], ep_end: int, rng_t: np.random.Generator, beta: float) -> np.ndarray:
        mask = _AXIS_SEGREGATED_MASK_4X8
        W = W_init.copy()
        W_anc = W_init.copy()
        rb = 0.0
        af_l, as_l, ae_l = DT_S / 0.020, DT_S / 0.100, DT_S / 0.100
        for ep in range(1, ep_end + 1):
            eta, sig = _arm_schedule("B6_local_synaptic_consolidation", ep, eta0_v, rb)
            p = np.asarray(starts_tr[(ep - 1) % len(starts_tr)], dtype=np.float64).copy()
            v = rng_t.uniform(-1.5, 1.5, size=2)
            lst = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs = up0.copy(), up0.copy()
            el = np.zeros_like(W)
            eh = [np.zeros_like(W)] * 2
            pr = math.hypot(float(p[0]), float(p[1]))
            for _ in range(150):
                up_n = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af_l) * ff + af_l * up_n
                fs = (1.0 - as_l) * fs + as_l * up_n
                psi = np.concatenate([ff, np.maximum(0.0, 5.0 * (ff - fs))])
                xi = rng_t.normal(0.0, sig, size=4)
                drv = _build_drive_compensated(CALIBRATED_G_D * (W @ psi) + xi, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                p, v = _plant_step_demand(p, v, act, beta=beta, mass=1.0)
                el = (1.0 - ae_l) * el + ae_l * np.outer(xi / (sig ** 2), psi) * mask
                eh.append(el.copy())
                eu = eh.pop(0)
                rsq = float(np.dot(p, p))
                rn = math.sqrt(rsq)
                rr = 0.5 * ((pr - rn) / DT_S) + 2.0 * math.exp(-rsq / 2.0) - 0.02 * float(np.dot(act, act))
                pr = rn
                rb = 0.95 * rb + 0.05 * rr
                Wc = np.clip(W + eta * DT_S * (rr - rb) * eu * mask - 0.004 * (W - W_anc) * mask, 0.0, 3.0) * mask
                W = Wc * np.minimum(1.0, 2.8 / np.maximum(np.linalg.norm(Wc, axis=1, keepdims=True), 1e-12))
                if rb > 0.25:
                    W_anc = 0.97 * W_anc + 0.03 * W
        return W

    plant_err = _verify_plant_parity()
    model = build_dev100()
    runner = JitLifRunner(model)
    jit_eq = verify_jit_equivalence(model, runner)
    assert jit_eq["bit_identical"]

    hom_s = _measure_pool_tonic_and_slope(runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = _measure_pool_tonic_and_slope(runner, RECRUIT_OFFSETS)
    eta0 = 4.50 / max(rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6), 1.0)
    starts_train = _dev_starts_2025(12)

    mask_12_axis = np.tile(_AXIS_SEGREGATED_MASK_4X8[:, :4], (1, 3))
    # Biological opponent push-pull mask (4x12, 3 nonnegative plastic weights per motor pool):
    # ff (0..3) & on1 (4..7) -> opposing motor pool; off1 (8..11) -> same-side braking motor pool.
    mask_12_pushpull = np.zeros((4, 12), dtype=np.float64)
    for off_c in (0, 4):
        mask_12_pushpull[1, off_c + 0] = 1.0
        mask_12_pushpull[0, off_c + 2] = 1.0
        mask_12_pushpull[3, off_c + 1] = 1.0
        mask_12_pushpull[2, off_c + 3] = 1.0
    for off_c in (8,):
        mask_12_pushpull[0, off_c + 0] = 1.0
        mask_12_pushpull[1, off_c + 2] = 1.0
        mask_12_pushpull[2, off_c + 1] = 1.0
        mask_12_pushpull[3, off_c + 3] = 1.0

    af, as1 = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.200
    w_norm_target = 4.2

    def _eval_5arms_for_W(W_eval_t2: np.ndarray, beta: float, mass: float, delay_steps: int, *, include_online: bool = False) -> dict[str, Any]:
        rng_e = np.random.default_rng(2025 + 8800)
        n_trials = 30
        thetas = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        n_acq, n_glo, fx_steps = 150, 231, 25
        tot_steps = n_acq + n_glo
        dists = _generate_disturbance_bank(rng_e, n_trials=n_trials, n_steps=tot_steps, sigma_dist=0.45, spec_type="white")

        def _run_arm(kind: str, W_mat: np.ndarray) -> dict[str, Any]:
            acq_l, val_l, rms_l = [], [], []
            for ti in range(n_trials):
                p = np.array([2.5 * math.cos(thetas[ti]), 2.5 * math.sin(thetas[ti])], dtype=np.float64)
                v = np.zeros(2, dtype=np.float64)
                p_buf = [p.copy() for _ in range(delay_steps + 1)]
                lif_state = None
                up0 = _encode_u(p, case="case2", available=True)
                ff, fs1 = up0.copy(), up0.copy()
                acq_ok, hold_ok = False, True
                r_all = []
                for st in range(tot_steps):
                    p_obs = p_buf[0]
                    if kind == "Passive_W0_zero":
                        act = np.zeros(2, dtype=np.float64)
                    elif kind == "Matched_Linear_PD_oracle_ref":
                        act = np.clip(-2.2 * p_obs - 2.0 * v, -6.0, 6.0)
                    else:
                        up_now = _encode_u(p_obs, case="case2", available=True)
                        ff = (1.0 - af) * ff + af * up_now
                        fs1 = (1.0 - as1) * fs1 + as1 * up_now
                        if kind in ("T2_ON_OFF_Adaptive", "T2_ON_OFF_OnlineAdapt", "T2_myopic_unconstrained"):
                            psi = _t2_psi(ff, fs1)
                        else:
                            psi = np.concatenate([ff, np.maximum(0.0, 5.0 * (ff - fs1))])
                        motor_amps = CALIBRATED_G_D * (W_mat @ psi)
                        drive = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                        spk, lif_state = runner.step_interval(drive, lif_state)
                        rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                        act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
                    p, v = _plant_step_demand(p, v, act + dists[ti, st], beta=beta, mass=mass)
                    p_buf.append(p.copy())
                    p_buf.pop(0)
                    r_now = math.hypot(float(p[0]), float(p[1]))
                    r_all.append(r_now)
                    if st == n_acq - 1:
                        acq_ok = bool(r_now <= ACQ_RADIUS)
                    elif st >= n_acq + fx_steps and r_now > ACQ_RADIUS:
                        hold_ok = False
                acq_l.append(1.0 if acq_ok else 0.0)
                val_l.append(1.0 if (acq_ok and hold_ok) else 0.0)
                rms_l.append(float(np.sqrt(np.mean(np.square(r_all)))))
            return {"acq_rate": float(np.mean(acq_l)), "valid_reward_rate": float(np.mean(val_l)), "mean_rms_r": float(np.mean(rms_l))}

        W_p_base = W_t1.copy()
        W_p_base[:, 4:8] = 0.0
        p_cands = [(sc, _run_arm("Best_Position_only_P", W_p_base * sc)) for sc in (0.75, 1.0, 1.5, 2.0)]
        best_sc, best_p = max(p_cands, key=lambda x: (x[1]["valid_reward_rate"], -x[1]["mean_rms_r"]))
        res_t1 = _run_arm("Learned_T1_B6_spiking", W_t1)
        res_t2 = _run_arm("T2_ON_OFF_Adaptive", W_eval_t2)
        out_r = {
            "Passive_W0_zero": _run_arm("Passive_W0_zero", W_t1),
            "Best_Position_only_P": {**best_p, "best_pos_gain_scale": best_sc},
            "Learned_T1_B6_spiking": res_t1,
            "T2_ON_OFF_Adaptive": res_t2,
            "Matched_Linear_PD_oracle_ref": _run_arm("Matched_Linear_PD_oracle_ref", W_t1),
            "T2_minus_P_delta": float(res_t2["valid_reward_rate"] - best_p["valid_reward_rate"]),
            "T2_minus_T1_delta": float(res_t2["valid_reward_rate"] - res_t1["valid_reward_rate"]),
        }
        if include_online:
            # Continue adapting W_t2 for 30 episodes with exact same plant-agnostic local rule (ZERO beta/mass/v)
            W_onl, W_anc_onl = W_eval_t2.copy(), W_eval_t2.copy()
            rb_onl = 0.5
            rng_onl = np.random.default_rng(2025 + int(round(beta * 100 + mass * 10)))
            for ep_o in range(51, 81):
                eta_o, sig_o = _arm_schedule("B6_local_synaptic_consolidation", ep_o, eta0, rb_onl)
                p_o = np.asarray(starts_train[(ep_o - 1) % len(starts_train)], dtype=np.float64).copy()
                v_o = rng_onl.uniform(-1.5, 1.5, size=2)
                lst_o = None
                up0_o = _encode_u(p_o, case="case2", available=True)
                ff_o, fs1_o = up0_o.copy(), up0_o.copy()
                el_o = np.zeros_like(W_onl)
                eh_o = [np.zeros_like(W_onl)] * 2
                pr_o = math.hypot(float(p_o[0]), float(p_o[1]))
                for _ in range(150):
                    up_n_o = _encode_u(p_o, case="case2", available=True)
                    ff_o = (1.0 - af) * ff_o + af * up_n_o
                    fs1_o = (1.0 - as1) * fs1_o + as1 * up_n_o
                    psi_o = _t2_psi(ff_o, fs1_o)
                    xi_o = rng_onl.normal(0.0, sig_o, size=4)
                    drv_o = _build_drive_compensated(CALIBRATED_G_D * (W_onl @ psi_o) + xi_o, p_o, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk_o, lst_o = runner.step_interval(drv_o, lst_o)
                    rts_o = [float(spk_o[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act_o = np.clip(np.array([F0_DECODER * (rts_o[0] - rts_o[1]) / 60.0, F0_DECODER * (rts_o[2] - rts_o[3]) / 60.0]), -6.0, 6.0)
                    p_o, v_o = _plant_step_demand(p_o, v_o, act_o, beta=beta, mass=mass)
                    el_o = (1.0 - alpha_e) * el_o + alpha_e * np.outer(xi_o / (sig_o ** 2), psi_o) * mask_12_pushpull
                    eh_o.append(el_o.copy())
                    eu_o = eh_o.pop(0)
                    rsq_o = float(np.dot(p_o, p_o))
                    rn_o = math.sqrt(rsq_o)
                    outer_p_o = (0.40 * math.tanh((pr_o - rn_o) / (2.0 * DT_S))) if (rn_o > 1.2) else 0.0
                    near_d_o = 0.80 * float(np.sum((ff_o - fs1_o) ** 2)) * math.exp(-rsq_o / 3.0)
                    rr_o = outer_p_o + 2.5 * math.exp(-rsq_o / 1.5) - near_d_o - 0.015 * float(np.dot(act_o, act_o))
                    pr_o = rn_o
                    rb_onl = 0.95 * rb_onl + 0.05 * rr_o
                    Wc_o = np.clip(W_onl + eta_o * DT_S * (rr_o - rb_onl) * eu_o * mask_12_pushpull - 0.004 * (W_onl - W_anc_onl) * mask_12_pushpull, 0.0, 3.0) * mask_12_pushpull
                    W_onl = Wc_o * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(Wc_o, axis=1, keepdims=True), 1e-12))
                    if rb_onl > 0.40:
                        W_anc_onl = 0.97 * W_anc_onl + 0.03 * W_onl
            res_onl = _run_arm("T2_ON_OFF_OnlineAdapt", W_onl)
            out_r["T2_ON_OFF_OnlineAdapt"] = {
                **res_onl,
                "mean_w_pos": float(np.mean([W_onl[1, 0], W_onl[0, 2], W_onl[3, 1], W_onl[2, 3]])),
                "mean_w_on": float(np.mean([W_onl[1, 4], W_onl[0, 6], W_onl[3, 5], W_onl[2, 7]])),
                "mean_w_off": float(np.mean([W_onl[0, 8], W_onl[1, 10], W_onl[2, 9], W_onl[3, 11]])),
            }
        return out_r

    # 1. Train T2_ON_OFF_Adaptive autonomously on ONE generic regime (beta=0.10, m=1.0, k_v=0.0)
    W_t2 = 0.50 * mask_12_pushpull
    W_anchor = W_t2.copy()
    r_bar = 0.0
    rng = np.random.default_rng(2025 + 707)
    for ep in range(1, 81):
        eta, sigma_xi = _arm_schedule("B6_local_synaptic_consolidation", ep, eta0, r_bar)
        p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
        v = rng.uniform(-1.5, 1.5, size=2)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs1 = up0.copy(), up0.copy()
        elig = np.zeros_like(W_t2)
        el_hist = [np.zeros_like(W_t2)] * 2
        prev_r = math.hypot(float(p[0]), float(p[1]))

        for _ in range(150):
            up_now = _encode_u(p, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs1 = (1.0 - as1) * fs1 + as1 * up_now
            psi = _t2_psi(ff, fs1)
            xi = rng.normal(0.0, sigma_xi, size=4)
            motor_amps = CALIBRATED_G_D * (W_t2 @ psi) + xi
            drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                -6.0,
                6.0,
            )
            p, v = _plant_step_demand(p, v, act, beta=0.10, mass=1.0)
            post_term = xi / (sigma_xi ** 2)
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_term, psi) * mask_12_pushpull
            el_hist.append(elig.copy())
            el_used = el_hist.pop(0)
            r_sq = float(np.dot(p, p))
            r_now = math.sqrt(r_sq)
            outer_prog = (0.40 * math.tanh((prev_r - r_now) / (2.0 * DT_S))) if (r_now > 1.2) else 0.0
            near_damp_pen = 0.80 * float(np.sum((ff - fs1) ** 2)) * math.exp(-r_sq / 3.0)
            raw_rew = outer_prog + 2.5 * math.exp(-r_sq / 1.5) - near_damp_pen - 0.015 * float(np.dot(act, act))
            prev_r = r_now
            r_bar = 0.95 * r_bar + 0.05 * raw_rew
            cons_pull = (-0.004 * (W_t2 - W_anchor) * mask_12_pushpull) if ep >= 45 else 0.0
            raw_dw = eta * DT_S * (raw_rew - r_bar) * el_used * mask_12_pushpull + cons_pull
            W_clip = np.clip(W_t2 + raw_dw, 0.0, 3.0) * mask_12_pushpull
            W_t2 = W_clip * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(W_clip, axis=1, keepdims=True), 1e-12))
            if ep >= 45 and r_bar > 0.40:
                W_anchor = 0.97 * W_anchor + 0.03 * W_t2

    learned_W_t2_summary = {
        "mean_w_pos": float(np.mean([W_t2[1, 0], W_t2[0, 2], W_t2[3, 1], W_t2[2, 3]])),
        "mean_w_on": float(np.mean([W_t2[1, 4], W_t2[0, 6], W_t2[3, 5], W_t2[2, 7]])),
        "mean_w_off": float(np.mean([W_t2[0, 8], W_t2[1, 10], W_t2[2, 9], W_t2[3, 11]])),
        "W_t2": W_t2.tolist(),
    }

    # 2. Failure-mode diagnostic: unconstrained axis-segregated mask + myopic O2 reward trains anti-damping on off1
    W_myo = 0.30 * mask_12_axis
    W_myo_anc = W_myo.copy()
    rb_myo = 0.0
    rng_myo = np.random.default_rng(2025 + 606)
    for ep_m in range(1, 41):
        eta_m, sig_m = _arm_schedule("B6_local_synaptic_consolidation", ep_m, eta0, rb_myo)
        p_m = np.asarray(starts_train[(ep_m - 1) % len(starts_train)], dtype=np.float64).copy()
        v_m = rng_myo.uniform(-1.5, 1.5, size=2)
        lst_m = None
        up0_m = _encode_u(p_m, case="case2", available=True)
        ff_m, fs1_m = up0_m.copy(), up0_m.copy()
        el_m = np.zeros_like(W_myo)
        eh_m = [np.zeros_like(W_myo)] * 2
        pr_m = math.hypot(float(p_m[0]), float(p_m[1]))
        for _ in range(150):
            up_n_m = _encode_u(p_m, case="case2", available=True)
            ff_m = (1.0 - af) * ff_m + af * up_n_m
            fs1_m = (1.0 - as1) * fs1_m + as1 * up_n_m
            psi_m = _t2_psi(ff_m, fs1_m)
            xi_m = rng_myo.normal(0.0, sig_m, size=4)
            drv_m = _build_drive_compensated(CALIBRATED_G_D * (W_myo @ psi_m) + xi_m, p_m, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk_m, lst_m = runner.step_interval(drv_m, lst_m)
            rts_m = [float(spk_m[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act_m = np.clip(np.array([F0_DECODER * (rts_m[0] - rts_m[1]) / 60.0, F0_DECODER * (rts_m[2] - rts_m[3]) / 60.0]), -6.0, 6.0)
            p_m, v_m = _plant_step_demand(p_m, v_m, act_m, beta=0.10, mass=1.0)
            el_m = (1.0 - DT_S / 0.100) * el_m + (DT_S / 0.100) * np.outer(xi_m / (sig_m ** 2), psi_m) * mask_12_axis
            eh_m.append(el_m.copy())
            eu_m = eh_m.pop(0)
            rsq_m = float(np.dot(p_m, p_m))
            rn_m = math.sqrt(rsq_m)
            rr_m = 0.5 * ((pr_m - rn_m) / DT_S) + 2.0 * math.exp(-rsq_m / 2.0) - 0.02 * float(np.dot(act_m, act_m))
            pr_m = rn_m
            rb_myo = 0.95 * rb_myo + 0.05 * rr_m
            Wc_m = np.clip(W_myo + eta_m * DT_S * (rr_m - rb_myo) * eu_m * mask_12_axis - 0.004 * (W_myo - W_myo_anc) * mask_12_axis, 0.0, 3.0) * mask_12_axis
            W_myo = Wc_m * np.minimum(1.0, 2.8 / np.maximum(np.linalg.norm(Wc_m, axis=1, keepdims=True), 1e-12))
            if rb_myo > 0.25:
                W_myo_anc = 0.97 * W_myo_anc + 0.03 * W_myo

    # 3. Train T1 baseline for fair head-to-head comparison (ep_end=60 matching Phase 3)
    W0_t1 = np.full((4, 8), 0.30, dtype=np.float64) * _AXIS_SEGREGATED_MASK_4X8
    W_t1 = _train_t1_demand(W0_t1, eta0, starts_train, 60, np.random.default_rng(2025 + 404), 0.05)

    myo_b50 = _eval_5arms_for_W(W_myo, 0.50, 1.0, 0)["T2_ON_OFF_Adaptive"]
    myo_b05 = _eval_5arms_for_W(W_myo, 0.05, 1.0, 0)["T2_ON_OFF_Adaptive"]
    myopic_unconstrained_T2_diagnostic = {
        "W_off_opposing_mean": float(np.mean([W_myo[1, 8], W_myo[0, 10], W_myo[3, 9], W_myo[2, 11]])),
        "W_off_sameside_mean": float(np.mean([W_myo[0, 8], W_myo[1, 10], W_myo[2, 9], W_myo[3, 11]])),
        "beta0.50_valid_reward_rate": float(myo_b50["valid_reward_rate"]),
        "beta0.05_valid_reward_rate": float(myo_b05["valid_reward_rate"]),
    }

    regimes_eval = {
        "beta0.50_m1.0_d0ms": _eval_5arms_for_W(W_t2, 0.50, 1.0, 0),
        "beta0.05_m1.0_d0ms": _eval_5arms_for_W(W_t2, 0.05, 1.0, 0),
        "beta0.00_m1.0_d0ms": _eval_5arms_for_W(W_t2, 0.00, 1.0, 0, include_online=True),
        "beta0.10_m2.0_d0ms": _eval_5arms_for_W(W_t2, 0.10, 2.0, 0, include_online=True),
        "beta0.15_m1.0_d40ms": _eval_5arms_for_W(W_t2, 0.15, 1.0, 2),
    }
    return {
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "stability_boundaries": _compute_stability_boundaries(),
        "learned_W_t2_summary": learned_W_t2_summary,
        "myopic_unconstrained_T2_diagnostic": myopic_unconstrained_T2_diagnostic,
        "plant_agnostic_T2_vs_baselines": regimes_eval,
        "learned_W_t2_shape": list(W_t2.shape),
        "learned_W_t2_off_channel_norm": float(np.linalg.norm(W_t2[:, 8:12])),
    }, W_t2, runner


def _run_part_b_continuous_reversal(lgn_pkg: dict[str, Any]) -> dict[str, Any]:
    """Continuous 240-trial unsignaled reversal (NO block resets) across n=8 dev seeds on GPU JAX."""
    import functools
    import jax
    import jax.numpy as jnp

    for s in DEV_SEEDS_8:
        _guard_seed(s)
    S = len(DEV_SEEDS_8)
    rngs = [np.random.default_rng(s + 60600) for s in DEV_SEEDS_8]
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_quad_a, w_quad_b = lgn_pkg["W_quad_A"], lgn_pkg["W_quad_B"]
    theta_tc, post_scale = float(lgn_pkg["theta_tc"]), float(lgn_pkg["post_scale"])
    b_tc, a_tc = lgn_pkg["b_tc"], lgn_pkg["a_tc"]

    n_ea, n_eb, n_pv, n_sst = 50, 50, 30, 30
    n_e, n_v1 = 100, 160
    n_ha, n_hr, n_h, n_err = 40, 40, 80, 20
    dt_ms = 1.0

    def _sparse_batch(n_pre: int, n_post: int, p: float, w_mean: float) -> jnp.ndarray:
        mats = []
        for r in rngs:
            m = (r.random((n_pre, n_post)) < p).astype(np.float32)
            mats.append(m * (w_mean / max(p * n_pre, 1.0)))
        return jnp.asarray(np.stack(mats, axis=0), dtype=jnp.float32)

    W_e_pv_j = _sparse_batch(n_e, n_pv, 0.30, 0.42)
    W_e_sst_j = _sparse_batch(n_e, n_sst, 0.25, 0.26)
    W_pv_e_j = _sparse_batch(n_pv, n_e, 0.35, 0.12)
    W_sst_e_j = _sparse_batch(n_sst, n_e, 0.35, 0.10)
    tau_v1_j = jnp.asarray(np.concatenate([np.full(n_e, 20.0), np.full(n_pv, 10.0), np.full(n_sst, 20.0)])[None, :], dtype=jnp.float32)
    decay_ampa = jnp.float32(math.exp(-dt_ms / 4.0))
    decay_pv = jnp.float32(math.exp(-dt_ms / 5.0))
    decay_sst = jnp.float32(math.exp(-dt_ms / 15.0))
    decay_nmda = jnp.float32(math.exp(-dt_ms / 40.0))
    decay_inh_h = jnp.float32(math.exp(-dt_ms / 25.0))
    dt_f32 = jnp.float32(dt_ms)

    @functools.partial(jax.jit, static_argnames=("is_stim", "ablate_ctx", "ablate_td"))
    def _run_slot_jit(state, drv_a_slot, drv_b_slot, slot_mem_snap, m_ctx, key_slot, is_stim, ablate_ctx, ablate_td):
        def _step(st, inp):
            (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_h, ref_h, g_nmda_h, g_inh_h, v_err, ref_err, g_nmda_err, x_std, r_fast, r_mem, fb_err) = st
            da, db, ms_idx = inp
            k1, k2, k3 = jax.random.split(jax.random.fold_in(key_slot, ms_idx), 3)
            tc_a, tc_b = da * x_std[:, 0], db * x_std[:, 1]
            x_std = jnp.stack([
                jnp.clip(x_std[:, 0] + (1.0 - x_std[:, 0]) / 650.0 - 0.25 * x_std[:, 0] * (da * 0.45), 0.12, 1.0),
                jnp.clip(x_std[:, 1] + (1.0 - x_std[:, 1]) / 650.0 - 0.25 * x_std[:, 1] * (db * 0.45), 0.12, 1.0),
            ], axis=1)

            bg_v1 = jax.random.poisson(k1, 0.05, shape=(S, n_v1)).astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1 * decay_ampa
            g_pv_v1 = g_pv_v1 * decay_pv
            g_sst_v1 = g_sst_v1 * decay_sst
            fb_drive = 0.0 if ablate_td else (0.045 * jnp.tanh(fb_err))[:, None]
            g_ampa_v1 = g_ampa_v1.at[:, :n_ea].add((2.2 * tc_a + 0.15 * tc_b)[:, None] + fb_drive + 0.15 * bg_v1[:, :n_ea])
            g_ampa_v1 = g_ampa_v1.at[:, n_ea:n_e].add((2.2 * tc_b + 0.15 * tc_a)[:, None] + fb_drive + 0.15 * bg_v1[:, n_ea:n_e])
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

            r_ea = jnp.sum(sp_v1[:, :n_ea], axis=1) / n_ea * 1000.0
            r_eb = jnp.sum(sp_v1[:, n_ea:n_e], axis=1) / n_eb * 1000.0
            r_fast = jnp.stack([0.96 * r_fast[:, 0] + 0.04 * r_ea, 0.96 * r_fast[:, 1] + 0.04 * r_eb], axis=1)
            r_mem = (0.992 * r_mem + 0.008 * r_fast) if is_stim else (0.9991 * r_mem)

            sel_f = (r_fast[:, 0] - r_fast[:, 1]) / (r_fast[:, 0] + r_fast[:, 1] + 5.0)
            sel_m = (slot_mem_snap[:, 0] - slot_mem_snap[:, 1]) / (slot_mem_snap[:, 0] + slot_mem_snap[:, 1] + 5.0)
            act_gate = jnp.minimum(1.0, (r_fast[:, 0] + r_fast[:, 1]) / 15.0) * jnp.minimum(1.0, (slot_mem_snap[:, 0] + slot_mem_snap[:, 1]) / 10.0)
            prod = sel_f * sel_m * act_gate
            rep_drv = jnp.tanh(3.0 * jnp.maximum(0.0, prod))
            alt_drv = jnp.tanh(3.0 * jnp.maximum(0.0, -prod))

            g_nmda_h = g_nmda_h * decay_nmda
            g_inh_h = g_inh_h * decay_inh_h
            bg_h = jax.random.poisson(k2, 0.05, shape=(S, n_h)).astype(jnp.float32)
            g_nmda_h = g_nmda_h.at[:, :n_ha].add((0.012 * alt_drv)[:, None] + 0.040 * bg_h[:, :n_ha])
            g_nmda_h = g_nmda_h.at[:, n_ha:].add((0.012 * rep_drv)[:, None] + 0.040 * bg_h[:, n_ha:])
            if not ablate_ctx:
                g_inh_h = g_inh_h.at[:, :n_ha].add((0.030 * m_ctx[:, 0] * (0.20 + alt_drv))[:, None])
                g_inh_h = g_inh_h.at[:, n_ha:].add((0.030 * m_ctx[:, 1] * (0.20 + rep_drv))[:, None])
            i_h = g_nmda_h * (0.0 - v_h) + g_inh_h * (-80.0 - v_h) + 15.0
            act_h = ref_h == 0
            v_h = jnp.where(act_h, v_h + (-(v_h + 70.0) + i_h) * (dt_f32 / 25.0), -65.0)
            sp_h = act_h & (v_h >= -50.0)
            v_h = jnp.where(sp_h, -65.0, v_h)
            ref_h = jnp.where(sp_h, 2, jnp.maximum(0, ref_h - 1))

            ctx_alt = jnp.zeros(S, dtype=jnp.float32) if ablate_ctx else m_ctx[:, 0]
            ctx_rep = jnp.zeros(S, dtype=jnp.float32) if ablate_ctx else m_ctx[:, 1]
            err_sig = alt_drv * (1.0 - 0.85 * ctx_alt) + rep_drv * (1.0 - 0.85 * ctx_rep)
            g_nmda_err = g_nmda_err * decay_nmda
            bg_err = jax.random.poisson(k3, 0.05, shape=(S, n_err)).astype(jnp.float32)
            g_nmda_err = g_nmda_err + (0.016 * err_sig)[:, None] + 0.040 * bg_err
            act_err = ref_err == 0
            v_err = jnp.where(act_err, v_err + (-(v_err + 70.0) + g_nmda_err * (0.0 - v_err) + 14.0) * (dt_f32 / 20.0), -65.0)
            sp_err = act_err & (v_err >= -50.0)
            v_err = jnp.where(sp_err, -65.0, v_err)
            ref_err = jnp.where(sp_err, 2, jnp.maximum(0, ref_err - 1))

            err_rate = jnp.sum(sp_err, axis=1) / n_err * 1000.0
            fb_err = 0.9875 * fb_err + 0.0125 * (err_rate / 20.0)
            return (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_h, ref_h, g_nmda_h, g_inh_h, v_err, ref_err, g_nmda_err, x_std, r_fast, r_mem, fb_err), (
                jnp.sum(sp_v1[:, :n_e], axis=1), jnp.sum(sp_h[:, :n_ha], axis=1), jnp.sum(sp_h[:, n_ha:], axis=1), jnp.sum(sp_err, axis=1), alt_drv, rep_drv
            )

        return jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, jnp.arange(drv_a_slot.shape[1])))

    # Continuous 240-trial stream: Ep1 (0..79: 80% AAAB / 20% AAAA), Ep2 (80..159: 80% AAAA / 20% AAAB), Ep3 (160..239: RRRR)
    rng_seq = np.random.default_rng(91001)
    ep1 = [("A", "A", "A", "A") if rng_seq.random() < 0.20 else ("A", "A", "A", "B") for _ in range(80)]
    ep2 = [("A", "A", "A", "B") if rng_seq.random() < 0.20 else ("A", "A", "A", "A") for _ in range(80)]
    ep3 = [tuple("A" if rng_seq.random() < 0.50 else "B" for _ in range(4)) for _ in range(80)]
    stream_240 = ep1 + ep2 + ep3

    def _run_stream(name: str, stream_idx: int, *, ablate_ctx: bool = False, ablate_td: bool = False) -> dict[str, Any]:
        rng_lgn = np.random.default_rng(92001 + stream_idx * 100)
        key_s = jax.random.PRNGKey(92001 + stream_idx * 100)
        # ONE continuous state (NO resets between epochs!)
        state = (
            jnp.full((S, n_v1), -68.0, dtype=jnp.float32), jnp.zeros((S, n_v1), dtype=jnp.int32),
            jnp.zeros((S, n_v1), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.full((S, n_h), -68.0, dtype=jnp.float32), jnp.zeros((S, n_h), dtype=jnp.int32),
            jnp.zeros((S, n_h), dtype=jnp.float32), jnp.zeros((S, n_h), dtype=jnp.float32),
            jnp.full((S, n_err), -68.0, dtype=jnp.float32), jnp.zeros((S, n_err), dtype=jnp.int32), jnp.zeros((S, n_err), dtype=jnp.float32),
            jnp.ones((S, 2), dtype=jnp.float32), jnp.zeros((S, 2), dtype=jnp.float32), jnp.zeros((S, 2), dtype=jnp.float32), jnp.zeros(S, dtype=jnp.float32),
        )
        m_ctx = jnp.full((S, 2), 0.50, dtype=jnp.float32)
        slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]

        trial_records = []
        m_ctx_curve = []
        step_ctr = 0
        for ti, seq in enumerate(stream_240):
            for tok in seq:
                if tok == "X" or tok == STIMULUS_OMITTED:
                    raise RuntimeError("OMISSION FIREWALL VIOLATION!")
            p4_counts = {"V1_E": np.zeros(S), "H_alt": np.zeros(S), "H_rep": np.zeros(S), "H_seq": np.zeros(S), "H_err": np.zeros(S)}
            for sname, r_fixed in slot_order:
                r_mat = (r_a if seq[int(sname[1]) - 1] == "A" else r_b) if sname.startswith("p") else r_fixed
                n_ms = r_mat.shape[0]
                lgn_sp = rng_lgn.poisson(np.broadcast_to(r_mat[None, :, :] * 1e-3, (S, n_ms, r_mat.shape[1])))
                z_a = signal.lfilter(b_tc, a_tc, lgn_sp @ w_quad_a, axis=1)
                z_b = signal.lfilter(b_tc, a_tc, lgn_sp @ w_quad_b, axis=1)
                drv_a = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_a - theta_tc), axis=-1), dtype=jnp.float32)
                drv_b = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_b - theta_tc), axis=-1), dtype=jnp.float32)
                state, (cv1, cha, chr_, cerr, alt_arr, rep_arr) = _run_slot_jit(
                    state, drv_a, drv_b, state[14], m_ctx, jax.random.fold_in(key_s, step_ctr),
                    sname.startswith("p"), ablate_ctx, ablate_td,
                )
                step_ctr += 1
                if sname == "p4":
                    p4_counts["V1_E"] = np.sum(np.asarray(cv1, dtype=np.float64), axis=0) / (n_e * 0.531)
                    p4_counts["H_alt"] = np.sum(np.asarray(cha, dtype=np.float64), axis=0) / (n_ha * 0.531)
                    p4_counts["H_rep"] = np.sum(np.asarray(chr_, dtype=np.float64), axis=0) / (n_hr * 0.531)
                    p4_counts["H_seq"] = (np.sum(np.asarray(cha, dtype=np.float64), axis=0) + np.sum(np.asarray(chr_, dtype=np.float64), axis=0)) / (n_h * 0.531)
                    p4_counts["H_err"] = np.sum(np.asarray(cerr, dtype=np.float64), axis=0) / (n_err * 0.531)
                    if not ablate_ctx:
                        p4_alt_s = jnp.sum(alt_arr[100:], axis=0)
                        p4_rep_s = jnp.sum(rep_arr[100:], axis=0)
                        tot_t = jnp.maximum(p4_alt_s + p4_rep_s, 1e-6)
                        m_ctx = 0.85 * m_ctx + 0.15 * jnp.stack([p4_alt_s / tot_t, p4_rep_s / tot_t], axis=1)
            m_ctx_np = np.asarray(m_ctx, dtype=np.float64)
            m_ctx_curve.append([float(np.mean(m_ctx_np[:, 0])), float(np.mean(m_ctx_np[:, 1]))])
            ep_idx = 1 if ti < 80 else (2 if ti < 160 else 3)
            trial_records.append({
                "ti": ti,
                "epoch": ep_idx,
                "seq": "".join(seq),
                "prev2": "".join(stream_240[ti - 1]) if ti >= 1 else "",
                "rates": {k: v.tolist() for k, v in p4_counts.items()},
            })

        # Unsignaled reversal dynamics around trial 80 (m_ctx cross-over lag)
        rev_lag = -1
        for ti in range(80, 160):
            if m_ctx_curve[ti][1] > m_ctx_curve[ti][0]:
                rev_lag = ti - 80
                break

        # Matched-history control: AAAA preceded by AAAB (Ep1 vs Ep3) & AAAB preceded by AAAA (Ep2 vs Ep3)
        ep1_aaaa_mh = [r for r in trial_records if r["epoch"] == 1 and r["ti"] >= 15 and r["seq"] == "AAAA" and r["prev2"] == "AAAB"]
        ep3_aaaa_mh = [r for r in trial_records if r["epoch"] == 3 and r["seq"].endswith("AA") and r["prev2"].endswith("AB")]
        ep2_aaab_mh = [r for r in trial_records if r["epoch"] == 2 and r["ti"] >= 95 and r["seq"] == "AAAB" and r["prev2"] == "AAAA"]
        ep3_aaab_mh = [r for r in trial_records if r["epoch"] == 3 and r["seq"].endswith("AB") and r["prev2"].endswith("AA")]

        mh_res = {}
        for pool in ("V1_E", "H_seq", "H_err"):
            d_aaaa = [float(np.mean([r["rates"][pool][si] for r in ep1_aaaa_mh]) - np.mean([r["rates"][pool][si] for r in ep3_aaaa_mh])) for si in range(S)] if (ep1_aaaa_mh and ep3_aaaa_mh) else [0.0] * S
            d_aaab = [float(np.mean([r["rates"][pool][si] for r in ep2_aaab_mh]) - np.mean([r["rates"][pool][si] for r in ep3_aaab_mh])) for si in range(S)] if (ep2_aaab_mh and ep3_aaab_mh) else [0.0] * S
            mh_res[pool] = {
                "AAAA_after_AAAB_ep1_vs_ep3": _seed_inference(d_aaaa),
                "AAAB_after_AAAA_ep2_vs_ep3": _seed_inference(d_aaab),
                "pooled_matched_history": _seed_inference([0.5 * a + 0.5 * b for a, b in zip(d_aaaa, d_aaab)]),
            }

        # Data-driven functional-identity matrix + OLS partial R^2
        # Pooled global surprise (transition-invariant: mean of Ep1 AAAA-RRRR_AA & Ep2 AAAB-RRRR_AB)
        ep1_aaaa = [r for r in trial_records if r["epoch"] == 1 and r["ti"] >= 15 and r["seq"] == "AAAA"]
        ep1_aaab = [r for r in trial_records if r["epoch"] == 1 and r["ti"] >= 15 and r["seq"] == "AAAB"]
        ep2_aaaa = [r for r in trial_records if r["epoch"] == 2 and r["ti"] >= 95 and r["seq"] == "AAAA"]
        ep2_aaab = [r for r in trial_records if r["epoch"] == 2 and r["ti"] >= 95 and r["seq"] == "AAAB"]
        ep3_aa = [r for r in trial_records if r["epoch"] == 3 and r["seq"].endswith("AA")]
        ep3_ab = [r for r in trial_records if r["epoch"] == 3 and r["seq"].endswith("AB")]
        ep3_a_all = [r for r in trial_records if r["epoch"] == 3 and r["seq"][3] == "A"]
        ep3_b_all = [r for r in trial_records if r["epoch"] == 3 and r["seq"][3] == "B"]

        func_id = {}
        for pool in ("V1_E", "H_alt", "H_rep", "H_seq", "H_err"):
            stim_a_sel = _seed_inference([float(np.mean([r["rates"][pool][si] for r in ep3_a_all]) - np.mean([r["rates"][pool][si] for r in ep3_b_all])) for si in range(S)])
            loc_alt_rrrr = _seed_inference([float(np.mean([r["rates"][pool][si] for r in ep3_ab]) - np.mean([r["rates"][pool][si] for r in ep3_aa])) for si in range(S)])
            glob_surp = _seed_inference([
                0.5 * (float(np.mean([r["rates"][pool][si] for r in ep1_aaaa])) - float(np.mean([r["rates"][pool][si] for r in ep3_aa])))
                + 0.5 * (float(np.mean([r["rates"][pool][si] for r in ep2_aaab])) - float(np.mean([r["rates"][pool][si] for r in ep3_ab])))
                for si in range(S)
            ])
            rev_pooled = _seed_inference([
                0.5 * (float(np.mean([r["rates"][pool][si] for r in ep1_aaaa])) - float(np.mean([r["rates"][pool][si] for r in ep2_aaaa])))
                + 0.5 * (float(np.mean([r["rates"][pool][si] for r in ep2_aaab])) - float(np.mean([r["rates"][pool][si] for r in ep1_aaab])))
                for si in range(S)
            ])

            # Single-trial OLS partial R^2 across post-burn-in trials (Ep1>=15, Ep2>=95, Ep3>=160)
            used = [r for r in trial_records if (r["epoch"] == 1 and r["ti"] >= 15) or (r["epoch"] == 2 and r["ti"] >= 95) or r["epoch"] == 3]
            X_ols = []
            y_ols = []
            for r in used:
                s_a = 1.0 if r["seq"][3] == "A" else -1.0
                l_alt = 1.0 if r["seq"][2] != r["seq"][3] else -1.0
                is_odd = ((r["epoch"] == 1 and r["seq"] == "AAAA") or (r["epoch"] == 2 and r["seq"] == "AAAB"))
                g_odd = 1.0 if is_odd else (0.0 if r["epoch"] == 3 else -1.0)
                X_ols.append([1.0, s_a, l_alt, g_odd, l_alt * g_odd])
                y_ols.append(float(np.mean(r["rates"][pool])))
            X_m = np.asarray(X_ols, dtype=np.float64)
            y_v = np.asarray(y_ols, dtype=np.float64)
            beta_full, *_ = np.linalg.lstsq(X_m, y_v, rcond=None)
            sse_full = float(np.sum((y_v - X_m @ beta_full) ** 2))
            partial_r2 = {}
            for ci, cname in enumerate(("stim_A", "local_alt", "global_oddball", "local_x_global"), start=1):
                X_red = np.delete(X_m, ci, axis=1)
                b_red, *_ = np.linalg.lstsq(X_red, y_v, rcond=None)
                sse_red = float(np.sum((y_v - X_red @ b_red) ** 2))
                partial_r2[cname] = float(max(0.0, (sse_red - sse_full) / max(sse_red, 1e-12)))

            func_id[pool] = {
                "stim_A_selectivity_RRRR": stim_a_sel,
                "local_alt_selectivity_RRRR": loc_alt_rrrr,
                "transition_invariant_global_surprise": glob_surp,
                "unsignaled_reversal_pooled": rev_pooled,
                "partial_R2": partial_r2,
            }

        return {
            "name": name,
            "reversal_crossover_lag_trials": rev_lag,
            "m_ctx_curve_240": m_ctx_curve,
            "matched_history_counts": {
                "ep1_aaaa_mh": len(ep1_aaaa_mh), "ep3_aaaa_mh": len(ep3_aaaa_mh),
                "ep2_aaab_mh": len(ep2_aaab_mh), "ep3_aaab_mh": len(ep3_aaab_mh),
            },
            "matched_history_control": mh_res,
            "functional_identity_matrix": func_id,
        }

    return {
        "dev_seeds_8": list(DEV_SEEDS_8),
        "n_trials_continuous": 240,
        "unsignaled_reversal_trial": 80,
        "lgn_spike_level_osi": float(lgn_pkg["lgn_spike_level_osi"]),
        "Intact_Continuous_Stream": _run_stream("Intact_Continuous_Stream", 0),
        "Context_Input_Removed": _run_stream("Context_Input_Removed", 1, ablate_ctx=True),
        "TopDown_Ablated": _run_stream("TopDown_Ablated", 2, ablate_td=True),
    }


def _run_part_c_unified_960r(
    lgn_pkg: dict[str, Any],
    W_t2: np.ndarray,
    runner: Any,
    *,
    smoke_10_trials: bool = False,
) -> dict[str, Any]:
    """ONE unified continuous closed-loop 960-reward GLO execution (LGN+V1+H_seq+H_err+T2+Boat+Reward) + 2x2 ablations."""
    import jax
    import jax.numpy as jnp
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS, _build_drive_compensated
    from run_fixation_stage1_dev_qualification import ACQ_RADIUS, CALIBRATED_G_D, DT_S, F0_DECODER, MOTOR_POOLS, _encode_u

    def _plant_step_demand(p: np.ndarray, v: np.ndarray, act: np.ndarray, *, beta: float, mass: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        a = (act - beta * v) / mass
        return p + DT_S * v + 0.5 * (DT_S ** 2) * a, v + DT_S * a

    def _generate_disturbance_bank(rng_d: np.random.Generator, *, n_trials: int, n_steps: int, sigma_dist: float, spec_type: str) -> np.ndarray:
        if spec_type == "white":
            return rng_d.normal(0.0, sigma_dist, size=(n_trials, n_steps, 2))
        raise ValueError(spec_type)

    _guard_seed(2025)
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_qa, w_qb = lgn_pkg["W_quad_A"], lgn_pkg["W_quad_B"]
    theta_tc, post_scale = float(lgn_pkg["theta_tc"]), float(lgn_pkg["post_scale"])
    b_tc, a_tc = lgn_pkg["b_tc"], lgn_pkg["a_tc"]

    # Build S=1 JIT-compiled spiking LIF visual hierarchy (V1 N=160 + H_seq N=80 + H_err N=20)
    rng_hier = np.random.default_rng(2025 + 60600)
    n_ea, n_eb, n_pv, n_sst = 50, 50, 30, 30
    n_e, n_v1 = 100, 160
    n_ha, n_hr, n_h, n_err = 40, 40, 80, 20
    dt_ms = 1.0

    def _sp_mat(n_pre: int, n_post: int, p: float, w_mean: float) -> jax.Array:
        m = (rng_hier.random((n_pre, n_post)) < p).astype(np.float32)
        return jnp.asarray((m * (w_mean / max(p * n_pre, 1.0)))[None, :, :], dtype=jnp.float32)

    W_e_pv_j = _sp_mat(n_e, n_pv, 0.30, 0.42)
    W_e_sst_j = _sp_mat(n_e, n_sst, 0.25, 0.26)
    W_pv_e_j = _sp_mat(n_pv, n_e, 0.35, 0.12)
    W_sst_e_j = _sp_mat(n_sst, n_e, 0.35, 0.10)
    tau_v1_j = jnp.asarray(np.concatenate([np.full(n_e, 20.0), np.full(n_pv, 10.0), np.full(n_sst, 20.0)])[None, :], dtype=jnp.float32)
    decay_ampa = jnp.float32(math.exp(-dt_ms / 4.0))
    decay_pv = jnp.float32(math.exp(-dt_ms / 5.0))
    decay_sst = jnp.float32(math.exp(-dt_ms / 15.0))
    decay_nmda = jnp.float32(math.exp(-dt_ms / 40.0))
    decay_inh_h = jnp.float32(math.exp(-dt_ms / 25.0))
    dt_f32 = jnp.float32(dt_ms)

    @functools.partial(jax.jit, static_argnames=("is_stim",))
    def _run_slot_s1_jit(state, drv_a_slot, drv_b_slot, slot_mem_snap, m_ctx_j, key_slot, is_stim):
        def _step(st, inp):
            (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_h, ref_h, g_nmda_h, g_inh_h, v_err, ref_err, g_nmda_err, x_std, r_fast, r_mem, fb_err) = st
            da, db, ms_idx = inp
            k1, k2, k3 = jax.random.split(jax.random.fold_in(key_slot, ms_idx), 3)
            tc_a, tc_b = da * x_std[:, 0], db * x_std[:, 1]
            x_std = jnp.stack([
                jnp.clip(x_std[:, 0] + (1.0 - x_std[:, 0]) / 650.0 - 0.25 * x_std[:, 0] * (da * 0.45), 0.12, 1.0),
                jnp.clip(x_std[:, 1] + (1.0 - x_std[:, 1]) / 650.0 - 0.25 * x_std[:, 1] * (db * 0.45), 0.12, 1.0),
            ], axis=1)

            bg_v1 = jax.random.poisson(k1, 0.05, shape=(1, n_v1)).astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1 * decay_ampa
            g_pv_v1 = g_pv_v1 * decay_pv
            g_sst_v1 = g_sst_v1 * decay_sst
            fb_drive = (0.045 * jnp.tanh(fb_err))[:, None]
            g_ampa_v1 = g_ampa_v1.at[:, :n_ea].add((2.2 * tc_a + 0.15 * tc_b)[:, None] + fb_drive + 0.15 * bg_v1[:, :n_ea])
            g_ampa_v1 = g_ampa_v1.at[:, n_ea:n_e].add((2.2 * tc_b + 0.15 * tc_a)[:, None] + fb_drive + 0.15 * bg_v1[:, n_ea:n_e])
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

            r_ea = jnp.sum(sp_v1[:, :n_ea], axis=1) / n_ea * 1000.0
            r_eb = jnp.sum(sp_v1[:, n_ea:n_e], axis=1) / n_eb * 1000.0
            r_fast = jnp.stack([0.96 * r_fast[:, 0] + 0.04 * r_ea, 0.96 * r_fast[:, 1] + 0.04 * r_eb], axis=1)
            r_mem = (0.992 * r_mem + 0.008 * r_fast) if is_stim else (0.9991 * r_mem)

            sel_f = (r_fast[:, 0] - r_fast[:, 1]) / (r_fast[:, 0] + r_fast[:, 1] + 5.0)
            sel_m = (slot_mem_snap[:, 0] - slot_mem_snap[:, 1]) / (slot_mem_snap[:, 0] + slot_mem_snap[:, 1] + 5.0)
            act_gate = jnp.minimum(1.0, (r_fast[:, 0] + r_fast[:, 1]) / 15.0) * jnp.minimum(1.0, (slot_mem_snap[:, 0] + slot_mem_snap[:, 1]) / 10.0)
            prod = sel_f * sel_m * act_gate
            rep_drv = jnp.tanh(3.0 * jnp.maximum(0.0, prod))
            alt_drv = jnp.tanh(3.0 * jnp.maximum(0.0, -prod))

            g_nmda_h = g_nmda_h * decay_nmda
            g_inh_h = g_inh_h * decay_inh_h
            bg_h = jax.random.poisson(k2, 0.05, shape=(1, n_h)).astype(jnp.float32)
            g_nmda_h = g_nmda_h.at[:, :n_ha].add((0.012 * alt_drv)[:, None] + 0.040 * bg_h[:, :n_ha])
            g_nmda_h = g_nmda_h.at[:, n_ha:].add((0.012 * rep_drv)[:, None] + 0.040 * bg_h[:, n_ha:])
            g_inh_h = g_inh_h.at[:, :n_ha].add((0.030 * m_ctx_j[:, 0] * (0.20 + alt_drv))[:, None])
            g_inh_h = g_inh_h.at[:, n_ha:].add((0.030 * m_ctx_j[:, 1] * (0.20 + rep_drv))[:, None])
            i_h = g_nmda_h * (0.0 - v_h) + g_inh_h * (-80.0 - v_h) + 15.0
            act_h = ref_h == 0
            v_h = jnp.where(act_h, v_h + (-(v_h + 70.0) + i_h) * (dt_f32 / 25.0), -65.0)
            sp_h = act_h & (v_h >= -50.0)
            v_h = jnp.where(sp_h, -65.0, v_h)
            ref_h = jnp.where(sp_h, 2, jnp.maximum(0, ref_h - 1))

            err_sig = alt_drv * (1.0 - 0.85 * m_ctx_j[:, 0]) + rep_drv * (1.0 - 0.85 * m_ctx_j[:, 1])
            g_nmda_err = g_nmda_err * decay_nmda
            bg_err = jax.random.poisson(k3, 0.05, shape=(1, n_err)).astype(jnp.float32)
            g_nmda_err = g_nmda_err + (0.016 * err_sig)[:, None] + 0.040 * bg_err
            act_err = ref_err == 0
            v_err = jnp.where(act_err, v_err + (-(v_err + 70.0) + g_nmda_err * (0.0 - v_err) + 14.0) * (dt_f32 / 20.0), -65.0)
            sp_err = act_err & (v_err >= -50.0)
            v_err = jnp.where(sp_err, -65.0, v_err)
            ref_err = jnp.where(sp_err, 2, jnp.maximum(0, ref_err - 1))

            err_rate = jnp.sum(sp_err, axis=1) / n_err * 1000.0
            fb_err = 0.9875 * fb_err + 0.0125 * (err_rate / 20.0)
            return (v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_h, ref_h, g_nmda_h, g_inh_h, v_err, ref_err, g_nmda_err, x_std, r_fast, r_mem, fb_err), (
                jnp.sum(sp_v1[:, :n_e]), jnp.sum(sp_h), jnp.sum(sp_err), alt_drv[0], rep_drv[0]
            )

        return jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, jnp.arange(drv_a_slot.shape[1])))

    # Unified 960-reward GLO session (seed 2025, k_v=0.0, beta=0.50 nominal GLO regime)
    rng_b = np.random.default_rng(2025 + 909)
    rng_v = np.random.default_rng(2025 + 910)
    key_v = jax.random.PRNGKey(2025 + 910)
    af, as1 = DT_S / 0.020, DT_S / 0.100
    slot_steps = [25, 27, 25, 27, 25, 27, 25, 27, 25]  # 231 steps = 4620 ms (fx + P1..D4)
    slot_names = ["fx", "p1", "d1", "p2", "d2", "p3", "d3", "p4", "d4"]

    hier_state = (
        jnp.full((1, n_v1), -68.0, dtype=jnp.float32), jnp.zeros((1, n_v1), dtype=jnp.int32),
        jnp.zeros((1, n_v1), dtype=jnp.float32), jnp.zeros((1, n_e), dtype=jnp.float32), jnp.zeros((1, n_e), dtype=jnp.float32),
        jnp.full((1, n_h), -68.0, dtype=jnp.float32), jnp.zeros((1, n_h), dtype=jnp.int32),
        jnp.zeros((1, n_h), dtype=jnp.float32), jnp.zeros((1, n_h), dtype=jnp.float32),
        jnp.full((1, n_err), -68.0, dtype=jnp.float32), jnp.zeros((1, n_err), dtype=jnp.int32), jnp.zeros((1, n_err), dtype=jnp.float32),
        jnp.ones((1, 2), dtype=jnp.float32), jnp.zeros((1, 2), dtype=jnp.float32), jnp.zeros((1, 2), dtype=jnp.float32), jnp.zeros(1, dtype=jnp.float32),
    )
    m_ctx = jnp.full((1, 2), 0.50, dtype=jnp.float32)
    step_ctr = 0

    def _run_unified_block(block_name: str, target_rewards: int, fixed_attempts: int | None = None) -> dict[str, Any]:
        nonlocal hier_state, m_ctx, step_ctr
        rewards, acq_f, hold_b, attempts = 0, 0, 0, 0
        v1_by_cat: dict[str, list[float]] = {"odd": [], "std": []}
        h_seq_by_cat: dict[str, list[float]] = {"odd": [], "std": []}
        h_err_by_cat: dict[str, list[float]] = {"odd": [], "std": []}
        p4_rad_by_stim = {"A": [], "B": []}
        p4_act_by_stim = {"A": [], "B": []}
        p4_rad_by_ctx = {"odd": [], "std": []}

        while (attempts < fixed_attempts) if (fixed_attempts is not None) else (rewards < target_rewards and attempts < 2000):
            attempts += 1
            if block_name == "Block_A":
                is_odd = rng_b.random() < 0.20
                seq = ("A", "A", "A", "A") if is_odd else ("A", "A", "A", "B")
            elif block_name == "Block_B":
                is_odd = rng_b.random() < 0.20
                seq = ("B", "B", "B", "B") if is_odd else ("B", "B", "B", "A")
            else:
                seq = tuple("A" if rng_b.random() < 0.50 else "B" for _ in range(4))
                is_odd = (seq[2] == seq[3])

            for tok in seq:
                if tok == "X" or tok == STIMULUS_OMITTED:
                    raise RuntimeError("OMISSION FIREWALL VIOLATION!")

            th = rng_b.uniform(0.0, 2.0 * math.pi)
            p = np.array([2.5 * math.cos(th), 2.5 * math.sin(th)], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            lif_state = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs1 = up0.copy(), up0.copy()

            # 1. Acquisition phase (up to 150 steps = 3.0 s)
            acq_ok = False
            for _ in range(150):
                up_now = _encode_u(p, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                psi = _t2_psi(ff, fs1)
                motor_amps = CALIBRATED_G_D * (W_t2 @ psi)
                drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lif_state = runner.step_interval(drive, lif_state)
                rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
                dist = rng_b.normal(0.0, 0.45, size=2)
                p, v = _plant_step_demand(p, v, act + dist, beta=0.50, mass=1.0)
            acq_ok = bool(math.hypot(float(p[0]), float(p[1])) <= ACQ_RADIUS)
            if not acq_ok:
                acq_f += 1
                continue

            # 2. Unified GLO trial (fx + P1..D4): boat control + live spiking LGN->V1->H_seq/H_err gated by fixation
            hold_ok = True
            p4_r_l, p4_a_l = [], []
            p4_v1_r, p4_hseq_r, p4_herr_r = 0.0, 0.0, 0.0
            for sname, n_st in zip(slot_names, slot_steps):
                is_stim = sname.startswith("p")
                r_mat = (r_a if seq[int(sname[1]) - 1] == "A" else r_b) if is_stim else r_d
                n_ms = r_mat.shape[0]
                lgn_sp = rng_v.poisson(r_mat * 1e-3)
                z_a = np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, lgn_sp @ w_qa, axis=0) - theta_tc), axis=-1) * post_scale
                z_b = np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, lgn_sp @ w_qb, axis=0) - theta_tc), axis=-1) * post_scale
                drv_a = jnp.asarray(z_a[None, :], dtype=jnp.float32)
                drv_b = jnp.asarray(z_b[None, :], dtype=jnp.float32)
                hier_state, (cv1, chseq, cerr, alt_arr, rep_arr) = _run_slot_s1_jit(
                    hier_state, drv_a, drv_b, hier_state[14], m_ctx, jax.random.fold_in(key_v, step_ctr), is_stim
                )
                step_ctr += 1

                # Motor control loop during this slot
                for _ in range(n_st):
                    up_now = _encode_u(p, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    psi = _t2_psi(ff, fs1)
                    motor_amps = CALIBRATED_G_D * (W_t2 @ psi)
                    drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lif_state = runner.step_interval(drive, lif_state)
                    rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
                    dist = rng_b.normal(0.0, 0.45, size=2)
                    p, v = _plant_step_demand(p, v, act + dist, beta=0.50, mass=1.0)
                    r_now = math.hypot(float(p[0]), float(p[1]))
                    if r_now > ACQ_RADIUS:
                        hold_ok = False
                    if sname == "p4":
                        p4_r_l.append(r_now)
                        p4_a_l.append(float(np.linalg.norm(act)))

                if sname == "p4":
                    p4_v1_r = float(jnp.sum(cv1)) / (n_e * (n_ms * 1e-3))
                    p4_hseq_r = float(jnp.sum(chseq)) / (n_h * (n_ms * 1e-3))
                    p4_herr_r = float(jnp.sum(cerr)) / (n_err * (n_ms * 1e-3))
                    p4_alt_s = jnp.sum(alt_arr[100:])
                    p4_rep_s = jnp.sum(rep_arr[100:])
                    tot_t = jnp.maximum(p4_alt_s + p4_rep_s, 1e-6)
                    m_ctx = 0.85 * m_ctx + 0.15 * jnp.asarray([[p4_alt_s / tot_t, p4_rep_s / tot_t]], dtype=jnp.float32)

            if hold_ok:
                rewards += 1
                ckey = "odd" if is_odd else "std"
                if block_name in ("Block_A", "Block_B") and attempts > 10:
                    v1_by_cat[ckey].append(p4_v1_r)
                    h_seq_by_cat[ckey].append(p4_hseq_r)
                    h_err_by_cat[ckey].append(p4_herr_r)
                    p4_rad_by_stim[seq[3]].append(float(np.mean(p4_r_l)))
                    p4_act_by_stim[seq[3]].append(float(np.mean(p4_a_l)))
                    p4_rad_by_ctx[ckey].append(float(np.mean(p4_r_l)))
            else:
                hold_b += 1

        return {
            "rewards": rewards, "acq_failures": acq_f, "hold_breaks": hold_b, "attempts": attempts,
            "conservation_err": (rewards + acq_f + hold_b) - attempts,
            "V1_E_odd_minus_std_hz": float(np.mean(v1_by_cat["odd"]) - np.mean(v1_by_cat["std"])) if v1_by_cat["odd"] else 0.0,
            "H_seq_odd_minus_std_hz": float(np.mean(h_seq_by_cat["odd"]) - np.mean(h_seq_by_cat["std"])) if h_seq_by_cat["odd"] else 0.0,
            "H_err_odd_minus_std_hz": float(np.mean(h_err_by_cat["odd"]) - np.mean(h_err_by_cat["std"])) if h_err_by_cat["odd"] else 0.0,
            "p4_rad_A_vs_B_diff": float(np.mean(p4_rad_by_stim["A"]) - np.mean(p4_rad_by_stim["B"])) if (p4_rad_by_stim["A"] and p4_rad_by_stim["B"]) else 0.0,
            "p4_rad_odd_vs_std_diff": float(np.mean(p4_rad_by_ctx["odd"]) - np.mean(p4_rad_by_ctx["std"])) if (p4_rad_by_ctx["odd"] and p4_rad_by_ctx["std"]) else 0.0,
            "p4_act_A_vs_B_diff": float(np.mean(p4_act_by_stim["A"]) - np.mean(p4_act_by_stim["B"])) if (p4_act_by_stim["A"] and p4_act_by_stim["B"]) else 0.0,
        }

    if smoke_10_trials:
        t_sm = time.perf_counter()
        blk_sm = _run_unified_block("Block_A", 10, fixed_attempts=10)
        return {"smoke_10_trials": blk_sm, "smoke_runtime_s": float(time.perf_counter() - t_sm)}

    blk_a = _run_unified_block("Block_A", 480)
    blk_b = _run_unified_block("Block_B", 480)
    blk_r = _run_unified_block("RRRR", 0, fixed_attempts=120)

    # 2x2 behavioral ablation: temporal (T2 vs P) x contextual arousal gain (H_err mod on/off) at beta=0.50 & 0.05
    ablation_2x2 = {}
    for beta_v in (0.50, 0.05):
        rng_a = np.random.default_rng(2025 + 9500)
        n_tr = 30
        thetas = rng_a.uniform(0.0, 2.0 * math.pi, size=n_tr)
        dists = _generate_disturbance_bank(rng_a, n_trials=n_tr, n_steps=381, sigma_dist=0.45, spec_type="white")

        def _eval_ctx_mod(use_t2: bool, use_ctx_mod: bool) -> dict[str, Any]:
            vals, rmss = [], []
            for ti in range(n_tr):
                p = np.array([2.5 * math.cos(thetas[ti]), 2.5 * math.sin(thetas[ti])], dtype=np.float64)
                v = np.zeros(2, dtype=np.float64)
                lif_state = None
                up0 = _encode_u(p, case="case2", available=True)
                ff, fs1 = up0.copy(), up0.copy()
                acq_ok, hold_ok, r_l = False, True, []
                g_mod = 1.15 if (use_ctx_mod and ti % 5 == 4) else 1.0
                for st in range(381):
                    up_now = _encode_u(p, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    if use_t2:
                        psi = _t2_psi(ff, fs1)
                        motor_amps = CALIBRATED_G_D * g_mod * (W_t2 @ psi)
                    else:
                        W_p = W_t2[:, :4]
                        motor_amps = CALIBRATED_G_D * g_mod * (W_p @ ff)
                    drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lif_state = runner.step_interval(drive, lif_state)
                    rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]), -6.0, 6.0)
                    p, v = _plant_step_demand(p, v, act + dists[ti, st], beta=beta_v, mass=1.0)
                    rn = math.hypot(float(p[0]), float(p[1]))
                    r_l.append(rn)
                    if st == 149:
                        acq_ok = bool(rn <= ACQ_RADIUS)
                    elif st >= 175 and rn > ACQ_RADIUS:
                        hold_ok = False
                vals.append(1.0 if (acq_ok and hold_ok) else 0.0)
                rmss.append(float(np.mean(r_l)))
            return {"valid_reward_rate": float(np.mean(vals)), "mean_r": float(np.mean(rmss))}

        ablation_2x2[f"beta_{beta_v}"] = {
            "P_only_no_ctx": _eval_ctx_mod(False, False),
            "P_only_with_ctx": _eval_ctx_mod(False, True),
            "T2_no_ctx": _eval_ctx_mod(True, False),
            "T2_with_ctx": _eval_ctx_mod(True, True),
        }

    return {
        "Block_A_480r": blk_a,
        "Block_B_480r": blk_b,
        "RRRR_120": blk_r,
        "total_valid_rewards": blk_a["rewards"] + blk_b["rewards"],
        "total_conservation_err": blk_a["conservation_err"] + blk_b["conservation_err"] + blk_r["conservation_err"],
        "ablation_2x2_temporal_x_context": ablation_2x2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="G-FIXATION-GLO Phase 4 Unified Runner")
    parser.add_argument("--part-b-only", action="store_true", help="Run Part B (GPU JAX) and merge into OUT_JSON")
    parser.add_argument("--part-ac-only", action="store_true", help="Run Part A + Part C (CPU jomission058) and merge into OUT_JSON")
    parser.add_argument("--part-a-smoke", action="store_true", help="Run Part A + 10-trial spiking Part C smoke without overwriting OUT_JSON")
    parser.add_argument("--recompute-stability-only", action="store_true", help="Recompute analytical stability_boundaries only and update OUT_JSON in-place")
    args = parser.parse_args()

    for s in DEV_SEEDS_8:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS_8
    t0 = time.perf_counter()

    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    if args.recompute_stability_only:
        assert prev and "partA_stability_and_T2_adaptive" in prev, "OUT_JSON missing"
        sb = _compute_stability_boundaries()
        prev["partA_stability_and_T2_adaptive"]["stability_boundaries"] = sb
        OUT_JSON.write_text(json.dumps(prev, indent=1), encoding="utf-8")
        b0 = sb["regimes"]["beta0.00_m1.0_d0ms"]
        print(
            f"RECOMPUTED stability_boundaries -> beta0.00: P_pm={b0['P_only_max_phase_margin_deg']:.2f} "
            f"(frac={b0['P_only_stable_frac']:.2f}), T2_pm={b0['T2_fullwave_max_phase_margin_deg']:.2f} "
            f"(frac={b0['T2_fullwave_stable_frac']:.2f})",
            flush=True,
        )
        return

    lgn_pkg = _build_lgn_rates_and_tc()

    if args.part_a_smoke:
        print("[Smoke A] Training plant-agnostic T2_ON_OFF_Adaptive & checking 5 regimes...", flush=True)
        part_a, W_t2, runner = _run_part_a_t2_adaptive()
        wsum = part_a["learned_W_t2_summary"]
        print(f"  learned_W_t2_summary: pos={wsum['mean_w_pos']:.3f}, on={wsum['mean_w_on']:.3f}, off={wsum['mean_w_off']:.3f}", flush=True)
        myo = part_a["myopic_unconstrained_T2_diagnostic"]
        print(f"  myopic_unconstrained_T2_diagnostic: W_off_opp={myo['W_off_opposing_mean']:.3f}, W_off_same={myo['W_off_sameside_mean']:.3f}, b0.50={myo['beta0.50_valid_reward_rate']:.2f}, b0.05={myo['beta0.05_valid_reward_rate']:.2f}", flush=True)
        for rname, rdata in part_a["plant_agnostic_T2_vs_baselines"].items():
            onl_str = f", T2_onl={rdata['T2_ON_OFF_OnlineAdapt']['valid_reward_rate']:.2f}" if "T2_ON_OFF_OnlineAdapt" in rdata else ""
            print(
                f"  {rname}: P={rdata['Best_Position_only_P']['valid_reward_rate']:.2f}, "
                f"T1={rdata['Learned_T1_B6_spiking']['valid_reward_rate']:.2f}, "
                f"T2={rdata['T2_ON_OFF_Adaptive']['valid_reward_rate']:.2f}{onl_str}, "
                f"PD={rdata['Matched_Linear_PD_oracle_ref']['valid_reward_rate']:.2f}",
                flush=True,
            )
        print("[Smoke C] Timing 10-trial spiking Part C...", flush=True)
        sm_c = _run_part_c_unified_960r(lgn_pkg, W_t2, runner, smoke_10_trials=True)
        print(f"  10-trial spiking Part C: {sm_c['smoke_runtime_s']:.2f}s | {sm_c['smoke_10_trials']}", flush=True)
        return

    if args.part_b_only or (not args.part_ac_only):
        print("[Part B] Running continuous 240-trial unsignaled reversal (n=8 dev seeds)...", flush=True)
        part_b = _run_part_b_continuous_reversal(lgn_pkg)
        intact = part_b["Intact_Continuous_Stream"]
        print(
            f"  Reversal lag = {intact['reversal_crossover_lag_trials']} trials | "
            f"Matched-history H_seq={intact['matched_history_control']['H_seq']['pooled_matched_history']['mean_delta_hz']:+.3f} Hz "
            f"(p={intact['matched_history_control']['H_seq']['pooled_matched_history']['exact_sign_flip_p_two_sided']:.4f}), "
            f"H_err={intact['matched_history_control']['H_err']['pooled_matched_history']['mean_delta_hz']:+.3f} Hz "
            f"(p={intact['matched_history_control']['H_err']['pooled_matched_history']['exact_sign_flip_p_two_sided']:.4f})",
            flush=True,
        )
    else:
        part_b = prev.get("partB_continuous_unsignaled_reversal", {})
        assert bool(part_b) and "Intact_Continuous_Stream" in part_b, "Part B missing from OUT_JSON; refusing to overwrite!"

    if args.part_ac_only or (not args.part_b_only):
        print("[Part A] Computing analytical stability boundaries & training plant-agnostic T2_ON_OFF_Adaptive...", flush=True)
        part_a, W_t2, runner = _run_part_a_t2_adaptive()
        for rname, rdata in part_a["plant_agnostic_T2_vs_baselines"].items():
            onl_str = f", T2_onl={rdata['T2_ON_OFF_OnlineAdapt']['valid_reward_rate']:.2f}" if "T2_ON_OFF_OnlineAdapt" in rdata else ""
            print(
                f"  {rname}: P={rdata['Best_Position_only_P']['valid_reward_rate']:.2f}, "
                f"T1={rdata['Learned_T1_B6_spiking']['valid_reward_rate']:.2f}, "
                f"T2={rdata['T2_ON_OFF_Adaptive']['valid_reward_rate']:.2f}{onl_str}, "
                f"PD={rdata['Matched_Linear_PD_oracle_ref']['valid_reward_rate']:.2f}",
                flush=True,
            )
        print("[Part C] Running ONE unified continuous closed-loop 960-reward GLO execution...", flush=True)
        part_c = _run_part_c_unified_960r(lgn_pkg, W_t2, runner)
        print(
            f"  Unified 960-reward GLO: rewards={part_c['total_valid_rewards']}/960, "
            f"conservation_err={part_c['total_conservation_err']}, "
            f"H_seq odd-std={part_c['Block_A_480r']['H_seq_odd_minus_std_hz']:+.2f} Hz, "
            f"H_err odd-std={part_c['Block_A_480r']['H_err_odd_minus_std_hz']:+.2f} Hz",
            flush=True,
        )
    else:
        part_a = prev.get("partA_stability_and_T2_adaptive", {})
        part_c = prev.get("partC_unified_960r_closed_loop", {})

    out = {
        "schema_version": "fixation_glo_phase4_2025_v1",
        "dev_seeds_8": list(DEV_SEEDS_8),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "partB_runtime_s": float(prev.get("partB_runtime_s", prev.get("runtime_s", 0.0))) if args.part_ac_only else float(time.perf_counter() - t0),
        "partA_stability_and_T2_adaptive": part_a,
        "partB_continuous_unsignaled_reversal": part_b,
        "partC_unified_960r_closed_loop": part_c,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
