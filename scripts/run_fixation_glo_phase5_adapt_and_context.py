#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 5 (Priorities 2 & 4): Online Adaptation-Law Diagnosis/Repair & Learned vs Assigned Context.

Strictly development seeds [2018..2025] ONLY (held-out seed 2026 strictly locked and NEVER executed;
k_v=0.0 for all neural arms; ZERO omissions).

Supports:
  --part-a-only : CPU (jomission058) — 5 adaptation laws A0..A4 across 4 regimes + stopping-rule MVUE/CI qualification.
  --part-b-only : GPU (jax) — M1 (Assigned ref) vs M2 (Unassigned Plastic RNN) vs M3 (Static RNN Control), n=8 seeds.
  --part-b-smoke: Quick 30-trial smoke check of M2/M3 firing rates without overwriting OUT_JSON.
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
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase5_2025_v1.json"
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
        "mean_delta_hz": mu,
        "sem_delta_hz": float(sem),
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": float(n_ext / (2 ** n)),
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def _stopping_rule_qualification(p4: dict[str, Any]) -> dict[str, Any]:
    """Exact inverse-binomial MVUE, negative-binomial 95% CI, and autocorrelation N_eff for 960r GLO."""
    pc = p4["partC_unified_960r_closed_loop"]
    blocks = {}
    for bname, is_nb in (("Block_A_480r", True), ("Block_B_480r", True), ("RRRR_120", False)):
        bd = pc[bname]
        r = int(bd["rewards"])
        n = int(bd["attempts"])
        p_mle = float(r / n)
        if is_nb:
            # Inverse-binomial (negative binomial stopping at r successes) MVUE and exact Clopper-Pearson/NB 95% CI
            p_mvue = float((r - 1) / (n - 1))
            ci_lo = float(stats.beta.ppf(0.025, r, n - r + 1))
            ci_hi = float(stats.beta.ppf(0.975, r, n - r))
        else:
            p_mvue = p_mle
            ci_lo = float(stats.beta.ppf(0.025, r, n - r + 1))
            ci_hi = float(stats.beta.ppf(0.975, r + 1, n - r))
        n_eff_table = {
            f"rho_{rho:.1f}": float(n * (1.0 - rho) / (1.0 + rho))
            for rho in (0.0, 0.1, 0.2, 0.3)
        }
        blocks[bname] = {
            "rewards": r,
            "attempts": n,
            "stopping_rule": "negative_binomial_r480" if is_nb else "fixed_n120",
            "p_mle": p_mle,
            "p_mvue": p_mvue,
            "ci95_exact": [ci_lo, ci_hi],
            "effective_n_under_lag1_rho": n_eff_table,
        }
    return blocks


def _run_part_a_adaptation_diagnosis(p4: dict[str, Any]) -> dict[str, Any]:
    """Compare 5 strictly plant-agnostic online adaptation laws A0..A4 from Phase 4 W_t2 across 4 regimes."""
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

    W_t2_base = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    assert W_t2_base.shape == (4, 12)
    mask_12 = (W_t2_base > 0.0).astype(np.float64)

    def _w_stats(W: np.ndarray) -> dict[str, float]:
        w_pos = float(np.mean([W[1, 0], W[0, 2], W[3, 1], W[2, 3]]))
        w_on = float(np.mean([W[1, 4], W[0, 6], W[3, 5], W[2, 7]]))
        w_off = float(np.mean([W[0, 8], W[1, 10], W[2, 9], W[3, 11]]))
        return {
            "mean_w_pos": w_pos,
            "mean_w_on": w_on,
            "mean_w_off": w_off,
            "gain_to_damp_ratio": float(w_pos / max(w_on + w_off, 1e-6)),
        }

    base_stats = _w_stats(W_t2_base)
    c_ratio_anchor = base_stats["gain_to_damp_ratio"]

    def _plant_step(p: np.ndarray, v: np.ndarray, act: np.ndarray, *, beta: float, mass: float) -> tuple[np.ndarray, np.ndarray]:
        a = (act - beta * v) / mass
        return p + DT_S * v + 0.5 * (DT_S ** 2) * a, v + DT_S * a

    af, as1 = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.200
    w_norm_target = 4.2

    def _adapt_online(arm_name: str, beta: float, mass: float) -> tuple[np.ndarray, list[dict[str, float]]]:
        if arm_name == "A0_Frozen_ZeroShot":
            return W_t2_base.copy(), [_w_stats(W_t2_base)]
        W = W_t2_base.copy()
        W_anc = W_t2_base.copy()
        W_commit = W_t2_base.copy()
        rb = 0.50
        rb_pre = 0.50
        rng = np.random.default_rng(2025 + int(round(beta * 100 + mass * 10)))
        traj_stats = []

        for ep_o in range(51, 81):
            eta_o, sig_o = _arm_schedule("B6_local_synaptic_consolidation", ep_o, eta0, rb)
            if arm_name == "A2_LowNoise_ExplorationGated":
                eta_o *= 0.35
                sig_o *= 0.35
            elif arm_name in ("A3_DampingRatio_Preserving_Online", "A4_PerformanceGated_Consolidation"):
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

                # Exploration-gated update for A2 when transient energy exceeds quiet threshold
                gate_ok = True
                if arm_name == "A2_LowNoise_ExplorationGated":
                    gate_ok = float(np.sum((ff - fs1) ** 2)) > 0.002

                if gate_ok:
                    dw = eta_o * DT_S * (rr - rb) * eu * mask_12 - 0.004 * (W - W_anc) * mask_12
                    Wc = np.clip(W + dw, 0.0, 3.0) * mask_12
                    W = Wc * np.minimum(1.0, w_norm_target / np.maximum(np.linalg.norm(Wc, axis=1, keepdims=True), 1e-12))

                    if arm_name in ("A3_DampingRatio_Preserving_Online", "A4_PerformanceGated_Consolidation"):
                        # Heterosynaptic local ratio cap: keep w_pos <= c_ratio_anchor * (w_on + w_off) per pool
                        for row_i, c_pos, c_on, c_off in ((0, 2, 6, 8), (1, 0, 4, 10), (2, 3, 7, 9), (3, 1, 5, 11)):
                            max_pos = c_ratio_anchor * (W[row_i, c_on] + W[row_i, c_off])
                            if W[row_i, c_pos] > max_pos:
                                W[row_i, c_pos] = max_pos

                    if rb > 0.40:
                        W_anc = 0.97 * W_anc + 0.03 * W

            if arm_name == "A4_PerformanceGated_Consolidation":
                ep_m = float(np.mean(ep_rews))
                if ep_m > rb_pre:
                    W_commit = 0.80 * W_commit + 0.20 * W
                    rb_pre = 0.90 * rb_pre + 0.10 * ep_m
                else:
                    # Rollback candidate W toward committed weights when performance drops
                    W = 0.50 * W + 0.50 * W_commit

            traj_stats.append(_w_stats(W_commit if arm_name == "A4_PerformanceGated_Consolidation" else W))

        return (W_commit if arm_name == "A4_PerformanceGated_Consolidation" else W), traj_stats

    def _eval_W(W_mat: np.ndarray, beta: float, mass: float, delay_steps: int) -> dict[str, Any]:
        rng_e = np.random.default_rng(2025 + 8800)
        n_trials = 30
        thetas = rng_e.uniform(0.0, 2.0 * math.pi, size=n_trials)
        tot_steps = 381
        dists = rng_e.normal(0.0, 0.45, size=(n_trials, tot_steps, 2))
        acq_l, val_l, rms_l = [], [], []
        for ti in range(n_trials):
            p = np.array([2.5 * math.cos(thetas[ti]), 2.5 * math.sin(thetas[ti])], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            p_buf = [p.copy() for _ in range(delay_steps + 1)]
            lst = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs1 = up0.copy(), up0.copy()
            acq_ok, hold_ok, r_all = False, True, []
            for st in range(tot_steps):
                p_obs = p_buf[0]
                up_now = _encode_u(p_obs, case="case2", available=True)
                ff = (1.0 - af) * ff + af * up_now
                fs1 = (1.0 - as1) * fs1 + as1 * up_now
                psi = _t2_psi(ff, fs1)
                drv = _build_drive_compensated(CALIBRATED_G_D * (W_mat @ psi), p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                spk, lst = runner.step_interval(drv, lst)
                rts = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                act = np.clip(np.array([F0_DECODER * (rts[0] - rts[1]) / 60.0, F0_DECODER * (rts[2] - rts[3]) / 60.0]), -6.0, 6.0)
                p, v = _plant_step(p, v, act + dists[ti, st], beta=beta, mass=mass)
                p_buf.append(p.copy())
                p_buf.pop(0)
                rn = math.hypot(float(p[0]), float(p[1]))
                r_all.append(rn)
                if st == 149:
                    acq_ok = bool(rn <= ACQ_RADIUS)
                elif st >= 175 and rn > ACQ_RADIUS:
                    hold_ok = False
            acq_l.append(1.0 if acq_ok else 0.0)
            val_l.append(1.0 if (acq_ok and hold_ok) else 0.0)
            rms_l.append(float(np.sqrt(np.mean(np.square(r_all)))))
        return {"acq_rate": float(np.mean(acq_l)), "valid_reward_rate": float(np.mean(val_l)), "mean_rms_r": float(np.mean(rms_l))}

    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
    ]
    arm_names = (
        "A0_Frozen_ZeroShot",
        "A1_Phase4_Unconstrained_Online",
        "A2_LowNoise_ExplorationGated",
        "A3_DampingRatio_Preserving_Online",
        "A4_PerformanceGated_Consolidation",
    )

    regimes_out = {}
    for rname, beta, mass, d_st in regimes:
        arms_r = {}
        for aname in arm_names:
            W_ad, tr = _adapt_online(aname, beta, mass)
            ev = _eval_W(W_ad, beta, mass, d_st)
            arms_r[aname] = {
                **ev,
                "final_weights": _w_stats(W_ad),
                "weight_trajectory": tr,
            }
        regimes_out[rname] = arms_r
        print(
            f"  {rname}: A0={arms_r['A0_Frozen_ZeroShot']['valid_reward_rate']:.2f}, "
            f"A1={arms_r['A1_Phase4_Unconstrained_Online']['valid_reward_rate']:.2f} "
            f"(ratio={arms_r['A1_Phase4_Unconstrained_Online']['final_weights']['gain_to_damp_ratio']:.2f}), "
            f"A2={arms_r['A2_LowNoise_ExplorationGated']['valid_reward_rate']:.2f}, "
            f"A3={arms_r['A3_DampingRatio_Preserving_Online']['valid_reward_rate']:.2f}, "
            f"A4={arms_r['A4_PerformanceGated_Consolidation']['valid_reward_rate']:.2f}",
            flush=True,
        )

    return {
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "initial_W_t2_stats": base_stats,
        "regimes": regimes_out,
        "stopping_rule_qualification_phase4_960r": _stopping_rule_qualification(p4),
    }


def _build_lgn_rates_and_tc() -> dict[str, Any]:
    bank = build_lgn_filter_bank(n_grid=5, dt_ms=1.0)
    dur_p = int(round(SLOT_DURATION_MS["p1"]))
    dur_d = int(round(SLOT_DURATION_MS["d1"]))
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
    return {"rates": {"A": r_a, "B": r_b, "D": r_d}, "W_quad_A": W_quad_A, "W_quad_B": W_quad_B, "theta_tc": theta_tc, "post_scale": post_scale, "b_tc": b_tc, "a_tc": a_tc}


def _run_part_b_learned_vs_assigned(p4: dict[str, Any], lgn_pkg: dict[str, Any], *, smoke: bool = False) -> dict[str, Any]:
    """Compare M1 (Assigned ref) vs M2 (Unassigned Plastic RNN) vs M3 (Static RNN Control) on 240-trial stream."""
    import jax
    import jax.numpy as jnp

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

    # Random unassigned V1->H_rec (fast + slow NMDA) and recurrent H_rec weights (ZERO H_alt/H_rep/H_err labels!)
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

            # Unassigned plastic RNN H_rec driven by V1 spikes (fast + slow NMDA memory)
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
    stream_240 = ep1[:10] + ep2[:10] + ep3[:10] if smoke else (ep1 + ep2 + ep3)

    def _run_rnn(name: str, *, plastic: bool) -> dict[str, Any]:
        rng_lgn = np.random.default_rng(92001)
        key_s = jax.random.PRNGKey(92001)
        state = (
            jnp.full((S, n_v1), -68.0, dtype=jnp.float32), jnp.zeros((S, n_v1), dtype=jnp.int32),
            jnp.zeros((S, n_v1), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32), jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.full((S, n_rec), -68.0, dtype=jnp.float32), jnp.zeros((S, n_rec), dtype=jnp.int32),
            jnp.zeros((S, n_rec), dtype=jnp.float32), jnp.zeros((S, n_rec), dtype=jnp.float32), jnp.zeros((S, n_re), dtype=jnp.float32),
            jnp.ones((S, 2), dtype=jnp.float32),
        )
        W_ie_j = W_rec_ie_init
        slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]
        step_ctr = 0
        trial_recs = []

        for ti, seq in enumerate(stream_240):
            for tok in seq:
                if tok == "X" or tok == STIMULUS_OMITTED:
                    raise RuntimeError("OMISSION FIREWALL VIOLATION!")
            p4_v1 = np.zeros(S)
            p4_re_neurons = np.zeros((S, n_re))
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
                if sname == "p4":
                    p4_v1 = np.sum(np.asarray(cv1, dtype=np.float64), axis=0) / (n_e * 0.531)
                    r_e_slot = np.sum(np.asarray(spre, dtype=np.float64), axis=0) / 0.531  # (S, n_re)
                    r_i_slot = np.sum(np.asarray(spri, dtype=np.float64), axis=0) / 0.531  # (S, n_ri)
                    p4_re_neurons = r_e_slot
                    if plastic:
                        # Purely local unsupervised Vogels-style homeostatic inhibitory plasticity
                        r_e_j = jnp.asarray(r_e_slot, dtype=jnp.float32)
                        r_i_j = jnp.asarray(r_i_slot, dtype=jnp.float32)
                        dw = 0.00018 * jnp.einsum("si,sj->sij", r_i_j, r_e_j - 12.0) - 0.08 * (W_ie_j - W_rec_ie_init)
                        W_ie_j = jnp.clip(W_ie_j + dw, 0.0, 0.25)

            ep_idx = 1 if ti < 80 else (2 if ti < 160 else 3)
            trial_recs.append({
                "ti": ti, "epoch": ep_idx, "seq": "".join(seq),
                "prev2": "".join(stream_240[ti - 1]) if ti >= 1 else "",
                "v1_rate": p4_v1,
                "re_mean": np.mean(p4_re_neurons, axis=1),
                "re_neurons": p4_re_neurons,
            })

        if smoke:
            return {
                "mean_v1_hz": float(np.mean([r["v1_rate"] for r in trial_recs])),
                "mean_hrec_hz": float(np.mean([r["re_mean"] for r in trial_recs])),
            }

        # Matched-history population mean & cross-validated (odd->even) oddball readout
        ep1_aaaa_mh = [r for r in trial_recs if r["epoch"] == 1 and r["ti"] >= 15 and r["seq"] == "AAAA" and r["prev2"] == "AAAB"]
        ep3_aaaa_mh = [r for r in trial_recs if r["epoch"] == 3 and r["seq"].endswith("AA") and r["prev2"].endswith("AB")]
        ep2_aaab_mh = [r for r in trial_recs if r["epoch"] == 2 and r["ti"] >= 95 and r["seq"] == "AAAB" and r["prev2"] == "AAAA"]
        ep3_aaab_mh = [r for r in trial_recs if r["epoch"] == 3 and r["seq"].endswith("AB") and r["prev2"].endswith("AA")]

        mh_pop = _seed_inference([
            0.5 * (float(np.mean([r["re_mean"][si] for r in ep1_aaaa_mh])) - float(np.mean([r["re_mean"][si] for r in ep3_aaaa_mh])))
            + 0.5 * (float(np.mean([r["re_mean"][si] for r in ep2_aaab_mh])) - float(np.mean([r["re_mean"][si] for r in ep3_aaab_mh])))
            for si in range(S)
        ])

        # Cross-validated signed neuron readout (fit odd trials in Ep1/Ep2, eval matched-history on even/all)
        odd_tr = [r for r in trial_recs if r["ti"] % 2 == 1 and ((r["epoch"] == 1 and r["ti"] >= 15) or (r["epoch"] == 2 and r["ti"] >= 95))]
        cv_deltas = []
        for si in range(S):
            odd_o = np.mean([r["re_neurons"][si] for r in odd_tr if (r["epoch"] == 1 and r["seq"] == "AAAA") or (r["epoch"] == 2 and r["seq"] == "AAAB")], axis=0)
            odd_s = np.mean([r["re_neurons"][si] for r in odd_tr if (r["epoch"] == 1 and r["seq"] == "AAAB") or (r["epoch"] == 2 and r["seq"] == "AAAA")], axis=0)
            w_cv = np.sign(odd_o - odd_s)
            d1 = float(np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep1_aaaa_mh]) - np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep3_aaaa_mh]))
            d2 = float(np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep2_aaab_mh]) - np.mean([np.mean(r["re_neurons"][si] * w_cv) for r in ep3_aaab_mh]))
            cv_deltas.append(0.5 * d1 + 0.5 * d2)
        mh_cv = _seed_inference(cv_deltas)

        # Per-neuron OLS partial R^2 across post-burn-in trials
        used = [r for r in trial_recs if (r["epoch"] == 1 and r["ti"] >= 15) or (r["epoch"] == 2 and r["ti"] >= 95) or r["epoch"] == 3]
        X_ols = []
        for r in used:
            s_a = 1.0 if r["seq"][3] == "A" else -1.0
            l_alt = 1.0 if r["seq"][2] != r["seq"][3] else -1.0
            is_odd = (r["epoch"] == 1 and r["seq"] == "AAAA") or (r["epoch"] == 2 and r["seq"] == "AAAB")
            g_odd = 1.0 if is_odd else (0.0 if r["epoch"] == 3 else -1.0)
            X_ols.append([1.0, s_a, l_alt, g_odd, l_alt * g_odd])
        X_m = np.asarray(X_ols, dtype=np.float64)
        # Fit all n_re neurons across seed mean
        Y_mat = np.asarray([np.mean(r["re_neurons"], axis=0) for r in used], dtype=np.float64)  # (N_trials, n_re)
        B_full, *_ = np.linalg.lstsq(X_m, Y_mat, rcond=None)
        sse_full = np.sum((Y_mat - X_m @ B_full) ** 2, axis=0)
        r2_by_pred = {}
        for ci, cname in enumerate(("stim_A", "local_alt", "global_oddball", "local_x_global"), start=1):
            X_red = np.delete(X_m, ci, axis=1)
            B_red, *_ = np.linalg.lstsq(X_red, Y_mat, rcond=None)
            sse_red = np.sum((Y_mat - X_red @ B_red) ** 2, axis=0)
            pr2 = np.maximum(0.0, (sse_red - sse_full) / np.maximum(sse_red, 1e-12))
            r2_by_pred[cname] = {
                "mean": float(np.mean(pr2)),
                "median": float(np.median(pr2)),
                "p90": float(np.percentile(pr2, 90)),
                "frac_gt_0p10": float(np.mean(pr2 > 0.10)),
                "frac_gt_0p25": float(np.mean(pr2 > 0.25)),
            }

        return {
            "name": name,
            "mean_v1_hz": float(np.mean([r["v1_rate"] for r in trial_recs])),
            "mean_hrec_hz": float(np.mean([r["re_mean"] for r in trial_recs])),
            "matched_history_pop_mean": mh_pop,
            "matched_history_cv_readout": mh_cv,
            "per_neuron_partial_R2": r2_by_pred,
        }

    if smoke:
        return {"M2_smoke": _run_rnn("M2", plastic=True), "M3_smoke": _run_rnn("M3", plastic=False)}

    m2 = _run_rnn("M2_Unassigned_Plastic_RNN", plastic=True)
    m3 = _run_rnn("M3_Unassigned_Static_RNN_Control", plastic=False)
    m2_minus_m3_pop = _seed_inference([a - b for a, b in zip(m2["matched_history_pop_mean"]["per_seed_deltas"], m3["matched_history_pop_mean"]["per_seed_deltas"])])
    m2_minus_m3_cv = _seed_inference([a - b for a, b in zip(m2["matched_history_cv_readout"]["per_seed_deltas"], m3["matched_history_cv_readout"]["per_seed_deltas"])])

    m1_p4 = p4["partB_continuous_unsignaled_reversal"]["Intact_Continuous_Stream"]
    return {
        "dev_seeds_8": list(DEV_SEEDS_8),
        "M1_Assigned_Hierarchy_Ref": {
            "reversal_crossover_lag_trials": m1_p4["reversal_crossover_lag_trials"],
            "H_seq_matched_history": m1_p4["matched_history_control"]["H_seq"]["pooled_matched_history"],
            "H_err_matched_history": m1_p4["matched_history_control"]["H_err"]["pooled_matched_history"],
            "H_seq_partial_R2": m1_p4["functional_identity_matrix"]["H_seq"]["partial_R2"],
            "H_err_partial_R2": m1_p4["functional_identity_matrix"]["H_err"]["partial_R2"],
        },
        "M2_Unassigned_Plastic_RNN": m2,
        "M3_Unassigned_Static_RNN_Control": m3,
        "M2_minus_M3_pop_mean": m2_minus_m3_pop,
        "M2_minus_M3_cv_readout": m2_minus_m3_cv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="G-FIXATION-GLO Phase 5 Runner")
    parser.add_argument("--part-a-only", action="store_true", help="Run Part A (CPU jomission058) and merge into OUT_JSON")
    parser.add_argument("--part-b-only", action="store_true", help="Run Part B (GPU JAX) and merge into OUT_JSON")
    parser.add_argument("--part-b-smoke", action="store_true", help="Run 30-trial smoke of M2/M3 on GPU without saving OUT_JSON")
    args = parser.parse_args()

    for s in DEV_SEEDS_8:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS_8
    t0 = time.perf_counter()
    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}

    if args.part_b_smoke:
        lgn_pkg = _build_lgn_rates_and_tc()
        sm = _run_part_b_learned_vs_assigned(p4, lgn_pkg, smoke=True)
        print(f"PART B SMOKE ({time.perf_counter() - t0:.2f}s): {sm}", flush=True)
        return

    if args.part_a_only or (not args.part_b_only):
        print("[Part A] Running online adaptation-law diagnosis (A0..A4) & stopping-rule qualification...", flush=True)
        part_a = _run_part_a_adaptation_diagnosis(p4)
    else:
        part_a = prev.get("partA_adaptation_diagnosis_and_stopping_rule", {})

    if args.part_b_only or (not args.part_a_only):
        print("[Part B] Running M1 vs M2 (Plastic RNN) vs M3 (Static RNN) across n=8 dev seeds...", flush=True)
        lgn_pkg = _build_lgn_rates_and_tc()
        part_b = _run_part_b_learned_vs_assigned(p4, lgn_pkg)
        print(
            f"  M2 mean_hrec={part_b['M2_Unassigned_Plastic_RNN']['mean_hrec_hz']:.2f} Hz | "
            f"M2_cv={part_b['M2_Unassigned_Plastic_RNN']['matched_history_cv_readout']['mean_delta_hz']:+.3f} Hz "
            f"(p={part_b['M2_Unassigned_Plastic_RNN']['matched_history_cv_readout']['exact_sign_flip_p_two_sided']:.4f}) | "
            f"M3_cv={part_b['M3_Unassigned_Static_RNN_Control']['matched_history_cv_readout']['mean_delta_hz']:+.3f} Hz | "
            f"M2-M3_cv={part_b['M2_minus_M3_cv_readout']['mean_delta_hz']:+.3f} Hz "
            f"(p={part_b['M2_minus_M3_cv_readout']['exact_sign_flip_p_two_sided']:.4f})",
            flush=True,
        )
    else:
        part_b = prev.get("partB_learned_vs_assigned_context", {})

    out = {
        "schema_version": "fixation_glo_phase5_2025_v1",
        "dev_seeds_8": list(DEV_SEEDS_8),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "runtime_s": float(time.perf_counter() - t0),
        "partA_adaptation_diagnosis_and_stopping_rule": part_a,
        "partB_learned_vs_assigned_context": part_b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
