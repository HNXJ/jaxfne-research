#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 3: Accounting Reconciliation, 5-Axis Demand Sweep & 8-Seed Hierarchy.

Strictly development seeds [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] ONLY (held-out
seed 2026 strictly locked and NEVER executed; k_v=0.0 for all neural arms; ZERO omissions).

  - Part 0: Programmatic reconciliation of Phase 2 reward-attempt accounting (Block A+B 1,051
            attempts = 960 rewards + 85 acq_failures + 6 hold_breaks; RRRR 120 attempts =
            99 rewards + 21 acq_failures; combined acq_failures 106 = 85 + 21).
  - Part A: 5-axis prospective computational-demand sweep (seed 2025, k_v=0.0 for neural arms):
            1. Plant damping beta in {0.50, 0.20, 0.05, 0.00}
            2. Inertia mass in {1.0, 2.0, 4.0}
            3. Sensory delay in {0, 40, 80, 120} ms
            4. Disturbance spectrum in {white, colored_OU_tau300ms, narrowband_1p5Hz}
            5. Actuator saturation u_max in {6.0, 3.0, 1.5}
            Competing Learned_T1_B6_spiking against Best_Position_only_P (best of 4 gain scales),
            Passive_W0_zero, and Matched_Linear_PD_oracle_ref.
  - Part B: Vectorized n=8 dev-seed ([2018..2025]) stochastic spiking visual hierarchy
            (V1 N=160 + H_seq N=80 + H_err N=20) driven by fresh per-seed/per-trial Poisson
            LGN spike trains across 4 protocols:
            P1_Main_GLO, P2_Adaptation_Control_ContextFrozen, P3_Context_Reversal (80/20 flip),
            and P4_Circuit_Interventions (ablate_H_context_inh, ablate_topdown_H_to_V1).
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

import jax
import jax.numpy as jnp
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

PHASE2_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase2_2025_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_2025_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise RuntimeError("Seed 2026 strictly locked")


def _build_lgn_rates_and_tc() -> dict[str, Any]:
    """Build zero-DC 4-phase quadrature simple-cell orientation filters from LGN moving gratings."""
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
            s_rf = np.where(is_son, g, -g)
            cols.append(s_rf)
        return np.stack(cols, axis=1)  # (75, 4)

    W_quad_A = _quad_bank(45.0)
    W_quad_B = _quad_bank(135.0)

    raw_pref = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ W_quad_A), axis=-1)))
    scale = 0.065 / max(raw_pref, 1e-12)
    W_quad_A = W_quad_A * scale
    W_quad_B = W_quad_B * scale

    e_aa = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ W_quad_A), axis=-1)))
    e_ab = float(np.mean(np.sum(np.maximum(0.0, (r_a * 1e-3) @ W_quad_B), axis=-1)))
    e_bb = float(np.mean(np.sum(np.maximum(0.0, (r_b * 1e-3) @ W_quad_B), axis=-1)))
    e_ba = float(np.mean(np.sum(np.maximum(0.0, (r_b * 1e-3) @ W_quad_A), axis=-1)))
    e_pref = 0.5 * (e_aa + e_bb)
    e_orth = 0.5 * (e_ab + e_ba)
    osi = (e_pref - e_orth) / max(e_pref + e_orth, 1e-12)
    assert osi > 0.70, f"LGN quadrature OSI too low: {osi:.4f}"

    # Verify spike-level OSI after causal linear push-pull synaptic filtering (tau_tc = 30 ms) + threshold
    alpha_tc = 1.0 - math.exp(-1.0 / 30.0)
    b_tc = np.array([alpha_tc], dtype=np.float64)
    a_tc = np.array([1.0, -(1.0 - alpha_tc)], dtype=np.float64)
    theta_tc = 0.015
    rng_test = np.random.default_rng(12345)
    sp_a = rng_test.poisson(r_a * 1e-3)
    sp_b = rng_test.poisson(r_b * 1e-3)
    raw_se_aa = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_a @ W_quad_A, axis=0) - theta_tc), axis=-1)))
    raw_se_bb = float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_b @ W_quad_B, axis=0) - theta_tc), axis=-1)))
    post_scale = 0.065 / max(0.5 * (raw_se_aa + raw_se_bb), 1e-12)
    se_aa = post_scale * raw_se_aa
    se_ab = post_scale * float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_a @ W_quad_B, axis=0) - theta_tc), axis=-1)))
    se_bb = post_scale * raw_se_bb
    se_ba = post_scale * float(np.mean(np.sum(np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_b @ W_quad_A, axis=0) - theta_tc), axis=-1)))
    sp_pref = 0.5 * (se_aa + se_bb)
    sp_orth = 0.5 * (se_ab + se_ba)
    spike_osi = (sp_pref - sp_orth) / max(sp_pref + sp_orth, 1e-12)
    assert spike_osi > 0.65, f"LGN spike-level OSI too low: {spike_osi:.4f}"

    return {
        "bank": bank,
        "rates": {"A": r_a, "B": r_b, "D": r_d},
        "W_quad_A": W_quad_A,
        "W_quad_B": W_quad_B,
        "theta_tc": float(theta_tc),
        "post_scale": float(post_scale),
        "lgn_orientation_selectivity_index": float(osi),
        "lgn_spike_level_osi": float(spike_osi),
    }


def _import_part_a() -> dict[str, Any]:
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
    return locals()


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    """Compute n=8 seed-level paired inference including exact 2^n two-sided sign-flip p."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    dz = mu / max(sd, 1e-12)
    t_stat, t_p = stats.ttest_1samp(arr, 0.0)
    abs_obs = abs(mu)
    n_ext = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= abs_obs - 1e-15:
            n_ext += 1
    p_sf = float(n_ext / (2 ** n))
    return {
        "n_seeds": n,
        "per_seed_deltas": [float(x) for x in arr],
        "mean_delta_hz": mu,
        "sem_delta_hz": float(sem),
        "cohens_dz": float(dz),
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "exact_sign_flip_p_two_sided": p_sf,
        "n_seeds_positive": int(np.sum(arr > 0.0)),
    }


def _reconcile_phase2_accounting() -> dict[str, Any]:
    """Programmatically reconcile Phase 2 Block A+B vs RRRR reward-attempt accounting."""
    p2 = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    glo = p2["partA_nontrivial_960_reward_glo"]
    bins = glo["block_learning_curve_120r_bins"]
    blk_att = sum(int(b["block_attempts"]) for b in bins)
    blk_acq = sum(int(b["block_acq_failures"]) for b in bins)
    blk_brk = sum(int(b["block_hold_breaks"]) for b in bins)
    glo_rew = int(glo["rewards_acquired"])
    rrrr_att = int(glo["rrrr_control_trials"])
    rrrr_rew = int(glo["rrrr_control_rewards"])
    rrrr_acq = rrrr_att - rrrr_rew
    rep_acq = int(glo["acquisition_failures"])
    return {
        "glo_block_rewards": glo_rew,
        "glo_block_acq_failures": blk_acq,
        "glo_block_hold_breaks": blk_brk,
        "glo_block_attempts": blk_att,
        "glo_block_conservation_err": (glo_rew + blk_acq + blk_brk) - blk_att,
        "rrrr_rewards": rrrr_rew,
        "rrrr_acq_failures": rrrr_acq,
        "rrrr_hold_breaks": 0,
        "rrrr_attempts": rrrr_att,
        "rrrr_conservation_err": (rrrr_rew + rrrr_acq) - rrrr_att,
        "reported_combined_acq_failures": rep_acq,
        "combined_acq_conservation_err": (blk_acq + rrrr_acq) - rep_acq,
        "explanation": "Phase 2 shared acq_failures counter incremented during RRRR (21 failures) while trials_attempted counted Block A+B (1,051) only; 85 + 21 = 106.",
    }


def _plant_step_demand(
    p: np.ndarray,
    v: np.ndarray,
    act: np.ndarray,
    *,
    beta: float,
    mass: float,
) -> tuple[np.ndarray, np.ndarray]:
    a = (act - beta * v) / mass
    v_next = v + DT_S * a
    p_next = p + DT_S * v + 0.5 * (DT_S ** 2) * a
    return p_next, v_next


def _train_episodes_demand(
    runner: JitLifRunner,
    *,
    W_init: np.ndarray,
    eta0: float,
    starts_train: list[np.ndarray],
    ep_end: int,
    rng: np.random.Generator,
    beta: float,
    mass: float = 1.0,
) -> np.ndarray:
    """Autonomous T1 + O2 + B6 training under configurable plant damping and inertia (k_v=0)."""
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = W_init.copy()
    W_anchor = W_init.copy()
    r_bar = 0.0
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    w_norm_target = 2.8

    for ep in range(1, ep_end + 1):
        eta, sigma_xi = _arm_schedule("B6_local_synaptic_consolidation", ep, eta0, r_bar)
        p = np.asarray(starts_train[(ep - 1) % len(starts_train)], dtype=np.float64).copy()
        v = rng.uniform(-1.5, 1.5, size=2)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p[0]), float(p[1]))

        for _ in range(150):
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
            p, v = _plant_step_demand(p, v, act, beta=beta, mass=mass)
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
    return W


def _generate_disturbance_bank(
    rng: np.random.Generator,
    *,
    n_trials: int,
    n_steps: int,
    sigma_dist: float,
    spec_type: str,
) -> np.ndarray:
    """Generate matched-RMS disturbance arrays (white, colored_OU_tau300ms, narrowband_1p5Hz)."""
    if spec_type == "white":
        return rng.normal(0.0, sigma_dist, size=(n_trials, n_steps, 2))
    if spec_type == "colored_OU_tau300ms":
        a = math.exp(-DT_S / 0.30)
        b = sigma_dist * math.sqrt(1.0 - a * a)
        out = np.zeros((n_trials, n_steps, 2), dtype=np.float64)
        x = rng.normal(0.0, sigma_dist, size=(n_trials, 2))
        for t in range(n_steps):
            x = a * x + b * rng.normal(0.0, 1.0, size=(n_trials, 2))
            out[:, t] = x
        return out
    if spec_type == "narrowband_1p5Hz":
        t_s = np.arange(n_steps, dtype=np.float64) * DT_S
        ph = rng.uniform(0.0, 2.0 * math.pi, size=(n_trials, 2))
        amp = sigma_dist * math.sqrt(2.0)
        return amp * np.sin(2.0 * math.pi * 1.5 * t_s[None, :, None] + ph[:, None, :])
    raise ValueError(spec_type)


def _eval_demand_regime(
    runner: JitLifRunner,
    *,
    W_ref: np.ndarray,
    beta: float,
    mass: float = 1.0,
    delay_steps: int = 0,
    dist_spec: str = "white",
    u_max: float = 6.0,
    sigma_dist: float = 0.45,
    n_trials: int = 30,
    seed: int = 2025,
    capture_traj: bool = False,
) -> dict[str, Any]:
    """Evaluate Passive, Best Position-only P (4 scales), Learned T1+B6, and Linear PD oracle."""
    rng = np.random.default_rng(seed + 8800)
    thetas = rng.uniform(0.0, 2.0 * math.pi, size=n_trials)
    n_acq, n_glo, fx_steps = 150, 231, 25
    tot_steps = n_acq + n_glo
    dists = _generate_disturbance_bank(rng, n_trials=n_trials, n_steps=tot_steps, sigma_dist=sigma_dist, spec_type=dist_spec)

    def _run_ctrl(ctrl_kind: str, W_mat: np.ndarray) -> dict[str, Any]:
        acq_l, val_l, rms_l = [], [], []
        samp_traj = None
        af, a_s = DT_S / 0.020, DT_S / 0.100
        for ti in range(n_trials):
            p = np.array([2.5 * math.cos(thetas[ti]), 2.5 * math.sin(thetas[ti])], dtype=np.float64)
            v = np.zeros(2, dtype=np.float64)
            p_buf = [p.copy() for _ in range(delay_steps + 1)]
            lif_state = None
            up0 = _encode_u(p, case="case2", available=True)
            ff, fs = up0.copy(), up0.copy()
            acq_ok, hold_ok = False, True
            r_all = []
            traj = []
            for st in range(tot_steps):
                p_obs = p_buf[0]
                if ctrl_kind == "Passive_W0_zero":
                    act = np.zeros(2, dtype=np.float64)
                elif ctrl_kind == "Matched_Linear_PD_oracle_ref":
                    act = np.clip(-2.2 * p_obs - 2.0 * v, -u_max, u_max)
                else:
                    up_now = _encode_u(p_obs, case="case2", available=True)
                    ff = (1.0 - af) * ff + af * up_now
                    fs = (1.0 - a_s) * fs + a_s * up_now
                    d_fs = np.maximum(0.0, 5.0 * (ff - fs))
                    psi = np.concatenate([ff, d_fs])
                    motor_amps = CALIBRATED_G_D * (W_mat @ psi)
                    drive = _build_drive_compensated(motor_amps, p_obs, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
                    spk, lif_state = runner.step_interval(drive, lif_state)
                    rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
                    act = np.clip(
                        np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                        -u_max,
                        u_max,
                    )
                p, v = _plant_step_demand(p, v, act + dists[ti, st], beta=beta, mass=mass)
                p_buf.append(p.copy())
                p_buf.pop(0)
                r_now = math.hypot(float(p[0]), float(p[1]))
                r_all.append(r_now)
                if capture_traj and ti == 0:
                    traj.append([float(p[0]), float(p[1])])
                if st == n_acq - 1:
                    acq_ok = bool(r_now <= ACQ_RADIUS)
                elif st >= n_acq + fx_steps:
                    if r_now > ACQ_RADIUS:
                        hold_ok = False
            acq_l.append(1.0 if acq_ok else 0.0)
            val_l.append(1.0 if (acq_ok and hold_ok) else 0.0)
            rms_l.append(float(np.sqrt(np.mean(np.square(r_all)))))
            if capture_traj and ti == 0:
                samp_traj = traj
        return {
            "acquisition_rate": float(np.mean(acq_l)),
            "valid_reward_rate": float(np.mean(val_l)),
            "mean_rms_radius_all": float(np.mean(rms_l)),
            "traj_xy": samp_traj,
        }

    res_pass = _run_ctrl("Passive_W0_zero", np.zeros_like(W_ref))
    res_pd = _run_ctrl("Matched_Linear_PD_oracle_ref", np.zeros_like(W_ref))
    res_t1 = _run_ctrl("Learned_T1_B6_spiking", W_ref)

    best_p, best_scale = None, 1.0
    for sc in (0.75, 1.0, 1.5, 2.0):
        W_p = W_ref.copy()
        W_p[:, :4] *= sc
        W_p[:, 4:8] = 0.0
        rp = _run_ctrl("Best_Position_only_P", W_p)
        if best_p is None or rp["valid_reward_rate"] > best_p["valid_reward_rate"]:
            best_p = rp
            best_scale = sc
    assert best_p is not None

    trajs = None
    if capture_traj:
        trajs = {
            "Best_Position_only_P": best_p.pop("traj_xy"),
            "Learned_T1_B6_spiking": res_t1.pop("traj_xy"),
            "Matched_Linear_PD_oracle_ref": res_pd.pop("traj_xy"),
        }
    else:
        for d in (res_pass, best_p, res_t1, res_pd):
            d.pop("traj_xy", None)

    return {
        "params": {"beta": beta, "mass": mass, "delay_ms": delay_steps * 20, "dist_spec": dist_spec, "u_max": u_max},
        "Passive_W0_zero": res_pass,
        "Best_Position_only_P": {**best_p, "best_pos_gain_scale": best_scale},
        "Learned_T1_B6_spiking": res_t1,
        "Matched_Linear_PD_oracle_ref": res_pd,
        "temporal_advantage_delta": float(res_t1["valid_reward_rate"] - best_p["valid_reward_rate"]),
        "sample_trajectories": trajs,
    }


def _simulate_vectorized_8seed_hierarchy(lgn_pkg: dict[str, Any], *, smoke: bool = False) -> dict[str, Any]:
    """Run vectorized S=8 dev-seed ([2018..2025]) spiking V1 + H_seq + H_err across 4 protocols."""
    for s in DEV_SEEDS_8:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS_8
    S = len(DEV_SEEDS_8)
    rngs = [np.random.default_rng(s + 60600) for s in DEV_SEEDS_8]
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_quad_a, w_quad_b = lgn_pkg["W_quad_A"], lgn_pkg["W_quad_B"]
    theta_tc = float(lgn_pkg["theta_tc"])
    post_scale = float(lgn_pkg["post_scale"])
    alpha_tc = 1.0 - math.exp(-1.0 / 30.0)
    b_tc = np.array([alpha_tc], dtype=np.float64)
    a_tc = np.array([1.0, -(1.0 - alpha_tc)], dtype=np.float64)

    # Network sizes per seed: V1 (50 E_A, 50 E_B, 30 I_PV, 30 I_SST) + H_seq (40 H_alt, 40 H_rep) + H_err (20)
    n_ea, n_eb, n_pv, n_sst = 50, 50, 30, 30
    n_e = n_ea + n_eb
    n_v1 = n_e + n_pv + n_sst  # 160
    n_ha, n_hr = 40, 40
    n_h = n_ha + n_hr  # 80
    n_err = 20
    dt_ms = 1.0

    def _sparse_batch(n_pre: int, n_post: int, p: float, w_mean: float) -> np.ndarray:
        mats = []
        for r in rngs:
            m = (r.random((n_pre, n_post)) < p).astype(np.float64)
            mats.append(m * (w_mean / max(p * n_pre, 1.0)))
        return np.stack(mats, axis=0)  # (S, n_pre, n_post)

    W_e_pv = _sparse_batch(n_e, n_pv, 0.30, 0.42)
    W_e_sst = _sparse_batch(n_e, n_sst, 0.25, 0.26)
    W_pv_e = _sparse_batch(n_pv, n_e, 0.35, 0.12)
    W_sst_e = _sparse_batch(n_sst, n_e, 0.35, 0.10)

    W_e_pv_j = jnp.asarray(W_e_pv, dtype=jnp.float32)
    W_e_sst_j = jnp.asarray(W_e_sst, dtype=jnp.float32)
    W_pv_e_j = jnp.asarray(W_pv_e, dtype=jnp.float32)
    W_sst_e_j = jnp.asarray(W_sst_e, dtype=jnp.float32)

    tau_v1 = np.concatenate([np.full(n_e, 20.0), np.full(n_pv, 10.0), np.full(n_sst, 20.0)])[None, :]
    tau_v1_j = jnp.asarray(tau_v1, dtype=jnp.float32)
    decay_ampa = jnp.float32(math.exp(-dt_ms / 4.0))
    decay_pv = jnp.float32(math.exp(-dt_ms / 5.0))
    decay_sst = jnp.float32(math.exp(-dt_ms / 15.0))
    decay_nmda = jnp.float32(math.exp(-dt_ms / 40.0))
    decay_inh_h = jnp.float32(math.exp(-dt_ms / 25.0))
    dt_f32 = jnp.float32(dt_ms)

    @functools.partial(jax.jit, static_argnames=("is_stim", "ablate_h_ctx_inh", "ablate_topdown_v1"))
    def _run_slot_jit(
        state: tuple[Any, ...],
        drv_a_slot: jax.Array,
        drv_b_slot: jax.Array,
        slot_mem_snap: jax.Array,
        m_ctx: jax.Array,
        key_slot: jax.Array,
        is_stim: bool,
        ablate_h_ctx_inh: bool,
        ablate_topdown_v1: bool,
    ) -> tuple[tuple[Any, ...], tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
        def _step(st: tuple[Any, ...], inp: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[tuple[Any, ...], tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
            (
                v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1,
                v_h, ref_h, g_nmda_h, g_inh_h,
                v_err, ref_err, g_nmda_err,
                x_std, r_fast, r_mem, fb_err,
            ) = st
            da, db, ms_idx = inp
            k_step = jax.random.fold_in(key_slot, ms_idx)
            k1, k2, k3 = jax.random.split(k_step, 3)

            tc_a = da * x_std[:, 0]
            tc_b = db * x_std[:, 1]
            x_std = jnp.stack([
                jnp.clip(x_std[:, 0] + (1.0 - x_std[:, 0]) / 650.0 - 0.25 * x_std[:, 0] * (da * 0.45), 0.12, 1.0),
                jnp.clip(x_std[:, 1] + (1.0 - x_std[:, 1]) / 650.0 - 0.25 * x_std[:, 1] * (db * 0.45), 0.12, 1.0),
            ], axis=1)

            # V1 LIF step (S, 160)
            bg_v1 = jax.random.poisson(k1, 0.05, shape=(S, n_v1)).astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1 * decay_ampa
            g_pv_v1 = g_pv_v1 * decay_pv
            g_sst_v1 = g_sst_v1 * decay_sst
            fb_drive = 0.0 if ablate_topdown_v1 else (0.045 * jnp.tanh(fb_err))[:, None]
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

            sp_e = sp_v1[:, :n_e].astype(jnp.float32)
            sp_pv = sp_v1[:, n_e:n_e + n_pv].astype(jnp.float32)
            sp_sst = sp_v1[:, n_e + n_pv:].astype(jnp.float32)
            g_ampa_v1 = g_ampa_v1.at[:, n_e:n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_e, W_e_pv_j))
            g_ampa_v1 = g_ampa_v1.at[:, n_e + n_pv:].add(jnp.einsum("si,sij->sj", sp_e, W_e_sst_j))
            g_pv_v1 = g_pv_v1 + jnp.einsum("si,sij->sj", sp_pv, W_pv_e_j)
            g_sst_v1 = g_sst_v1 + jnp.einsum("si,sij->sj", sp_sst, W_sst_e_j)

            r_ea = jnp.sum(sp_v1[:, :n_ea], axis=1) / n_ea * 1000.0
            r_eb = jnp.sum(sp_v1[:, n_ea:n_e], axis=1) / n_eb * 1000.0
            r_fast = jnp.stack([0.96 * r_fast[:, 0] + 0.04 * r_ea, 0.96 * r_fast[:, 1] + 0.04 * r_eb], axis=1)
            if is_stim:
                r_mem = 0.992 * r_mem + 0.008 * r_fast
            else:
                r_mem = 0.9991 * r_mem

            # Opponent-normalized feature selectivity for H_seq (S, 80) & H_err (S, 20)
            sel_f = (r_fast[:, 0] - r_fast[:, 1]) / (r_fast[:, 0] + r_fast[:, 1] + 2.0)
            sel_m = (slot_mem_snap[:, 0] - slot_mem_snap[:, 1]) / (slot_mem_snap[:, 0] + slot_mem_snap[:, 1] + 2.0)
            act_gate = jnp.minimum(1.0, (r_fast[:, 0] + r_fast[:, 1]) / 10.0) * jnp.minimum(1.0, (slot_mem_snap[:, 0] + slot_mem_snap[:, 1]) / 4.0)
            prod = sel_f * sel_m * act_gate
            rep_drv = jnp.tanh(4.0 * jnp.maximum(0.0, prod))
            alt_drv = jnp.tanh(4.0 * jnp.maximum(0.0, -prod))

            g_nmda_h = g_nmda_h * decay_nmda
            g_inh_h = g_inh_h * decay_inh_h
            bg_h = jax.random.poisson(k2, 0.05, shape=(S, n_h)).astype(jnp.float32)
            g_nmda_h = g_nmda_h.at[:, :n_ha].add((0.012 * alt_drv)[:, None] + 0.040 * bg_h[:, :n_ha])
            g_nmda_h = g_nmda_h.at[:, n_ha:].add((0.012 * rep_drv)[:, None] + 0.040 * bg_h[:, n_ha:])
            if not ablate_h_ctx_inh:
                g_inh_h = g_inh_h.at[:, :n_ha].add((0.030 * m_ctx[:, 0] * (0.20 + alt_drv))[:, None])
                g_inh_h = g_inh_h.at[:, n_ha:].add((0.030 * m_ctx[:, 1] * (0.20 + rep_drv))[:, None])

            i_h = g_nmda_h * (0.0 - v_h) + g_inh_h * (-80.0 - v_h) + 15.0
            act_h = ref_h == 0
            v_h = jnp.where(act_h, v_h + (-(v_h + 70.0) + i_h) * (dt_f32 / 25.0), -65.0)
            sp_h = act_h & (v_h >= -50.0)
            v_h = jnp.where(sp_h, -65.0, v_h)
            ref_h = jnp.where(sp_h, 2, jnp.maximum(0, ref_h - 1))

            # H_err (mismatch / prediction error): multiplicative prediction-error gate
            ctx_alt = jnp.zeros(S, dtype=jnp.float32) if ablate_h_ctx_inh else m_ctx[:, 0]
            ctx_rep = jnp.zeros(S, dtype=jnp.float32) if ablate_h_ctx_inh else m_ctx[:, 1]
            err_sig = alt_drv * (1.0 - 0.85 * ctx_alt) + rep_drv * (1.0 - 0.85 * ctx_rep)
            g_nmda_err = g_nmda_err * decay_nmda
            bg_err = jax.random.poisson(k3, 0.05, shape=(S, n_err)).astype(jnp.float32)
            g_nmda_err = g_nmda_err + (0.016 * err_sig)[:, None] + 0.040 * bg_err
            act_err = ref_err == 0
            v_err = jnp.where(act_err, v_err + (-(v_err + 70.0) + g_nmda_err * (0.0 - v_err) + 14.0) * (dt_f32 / 20.0), -65.0)
            sp_err = act_err & (v_err >= -50.0)
            v_err = jnp.where(sp_err, -65.0, v_err)
            ref_err = jnp.where(sp_err, 2, jnp.maximum(0, ref_err - 1))

            # Delayed top-down feedback from H_err -> V1 (tau_fb ~ 80 ms)
            err_rate = jnp.sum(sp_err, axis=1) / n_err * 1000.0
            fb_err = 0.9875 * fb_err + 0.0125 * (err_rate / 20.0)

            c_v1 = jnp.sum(sp_v1[:, :n_e], axis=1)
            c_h = jnp.sum(sp_h, axis=1)
            c_er = jnp.sum(sp_err, axis=1)
            new_st = (
                v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1,
                v_h, ref_h, g_nmda_h, g_inh_h,
                v_err, ref_err, g_nmda_err,
                x_std, r_fast, r_mem, fb_err,
            )
            return new_st, (c_v1, c_h, c_er, alt_drv, rep_drv)

        return jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, jnp.arange(drv_a_slot.shape[1])))

    def _run_protocol(
        proto_name: str,
        proto_idx: int,
        *,
        freeze_mctx: bool = False,
        reverse_blocks: bool = False,
        ablate_h_ctx_inh: bool = False,
        ablate_topdown_v1: bool = False,
    ) -> dict[str, Any]:
        # Deterministic per-protocol sequence & noise streams
        rng_seq = np.random.default_rng(77001 + proto_idx * 100)
        p_odd = 0.20
        if smoke:
            seq_a = [("A", "A", "A", "A") if i % 5 == 4 else ("A", "A", "A", "B") for i in range(25)]
            seq_b: list[tuple[str, str, str, str]] = []
            seq_r = [tuple("A" if rng_seq.random() < 0.5 else "B" for _ in range(4)) for _ in range(25)]
            blocks = (("Block_A", seq_a), ("RRRR", seq_r))
            burn_in = 5
        else:
            if not reverse_blocks:
                seq_a = [("A", "A", "A", "A") if rng_seq.random() < p_odd else ("A", "A", "A", "B") for _ in range(70)]
                seq_b = [("B", "B", "B", "B") if rng_seq.random() < p_odd else ("B", "B", "B", "A") for _ in range(70)]
            else:
                seq_a = [("A", "A", "A", "B") if rng_seq.random() < p_odd else ("A", "A", "A", "A") for _ in range(70)]
                seq_b = [("B", "B", "B", "A") if rng_seq.random() < p_odd else ("B", "B", "B", "B") for _ in range(70)]
            seq_r = [tuple("A" if rng_seq.random() < 0.5 else "B" for _ in range(4)) for _ in range(80)]
            blocks = (("Block_A", seq_a), ("Block_B", seq_b), ("RRRR", seq_r))
            burn_in = 10

        cats = ("AAAA", "AAAB", "BBBB", "BBBA", "RRRR_AA", "RRRR_BB", "RRRR_BA", "RRRR_AB")
        acc = {pool: {c: [[] for _ in range(S)] for c in cats} for pool in ("V1_E", "H_seq", "H_err")}
        acc_win = {pool: {c: {w: [[] for _ in range(S)] for w in ("early", "mid", "late")} for c in cats} for pool in ("V1_E", "H_seq", "H_err")}
        psth = {pool: {c: [[] for _ in range(S)] for c in cats} for pool in ("V1_E", "H_seq", "H_err")}
        fano_cnt = {pool: {c: [[] for _ in range(S)] for c in cats} for pool in ("V1_E", "H_seq", "H_err")}
        p1_r = {pool: [[] for _ in range(S)] for pool in ("V1_E", "H_seq", "H_err")}
        p3_r = {pool: [[] for _ in range(S)] for pool in ("V1_E", "H_seq", "H_err")}
        m_ctx_by_block: dict[str, list[float]] = {}

        rng_lgn = np.random.default_rng(88001 + proto_idx * 100)
        key_proto = jax.random.PRNGKey(88001 + proto_idx * 100)
        slot_step_counter = 0

        for block_name, seq_list in blocks:
            state = (
                jnp.full((S, n_v1), -68.0, dtype=jnp.float32),
                jnp.zeros((S, n_v1), dtype=jnp.int32),
                jnp.zeros((S, n_v1), dtype=jnp.float32),
                jnp.zeros((S, n_e), dtype=jnp.float32),
                jnp.zeros((S, n_e), dtype=jnp.float32),
                jnp.full((S, n_h), -68.0, dtype=jnp.float32),
                jnp.zeros((S, n_h), dtype=jnp.int32),
                jnp.zeros((S, n_h), dtype=jnp.float32),
                jnp.zeros((S, n_h), dtype=jnp.float32),
                jnp.full((S, n_err), -68.0, dtype=jnp.float32),
                jnp.zeros((S, n_err), dtype=jnp.int32),
                jnp.zeros((S, n_err), dtype=jnp.float32),
                jnp.ones((S, 2), dtype=jnp.float32),
                jnp.zeros((S, 2), dtype=jnp.float32),
                jnp.zeros((S, 2), dtype=jnp.float32),
                jnp.zeros(S, dtype=jnp.float32),
            )
            m_ctx = jnp.full((S, 2), 0.50, dtype=jnp.float32)

            slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]

            for ti, seq in enumerate(seq_list):
                for tok in seq:
                    if tok == "X" or tok == STIMULUS_OMITTED:
                        raise RuntimeError("OMISSION FIREWALL VIOLATION!")

                p1_sp = {k: np.zeros(S, dtype=np.int32) for k in ("V1_E", "H_seq", "H_err")}
                p3_sp = {k: np.zeros(S, dtype=np.int32) for k in ("V1_E", "H_seq", "H_err")}
                p4_sp = {k: np.zeros(S, dtype=np.int32) for k in ("V1_E", "H_seq", "H_err")}
                p4_tr = {k: np.zeros((S, 531), dtype=np.float64) for k in ("V1_E", "H_seq", "H_err")}

                for sname, r_fixed in slot_order:
                    r_mat = (r_a if seq[int(sname[1]) - 1] == "A" else r_b) if sname.startswith("p") else r_fixed
                    n_ms_slot = r_mat.shape[0]
                    lam_lgn = np.broadcast_to(r_mat[None, :, :] * 1e-3, (S, n_ms_slot, r_mat.shape[1]))
                    lgn_sp = rng_lgn.poisson(lam_lgn)
                    z_a = signal.lfilter(b_tc, a_tc, lgn_sp @ w_quad_a, axis=1)
                    z_b = signal.lfilter(b_tc, a_tc, lgn_sp @ w_quad_b, axis=1)
                    drv_a = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_a - theta_tc), axis=-1), dtype=jnp.float32)
                    drv_b = jnp.asarray(post_scale * np.sum(np.maximum(0.0, z_b - theta_tc), axis=-1), dtype=jnp.float32)
                    slot_mem_snap = state[14]  # r_mem
                    key_slot = jax.random.fold_in(key_proto, slot_step_counter)
                    slot_step_counter += 1

                    state, (c_v1_arr, c_h_arr, c_er_arr, alt_arr, rep_arr) = _run_slot_jit(
                        state, drv_a, drv_b, slot_mem_snap, m_ctx, key_slot,
                        sname.startswith("p"), ablate_h_ctx_inh, ablate_topdown_v1,
                    )
                    c_v1_np = np.asarray(c_v1_arr, dtype=np.int32).T  # (S, n_ms_slot)
                    c_h_np = np.asarray(c_h_arr, dtype=np.int32).T
                    c_er_np = np.asarray(c_er_arr, dtype=np.int32).T

                    if sname == "p1":
                        p1_sp["V1_E"] += np.sum(c_v1_np, axis=1)
                        p1_sp["H_seq"] += np.sum(c_h_np, axis=1)
                        p1_sp["H_err"] += np.sum(c_er_np, axis=1)
                    elif sname == "p3":
                        p3_sp["V1_E"] += np.sum(c_v1_np, axis=1)
                        p3_sp["H_seq"] += np.sum(c_h_np, axis=1)
                        p3_sp["H_err"] += np.sum(c_er_np, axis=1)
                    elif sname == "p4":
                        p4_sp["V1_E"] += np.sum(c_v1_np, axis=1)
                        p4_sp["H_seq"] += np.sum(c_h_np, axis=1)
                        p4_sp["H_err"] += np.sum(c_er_np, axis=1)
                        p4_tr["V1_E"] = c_v1_np / n_e * 1000.0
                        p4_tr["H_seq"] = c_h_np / n_h * 1000.0
                        p4_tr["H_err"] = c_er_np / n_err * 1000.0
                        if not freeze_mctx:
                            p4_alt_sum = jnp.sum(alt_arr[100:], axis=0)
                            p4_rep_sum = jnp.sum(rep_arr[100:], axis=0)
                            tot_tr = jnp.maximum(p4_alt_sum + p4_rep_sum, 1e-6)
                            m_ctx = 0.85 * m_ctx + 0.15 * jnp.stack([p4_alt_sum / tot_tr, p4_rep_sum / tot_tr], axis=1)

                if ti >= burn_in:
                    cat = "".join(seq) if block_name in ("Block_A", "Block_B") else f"RRRR_{seq[2]}{seq[3]}"
                    den_map = {"V1_E": n_e * 0.531, "H_seq": n_h * 0.531, "H_err": n_err * 0.531}
                    for pool in ("V1_E", "H_seq", "H_err"):
                        for si in range(S):
                            p1_r[pool][si].append(float(p1_sp[pool][si] / den_map[pool]))
                            p3_r[pool][si].append(float(p3_sp[pool][si] / den_map[pool]))
                            acc[pool][cat][si].append(float(p4_sp[pool][si] / den_map[pool]))
                            fano_cnt[pool][cat][si].append(float(p4_sp[pool][si]))
                            acc_win[pool][cat]["early"][si].append(float(np.mean(p4_tr[pool][si, :150])))
                            acc_win[pool][cat]["mid"][si].append(float(np.mean(p4_tr[pool][si, 150:350])))
                            acc_win[pool][cat]["late"][si].append(float(np.mean(p4_tr[pool][si, 350:])))
                            psth[pool][cat][si].append([float(np.mean(p4_tr[pool][si, b * 20:min((b + 1) * 20, 531)])) for b in range(27)])
            m_ctx_by_block[block_name] = [float(np.mean(np.asarray(m_ctx[:, 0]))), float(np.mean(np.asarray(m_ctx[:, 1])))]

        if not smoke:
            for c in cats:
                assert len(acc["V1_E"][c][0]) >= 5, f"{proto_name} category {c} has < 5 trials"

        def _fano(cnts: list[float]) -> float:
            a = np.asarray(cnts, dtype=np.float64)
            return float(np.var(a, ddof=1) / max(float(np.mean(a)), 1e-12)) if a.size > 1 else 0.0

        if smoke:
            active_cats = [c for c in cats if len(acc["V1_E"][c][0]) > 0]
            s_means = {
                pool: [{c: float(np.mean(acc[pool][c][si])) for c in active_cats} for si in range(S)]
                for pool in ("V1_E", "H_seq", "H_err")
            }
            return {
                "mean_rates_hz": {pool: float(np.mean([[m[c] for c in active_cats] for m in s_means[pool]])) for pool in ("V1_E", "H_seq", "H_err")},
                "fano_factors_p4": {
                    pool: float(np.mean([_fano(fano_cnt[pool][c][si]) for c in active_cats for si in range(S) if len(fano_cnt[pool][c][si]) > 2]))
                    for pool in ("V1_E", "H_seq", "H_err")
                },
                "m_ctx_by_block": m_ctx_by_block,
                "aaaa_minus_rrrr_aa": {
                    pool: _seed_inference([m["AAAA"] - m["RRRR_AA"] for m in s_means[pool]])
                    for pool in ("V1_E", "H_seq", "H_err")
                },
            }

        per_seed_means = {
            pool: [{c: float(np.mean(acc[pool][c][si])) for c in cats} for si in range(S)]
            for pool in ("V1_E", "H_seq", "H_err")
        }
        per_seed_wins = {
            pool: [{c: {w: float(np.mean(acc_win[pool][c][w][si])) for w in ("early", "mid", "late")} for c in cats} for si in range(S)]
            for pool in ("V1_E", "H_seq", "H_err")
        }

        def _pool_contrasts(pool: str) -> dict[str, Any]:
            ms = per_seed_means[pool]
            ws = per_seed_wins[pool]
            return {
                "global_oddball_A_matched": _seed_inference([m["AAAA"] - m["RRRR_AA"] for m in ms]),
                "global_oddball_B_matched": _seed_inference([m["BBBB"] - m["RRRR_BB"] for m in ms]),
                "global_oddball_pooled": _seed_inference([0.5 * (m["AAAA"] - m["RRRR_AA"]) + 0.5 * (m["BBBB"] - m["RRRR_BB"]) for m in ms]),
                "global_oddball_late_window": _seed_inference([0.5 * (w["AAAA"]["late"] - w["RRRR_AA"]["late"]) + 0.5 * (w["BBBB"]["late"] - w["RRRR_BB"]["late"]) for w in ws]),
                "global_standard_pooled": _seed_inference([0.5 * (m["BBBA"] - m["RRRR_BA"]) + 0.5 * (m["AAAB"] - m["RRRR_AB"]) for m in ms]),
                "local_oddball_pooled_in_RRRR": _seed_inference([0.5 * (m["RRRR_BA"] - m["RRRR_AA"]) + 0.5 * (m["RRRR_AB"] - m["RRRR_BB"]) for m in ms]),
                "repetition_suppression_P1_vs_P3": _seed_inference([float(np.mean(p1_r[pool][si]) - np.mean(p3_r[pool][si])) for si in range(S)]),
            }

        psth_summary = {}
        for pool in ("V1_E", "H_seq", "H_err"):
            psth_summary[pool] = {}
            for cname in ("AAAA", "RRRR_AA", "AAAB", "RRRR_AB", "RRRR_BA"):
                seed_curves = np.asarray([np.mean(psth[pool][cname][si], axis=0) for si in range(S)], dtype=np.float64)
                psth_summary[pool][cname] = {
                    "mean": np.mean(seed_curves, axis=0).tolist(),
                    "sem": (np.std(seed_curves, axis=0, ddof=1) / math.sqrt(S)).tolist(),
                }

        return {
            "per_seed_means": per_seed_means,
            "contrasts": {pool: _pool_contrasts(pool) for pool in ("V1_E", "H_seq", "H_err")},
            "mean_rates_hz": {pool: float(np.mean([[m[c] for c in cats] for m in per_seed_means[pool]])) for pool in ("V1_E", "H_seq", "H_err")},
            "fano_factors_p4": {
                pool: float(np.mean([_fano(fano_cnt[pool][c][si]) for c in cats for si in range(S) if len(fano_cnt[pool][c][si]) > 2]))
                for pool in ("V1_E", "H_seq", "H_err")
            },
            "p4_psth_20ms": psth_summary,
        }

    if smoke:
        return {"P1_smoke": _run_protocol("P1_Main_GLO", 0)}

    p1 = _run_protocol("P1_Main_GLO", 0)
    p2 = _run_protocol("P2_Adaptation_Control_ContextFrozen", 1, freeze_mctx=True)
    p3 = _run_protocol("P3_Context_Reversal", 2, reverse_blocks=True)
    p4_ctx = _run_protocol("P4a_ablate_H_context_inh", 3, ablate_h_ctx_inh=True)
    p4_td = _run_protocol("P4b_ablate_topdown_H_to_V1", 4, ablate_topdown_v1=True)

    # Identical-sequence context reversal contrasts: P1(oddball) - P3(standard)
    rev_contrasts = {}
    for pool in ("V1_E", "H_seq", "H_err"):
        m1 = p1["per_seed_means"][pool]
        m3 = p3["per_seed_means"][pool]
        rev_contrasts[pool] = {
            "AAAA_odd_minus_std": _seed_inference([m1[si]["AAAA"] - m3[si]["AAAA"] for si in range(S)]),
            "BBBB_odd_minus_std": _seed_inference([m1[si]["BBBB"] - m3[si]["BBBB"] for si in range(S)]),
            "AAAB_odd_minus_std": _seed_inference([m3[si]["AAAB"] - m1[si]["AAAB"] for si in range(S)]),
            "pooled_identical_seq_global": _seed_inference([
                0.5 * (m1[si]["AAAA"] - m3[si]["AAAA"]) + 0.5 * (m1[si]["BBBB"] - m3[si]["BBBB"]) for si in range(S)
            ]),
        }

    return {
        "lgn_orientation_selectivity_index": float(lgn_pkg["lgn_orientation_selectivity_index"]),
        "lgn_spike_level_osi": float(lgn_pkg["lgn_spike_level_osi"]),
        "prospective_power_qualification": {
            "n_seeds": S,
            "dev_seeds": list(DEV_SEEDS_8),
            "exact_sign_flip_floor_two_sided": float(2.0 / (2 ** S)),
            "paired_t_80pct_power_min_dz_alpha05": 1.154,
        },
        "P1_Main_GLO": p1,
        "P2_Adaptation_Control_ContextFrozen": p2,
        "P3_Context_Reversal": p3,
        "P3_identical_sequence_reversal_contrasts": rev_contrasts,
        "P4_ablate_H_context_inh": p4_ctx,
        "P4_ablate_topdown_H_to_V1": p4_td,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixation-GLO Phase 3 demand sweep and 8-seed visual hierarchy")
    parser.add_argument("--part-b-only", action="store_true", help="Preserve Part 0 + Part A from OUT_JSON and re-run Part B only")
    parser.add_argument("--smoke-part-b", action="store_true", help="Run fast P1 smoke check (Block_A=25, RRRR=25) without overwriting OUT_JSON")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON path (never overwrites sealed OUT_JSON)")
    args = parser.parse_args()
    target_out = args.out_json if args.out_json is not None else OUT_JSON
    if not args.smoke_part_b and target_out.resolve() == OUT_JSON.resolve() and OUT_JSON.exists():
        raise FileExistsError(
            f"Refusing to overwrite sealed artifact {OUT_JSON}; pass --out-json <new_path>."
        )

    for s in DEV_SEEDS_8:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS_8
    t0 = time.perf_counter()

    if args.smoke_part_b:
        print(f"[Smoke Part B] JAX backend: {jax.default_backend()}", flush=True)
        lgn_pkg = _build_lgn_rates_and_tc()
        print(f"  LGN rate OSI: {lgn_pkg['lgn_orientation_selectivity_index']:.4f}, spike-level OSI: {lgn_pkg['lgn_spike_level_osi']:.4f}", flush=True)
        sm = _simulate_vectorized_8seed_hierarchy(lgn_pkg, smoke=True)["P1_smoke"]
        dt_s = time.perf_counter() - t0
        print(f"  Smoke rates (Hz): {sm['mean_rates_hz']}", flush=True)
        print(f"  Smoke Fano: {sm['fano_factors_p4']}", flush=True)
        print(f"  Smoke m_ctx [alt, rep] by block: {sm['m_ctx_by_block']}", flush=True)
        for pool in ("V1_E", "H_seq", "H_err"):
            d = sm["aaaa_minus_rrrr_aa"][pool]
            print(f"  Smoke AAAA-RRRR_AA {pool}: {d['mean_delta_hz']:+.3f} Hz (p_sf={d['exact_sign_flip_p_two_sided']:.4f})", flush=True)
        print(f"SMOKE DONE in {dt_s:.2f}s", flush=True)
        return

    if args.part_b_only:
        if not OUT_JSON.exists():
            raise FileNotFoundError(f"--part-b-only requires existing {OUT_JSON}")
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        acc_rec = prev["part0_phase2_accounting_reconciliation"]
        part_a = prev["partA_5axis_demand_sweep"]
        jit_eq = prev["jit_equivalence"]
        plant_err = prev["fast_plant_parity_max_abs_err"]
        part_a_runtime_s = float(prev.get("partA_runtime_s", prev["runtime_s"]))
        print("[Part B only] Preserved Part 0 + Part A from existing JSON.", flush=True)
    else:
        pa = _import_part_a()
        globals().update(pa)
        print("[Part 0] Reconciling Phase 2 reward-attempt accounting...", flush=True)
        acc_rec = _reconcile_phase2_accounting()
        assert acc_rec["glo_block_conservation_err"] == 0
        assert acc_rec["rrrr_conservation_err"] == 0
        assert acc_rec["combined_acq_conservation_err"] == 0

        plant_err = pa["_verify_plant_parity"]()
        model = pa["build_dev100"]()
        runner = pa["JitLifRunner"](model)
        jit_eq = pa["verify_jit_equivalence"](model, runner)
        if not jit_eq["bit_identical"]:
            raise RuntimeError(f"JIT equivalence failed: {jit_eq}")

        hom_s = pa["_measure_pool_tonic_and_slope"](runner, np.zeros(5))["eff_slope_hz_per_amp"]
        rec_st = pa["_measure_pool_tonic_and_slope"](runner, pa["RECRUIT_OFFSETS"])
        eta0 = 4.50 / max(rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6), 1.0)
        starts_train = pa["_dev_starts_2025"](12)
        W0 = np.full((4, 8), 0.30, dtype=np.float64) * pa["_AXIS_SEGREGATED_MASK_4X8"]

        print("[Part A.1] Training W_beta050 and W_lowdamp (beta=0.05) autonomously (k_v=0.0)...", flush=True)
        W_b050 = _train_episodes_demand(runner, W_init=W0, eta0=eta0, starts_train=starts_train, ep_end=60, rng=np.random.default_rng(2025 + 303), beta=0.50)
        W_low = _train_episodes_demand(runner, W_init=W0, eta0=eta0, starts_train=starts_train, ep_end=60, rng=np.random.default_rng(2025 + 404), beta=0.05)

        print("[Part A.2] Running 5-axis prospective computational-demand sweep...", flush=True)
        ax1_low = {
            f"beta_{b}": _eval_demand_regime(runner, W_ref=W_low, beta=b, capture_traj=(b == 0.05))
            for b in (0.50, 0.20, 0.05, 0.00)
        }
        ax1_zs = {
            f"beta_{b}_zeroshot_W050": _eval_demand_regime(runner, W_ref=W_b050, beta=b)
            for b in (0.50, 0.05)
        }
        ax2_mass = {f"mass_{m}": _eval_demand_regime(runner, W_ref=W_low, beta=0.10, mass=m) for m in (1.0, 2.0, 4.0)}
        ax3_del = {f"delay_{d * 20}ms": _eval_demand_regime(runner, W_ref=W_low, beta=0.15, delay_steps=d) for d in (0, 2, 4, 6)}
        ax4_spec = {sp: _eval_demand_regime(runner, W_ref=W_low, beta=0.10, dist_spec=sp) for sp in ("white", "colored_OU_tau300ms", "narrowband_1p5Hz")}
        ax5_sat = {f"umax_{u}": _eval_demand_regime(runner, W_ref=W_low, beta=0.10, u_max=u) for u in (6.0, 3.0, 1.5)}

        for b, d in ax1_low.items():
            print(
                f"  Axis1 {b}: P_best={d['Best_Position_only_P']['valid_reward_rate']:.2f} "
                f"(scale={d['Best_Position_only_P']['best_pos_gain_scale']}), "
                f"T1+B6={d['Learned_T1_B6_spiking']['valid_reward_rate']:.2f}, "
                f"delta={d['temporal_advantage_delta']:+.2f}",
                flush=True,
            )
        part_a = {
            "axis1_plant_damping_W_lowdamp": ax1_low,
            "axis1_plant_damping_W_beta050_zeroshot": ax1_zs,
            "axis2_inertia": ax2_mass,
            "axis3_sensory_delay": ax3_del,
            "axis4_disturbance_spectrum": ax4_spec,
            "axis5_actuator_saturation": ax5_sat,
        }
        part_a_runtime_s = float(time.perf_counter() - t0)

    print("[Part B] Running vectorized 8-dev-seed spiking visual hierarchy (4 protocols)...", flush=True)
    tb0 = time.perf_counter()
    lgn_pkg = _build_lgn_rates_and_tc()
    part_b = _simulate_vectorized_8seed_hierarchy(lgn_pkg)
    part_b_runtime_s = float(time.perf_counter() - tb0)
    print(
        f"  P1 rates (Hz): V1_E={part_b['P1_Main_GLO']['mean_rates_hz']['V1_E']:.2f}, "
        f"H_seq={part_b['P1_Main_GLO']['mean_rates_hz']['H_seq']:.2f}, "
        f"H_err={part_b['P1_Main_GLO']['mean_rates_hz']['H_err']:.2f}",
        flush=True,
    )
    print(
        f"  P1 Fano: V1_E={part_b['P1_Main_GLO']['fano_factors_p4']['V1_E']:.3f}, "
        f"H_seq={part_b['P1_Main_GLO']['fano_factors_p4']['H_seq']:.3f}, "
        f"H_err={part_b['P1_Main_GLO']['fano_factors_p4']['H_err']:.3f}",
        flush=True,
    )
    print(
        f"  P1 Global Oddball H_seq={part_b['P1_Main_GLO']['contrasts']['H_seq']['global_oddball_pooled']['mean_delta_hz']:+.3f} Hz "
        f"(p_sf={part_b['P1_Main_GLO']['contrasts']['H_seq']['global_oddball_pooled']['exact_sign_flip_p_two_sided']:.4f}), "
        f"H_err={part_b['P1_Main_GLO']['contrasts']['H_err']['global_oddball_pooled']['mean_delta_hz']:+.3f} Hz "
        f"(p_sf={part_b['P1_Main_GLO']['contrasts']['H_err']['global_oddball_pooled']['exact_sign_flip_p_two_sided']:.4f})",
        flush=True,
    )
    print(
        f"  P2 Frozen H_err={part_b['P2_Adaptation_Control_ContextFrozen']['contrasts']['H_err']['global_oddball_pooled']['mean_delta_hz']:+.3f} Hz, "
        f"P3 Reversal H_err={part_b['P3_identical_sequence_reversal_contrasts']['H_err']['pooled_identical_seq_global']['mean_delta_hz']:+.3f} Hz",
        flush=True,
    )

    out = {
        "schema_version": "fixation_glo_phase3_2025_v1",
        "dev_seeds_8": list(DEV_SEEDS_8),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "runtime_s": part_a_runtime_s if args.part_b_only else float(time.perf_counter() - t0),
        "partB_runtime_s": part_b_runtime_s,
        "part0_phase2_accounting_reconciliation": acc_rec,
        "partA_5axis_demand_sweep": part_a,
        "partB_8seed_spiking_hierarchy": part_b,
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE Part B in {part_b_runtime_s:.2f}s -> {target_out}", flush=True)


if __name__ == "__main__":
    main()
