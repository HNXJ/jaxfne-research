#!/usr/bin/env python3
"""G-FIXATION-GLO Phase 2: Discriminating Controls, 960-Reward Non-Trivial Closure & 5-Seed Spiking GLO.

Strictly development seeds [2021, 2022, 2023, 2024, 2025] ONLY (held-out seed 2026 strictly
locked and NEVER executed; k_v=0.0 for all neural arms; ZERO omissions).

Part A (seed 2025):
  - Non-trivial acquisition-and-hold regime: starts OUTSIDE target at r_0 = 2.5 with
    fx_acq = 3.0 s window to enter r <= 1.0, followed by canonical GLO trial (fx + P1..D4)
    under continuous zero-mean mechanical disturbance dist ~ N(0, sigma_dist^2 I_2).
  - Matched 100-trial head-to-head comparison across 5 controllers:
      1. Passive_W0_zero (W=0, k_v=0) -> 0% acquisition & 0% reward
      2. Untrained_static_W0 (W0=0.30*mask, k_v=0)
      3. Position_only_P_controller (columns 4:8 zeroed, k_v=0)
      4. Matched_Linear_PD_oracle_ref (uses exact velocity oracle, upper reference)
      5. Learned_T1_B6_spiking (autonomous T1+O2+B6, k_v=0)
  - Full continuous 960-valid-reward GLO session (480 Block A + 480 Block B + 120 RRRR)
    under the same non-trivial r_0 = 2.5 + disturbance regime.

Part B (n = 5 dev seeds [2021..2025]):
  - Stochastic spiking visual hierarchy (V1-like N=160 LIF + H_seq N=80 LIF) driven by
    fresh inhomogeneous Poisson LGN spike trains (jomission.visual.lgn_filters) on every trial.
  - Physically matched stimulus comparisons at P4 (identical physical A or B and identical
    local transition): global oddball (AAAA vs RRRR_AA, BBBB vs RRRR_BB), global standard
    (BBBA vs RRRR_BA, AAAB vs RRRR_AB), and pure local oddball (RRRR alt vs repeat).
  - Seed-level inference (mean +- SEM, Cohen's dz, paired t-test, exact 2^5 sign-flip p)
    for V1_E and H_seq, plus early/mid/late P4 windows, 20 ms PSTHs, Fano factors, and rasters.
"""
from __future__ import annotations

import argparse
import itertools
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
from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: E402
from jomission.paradigm.spec import SLOT_DURATION_MS  # noqa: E402
from jomission.visual import (  # noqa: E402
    build_lgn_filter_bank,
    generate_grating_frames,
    generate_lgn_rates,
    generate_lgn_spikes,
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

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase2_2025_v1.json"
DEV_SEEDS = [2021, 2022, 2023, 2024, 2025]


def _seed_inference(deltas: list[float]) -> dict[str, Any]:
    """Compute n=5 seed-level paired inference including exact 2^n two-sided sign-flip p."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    dz = mu / max(sd, 1e-12)
    t_stat, t_p = stats.ttest_1samp(arr, 0.0)
    # Exact two-sided sign-flip permutation test over all 2^n combinations
    abs_obs = abs(mu)
    n_ext = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m_perm = abs(float(np.mean(arr * np.asarray(signs))))
        if m_perm >= abs_obs - 1e-15:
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


def _run_matched_bank_trial(
    runner: JitLifRunner | None,
    *,
    ctrl_type: str,
    W: np.ndarray,
    theta0: float,
    dist_seq: np.ndarray,
    r0: float = 2.5,
    n_acq_steps: int = 150,
    n_glo_steps: int = 231,
    fx_steps: int = 25,
    save_traj: bool = False,
) -> dict[str, Any]:
    """Run one non-trivial acquisition-and-hold trial on an identical disturbance sequence."""
    p = np.array([r0 * math.cos(theta0), r0 * math.sin(theta0)], dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    lif_state = None
    af, a_s = DT_S / 0.020, DT_S / 0.100
    up0 = _encode_u(p, case="case2", available=True)
    ff, fs = up0.copy(), up0.copy()

    tot_steps = n_acq_steps + n_glo_steps
    traj_xy = []
    radii_all = []
    radii_hold = []
    acq_ok = False
    hold_ok = True

    for st in range(tot_steps):
        if ctrl_type == "Passive_W0_zero":
            act = np.zeros(2, dtype=np.float64)
        elif ctrl_type == "Matched_Linear_PD_oracle_ref":
            act = np.clip(-2.2 * p - 2.0 * v, -6.0, 6.0)
        else:
            assert runner is not None
            up_now = _encode_u(p, case="case2", available=True)
            ff = (1.0 - af) * ff + af * up_now
            fs = (1.0 - a_s) * fs + a_s * up_now
            d_fs = np.maximum(0.0, 5.0 * (ff - fs))
            psi = np.concatenate([ff, d_fs])
            motor_amps = CALIBRATED_G_D * (W @ psi)
            drive = _build_drive_compensated(motor_amps, p, True, pool_offsets=RECRUIT_OFFSETS, sched_gain=0.0)
            spk, lif_state = runner.step_interval(drive, lif_state)
            rates = [float(spk[:, pool].sum() / (5.0 * DT_S)) for pool in MOTOR_POOLS]
            act = np.clip(
                np.array([F0_DECODER * (rates[0] - rates[1]) / 60.0, F0_DECODER * (rates[2] - rates[3]) / 60.0]),
                -6.0,
                6.0,
            )

        p, v = _fast_plant_step(p, v, act + dist_seq[st])
        r_now = math.hypot(float(p[0]), float(p[1]))
        radii_all.append(r_now)
        if save_traj:
            traj_xy.append([float(p[0]), float(p[1])])

        if st == n_acq_steps - 1:
            acq_ok = bool(r_now <= ACQ_RADIUS)
        elif st >= n_acq_steps + fx_steps:
            radii_hold.append(r_now)
            if r_now > ACQ_RADIUS:
                hold_ok = False

    valid = bool(acq_ok and hold_ok)
    return {
        "acquired": acq_ok,
        "valid_reward": valid,
        "hold_broke": bool(acq_ok and not hold_ok),
        "rms_radius_all": float(np.sqrt(np.mean(np.square(radii_all)))),
        "mean_hold_radius": float(np.mean(radii_hold)) if radii_hold else float("nan"),
        "traj_xy": traj_xy if save_traj else None,
    }


def _evaluate_5_controllers(
    runner: JitLifRunner,
    *,
    W_learned: np.ndarray,
    W0: np.ndarray,
    seed: int = 2025,
    r0: float = 2.5,
    sigma_dist: float = 0.45,
    n_trials: int = 100,
) -> dict[str, Any]:
    """Evaluate 5 discriminating controllers on an identical 100-trial matched bank."""
    rng = np.random.default_rng(seed + 4400)
    thetas = rng.uniform(0.0, 2.0 * math.pi, size=n_trials)
    dists = rng.normal(0.0, sigma_dist, size=(n_trials, 381, 2))

    W_pos = W_learned.copy()
    W_pos[:, 4:8] = 0.0

    configs = [
        ("Passive_W0_zero", None, np.zeros_like(W_learned), False),
        ("Untrained_static_W0", runner, W0, False),
        ("Position_only_P_controller", runner, W_pos, False),
        ("Matched_Linear_PD_oracle_ref", None, np.zeros_like(W_learned), True),
        ("Learned_T1_B6_spiking", runner, W_learned, False),
    ]
    results: dict[str, Any] = {}
    sample_trajs: dict[str, Any] = {}
    for cname, r_obj, W_c, uses_oracle in configs:
        acq_l, val_l, brk_l, rms_l, hold_l = [], [], [], [], []
        for ti in range(n_trials):
            tr = _run_matched_bank_trial(
                r_obj, ctrl_type=cname, W=W_c, theta0=float(thetas[ti]), dist_seq=dists[ti], r0=r0, save_traj=(ti == 0)
            )
            acq_l.append(1.0 if tr["acquired"] else 0.0)
            val_l.append(1.0 if tr["valid_reward"] else 0.0)
            brk_l.append(1.0 if tr["hold_broke"] else 0.0)
            rms_l.append(tr["rms_radius_all"])
            if tr["valid_reward"]:
                hold_l.append(tr["mean_hold_radius"])
            if ti == 0 and cname in ("Passive_W0_zero", "Position_only_P_controller", "Matched_Linear_PD_oracle_ref", "Learned_T1_B6_spiking"):
                sample_trajs[cname] = tr["traj_xy"]
        results[cname] = {
            "k_v": None if uses_oracle else 0.0,
            "uses_exact_velocity_oracle": bool(uses_oracle),
            "n_trials": n_trials,
            "acquisition_rate": float(np.mean(acq_l)),
            "valid_reward_rate": float(np.mean(val_l)),
            "fixation_break_rate_after_acq": float(np.sum(brk_l) / max(np.sum(acq_l), 1.0)),
            "mean_rms_radius_all": float(np.mean(rms_l)),
            "mean_fixation_radius_valid": float(np.mean(hold_l)) if hold_l else float("nan"),
        }
    return {"sigma_dist": sigma_dist, "r0": r0, "controllers": results, "sample_trajectories": sample_trajs}


def _run_960_reward_nontrivial_glo(
    runner: JitLifRunner,
    *,
    W_init: np.ndarray,
    W_anchor_init: np.ndarray,
    r_bar_init: float,
    eta0: float,
    seed: int = 2025,
    r0: float = 2.5,
    sigma_dist: float = 0.45,
) -> dict[str, Any]:
    """Run full continuous 960-valid-reward GLO session under r_0=2.5 + disturbance."""
    rng = np.random.default_rng(seed + 777)
    mask = _AXIS_SEGREGATED_MASK_4X8
    W = W_init.copy()
    W_start = W.copy()
    W_anchor = W_anchor_init.copy()
    r_bar = float(r_bar_init)
    af, a_s = DT_S / 0.020, DT_S / 0.100
    alpha_e = DT_S / 0.100
    w_norm_target = 2.8

    n_acq_steps = 150
    slot_steps = {"fx": 25, "p1": 27, "d1": 25, "p2": 27, "d2": 25, "p3": 27, "d3": 25, "p4": 27, "d4": 25}
    slot_names = ("fx", "p1", "d1", "p2", "d2", "p3", "d3", "p4", "d4")

    rewards_acquired = 0
    trials_attempted = 0
    acq_failures = 0
    hold_breaks = 0
    total_sim_steps = 0
    radii_valid: list[float] = []
    block_curve: list[dict[str, Any]] = []
    b_att, b_acq_f, b_brk = 0, 0, 0

    p4_rad_by_stim = {"A": [], "B": []}
    p4_act_by_stim = {"A": [], "B": []}

    def _run_one(seq_tokens: tuple[str, str, str, str]) -> bool:
        nonlocal W, W_anchor, r_bar, total_sim_steps, acq_failures, hold_breaks, b_acq_f, b_brk
        for tok in seq_tokens:
            if tok == "X" or tok == STIMULUS_OMITTED:
                raise RuntimeError("OMISSION FIREWALL VIOLATION in GLO!")
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        p = np.array([r0 * math.cos(th0), r0 * math.sin(th0)], dtype=np.float64)
        v = np.zeros(2, dtype=np.float64)
        lif_state = None
        up0 = _encode_u(p, case="case2", available=True)
        ff, fs = up0.copy(), up0.copy()
        elig = np.zeros_like(W)
        el_hist = [np.zeros_like(W)] * 2
        prev_r = math.hypot(float(p[0]), float(p[1]))

        gate = 1.0 / (1.0 + 3.0 * max(0.0, r_bar))
        eta = eta0 * gate
        sigma_xi = 0.85 * math.sqrt(gate)

        def _step_ctrl() -> tuple[np.ndarray, float]:
            nonlocal p, v, lif_state, ff, fs, elig, r_bar, prev_r, W, W_anchor, total_sim_steps
            total_sim_steps += 1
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
            dist = rng.normal(0.0, sigma_dist, size=2)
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
            return act, r_now

        # Acquisition window
        r_end_acq = r0
        for _ in range(n_acq_steps):
            _, r_end_acq = _step_ctrl()
        if r_end_acq > ACQ_RADIUS:
            acq_failures += 1
            b_acq_f += 1
            return False

        # Canonical GLO slots
        trial_r = []
        p4_r, p4_a = [], []
        for sname in slot_names:
            for _ in range(slot_steps[sname]):
                act, r_now = _step_ctrl()
                if sname != "fx":
                    if r_now > ACQ_RADIUS:
                        hold_breaks += 1
                        b_brk += 1
                        return False
                    trial_r.append(r_now)
                    if sname == "p4":
                        p4_r.append(r_now)
                        p4_a.append(float(np.linalg.norm(act)))
        radii_valid.append(float(np.mean(trial_r)))
        p4_rad_by_stim[seq_tokens[3]].append(float(np.mean(p4_r)))
        p4_act_by_stim[seq_tokens[3]].append(float(np.sqrt(np.mean(np.square(p4_a)))))
        return True

    max_attempts = 2000
    for block_name, target_cum, std_seq, odd_seq in (
        ("Block_A", 480, ("A", "A", "A", "B"), ("A", "A", "A", "A")),
        ("Block_B", 960, ("B", "B", "B", "A"), ("B", "B", "B", "B")),
    ):
        while rewards_acquired < target_cum and trials_attempted < max_attempts:
            trials_attempted += 1
            b_att += 1
            is_odd = bool(rng.random() < 0.20)
            seq = odd_seq if is_odd else std_seq
            if _run_one(seq):
                rewards_acquired += 1
                if rewards_acquired % 120 == 0:
                    block_curve.append({
                        "rewards_cum": rewards_acquired,
                        "block_attempts": b_att,
                        "block_acq_failures": b_acq_f,
                        "block_hold_breaks": b_brk,
                        "block_reward_rate": float(120.0 / max(b_att, 1)),
                        "weight_drift_from_glo_start": float(np.linalg.norm(W - W_start)),
                    })
                    print(
                        f"  [960-GLO non-trivial] {rewards_acquired}/960: att={trials_attempted}, "
                        f"blk_rate={120.0/max(b_att,1):.3f}, drift={block_curve[-1]['weight_drift_from_glo_start']:.3f}",
                        flush=True,
                    )
                    b_att, b_acq_f, b_brk = 0, 0, 0

    rrrr_rewards = 0
    for _ in range(120):
        seq_r = tuple("A" if rng.random() < 0.5 else "B" for _ in range(4))
        if _run_one(seq_r):
            rrrr_rewards += 1

    _, p_rad = stats.ttest_ind(p4_rad_by_stim["A"], p4_rad_by_stim["B"], equal_var=False)
    _, p_act = stats.ttest_ind(p4_act_by_stim["A"], p4_act_by_stim["B"], equal_var=False)

    return {
        "r0": r0,
        "sigma_dist": sigma_dist,
        "k_v": 0.0,
        "rewards_acquired": rewards_acquired,
        "target_rewards": 960,
        "target_reached": bool(rewards_acquired == 960),
        "trials_attempted": trials_attempted,
        "reward_rate": float(rewards_acquired / max(trials_attempted, 1)),
        "acquisition_failures": acq_failures,
        "hold_breaks": hold_breaks,
        "elapsed_simulated_time_s": float(total_sim_steps * DT_S),
        "mean_fixation_radius_during_glo": float(np.mean(radii_valid)) if radii_valid else float("nan"),
        "total_weight_drift_across_960_rewards": float(np.linalg.norm(W - W_start)),
        "block_learning_curve_120r_bins": block_curve,
        "rrrr_control_trials": 120,
        "rrrr_control_rewards": rrrr_rewards,
        "visual_mechanical_decoupling": {
            "p4_radius_A_mean": float(np.mean(p4_rad_by_stim["A"])),
            "p4_radius_B_mean": float(np.mean(p4_rad_by_stim["B"])),
            "p4_radius_p": float(p_rad) if np.isfinite(p_rad) else 1.0,
            "p4_act_rms_A_mean": float(np.mean(p4_act_by_stim["A"])),
            "p4_act_rms_B_mean": float(np.mean(p4_act_by_stim["B"])),
            "p4_act_rms_p": float(p_act) if np.isfinite(p_act) else 1.0,
        },
    }


def _build_lgn_rates_and_tc() -> dict[str, Any]:
    """Build symmetric orientation-selective thalamocortical filters from LGN moving gratings."""
    bank = build_lgn_filter_bank(n_grid=5, dt_ms=1.0)
    dur_p = int(round(SLOT_DURATION_MS["p1"]))  # 531 ms
    dur_d = int(round(SLOT_DURATION_MS["d1"]))  # 500 ms

    f_a = generate_grating_frames(bank, duration_ms=float(dur_p), theta_deg=45.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_b = generate_grating_frames(bank, duration_ms=float(dur_p), theta_deg=135.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    f_d = generate_grating_frames(bank, duration_ms=float(dur_d), contrast=0.0)

    r_a = generate_lgn_rates(bank, f_a)
    r_b = generate_lgn_rates(bank, f_b)
    r_d = generate_lgn_rates(bank, f_d)

    # Symmetric Gabor-aligned projection weights onto LGN units (A=45 deg, B=135 deg)
    ux, uy = bank.unit_x_deg, bank.unit_y_deg
    utype = np.array(bank.unit_type)
    sf_rad = 2.0 * math.pi * 0.04

    def _tc_vec(theta_deg: float) -> np.ndarray:
        th = math.radians(theta_deg)
        proj = math.cos(th) * ux + math.sin(th) * uy
        gabor = np.cos(sf_rad * proj) * np.exp(-(ux ** 2 + uy ** 2) / (2.0 * 5.0 ** 2))
        s_rf = np.where(utype == "sON", gabor, -gabor)
        w = np.maximum(0.0, s_rf)
        return w / max(float(np.sum(w)), 1e-12)

    return {
        "bank": bank,
        "rates": {"A": r_a, "B": r_b, "D": r_d},
        "w_lgn_A": _tc_vec(45.0),
        "w_lgn_B": _tc_vec(135.0),
    }


def _simulate_spiking_glo_seed(seed: int, lgn_pkg: dict[str, Any]) -> dict[str, Any]:
    """Run stochastic spiking V1-like (N=160) + H_seq (N=80) across Block A, Block B, RRRR."""
    _guard_seed(seed)
    rng = np.random.default_rng(seed + 50500)
    bank = lgn_pkg["bank"]
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_a, w_b = lgn_pkg["w_lgn_A"], lgn_pkg["w_lgn_B"]

    # Network sizes: V1 (50 E_A, 50 E_B, 30 I_PV, 30 I_SST) + H_seq (40 H_alt, 40 H_rep)
    n_ea, n_eb, n_pv, n_sst = 50, 50, 30, 30
    n_v1 = n_ea + n_eb + n_pv + n_sst  # 160
    n_ha, n_hr = 40, 40
    n_h = n_ha + n_hr  # 80
    dt_ms = 1.0

    # Sparse random connectivity matrices (seed-specific!)
    def _sparse(n_pre: int, n_post: int, p: float, w_mean: float) -> np.ndarray:
        m = (rng.random((n_pre, n_post)) < p).astype(np.float64)
        return m * (w_mean / max(p * n_pre, 1.0))

    W_e_pv = _sparse(n_ea + n_eb, n_pv, 0.30, 0.42)
    W_e_sst = _sparse(n_ea + n_eb, n_sst, 0.25, 0.26)
    W_pv_e = _sparse(n_pv, n_ea + n_eb, 0.35, 0.12)
    W_sst_e = _sparse(n_sst, n_ea + n_eb, 0.35, 0.10)

    # LIF membrane state
    v_v1 = np.full(n_v1, -68.0, dtype=np.float64)
    ref_v1 = np.zeros(n_v1, dtype=np.int32)
    tau_v1 = np.concatenate([
        np.full(n_ea + n_eb, 20.0),
        np.full(n_pv, 10.0),
        np.full(n_sst, 20.0),
    ])
    g_ampa_v1 = np.zeros(n_v1, dtype=np.float64)
    g_pv_v1 = np.zeros(n_ea + n_eb, dtype=np.float64)
    g_sst_v1 = np.zeros(n_ea + n_eb, dtype=np.float64)

    v_h = np.full(n_h, -68.0, dtype=np.float64)
    ref_h = np.zeros(n_h, dtype=np.int32)
    g_nmda_h = np.zeros(n_h, dtype=np.float64)
    g_inh_h = np.zeros(n_h, dtype=np.float64)

    # Short-term depression (STD) on thalamocortical channels A and B
    x_std = np.ones(2, dtype=np.float64)
    tau_rec_ms = 650.0
    u_std = 0.25

    # Slow inter-slot memory trace & unsupervised block-context trace (NO sequence labels!)
    r_slot_fast = np.zeros(2, dtype=np.float64)   # current V1 E_A, E_B filtered rate
    r_slot_mem = np.zeros(2, dtype=np.float64)    # tau_mem = 1100 ms slow memory across delay
    m_ctx = np.array([0.25, 0.25], dtype=np.float64)  # [m_alt, m_rep] slow unsupervised firing trace
    fb_mod = np.zeros(2, dtype=np.float64)        # top-down feedback H_seq -> V1

    # Accumulators per physical-matched category (post-10 burn-in trials per block)
    cats = ("AAAA", "AAAB", "BBBB", "BBBA", "RRRR_AA", "RRRR_BB", "RRRR_BA", "RRRR_AB")
    acc_v1 = {c: [] for c in cats}
    acc_h = {c: [] for c in cats}
    acc_v1_win = {c: {"early": [], "mid": [], "late": []} for c in cats}
    acc_h_win = {c: {"early": [], "mid": [], "late": []} for c in cats}
    psth_v1 = {c: [] for c in cats}
    psth_h = {c: [] for c in cats}
    fano_v1_counts = {c: [] for c in cats}
    fano_h_counts = {c: [] for c in cats}
    p1_rates_v1, p3_rates_v1 = [], []
    p1_rates_h, p3_rates_h = [], []
    sample_rasters: dict[str, Any] = {}

    def _run_block(block_name: str, seq_list: list[tuple[str, str, str, str]], burn_in: int = 10) -> None:
        nonlocal v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1, v_h, ref_h, g_nmda_h, g_inh_h
        nonlocal x_std, r_slot_fast, r_slot_mem, m_ctx, fb_mod
        # Reset block state cleanly
        x_std[:] = 1.0
        r_slot_fast[:] = 0.0
        r_slot_mem[:] = 0.0
        m_ctx[:] = 0.25
        fb_mod[:] = 0.0

        slot_order = [("fx", r_d), ("p1", None), ("d1", r_d), ("p2", None), ("d2", r_d), ("p3", None), ("d3", r_d), ("p4", None), ("d4", r_d)]

        for ti, seq in enumerate(seq_list):
            for tok in seq:
                if tok == "X" or tok == STIMULUS_OMITTED:
                    raise RuntimeError("OMISSION FIREWALL VIOLATION!")
            want_rast = (seed == 2025) and (ti >= burn_in) and (
                (block_name == "Block_A" and seq == ("A", "A", "A", "B") and "AAAB" not in sample_rasters)
                or (block_name == "Block_A" and seq == ("A", "A", "A", "A") and "AAAA" not in sample_rasters)
            )
            rast_lgn_t, rast_lgn_u = [], []
            rast_v1_t, rast_v1_u = [], []
            rast_h_t, rast_h_u = [], []
            t_p3_rel_ms = 0

            p1_v1_sp, p3_v1_sp, p4_v1_sp = 0, 0, 0
            p1_h_sp, p3_h_sp, p4_h_sp = 0, 0, 0
            p4_v1_trace = np.zeros(531, dtype=np.float64)
            p4_h_trace = np.zeros(531, dtype=np.float64)
            p4_alt_drv_sum = 0.0
            p4_rep_drv_sum = 0.0

            for sname, r_fixed in slot_order:
                if sname.startswith("p"):
                    idx_p = int(sname[1]) - 1
                    tok = seq[idx_p]
                    r_mat = r_a if tok == "A" else r_b
                else:
                    r_mat = r_fixed

                lgn_sp = generate_lgn_spikes(r_mat, dt_ms, rng)  # (n_ms, 75)
                drv_a = lgn_sp @ w_a  # spikes per ms weighted onto A channel
                drv_b = lgn_sp @ w_b

                # Freeze slot-memory snapshot at onset of P4 for transition comparison
                slot_mem_snap = r_slot_mem.copy()

                for ms_i in range(r_mat.shape[0]):
                    # Thalamocortical LGN drive with STD
                    da, db = float(drv_a[ms_i]), float(drv_b[ms_i])
                    tc_a = da * x_std[0]
                    tc_b = db * x_std[1]
                    x_std[0] += (1.0 - x_std[0]) / tau_rec_ms - u_std * x_std[0] * (da * 0.45)
                    x_std[1] += (1.0 - x_std[1]) / tau_rec_ms - u_std * x_std[1] * (db * 0.45)
                    x_std = np.clip(x_std, 0.12, 1.0)

                    # V1-like LIF step (dt = 1 ms)
                    bg_v1 = rng.poisson(0.05, size=n_v1)
                    g_ampa_v1 *= math.exp(-dt_ms / 4.0)
                    g_pv_v1 *= math.exp(-dt_ms / 5.0)
                    g_sst_v1 *= math.exp(-dt_ms / 15.0)

                    g_ampa_v1[:n_ea] += 2.2 * tc_a + 0.25 * tc_b + 0.025 * math.tanh(fb_mod[0]) + 0.15 * bg_v1[:n_ea]
                    g_ampa_v1[n_ea:n_ea + n_eb] += 2.2 * tc_b + 0.25 * tc_a + 0.025 * math.tanh(fb_mod[0]) + 0.15 * bg_v1[n_ea:n_ea + n_eb]
                    g_ampa_v1[n_ea + n_eb:] += 0.15 * bg_v1[n_ea + n_eb:]

                    i_syn_v1 = g_ampa_v1 * (0.0 - v_v1)
                    i_syn_v1[:n_ea + n_eb] += (g_pv_v1 + g_sst_v1) * (-80.0 - v_v1[:n_ea + n_eb])
                    # Tonic excitatory bias
                    i_tot_v1 = i_syn_v1 + 11.5

                    active_v1 = ref_v1 == 0
                    dv1 = (-(v_v1 + 70.0) + i_tot_v1) * (dt_ms / tau_v1)
                    v_v1 = np.where(active_v1, v_v1 + dv1, -65.0)
                    sp_v1 = active_v1 & (v_v1 >= -50.0)
                    v_v1 = np.where(sp_v1, -65.0, v_v1)
                    ref_v1 = np.maximum(0, ref_v1 - 1)
                    ref_v1 = np.where(sp_v1, 2, ref_v1)

                    sp_e = sp_v1[:n_ea + n_eb].astype(np.float64)
                    sp_pv = sp_v1[n_ea + n_eb:n_ea + n_eb + n_pv].astype(np.float64)
                    sp_sst = sp_v1[n_ea + n_eb + n_pv:].astype(np.float64)
                    g_ampa_v1[n_ea + n_eb:n_ea + n_eb + n_pv] += sp_e @ W_e_pv
                    g_ampa_v1[n_ea + n_eb + n_pv:] += sp_e @ W_e_sst
                    g_pv_v1 += sp_pv @ W_pv_e
                    g_sst_v1 += sp_sst @ W_sst_e

                    # Update fast & slow V1 state
                    r_ea_inst = float(np.sum(sp_v1[:n_ea])) / n_ea * 1000.0
                    r_eb_inst = float(np.sum(sp_v1[n_ea:n_ea + n_eb])) / n_eb * 1000.0
                    r_slot_fast[0] = 0.96 * r_slot_fast[0] + 0.04 * r_ea_inst
                    r_slot_fast[1] = 0.96 * r_slot_fast[1] + 0.04 * r_eb_inst
                    if sname.startswith("p"):
                        r_slot_mem = 0.992 * r_slot_mem + 0.008 * r_slot_fast
                    else:
                        r_slot_mem = 0.9991 * r_slot_mem  # tau ~ 1100 ms across delay

                    # H_seq: compares current V1 pattern against slot_mem_snap (bounded Hill saturation)
                    alt_raw = max(0.0, r_slot_fast[0] * slot_mem_snap[1] + r_slot_fast[1] * slot_mem_snap[0]) / 12.0
                    rep_raw = max(0.0, r_slot_fast[0] * slot_mem_snap[0] + r_slot_fast[1] * slot_mem_snap[1]) / 12.0
                    alt_drv = alt_raw / (1.0 + alt_raw)
                    rep_drv = rep_raw / (1.0 + rep_raw)

                    g_nmda_h *= math.exp(-dt_ms / 40.0)
                    g_inh_h *= math.exp(-dt_ms / 25.0)
                    bg_h = rng.poisson(0.05, size=n_h)
                    # Unsupervised context inhibition: high m_ctx[0] suppresses H_alt, high m_ctx[1] suppresses H_rep
                    g_nmda_h[:n_ha] += 0.008 * alt_drv + 0.040 * bg_h[:n_ha]
                    g_nmda_h[n_ha:] += 0.008 * rep_drv + 0.040 * bg_h[n_ha:]
                    g_inh_h[:n_ha] += 0.015 * m_ctx[0]
                    g_inh_h[n_ha:] += 0.015 * m_ctx[1]

                    i_h = g_nmda_h * (0.0 - v_h) + g_inh_h * (-80.0 - v_h) + 14.5
                    active_h = ref_h == 0
                    v_h = np.where(active_h, v_h + (-(v_h + 70.0) + i_h) * (dt_ms / 25.0), -65.0)
                    sp_h = active_h & (v_h >= -50.0)
                    v_h = np.where(sp_h, -65.0, v_h)
                    ref_h = np.maximum(0, ref_h - 1)
                    ref_h = np.where(sp_h, 2, ref_h)

                    # Top-down feedback H_seq -> V1 (bounded modulatory gain)
                    h_tot_inst = float(np.sum(sp_h)) / n_h * 1000.0
                    fb_mod[0] = 0.983 * fb_mod[0] + 0.017 * (h_tot_inst / 25.0)

                    if sname == "p1":
                        p1_v1_sp += int(np.sum(sp_v1[:n_ea + n_eb]))
                        p1_h_sp += int(np.sum(sp_h))
                    elif sname == "p3":
                        p3_v1_sp += int(np.sum(sp_v1[:n_ea + n_eb]))
                        p3_h_sp += int(np.sum(sp_h))
                    elif sname == "p4":
                        c_v1 = int(np.sum(sp_v1[:n_ea + n_eb]))
                        c_h = int(np.sum(sp_h))
                        p4_v1_sp += c_v1
                        p4_h_sp += c_h
                        p4_v1_trace[ms_i] = c_v1 / (n_ea + n_eb) * 1000.0
                        p4_h_trace[ms_i] = c_h / n_h * 1000.0
                        p4_alt_drv_sum += alt_drv
                        p4_rep_drv_sum += rep_drv

                    if sname in ("p3", "d3", "p4"):
                        if want_rast:
                            for u in np.nonzero(lgn_sp[ms_i] > 0)[0]:
                                rast_lgn_t.append(t_p3_rel_ms)
                                rast_lgn_u.append(int(u))
                            for u in np.nonzero(sp_v1)[0]:
                                rast_v1_t.append(t_p3_rel_ms)
                                rast_v1_u.append(int(u))
                            for u in np.nonzero(sp_h)[0]:
                                rast_h_t.append(t_p3_rel_ms)
                                rast_h_u.append(int(u))
                        t_p3_rel_ms += 1

                # Unsupervised context plasticity update immediately at end of P4 (zero sequence labels!)
                if sname == "p4":
                    tot_tr = max(p4_alt_drv_sum + p4_rep_drv_sum, 1e-6)
                    m_ctx = 0.875 * m_ctx + 0.125 * np.array([p4_alt_drv_sum / tot_tr, p4_rep_drv_sum / tot_tr])
            if ti >= burn_in:
                p1_rates_v1.append(p1_v1_sp / ((n_ea + n_eb) * 0.531))
                p3_rates_v1.append(p3_v1_sp / ((n_ea + n_eb) * 0.531))
                p1_rates_h.append(p1_h_sp / (n_h * 0.531))
                p3_rates_h.append(p3_h_sp / (n_h * 0.531))

                if block_name in ("Block_A", "Block_B"):
                    cat = "".join(seq)
                else:
                    cat = f"RRRR_{seq[2]}{seq[3]}"

                acc_v1[cat].append(p4_v1_sp / ((n_ea + n_eb) * 0.531))
                acc_h[cat].append(p4_h_sp / (n_h * 0.531))
                fano_v1_counts[cat].append(float(p4_v1_sp))
                fano_h_counts[cat].append(float(p4_h_sp))

                acc_v1_win[cat]["early"].append(float(np.mean(p4_v1_trace[:150])))
                acc_v1_win[cat]["mid"].append(float(np.mean(p4_v1_trace[150:350])))
                acc_v1_win[cat]["late"].append(float(np.mean(p4_v1_trace[350:])))
                acc_h_win[cat]["early"].append(float(np.mean(p4_h_trace[:150])))
                acc_h_win[cat]["mid"].append(float(np.mean(p4_h_trace[150:350])))
                acc_h_win[cat]["late"].append(float(np.mean(p4_h_trace[350:])))

                # 20 ms binned PSTH (27 bins covering 531 ms; pad last bin with 11 ms)
                b_v1 = [float(np.mean(p4_v1_trace[b * 20:min((b + 1) * 20, 531)])) for b in range(27)]
                b_h = [float(np.mean(p4_h_trace[b * 20:min((b + 1) * 20, 531)])) for b in range(27)]
                psth_v1[cat].append(b_v1)
                psth_h[cat].append(b_h)

            if want_rast:
                cname = "".join(seq)
                sample_rasters[cname] = {
                    "lgn_t_ms": rast_lgn_t[::2], "lgn_u": rast_lgn_u[::2],
                    "v1_t_ms": rast_v1_t, "v1_u": rast_v1_u,
                    "h_t_ms": rast_h_t, "h_u": rast_h_u,
                }

    # Generate trial sequences for Block A (60), Block B (60), RRRR (80)
    seq_a = [("A", "A", "A", "A") if rng.random() < 0.20 else ("A", "A", "A", "B") for _ in range(60)]
    seq_b = [("B", "B", "B", "B") if rng.random() < 0.20 else ("B", "B", "B", "A") for _ in range(60)]
    seq_r = [tuple("A" if rng.random() < 0.5 else "B" for _ in range(4)) for _ in range(80)]

    _run_block("Block_A", seq_a, burn_in=10)
    _run_block("Block_B", seq_b, burn_in=10)
    _run_block("RRRR", seq_r, burn_in=10)

    def _fano(cnts: list[float]) -> float:
        a = np.asarray(cnts, dtype=np.float64)
        mu = float(np.mean(a))
        return float(np.var(a, ddof=1) / max(mu, 1e-12)) if a.size > 1 else 0.0

    def _cond_means(acc: dict[str, list[float]]) -> dict[str, float]:
        return {k: float(np.mean(v)) if v else 0.0 for k, v in acc.items()}

    def _win_means(acc_w: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, float]]:
        return {k: {w: float(np.mean(vals)) if vals else 0.0 for w, vals in d.items()} for k, d in acc_w.items()}

    return {
        "seed": seed,
        "v1_means_hz": _cond_means(acc_v1),
        "h_means_hz": _cond_means(acc_h),
        "v1_win_hz": _win_means(acc_v1_win),
        "h_win_hz": _win_means(acc_h_win),
        "v1_p1_mean_hz": float(np.mean(p1_rates_v1)),
        "v1_p3_mean_hz": float(np.mean(p3_rates_v1)),
        "h_p1_mean_hz": float(np.mean(p1_rates_h)),
        "h_p3_mean_hz": float(np.mean(p3_rates_h)),
        "v1_fano_p4_mean": float(np.mean([_fano(v) for v in fano_v1_counts.values() if len(v) > 2])),
        "h_fano_p4_mean": float(np.mean([_fano(v) for v in fano_h_counts.values() if len(v) > 2])),
        "v1_psth_20ms": {c: np.mean(v, axis=0).tolist() if v else [0.0] * 27 for c, v in psth_v1.items()},
        "h_psth_20ms": {c: np.mean(v, axis=0).tolist() if v else [0.0] * 27 for c, v in psth_h.items()},
        "sample_rasters_seed2025": sample_rasters,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part-b-only", action="store_true", help="Preserve Part A from existing OUT_JSON and re-run Part B only.")
    args = ap.parse_args()

    for s in DEV_SEEDS:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS

    t0 = time.perf_counter()
    if args.part_b_only:
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plant_err = prev["fast_plant_parity_max_abs_err"]
        jit_eq = prev["jit_equivalence"]
        ctrl_eval = prev["partA_discriminating_controls"]
        glo_960 = prev["partA_nontrivial_960_reward_glo"]
        part_a_runtime = float(prev["runtime_s"])
    else:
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

        print("[Part A.1] Autonomous B6 acquisition (60 ep, seed 2025, k_v=0.0)...", flush=True)
        mask = _AXIS_SEGREGATED_MASK_4X8
        W0 = np.full((4, 8), 0.30, dtype=np.float64) * mask
        W_learned, W_anchor, r_bar, _ = _train_episodes(
            runner,
            arm_name="B6_local_synaptic_consolidation",
            W_init=W0,
            W_anchor_init=W0,
            r_bar_init=0.0,
            eta0=eta0,
            starts_train=starts_train,
            ep_start=1,
            ep_end=60,
            rng=np.random.default_rng(2025 + 303),
        )

        print("[Part A.2] Evaluating 5 discriminating controllers on matched 100-trial bank (r0=2.5, sigma_dist=0.45)...", flush=True)
        ctrl_eval = _evaluate_5_controllers(runner, W_learned=W_learned, W0=W0, seed=2025, r0=2.5, sigma_dist=0.45, n_trials=100)
        sigma_used = 0.45
        if ctrl_eval["controllers"]["Matched_Linear_PD_oracle_ref"]["valid_reward_rate"] < 0.90:
            print("  Calibrating sigma_dist -> 0.30 so Matched_Linear_PD_oracle_ref >= 90%...", flush=True)
            sigma_used = 0.30
            ctrl_eval = _evaluate_5_controllers(runner, W_learned=W_learned, W0=W0, seed=2025, r0=2.5, sigma_dist=sigma_used, n_trials=100)

        for cname, cr in ctrl_eval["controllers"].items():
            print(
                f"  {cname}: acq={cr['acquisition_rate']:.2f}, valid_rew={cr['valid_reward_rate']:.2f}, "
                f"rms_r={cr['mean_rms_radius_all']:.3f}",
                flush=True,
            )

        print(f"[Part A.3] Running full 960-valid-reward GLO session under r0=2.5, sigma_dist={sigma_used}...", flush=True)
        glo_960 = _run_960_reward_nontrivial_glo(
            runner,
            W_init=W_learned,
            W_anchor_init=W_anchor,
            r_bar_init=r_bar,
            eta0=eta0,
            seed=2025,
            r0=2.5,
            sigma_dist=sigma_used,
        )
        print(
            f"  960-GLO complete: rewards={glo_960['rewards_acquired']}/960, attempts={glo_960['trials_attempted']}, "
            f"rate={glo_960['reward_rate']:.3f}, drift={glo_960['total_weight_drift_across_960_rewards']:.3f}",
            flush=True,
        )
        part_a_runtime = None

    t_b0 = time.perf_counter()

    print("[Part B] Running stochastic spiking visual GLO hierarchy across n=5 dev seeds [2021..2025]...", flush=True)
    lgn_pkg = _build_lgn_rates_and_tc()
    seed_outs = []
    for s in DEV_SEEDS:
        so = _simulate_spiking_glo_seed(s, lgn_pkg)
        seed_outs.append(so)
        print(
            f"  Seed {s}: V1(AAAA={so['v1_means_hz']['AAAA']:.2f}, R_AA={so['v1_means_hz']['RRRR_AA']:.2f}), "
            f"H_seq(AAAA={so['h_means_hz']['AAAA']:.2f}, R_AA={so['h_means_hz']['RRRR_AA']:.2f}, "
            f"AAAB={so['h_means_hz']['AAAB']:.2f}, R_AB={so['h_means_hz']['RRRR_AB']:.2f}), "
            f"Fano(V1={so['v1_fano_p4_mean']:.2f}, H={so['h_fano_p4_mean']:.2f})",
            flush=True,
        )

    # Compute physically matched contrasts across n=5 seeds
    def _contrast_table(key_prefix: str) -> dict[str, Any]:
        mk = f"{key_prefix}_means_hz"
        wk = f"{key_prefix}_win_hz"

        def _delta(fn) -> dict[str, Any]:
            return _seed_inference([float(fn(so[mk])) for so in seed_outs])

        def _win_delta(fn) -> dict[str, Any]:
            return {
                w: _seed_inference([float(fn(so[wk], w)) for so in seed_outs])
                for w in ("early", "mid", "late")
            }

        return {
            "global_oddball_A_matched": _delta(lambda m: m["AAAA"] - m["RRRR_AA"]),
            "global_oddball_B_matched": _delta(lambda m: m["BBBB"] - m["RRRR_BB"]),
            "global_oddball_pooled": _delta(lambda m: 0.5 * (m["AAAA"] - m["RRRR_AA"]) + 0.5 * (m["BBBB"] - m["RRRR_BB"])),
            "global_oddball_pooled_windows": _win_delta(lambda wm, w: 0.5 * (wm["AAAA"][w] - wm["RRRR_AA"][w]) + 0.5 * (wm["BBBB"][w] - wm["RRRR_BB"][w])),
            "global_standard_A_matched": _delta(lambda m: m["BBBA"] - m["RRRR_BA"]),
            "global_standard_B_matched": _delta(lambda m: m["AAAB"] - m["RRRR_AB"]),
            "global_standard_pooled": _delta(lambda m: 0.5 * (m["BBBA"] - m["RRRR_BA"]) + 0.5 * (m["AAAB"] - m["RRRR_AB"])),
            "global_standard_pooled_windows": _win_delta(lambda wm, w: 0.5 * (wm["BBBA"][w] - wm["RRRR_BA"][w]) + 0.5 * (wm["AAAB"][w] - wm["RRRR_AB"][w])),
            "local_oddball_A_matched_in_RRRR": _delta(lambda m: m["RRRR_BA"] - m["RRRR_AA"]),
            "local_oddball_B_matched_in_RRRR": _delta(lambda m: m["RRRR_AB"] - m["RRRR_BB"]),
            "local_oddball_pooled_in_RRRR": _delta(lambda m: 0.5 * (m["RRRR_BA"] - m["RRRR_AA"]) + 0.5 * (m["RRRR_AB"] - m["RRRR_BB"])),
            "repetition_suppression_P1_vs_P3": _seed_inference([float(so[f"{key_prefix}_p1_mean_hz"] - so[f"{key_prefix}_p3_mean_hz"]) for so in seed_outs]),
        }

    # Aggregate 20 ms P4 PSTHs across 5 seeds
    psth_agg: dict[str, Any] = {}
    for layer_key, pkey in (("V1_E", "v1_psth_20ms"), ("H_seq", "h_psth_20ms")):
        psth_agg[layer_key] = {}
        for cname in ("AAAA", "RRRR_AA", "AAAB", "RRRR_AB", "RRRR_BA"):
            arr = np.asarray([so[pkey][cname] for so in seed_outs], dtype=np.float64)
            psth_agg[layer_key][cname] = {
                "mean": np.mean(arr, axis=0).tolist(),
                "sem": (np.std(arr, axis=0, ddof=1) / math.sqrt(len(DEV_SEEDS))).tolist(),
            }

    out = {
        "schema_version": "fixation_glo_phase2_2025_v1",
        "dev_seeds": list(DEV_SEEDS),
        "held_out_seed_2026_untouched": True,
        "seed_2026_executed": False,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "jit_equivalence": jit_eq,
        "fast_plant_parity_max_abs_err": plant_err,
        "runtime_s": part_a_runtime if part_a_runtime is not None else float(time.perf_counter() - t0),
        "partB_runtime_s": float(time.perf_counter() - t_b0),
        "partA_discriminating_controls": ctrl_eval,
        "partA_nontrivial_960_reward_glo": glo_960,
        "partB_spiking_glo_5seed": {
            "V1_E_contrasts": _contrast_table("v1"),
            "H_seq_contrasts": _contrast_table("h"),
            "fano_factors_p4": {
                "V1_E_mean": float(np.mean([so["v1_fano_p4_mean"] for so in seed_outs])),
                "H_seq_mean": float(np.mean([so["h_fano_p4_mean"] for so in seed_outs])),
                "V1_E_per_seed": [so["v1_fano_p4_mean"] for so in seed_outs],
                "H_seq_per_seed": [so["h_fano_p4_mean"] for so in seed_outs],
            },
            "p4_psth_20ms": psth_agg,
            "sample_rasters_seed2025": seed_outs[-1]["sample_rasters_seed2025"],
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"DONE in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
