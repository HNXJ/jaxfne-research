#!/usr/bin/env python3
"""Synthetic-oracle, boundary, symmetry, and mutation tests for Fixation Boat (dev seed 2025 only)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat import (  # noqa: E402
    Case2PDController,
    FixationBoatConfig,
    FixationBoatEnv,
    ShuffledCase2Controller,
    TrialState,
    ZeroActionController,
    analytic_passive_restoring_radius,
    dev_starts_2025,
    encode_observation,
    evaluate_paired_bootstrap_holm,
    verify_case1_case3_symmetry_null,
)


def _rollout(env: FixationBoatEnv, ctrl, p0: np.ndarray, total_s: float) -> list[dict]:
    obs = env.reset(p0)
    steps = int(round(total_s / env.cfg.dt_s))
    trace = []
    for _ in range(steps):
        act = ctrl(obs, env.v, env.state)
        obs, info = env.step(act)
        trace.append(info)
    return trace


def test_case2_positive_zero_negative_and_shuffled_adversarial() -> None:
    starts = dev_starts_2025(20, radius=5.0)
    cfg = FixationBoatConfig(iti_ms=2000.0, active_duration_s=1.0, case="case2", start_iti=False)

    pd_ctrl = Case2PDController(kp=1.5, kd=1.2)
    z_ctrl = ZeroActionController()
    shuf_ctrl = ShuffledCase2Controller(kp=1.5)

    pd_acq, z_acq, shuf_acq = 0, 0, 0
    for p0 in starts:
        env = FixationBoatEnv(cfg)
        tr_pd = _rollout(env, pd_ctrl, p0, 12.0)
        if env.n_completed >= 1 and tr_pd[-1]["r"] <= 1.0:
            pd_acq += 1

        env_z = FixationBoatEnv(cfg)
        _rollout(env_z, z_ctrl, p0, 12.0)
        if env_z.n_acquired > 0:
            z_acq += 1

        env_s = FixationBoatEnv(cfg)
        _rollout(env_s, shuf_ctrl, p0, 12.0)
        if env_s.n_acquired > 0:
            shuf_acq += 1

    assert pd_acq == 20
    assert z_acq == 0
    assert shuf_acq == 0


def test_passive_restoring_force_confound_matches_analytic() -> None:
    cfg = FixationBoatConfig(beta=2.0, restoring_k=1.0, start_iti=False)
    env = FixationBoatEnv(cfg)
    z_ctrl = ZeroActionController()
    tr = _rollout(env, z_ctrl, np.array([5.0, 0.0]), 20.0)
    r_num = tr[-1]["r"]
    r_exact = analytic_passive_restoring_radius(20.0, r0=5.0, beta=2.0, k=1.0)
    assert math.isclose(r_exact, 105.0 * math.exp(-20.0), rel_tol=1e-12)
    assert abs(r_num - r_exact) < 5e-4
    assert r_num < 1e-4  # Confirms passive convergence without neural control


def test_iti_zero_current_acquisition_boundary_and_box_bounds() -> None:
    cfg = FixationBoatConfig(iti_ms=2000.0, active_duration_s=0.5, case="case2", start_iti=True)
    env = FixationBoatEnv(cfg)
    obs = env.reset(np.array([5.0, 0.0]))
    assert env.state == TrialState.ITI
    assert np.all(obs == 0.0)

    for step_idx in range(cfg.iti_steps - 1):
        obs, info = env.step(np.zeros(2))
        assert info["state"] == TrialState.ITI
        assert np.all(obs == 0.0), f"ITI current leaked at step {step_idx}"
    obs, info = env.step(np.zeros(2))
    assert info["state"] == TrialState.ACQUISITION
    assert info["event"] == "ITI_END"
    assert obs[0] == 5.0

    # Exact r=1.0 boundary (<= 1.0 enters ACTIVE, > 1.0 aborts)
    env_b = FixationBoatEnv(FixationBoatConfig(start_iti=False, active_duration_s=0.2))
    env_b.reset(np.array([1.0, 0.0]))
    _, info_in = env_b.step(np.zeros(2))
    assert info_in["state"] == TrialState.ACTIVE
    assert info_in["event"] == "ACQUIRED"

    env_b.p = np.array([1.0 + 1e-6, 0.0])
    _, info_out = env_b.step(np.zeros(2))
    assert info_out["state"] == TrialState.ITI
    assert info_out["event"] == "ABORTED"

    # Corner [-10, 10]^2 clamping & outward velocity zeroing
    env_c = FixationBoatEnv(FixationBoatConfig(start_iti=False))
    env_c.reset(np.array([9.99, 9.99]), v0=np.array([5.0, 5.0]))
    _, info_c = env_c.step(np.array([20.0, 20.0]))
    assert info_c["p"][0] == 10.0 and info_c["p"][1] == 10.0
    assert info_c["v"][0] == 0.0 and info_c["v"][1] == 0.0


def test_case1_case3_observability_symmetry_null() -> None:
    res = verify_case1_case3_symmetry_null(lambda obs: np.array([float(np.sum(obs)), -0.5 * float(np.mean(obs))]))
    assert res["ok"] is True


def test_paired_bootstrap_holm_synthetic_controls() -> None:
    np.random.default_rng(7)
    n = 40
    s1 = np.full(n, 0.30, dtype=np.float64)
    s_pos = np.clip(s1 + np.arange(1, n + 1, dtype=np.float64) / 120.0, 0.0, 1.0)
    s_null = np.clip(s1 + (np.arange(n, dtype=np.float64) - 19.5) / 120.0, 0.0, 1.0)
    s_deg = s1.copy()

    out = evaluate_paired_bootstrap_holm({"S_pos": (s_pos, s1), "S_null": (s_null, s1), "S_deg": (s_deg, s1)})
    assert out["S_pos"]["gate_passed"] is True and out["S_pos"]["changes_occupancy"] is True
    assert out["S_null"]["changes_occupancy"] is False
    assert out["S_deg"]["gate_passed"] is False and out["S_deg"]["changes_occupancy"] is False


def test_mutations_fail() -> None:
    # Mutant 1: leaked nonzero current during ITI should be caught
    obs_iti = encode_observation(np.array([3.0, -4.0]), case="case2", fixation_available=False)
    assert np.all(obs_iti == 0.0)
    # Mutant 2: sign-flipped Case 2 PD controller fails to acquire
    env = FixationBoatEnv(FixationBoatConfig(start_iti=False))
    tr = _rollout(env, lambda o, v, s: -Case2PDController()(o, v, s), np.array([5.0, 0.0]), 2.0)
    assert tr[-1]["r"] > 5.0
