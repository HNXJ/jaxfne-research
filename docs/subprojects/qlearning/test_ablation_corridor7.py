"""Tests for the corridor7 Q-learning mechanism ablation.

Fast CPU-only checks covering mathematical preconditions, invariance controls,
parity with ``qlearn_jaxfne.run_corridor``, verified mechanism contrasts, and
receipt parity with ``ablation_corridor7_results.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ablation_corridor7 import (  # noqa: E402
    ARMS,
    NON_TERM,
    build_arm_features,
    gram_stats,
    run_corridor_arm,
    run_signed_corridor_arm,
    signed_corridor_bellman_residual,
    signed_corridor_q_star,
)
from qlearn_jaxfne import ALPHA, CORRIDOR_DESC, run_corridor  # noqa: E402

RESULTS_PATH = HERE / "ablation_corridor7_results.json"


def _load_results() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_signed_corridor_bellman_fixed_point():
    q_opt = signed_corridor_q_star(CORRIDOR_DESC.gamma)
    res = signed_corridor_bellman_residual(q_opt, CORRIDOR_DESC.gamma)
    assert res < 1e-12, f"Bellman residual {res}"
    assert abs(q_opt[1, 0] - (-1.0)) < 1e-12
    assert abs(q_opt[5, 1] - 1.0) < 1e-12


def test_all_arms_unit_norm_stability_seed0():
    for arm in ARMS:
        phi = build_arm_features(arm, 0).astype(np.float64)
        norms_sq = (phi**2).sum(axis=1)
        assert np.allclose(norms_sq, 1.0, atol=1e-6), (arm, norms_sq.tolist())
        assert np.all(ALPHA * norms_sq <= ALPHA * (1.0 + 1e-6))


def test_nonvacuity_norec_and_tabular_plus_dc_seed0():
    phi_net = build_arm_features("network", 0)
    phi_norec = build_arm_features("network_norec", 0)
    diff = float(np.abs(phi_net - phi_norec).max())
    assert diff > 0.01, f"expected E->E weight=0.0 to change phi, got {diff}"

    rho_net = gram_stats(phi_net, NON_TERM)["mean_offdiag_cos"]
    phi_dc = build_arm_features("tabular_plus_dc", 0)
    dc_stats = gram_stats(phi_dc, NON_TERM)
    assert abs(dc_stats["mean_offdiag_cos"] - rho_net) < 1e-10
    assert abs(dc_stats["min_offdiag_cos"] - dc_stats["max_offdiag_cos"]) < 1e-10


def test_lowdin_orthogonalization_exact_gram_seed0():
    phi_orth = build_arm_features("network_orth", 0)
    g = phi_orth[NON_TERM] @ phi_orth[NON_TERM].T
    assert np.allclose(g, np.eye(len(NON_TERM)), atol=1e-10)
    # Terminals lie in the orthogonal complement with unit norm.
    assert np.allclose(phi_orth[[0, 6]] @ phi_orth[NON_TERM].T, 0.0, atol=1e-10)
    assert abs(float(phi_orth[0] @ phi_orth[6])) < 1e-10


def test_block1_parity_with_run_corridor_seed0():
    for arm in ("tabular", "network"):
        ref = run_corridor(arm, 0, n_episodes=1000)
        got = run_corridor_arm(arm, 0, n_episodes=1000)
        assert got["episodes_to_policy"] == ref["episodes_to_policy"]
        assert got["final_correct"] == ref["final_correct"]
        assert abs(got["max_err"] - ref["max_err"]) < 1e-12


def test_receipt_matches_live_seed0_and_mechanisms():
    data = _load_results()
    assert data["schema"] == "jaxfne_research.qlearning_corridor7_ablation.v1"
    assert data["preconditions"]["signed_corridor7_bellman_residual"] < 1e-12
    assert data["preconditions"]["network_norec_max_diff_seed0"] > 0.01

    # Seed 0 live recomputation parity for fast arms + network.
    for arm in ("tabular", "network", "tabular_plus_dc", "network_centered", "network_orth"):
        rec = data["block1_seeds_0_4_1000ep"][arm][0]
        live = run_corridor_arm(arm, 0, n_episodes=1000)
        assert live["episodes_to_policy"] == rec["episodes_to_policy"]
        assert abs(live["max_err"] - rec["max_err"]) < 1e-12

    # Signed corridor7 live falsifier check on seed 0 (network & tabular_plus_dc flip sign).
    s_tab = run_signed_corridor_arm("tabular", 0, n_episodes=1000)
    s_net = run_signed_corridor_arm("network", 0, n_episodes=1000)
    s_dc = run_signed_corridor_arm("tabular_plus_dc", 0, n_episodes=1000)
    assert s_tab["q_1_left"] < 0.0
    assert s_net["q_1_left"] > 0.0
    assert s_dc["q_1_left"] > 0.0

    # Block 2 (n=20) directional invariants.
    c2 = data["block2_paired_contrasts"]
    assert c2["network_vs_tabular"]["n_a_lt_b"] == 20
    assert c2["tabular_plus_dc_vs_tabular"]["n_a_lt_b"] == 20
    assert c2["network_centered_vs_network"]["n_a_gt_b"] == 20
    assert c2["network_perm_vs_network"]["n_a_gt_b"] == 20
    assert c2["driven_binary_vs_network"]["n_a_gt_b"] == 20

    # Block 3 horizon check: tabular converges near zero at 10,000 episodes.
    b3 = data["block3_seeds_0_4_10000ep_summary"]
    assert b3["tabular"]["max_err"]["max"] < 1e-3
    assert b3["network_orth"]["max_err"]["max"] < 1e-3

    # Block 4 signed_corridor7 falsifier (n=20): positive overlap worsens (1, left) on all 20 pairs.
    c4 = data["block4_signed_corridor7_contrasts"]
    assert c4["network_vs_tabular_err_1_left"]["n_a_gt_b"] == 20
    assert c4["tabular_plus_dc_vs_tabular_err_1_left"]["n_a_gt_b"] == 20
    s4 = data["block4_signed_corridor7_n20_1000ep_summary"]
    assert s4["network"]["q_1_left"]["median"] > 0.0
    assert s4["tabular_plus_dc"]["q_1_left"]["median"] > 0.0
    assert s4["tabular"]["q_1_left"]["median"] < 0.0
    assert s4["network_centered"]["n_correct"] == 0
