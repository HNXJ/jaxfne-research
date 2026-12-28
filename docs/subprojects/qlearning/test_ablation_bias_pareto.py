"""Tests for the explicit-bias Pareto sweep on centered jaxfne E/I features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ablation_bias_pareto import (  # noqa: E402
    BETAS,
    MATCHED_DC_BETAS,
    _beta_tag,
    _run_corridor_phi,
    _run_signed_phi,
    build_matched_dc_features,
    build_network_bias_features,
    geometry_stats,
)
from qlearn_jaxfne import ALPHA  # noqa: E402

RESULTS_PATH = HERE / "ablation_bias_pareto_results.json"


def _load_results() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_network_bias_unit_norm_full_rank_and_neighbor_geometry_seed0():
    for beta in BETAS:
        phi = build_network_bias_features(0, beta)
        norms_sq = (phi**2).sum(axis=1)
        assert np.allclose(norms_sq, 1.0, atol=1e-6), (beta, norms_sq.tolist())
        assert np.all(ALPHA * norms_sq <= ALPHA * (1.0 + 1e-6))

        geom = geometry_stats(phi)
        assert geom["gram_min_eig"] > 1e-3, (beta, geom["gram_min_eig"])
        assert geom["adj_cos"] > geom["nonadj_cos"], (beta, geom["adj_cos"], geom["nonadj_cos"])

    geom20 = geometry_stats(build_network_bias_features(0, 0.20))
    assert abs(geom20["mean_offdiag_cos"]) < 1e-3, geom20["mean_offdiag_cos"]


def test_matched_dc_matches_mean_offdiag_cos_seed0():
    for beta in MATCHED_DC_BETAS:
        rho_nb = geometry_stats(build_network_bias_features(0, beta))["mean_offdiag_cos"]
        rho_dc = geometry_stats(build_matched_dc_features(0, beta))["mean_offdiag_cos"]
        assert abs(rho_nb - rho_dc) < 1e-10, (beta, rho_nb, rho_dc)


def test_seed0_rl100_receipt_parity():
    data = _load_results()
    assert data["schema"] == "jaxfne_research.qlearning_bias_pareto.v1"
    for beta in (0.20, 0.80):
        tag = _beta_tag(beta)
        nb_arm = f"network_bias_{tag}"
        phi_nb = build_network_bias_features(0, beta)
        c_got = _run_corridor_phi(nb_arm, phi_nb, 0, 100, 1000)
        s_got = _run_signed_phi(nb_arm, phi_nb, 0, 100, 1000)
        rec = data["seed0_rl100_exact"][nb_arm]
        assert c_got["episodes_to_policy"] == rec["corridor7_episodes_to_policy"]
        assert abs(c_got["max_err"] - rec["corridor7_max_err"]) < 1e-12
        assert abs(s_got["q_1_left"] - rec["signed_q_1_left"]) < 1e-12
        assert abs(s_got["err_1_left"] - rec["signed_err_1_left"]) < 1e-12


def test_pareto_tradeoff_and_dc_isolation_invariants():
    data = _load_results()
    c = data["corridor7_n20_1000ep_summary"]
    s = data["signed_corridor7_n20_1000ep_summary"]

    # Increasing bias weight monotonically lowers corridor7 error (0.15..0.80)
    # and raises signed_corridor7 error (0.15..0.80).
    sweep_arms = [f"network_bias_{_beta_tag(b)}" for b in (0.15, 0.20, 0.35, 0.50, 0.65, 0.80)]
    c_errs = [c[a]["max_err"]["median"] for a in sweep_arms]
    s_errs = [s[a]["max_err"]["median"] for a in sweep_arms]
    assert all(x > y for x, y in zip(c_errs, c_errs[1:])), c_errs
    assert all(x < y for x, y in zip(s_errs, s_errs[1:])), s_errs

    # At beta=0.20 (mean cos ~0), rank-4 explosion is resolved and Q(1,L) stays negative.
    assert c["network_bias_20"]["n_correct"] == 20
    assert c["network_bias_20"]["max_err"]["median"] < c["tabular"]["max_err"]["median"]
    assert s["network_bias_20"]["q_1_left"]["median"] < 0.0
    assert s["network_bias_80"]["q_1_left"]["median"] > 0.0

    # At every matched beta >= 0.20, neighbor contrast helps corridor7 and hurts signed (1, left).
    iso = data["nb_minus_matched_dc"]
    for beta in MATCHED_DC_BETAS:
        nb_arm = f"network_bias_{_beta_tag(beta)}"
        assert iso[nb_arm]["corridor7_max_err"]["n_a_lt_b"] >= 15
        assert iso[nb_arm]["signed_err_1_left"]["n_a_gt_b"] >= 19
