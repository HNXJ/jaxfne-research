from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed
from jomission.fixation_boat.glo_p2_multiscale_rf import (
    ALL_MATCHED_ARCHS,
    C_TARGET_LOCAL,
    _arch_basis_params,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
P2_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiscale_rf_v1.json"


def test_p2_seed_2026_guard() -> None:
    with pytest.raises(RuntimeError, match="2026"):
        guard_seed(2026)


def test_p2_matched_nominal_budgets() -> None:
    assert abs(C_TARGET_LOCAL - 0.9858) < 1e-9
    for arch in ALL_MATCHED_ARCHS:
        theta_h, sigma_h, tau_slow, mode_i = _arch_basis_params(arch)
        assert theta_h.shape == (1, 24)
        assert sigma_h.shape == (1, 24)
        assert tau_slow.shape == (24,)
        assert mode_i in (0, 1)


def test_p2_result_schema_and_holds() -> None:
    assert P2_JSON.exists(), f"Missing P2 result JSON: {P2_JSON}"
    d = json.loads(P2_JSON.read_text(encoding="utf-8"))

    assert d["jaxfne_version"] == "0.5.17"
    assert d["seeds"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in d["seeds"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["p2_multiscale_executed"] is True

    verdict = d["decision_verdict"]["verdict"]
    assert verdict in {
        "MULTISCALE_SUPERIOR",
        "MULTISCALE_EQUIVALENT",
        "MULTISCALE_INFERIOR",
        "INCONCLUSIVE",
    }

    for split_key in (
        "primary_contrasts_pooled_8seeds",
        "primary_contrasts_p1_exploratory_2018_2021",
        "primary_contrasts_fresh_dev_2022_2025",
    ):
        assert split_key in d
        sub = d[split_key]
        for axis in (
            "Delta_GO_sym_0ms",
            "Delta_GO_sym_80ms",
            "Delta_dec_p3p4_h",
            "Delta_dec_p3p4_pfc",
            "Delta_xjit_pos4_h",
            "Delta_xjit_pos4_pfc",
        ):
            assert axis in sub
            assert sub[axis]["best_homogeneous_comparator"] in {"narrow", "intermediate", "broad"}
            assert "ci95_low" in sub[axis]["diff"] and "ci95_high" in sub[axis]["diff"]
        assert "syn_event_cost_rel_vs_intermediate" in sub
