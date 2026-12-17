from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
P3_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p3_bottleneck_dissection_v1.json"


def test_p3_seed_2026_guard() -> None:
    with pytest.raises(RuntimeError, match="2026"):
        guard_seed(2026)


def test_p3_result_schema_holds_and_bounds() -> None:
    assert P3_JSON.exists(), f"Missing P3 receipt: {P3_JSON}"
    d = json.loads(P3_JSON.read_text(encoding="utf-8"))

    assert d["schema_version"] == "fixation_glo_p3_bottleneck_dissection_v1"
    assert d["jaxfne_version"] == "0.5.17"
    assert d["a0b0_reused_from"] == "results/fixation_boat/fixation_glo_p2_multiscale_rf_v1.json"
    assert d["seeds"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in d["seeds"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["p3_bottleneck_executed"] is True

    v = d["decision_verdict"]
    assert v["verdict"] in {
        "UPSTREAM_DOMINANT",
        "DOWNSTREAM_DOMINANT",
        "JOINT_BOTTLENECK",
        "INCONCLUSIVE_OR_NEITHER",
    }
    assert v["verdict"] == "INCONCLUSIVE_OR_NEITHER"
    assert v["rates_within_15pct_of_A0B0"] is False
    assert v["syn_cost_within_10pct_of_A0B0"] is False

    for split_key in (
        "factorial_pooled_8seeds",
        "factorial_p1_exploratory_2018_2021",
        "factorial_fresh_dev_2022_2025",
    ):
        assert split_key in d
        sub = d[split_key]
        for eff in ("main_A", "main_B", "interaction_AB", "A1B1_minus_A0B0"):
            assert eff in sub
            for m in ("h_pre_p3_p4_confusion", "p3_interference_hz", "aaaa_go_hz", "pfc_pos4_acc", "pfc_p3v4_acc"):
                assert "ci95_low" in sub[eff][m] and "ci95_high" in sub[eff][m]
