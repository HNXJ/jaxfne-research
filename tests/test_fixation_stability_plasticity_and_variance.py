"""Strictly read-only tests for Fixation variance law & stability-plasticity trade-off."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/fixation_boat/stage1_stability_plasticity_and_variance_2025.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_fixation_variance_law_and_seed_guard() -> None:
    d = _load()
    assert d["schema_version"] == "fixation_stability_plasticity_and_variance_2025_v1"
    assert d["seed"] == 2025
    assert d["held_out_seed_2026_untouched"] is True
    assert d["seed_2026_executed"] is False
    assert d["k_v"] == 0.0
    assert d["jit_equivalence"]["bit_identical"] is True
    assert d["frozen_confirmatory_spec_proposal"]["seed_2026_executed"] is False

    scheds = d["part1_variance_law_verification"]["schedules"]
    assert set(scheds.keys()) == {"const_eta", "eta_prop_sigma", "eta_prop_sigma_sq"}
    # Predicted log-log slopes for unconstrained raw_dw: ~ -2.0, ~ 0.0, ~ +2.0
    assert scheds["const_eta"]["empirical_loglog_slope_raw"] < -1.5
    assert abs(scheds["eta_prop_sigma"]["empirical_loglog_slope_raw"]) < 0.6
    assert scheds["eta_prop_sigma_sq"]["empirical_loglog_slope_raw"] > 1.5


def test_fixation_stability_plasticity_five_interventions() -> None:
    d = _load()
    arms = d["part2_stability_plasticity_interventions"]
    assert set(arms.keys()) == {
        "B4_annealed_eta",
        "B6_local_synaptic_consolidation",
        "B7_coordinated_eta_sigma_sq",
    }
    expected_branches = {
        "E1_unchanged_env",
        "E2_transient_disturbance",
        "E3_persistent_plant_perturbation",
        "E4_increased_sensory_noise",
        "E5_changed_initial_conditions",
    }
    for aname, arow in arms.items():
        assert set(arow["branches"].keys()) == expected_branches
        for bname, brow in arow["branches"].items():
            assert math.isfinite(float(brow["post_acq_weight_drift"])), f"{aname}/{bname}"
