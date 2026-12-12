"""Strictly read-only tests for Fixation Phase 1 (acquisition vs. retention, seed 2025)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/fixation_boat/stage1_acquisition_vs_retention_2025.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_fixation_phase1_provenance_and_guards() -> None:
    d = _load()
    assert d["schema_version"] == "fixation_acquisition_vs_retention_2025_v1"
    assert d["seed"] == 2025
    assert d["held_out_seed_2026_untouched"] is True
    assert d["k_v"] == 0.0
    assert d["jit_equivalence"]["bit_identical"] is True
    assert d["fast_plant_parity_max_abs_err"] < 1e-5


def test_fixation_phase1_differentiator_peak_and_constructive() -> None:
    d = _load()
    sweep = d["part1_differentiator_and_constructive"]["tau_s_sweep"]
    assert len(sweep) == 3
    for row in sweep:
        f_ana = 1.0 / (2.0 * math.pi * math.sqrt((row["tau_fast_ms"] * 1e-3) * (row["tau_slow_ms"] * 1e-3)))
        assert abs(row["f_peak_analytical_hz"] - f_ana) < 1e-9
        assert row["rel_err"] < 0.01
        assert row["constructive_control"]["sustained_fixation_rate"] == 1.0


def test_fixation_phase1_five_arms_and_probes() -> None:
    d = _load()
    arms = d["part2_acquisition_vs_retention_arms"]
    expected = (
        "B2_baseline_node_pert",
        "B3_freeze_ep40_diagnostic",
        "B4_annealed_eta",
        "B5_annealed_sigma_xi",
        "B6_local_synaptic_consolidation",
    )
    assert tuple(arms.keys()) == expected
    assert arms["B3_freeze_ep40_diagnostic"]["diagnostic_only_not_autonomous_stopping_rule"] is True

    for name in expected:
        arm = arms[name]
        probes = arm["probes_10ep"]
        assert [p["ep"] for p in probes] == [10, 20, 30, 40, 50, 60, 70, 80]
        for p in probes:
            for k in (
                "sustained_fixation_rate",
                "acquisition_rate",
                "normative_J_mean",
                "shaped_O2_mean",
                "mean_occupancy",
                "w_p_eff",
                "w_d_eff",
                "linear_stability_abscissa",
                "block_weight_displacement",
                "block_mean_ep_dw_norm",
            ):
                assert math.isfinite(float(p[k])), f"{name} ep{p['ep']} {k} non-finite"
        assert set(arm["full_eval_20x400"].keys()) == {"ep40", "ep60", "ep80"}

    # B3 freezes plasticity after ep40
    for p in arms["B3_freeze_ep40_diagnostic"]["probes_10ep"]:
        if p["ep"] > 40:
            assert p["eta_active"] == 0.0
            assert p["block_weight_displacement"] == 0.0
