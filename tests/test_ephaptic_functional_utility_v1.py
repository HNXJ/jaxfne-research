"""Read-only verification tests for prospective ephaptic functional utility frontier."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_divergence" / "ephaptic_functional_utility_v1.json"


def _load() -> dict:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_ephaptic_budgeted_frontier_and_controls() -> None:
    d = _load()
    assert d["seeds"] == [0, 1, 2, 3, 4]
    assert d["budget_constraint"]["max_mean_E_rate_hz"] == 5.5
    front = d["independent_opt_J_star_frontier"]
    j0 = front["alpha_0.0"]["d_prime"]
    assert j0 > 1.8
    for ak in ("alpha_0.25", "alpha_0.5", "alpha_0.75", "alpha_1.0"):
        assert front[ak]["d_prime"] <= j0 + 1e-9
        assert d["delta_J_star_vs_alpha0"][ak] <= 0.0
    assert d["acute_alpha_phys_0p5mVmm"]["d_prime"] > 2.0
    assert d["matched_weak_synaptic_alternative"]["d_prime"] > d["matched_unstructured_surrogate_control"]["d_prime"]
