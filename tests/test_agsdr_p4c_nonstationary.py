"""Tests for AGSDR-P4c nonstationary & 5-task continual learning benchmarks."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "agsdr" / "agsdr_p4c_nonstationary_v1.json"
FIG_PATH = ROOT / "results" / "agsdr" / "fig_agsdr_p4c_nonstationary.png"

EXPECTED_REGIMES = (
    "nonstat_sup_noise",
    "nonstat_unsup_bias",
    "continual_5task",
    "nonstat_label_avail",
)


def test_agsdr_p4c_artifacts_exist_and_schema() -> None:
    assert JSON_PATH.is_file(), f"Missing {JSON_PATH}"
    assert FIG_PATH.is_file() and FIG_PATH.stat().st_size > 10_000, f"Missing/empty {FIG_PATH}"

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "agsdr.p4c_nonstationary.v1"
    assert data["n_seeds"] == 5
    assert data["static_alpha_sweep"] == [0.10, 0.25, 0.50, 0.75, 0.90]

    regimes = data["regimes"]
    for reg in EXPECTED_REGIMES:
        assert reg in regimes, f"Missing regime {reg}"
        rblock = regimes[reg]
        assert "best_static_gsdr" in rblock
        methods = rblock["methods"]
        for a in (0.10, 0.25, 0.50, 0.75, 0.90):
            assert f"Static-GSDR-{a:.2f}" in methods
        for mname, mdata in methods.items():
            assert mdata["is_oracle"] is False, f"{reg}:{mname} unexpectedly marked oracle"
            cost = mdata["compute_cost"]
            assert math.isfinite(cost["wall_clock_s"]) and cost["wall_clock_s"] > 0.0
            assert math.isfinite(cost["overhead_vs_adamw_pct"])
            assert math.isfinite(cost["relative_flops_per_step"]) and cost["relative_flops_per_step"] >= 1.0
            c_best = mdata["contrast_vs_best_static"]
            assert math.isfinite(c_best["mean_diff"])
            assert c_best["ci95_low"] <= c_best["mean_diff"] <= c_best["ci95_high"]


def test_agsdr_p4c_continual_5task_baselines() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    cl5 = data["regimes"]["continual_5task"]["methods"]
    for req in (
        "Supervised-AdamW",
        "EWC-AdamW",
        "Replay-AdamW",
        "Static-GSDR-0.50",
        "Scheduled-Cosine",
        "Practical-AGSDR-B",
        "Practical-AGSDR-H",
        "AGSDR-W",
        "AGSDR-X",
    ):
        assert req in cl5
        assert math.isfinite(cl5[req]["avg_continual_acc_mean"])
        assert math.isfinite(cl5[req]["mean_forgetting_mean"])
    assert cl5["Replay-AdamW"]["uses_stored_labels"] is True
    assert cl5["Practical-AGSDR-B"]["uses_stored_labels"] is False
    assert cl5["EWC-AdamW"]["ewc_lambda"] == 25.0
