"""Tests for AGSDR-P4d compute/wall-time-matched, multiscale K-step, and conventional ANN benchmarks."""
from __future__ import annotations

import json
import math
import pathlib

from jomission.agsdr_theory import MultiscaleAdaptiveController
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "agsdr" / "agsdr_p4d_multiscale_and_ann_v1.json"
FIG_PATH = ROOT / "results" / "agsdr" / "fig_agsdr_p4d_multiscale_and_ann.png"


def test_multiscale_controller_update_interval() -> None:
    ctrl = MultiscaleAdaptiveController(mode="AGSDR-H", update_interval=5)
    rng = np.random.default_rng(11)
    for _ in range(15):
        a = ctrl.step_alpha(rng.normal(size=8), rng.normal(size=8))
        assert 0.0 <= a <= 1.0
    assert ctrl.step_count == 15
    assert ctrl.alpha_updates == 3


def test_agsdr_p4d_artifacts_and_schema() -> None:
    assert JSON_PATH.is_file(), f"Missing {JSON_PATH}"
    assert FIG_PATH.is_file() and FIG_PATH.stat().st_size > 10_000, f"Missing/empty {FIG_PATH}"
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "agsdr.p4d_multiscale_and_ann.v1"
    assert data["n_seeds"] == 5
    assert data["k_intervals"] == [1, 5, 10, 20]

    for bm in (
        "unseen_transition_schedule",
        "conventional_ann_moons_sparse",
        "conventional_ann_moons_corrupt",
        "conventional_ann_digits_clean",
        "conventional_ann_digits_sparse",
    ):
        assert bm in data["benchmarks"]
        methods = data["benchmarks"][bm]["methods"]
        for req in (
            "Supervised-AdamW",
            "Supervised-SGD",
            "Supervised-AdamW-FLOPsMatched",
            "Supervised-SGD-FLOPsMatched",
            "Supervised-AdamW-WallMatched",
            "Supervised-SGD-WallMatched",
            "Multiscale-AGSDR-H-K1",
            "Multiscale-AGSDR-H-K5",
            "Multiscale-AGSDR-H-K10",
            "Multiscale-AGSDR-H-K20",
            "Practical-AGSDR-B-Layer",
            "Practical-AGSDR-C",
        ):
            assert req in methods
            assert methods[req]["is_oracle"] is False
            assert math.isfinite(methods[req]["acc_mean"])
            assert math.isfinite(methods[req]["compute_cost"]["wall_clock_s"])
