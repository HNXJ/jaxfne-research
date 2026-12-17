"""Tests for AGSDR-P4e two-timescale (K_R, K_alpha), trajectory AUAC, SSL, and SNN verification."""
from __future__ import annotations

import json
import math
import pathlib

from jomission.agsdr_theory import MultiscaleAdaptiveController
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "agsdr" / "agsdr_p4e_two_timescale_and_trajectories_v1.json"
FIG_PATH = ROOT / "results" / "agsdr" / "fig_agsdr_p4e_two_timescale_and_trajectories.png"


def test_two_timescale_controller_sparse_aux_and_alpha() -> None:
    ctrl = MultiscaleAdaptiveController(mode="AGSDR-H", update_interval=5, k_aux=5)
    rng = np.random.default_rng(23)
    calls = 0

    def _r_fn() -> np.ndarray:
        nonlocal calls
        calls += 1
        return rng.normal(size=8)

    for _ in range(25):
        a, r_hat = ctrl.step_two_timescale(rng.normal(size=8), _r_fn)
        assert 0.0 <= a <= 1.0
        assert r_hat.shape == (8,)
    assert calls == 5
    assert ctrl.aux_evals == 5
    assert ctrl.alpha_updates == 5


def test_agsdr_p4e_artifacts_and_schema() -> None:
    assert JSON_PATH.is_file(), f"Missing {JSON_PATH}"
    assert FIG_PATH.is_file() and FIG_PATH.stat().st_size > 10_000, f"Missing/empty {FIG_PATH}"
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "agsdr.p4e_two_timescale_and_trajectories.v1"
    assert data["n_seeds"] == 5

    for bm in (
        "unseen_transition_schedule",
        "nonstat_unsup_bias",
        "conventional_ann_moons_corrupt",
        "conventional_ann_digits_sparse",
    ):
        assert bm in data["benchmarks"]
        methods = data["benchmarks"][bm]["methods"]
        assert "best_ssl" in data["benchmarks"][bm]
        for req in (
            "Supervised-AdamW",
            "Supervised-AdamW-FLOPsMatched",
            "Supervised-AdamW-WallMatched",
            "PiModel-SSL-0.25",
            "TwoTimescale-H-KR1-KA1",
            "TwoTimescale-H-KR2-KA2",
            "TwoTimescale-H-KR5-KA5",
            "TwoTimescale-H-KR10-KA10",
            "TwoTimescale-B-Layer-KR5-KA5",
        ):
            assert req in methods
            assert methods[req]["is_oracle"] is False
            assert math.isfinite(methods[req]["auac_mean"])
            assert math.isfinite(methods[req]["contrast_vs_best_static"]["mean_diff"])

    snn = data["benchmarks"]["snn_activity_sparse"]["methods"]
    for req in ("Supervised-AdamW", "PiModel-SSL-0.50", "Practical-AGSDR-X", "TwoTimescale-SNN-X-KR5-KA5"):
        assert req in snn
        assert math.isfinite(snn[req]["auac_mean"])
