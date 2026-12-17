"""Verification tests for AGSDR-P5 deterministic LIF SNN benchmarks."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
P5_JSON = ROOT / "results" / "agsdr" / "agsdr_p5_snn_benchmarks_v1.json"
P5_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p5_snn.png"


def test_agsdr_p5_snn_benchmarks_schema_and_metrics() -> None:
    assert P5_JSON.exists()
    assert P5_FIG.exists() and P5_FIG.stat().st_size > 20_000
    d = json.loads(P5_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p5_snn_benchmarks.v1"
    assert d["n_seeds"] == 5
    assert "label-free" in d["unsupervised_rule"]

    for reg in ("clean", "sparse_supervision", "corrupted_labels"):
        rdict = d["regimes"][reg]
        for req in (
            "Supervised-AdamW",
            "Static-GSDR-0.50",
            "Practical-AGSDR-V",
            "Practical-AGSDR-C",
            "Practical-AGSDR-B",
            "Practical-AGSDR-H",
        ):
            assert req in rdict
        for _, row in rdict.items():
            assert math.isfinite(row["test_acc_mean"]) and 0.0 <= row["test_acc_mean"] <= 1.0
            assert math.isfinite(row["test_loss_mean"])
            assert math.isfinite(row["mean_hid_rate"]) and 0.0 <= row["mean_hid_rate"] <= 1.0
            assert math.isfinite(row["wall_s_mean"]) and row["wall_s_mean"] > 0.0
            assert 0.0 <= row["mean_alpha"] <= 1.0
