"""Verification tests for AGSDR-P4 controlled ANN benchmarks (Oracle vs Practical)."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
P4_JSON = ROOT / "results" / "agsdr" / "agsdr_p4_ann_benchmarks_v1.json"
P4_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4_benchmarks.png"


def test_agsdr_p4_benchmarks_schema_and_oracle_separation() -> None:
    assert P4_JSON.exists()
    assert P4_FIG.exists() and P4_FIG.stat().st_size > 20_000
    d = json.loads(P4_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p4_ann_benchmarks.v1"
    assert d["n_seeds"] == 5
    assert "label-free" in d["unsupervised_objective"]

    for reg in ("clean_full", "reduced_supervision", "corrupted_labels"):
        rdict = d["regimes"][reg]
        assert "AdamW" in rdict and "Practical-AGSDR-B" in rdict and "Oracle-AGSDR" in rdict
        assert "Practical-AGSDR-B-Layer" in rdict and "Practical-AGSDR-H" in rdict
        assert rdict["Oracle-AGSDR"]["is_oracle"] is True
        assert rdict["Practical-AGSDR-B"]["is_oracle"] is False
        assert rdict["Practical-AGSDR-B-Layer"]["is_oracle"] is False
        assert rdict["Practical-AGSDR-H"]["is_oracle"] is False
        for m, row in rdict.items():
            assert math.isfinite(row["test_acc_mean"])
            assert math.isfinite(row["test_loss_mean"])
            assert math.isfinite(row["wall_s_mean"]) and row["wall_s_mean"] > 0.0
            assert 0.0 <= row["mean_alpha"] <= 1.0
