"""Verification tests for LANSA-P12 2-area interareal theta 3-seed GPU receipt."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_divergence" / "lansa_p12_interareal_theta_v1.json"
FIG_PATH = ROOT / "results" / "lansa_divergence" / "fig_lansa_p12_interareal_theta.png"


def test_lansa_p12_interareal_theta_receipt() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 10_000
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p12_interareal_theta_v1"
    assert d["external_theta_drive"] is False
    assert d["adaptive_retuning_across_arms"] is False
    assert d["smoke_mode"] is False
    assert d["seeds"] == [1001, 1002, 1003]
    assert d["provenance"]["jaxfne_version"] == "0.5.17"
    assert d["provenance"]["jax_backend"] == "gpu"
    assert d["kirchhoff_err"] < 1e-12

    expected_arms = [
        "A0_Uncoupled",
        "A1_FF_Only",
        "A2_MinDelay_Loop",
        "A3_PhysDelay_Loop",
        "A4_DispersedDelay_Control",
    ]
    for arm in expected_arms:
        a = d["arms"][arm]
        assert len(a["regimes_per_seed"]) == 3
        for mk in ("delta_th_minus_ab_log10", "sup_theta_raw", "deep_theta_raw", "M_sup_theta", "M_deep_theta", "coh_V1SE_V4DE_theta"):
            assert len(a[mk]["per_seed"]) == 3
            assert all(math.isfinite(x) for x in a[mk]["per_seed"])

    for cname in (
        "A3_vs_A0_PhysLoopVsUncoupled",
        "A3_vs_A1_PhysLoopVsFFOnly",
        "A3_vs_A2_PhysDelayVsMinDelay",
        "A3_vs_A4_PhysDelayVsDispersed",
    ):
        assert cname in d["paired_contrasts"]
        assert "delta_th_minus_ab_log10" in d["paired_contrasts"][cname]
