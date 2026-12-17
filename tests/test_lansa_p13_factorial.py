"""Verification tests for LANSA-P13 2x2 factorial 3-seed GPU receipt."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_divergence" / "lansa_p13_factorial_v1.json"
FIG_PATH = ROOT / "results" / "lansa_divergence" / "fig_lansa_p13_factorial.png"


def test_lansa_p13_factorial_receipt() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 10_000
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p13_factorial_v1"
    assert d["external_theta_drive"] is False
    assert d["smoke_mode"] is False
    assert d["seeds"] == [1001, 1002, 1003]
    assert d["provenance"]["jaxfne_version"] == "0.5.17"
    assert d["provenance"]["jax_backend"] == "gpu"
    assert d["kirchhoff_err"] < 1e-12
    assert d["max_theorem_p13_m1_closure_err"] < 1e-12
    assert d["f00_parity_err_vs_p12_a3"] < 1e-4

    for cname in ("F00_K0_R0", "F01_K0_R1", "F10_K1_R0", "F11_K1_R1"):
        a = d["arms"][cname]
        for mk in ("Delta_0", "Delta_coh_S", "neg_Delta_coh_D", "delta_th_minus_ab_log10", "fb_theta_over_ab_db"):
            assert len(a[mk]["per_seed"]) == 3
            assert all(math.isfinite(x) for x in a[mk]["per_seed"])

    assert d["frozen_decision_verdict"] in (
        "K_RESCUE_SUPPORTED",
        "R_OPERATING_POINT_SUPPORTED",
        "JOINT_EFFECT_SUPPORTED",
        "RESCUE_FAILED_BOUNDED",
        "INCONCLUSIVE",
    )
    assert "F00_K0_R0" in d["empirical_susceptibility_s1001"]
    assert "F11_K1_R1" in d["empirical_susceptibility_s1001"]
