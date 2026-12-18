"""Unit tests for LANSA-P14 NMDA kinetics & AMPA-suppression study."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p14_nmda_kinetics as mod  # noqa: E402


def test_charge_conservation_and_analytical_selectivity() -> None:
    for arm, cfg in mod.ARM_CONFIGS.items():
        q = cfg["ampa_w"] * cfg["ampa_tau"] + cfg["nmda_w"] * cfg["nmda_tau"]
        assert abs(q - 6.0) < 1e-12, f"{arm} charge {q} != 6.0"
    s0 = mod.analytical_kernel_selectivity_db("K0_AMPA50_NMDA50")
    s1 = mod.analytical_kernel_selectivity_db("K1_NMDA50")
    s2 = mod.analytical_kernel_selectivity_db("K2_NMDA100")
    s3 = mod.analytical_kernel_selectivity_db("K3_NMDA150")
    assert s0 < s1 < s2 < s3
    assert (s1 - s0) > 6.0  # pure AMPA removal gives >6 dB selectivity jump
    assert (s3 - s2) < 0.5  # saturation between 100 and 150 ms


def test_lansa_p14_receipt_if_present() -> None:
    p = ROOT / "results" / "lansa_divergence" / "lansa_p14_nmda_kinetics_v1.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    assert data["schema_version"] == "lansa_p14_nmda_kinetics_v1"
    assert data["external_theta_drive"] is False
    assert data["max_theorem_p13_m1_closure_err"] < 1e-12
    assert data["p13_parity_max_abs_err"] < 1e-4
    assert data["frozen_decision_verdict"] in {
        "CONFIRMED_AMPA_REMOVAL",
        "CONFIRMED_SLOW_NMDA_SPECIFIC",
        "PARTIAL_NMDA_RESCUE",
        "NULL_OR_INCONCLUSIVE",
    }
