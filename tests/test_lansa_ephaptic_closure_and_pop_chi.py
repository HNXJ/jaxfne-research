"""Strictly read-only tests for LANSA ephaptic physical closure & population-specific chi_pop(omega)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/lansa_divergence/ephaptic_physical_closure_and_pop_chi_v1.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_lansa_ephaptic_closure_root_cause_and_activity() -> None:
    d = _load()
    assert d["schema_version"] == "lansa_ephaptic_physical_closure_and_pop_chi_v1"
    p1 = d["part1_physical_ephaptic_closure"]
    rc = p1["v2_12_root_cause_audit"]
    assert "spiking_implementation_inactivity" in rc
    assert "linear_coupling_unit_mismatch" in rc

    sp_rows = p1["spiking_AdEx_MS4_physical_closure"]
    assert len(sp_rows) == 9
    assert sp_rows[0]["alpha_eph"] == 0.0
    assert sp_rows[0]["bit_identical_to_alpha0"] is True
    for r in sp_rows[1:]:
        assert r["C_eph_max_abs"] > 0.0
        assert max(r["dV_eph_peak_mV"]) > 0.0
        assert max(r["E_rms_mV_mm"]) > 0.0

    lin_rows = p1["linear_MS4_dimensionally_matched_eph1_closure"]
    assert len(lin_rows) == 9
    for r in lin_rows:
        assert "NOT a complete Nyquist stability certificate" in r["unstructured_sv_margin_note"]
        assert math.isfinite(float(r["max_omega_rho_L_eph"]))
        assert math.isfinite(float(r["min_sigma_min_I_minus_L_tot"]))


def test_lansa_pop_specific_chi_and_controls() -> None:
    d = _load()
    p2 = d["part2_measured_pop_susceptibilities"]
    assert set(p2.keys()) == {
        "MS0_baseline",
        "MS1_laminar_selective_rec",
        "MS3_structured_adaptation",
        "MS4_combined_mode_selective",
    }
    for cname, row in p2.items():
        assert "NOT a complete Nyquist stability certificate" in row["unstructured_sv_margin_note"]
        assert len(row["chi_pop_20Hz_mag"]) == 9
        assert math.isfinite(float(row["u1_overlap_LR_pop_vs_AdEx_ab"]))
        assert math.isfinite(float(row["Gcl_vs_pred_rel_frob_20Hz"]))

    ctrl = d["part1_physical_ephaptic_closure"]["acute_removal_and_matched_generic_control_Gmax05"]
    assert math.isfinite(float(ctrl["reoptimized_g050_on"]["V1_r_ab"]))
    assert math.isfinite(float(ctrl["acute_removal_g050_to_0"]["V1_r_ab"]))
    assert math.isfinite(float(ctrl["matched_generic_perturbation_n5"]["V1_r_ab_mean"]))
