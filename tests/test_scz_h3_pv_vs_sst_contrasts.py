"""Verification tests for SCZ-H3 direct paired rate-matched PV-vs-SST contrasts."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_scz" / "scz_h3_pv_vs_sst_ratematched_contrasts_v1.json"


def test_scz_h3_pv_vs_sst_ratematched_contrasts() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert d["schema_version"] == "scz_h3_pv_vs_sst_ratematched_contrasts_v1"
    assert d["reconciliation_check"]["status"] == "PASS"
    assert d["reconciliation_check"]["max_mean_abs_err"] <= 0.006
    assert d["reconciliation_check"]["max_sem_abs_err"] <= 0.006

    stim = d["direct_pv_rm_minus_sst_rm"]["stim_dc"]
    # Exact paired per-seed contrasts with CIs excluding zero
    assert stim["sup_deep_gamma_ratio"]["ci_excludes_zero"] is True
    assert stim["r_gm40"]["ci_excludes_zero"] is True
    assert stim["ssim_100"]["ci_excludes_zero"] is True
    assert stim["sup_gamma_peak_db"]["ci_excludes_zero"] is True
    # Summary-bounded metrics must be explicitly tagged
    assert stim["sup_gamma_raw"]["evidence_class"] == "SUMMARY_BOUNDED_NO_PER_SEED_IN_JSON"
    assert stim["S_epv_gamma_coh"]["evidence_class"] == "SUMMARY_BOUNDED_NO_PER_SEED_IN_JSON"

    # Residual rate mismatches must be present for both states
    for state in ("spontaneous", "stim_dc"):
        assert "S_E" in d["residual_rate_mismatches"][state]
        assert "S_PV" in d["residual_rate_mismatches"][state]
        assert "S_SST" in d["residual_rate_mismatches"][state]
