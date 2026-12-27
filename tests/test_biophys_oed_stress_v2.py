"""Tests for works/biophys-oed v2 debiased-PSD benchmark, mismatch stress, and manuscript."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
V2_SCRIPT = (
    ROOT / "works" / "biophys-oed" / "info" / "diagnose_inverse_stress_and_debiased_psd_0519.py"
)
V2_RECEIPT = (
    ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_inverse_stress_debiased_psd_v2.json"
)
PAPER_PDF = ROOT / "works" / "biophys-oed" / "paper" / "main.pdf"
FIG_DIR = ROOT / "works" / "biophys-oed" / "paper" / "figures"


def _load_mod():
    spec = importlib.util.spec_from_file_location("biophys_v2", V2_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_white_noise_periodogram_estimator_unbiased():
    mod = _load_mod()
    res = mod.verify_white_noise_periodogram_estimator(seed=1001)
    assert res["unbiased_verified"] is True
    assert abs(res["rel_bias"]) < 0.05


def test_v2_seed_firewall():
    mod = _load_mod()
    mod.validate_diagnostic_seeds(list(range(1001, 1011)))
    with pytest.raises(RuntimeError):
        mod.validate_diagnostic_seeds([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 8027])
    with pytest.raises(RuntimeError):
        mod.validate_diagnostic_seeds([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 9101])
    with pytest.raises(RuntimeError):
        mod.validate_diagnostic_seeds([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 12127])


def test_v2_receipt_schema_and_invariants():
    assert V2_RECEIPT.exists(), f"Missing v2 receipt: {V2_RECEIPT}"
    d = json.loads(V2_RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "biophys_oed_inverse_stress_debiased_psd_v2"
    assert d["work"] == "biophys-oed"
    assert d["jaxfne_version"] == "0.5.19"
    assert d["platform"] == "cpu"
    assert d["empirical_omission_data_accessed"] is False
    assert d["empirical_human_or_macaque_data_accessed"] is False
    assert d["seeds"] == list(range(1001, 1011))
    assert d["periodogram_estimator_check"]["unbiased_verified"] is True
    assert d["all_finite"] is True
    assert d["passed"] is True
    assert d["repeat_run_check"]["passed"] is True
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01

    for dom in ("sensory", "motor", "cognitive"):
        for arm in ("OED_Raw", "OED_LinearUnbiased", "OED_DebiasedPSD_Oracle", "OED_DebiasedPSD_EstVar"):
            s = d["exp_a_debiased_psd_10db"][dom][arm]["summary"]
            assert s["lm_e_r2"]["n"] == 10
            assert math.isfinite(s["lm_e_r2"]["mean"])
        for key in ("exp_b_skull_2x_mismatch", "exp_b_tau_1p4x_mismatch"):
            assert "noiseless_inf" in d[key][dom]
            assert "snr_10db" in d[key][dom]
            assert math.isfinite(
                d[key][dom]["snr_10db"]["OED_DebiasedPSD_EstVar"]["summary"]["lm_e_r2"]["mean"]
            )


def test_figures_and_manuscript_pdf_exist():
    for fname in (
        "fig1_bias_decomposition_and_factorial.png",
        "fig2_fim_and_macaque_transfer.png",
        "fig3_debiased_psd_and_mismatch_stress.png",
    ):
        p = FIG_DIR / fname
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/tiny figure: {p}"
    assert PAPER_PDF.exists() and PAPER_PDF.stat().st_size > 50_000, f"Missing/tiny PDF: {PAPER_PDF}"
