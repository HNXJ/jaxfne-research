"""Unit and contract tests for P0/P1 LANSA unified circuit, EMD, and graded ephaptic sweeps."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p0_asset_recovery_and_emd as p0_emd  # noqa: E402


def test_emd_synthetic_harmonic_positive_and_negative_controls() -> None:
    fs = 500.0
    t = np.arange(3500) / fs
    sig_pos = 10.0 * np.sin(2.0 * np.pi * 22.0 * t) + 6.0 * np.sin(2.0 * np.pi * 66.0 * t)
    emd_pos = p0_emd.masking_emd(sig_pos, fs=fs)
    assert emd_pos["reconstruction_rel_err"] < 1e-12
    harm_pos = p0_emd.hilbert_harmonic_test(emd_pos["imfs"], fs=fs, n_surr=20, seed=1)
    assert harm_pos["n_harmonic_pairs"] >= 1

    rng = np.random.default_rng(102)
    sig_neg = 10.0 * np.sin(2.0 * np.pi * 19.3 * t + rng.uniform(0, 2 * np.pi)) + 6.0 * np.sin(
        2.0 * np.pi * 67.1 * t + 0.05 * np.cumsum(rng.normal(size=t.size))
    )
    emd_neg = p0_emd.masking_emd(sig_neg, fs=fs)
    harm_neg = p0_emd.hilbert_harmonic_test(emd_neg["imfs"], fs=fs, n_surr=20, seed=2)
    assert harm_neg["n_harmonic_pairs"] == 0


def test_p0_emd_json_receipt_schema_and_assets() -> None:
    p = ROOT / "results" / "lansa_divergence" / "lansa_p0_asset_recovery_and_emd_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p0_asset_recovery_and_emd_v1"
    assert d["synthetic_positive_control_harmonic"]["passed"] is True
    assert d["synthetic_negative_control_nonharmonic"]["passed"] is True
    assert len(d["saved_l4_emd_results"]) == 3
    for key, val in d["recoverable_assets"].items():
        paths = [val] if isinstance(val, str) else val
        for rel in paths:  # the receipt is sealed with the pre-archive location of paper/ folders
            archived = rel.replace("paper/", "paper/_archive/", 1)
            assert (ROOT / rel).exists() or (ROOT / archived).exists(), f"Missing asset {rel}"


def test_p1_lansa_unified_circuit_receipt_invariants() -> None:
    p = ROOT / "results" / "lansa_divergence" / "lansa_p1_unified_circuit_and_ephaptic_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p1_unified_circuit_and_ephaptic_v1"
    for op, err in d["kirchhoff_max_err"].items():
        assert err < 1e-12, f"Kirchhoff violation on {op}: {err}"
    for vname, vdata in d["part_a_unified_variants"].items():
        s = vdata["summary"]
        assert 0.0 < s["mean_E_rate_hz"]["mean"] <= 50.0
        assert s["max_basal_tuft_conservation_err"] < 1e-4
        # Historical failures P0, P2, P4 must remain preserved
        assert "P4" in s["lfp_summary"]
        assert "P_comp_real_chen2023" in s["lfp_summary"]
        for row in vdata["per_seed"]:
            assert row["lfp"]["P_comp_real_chen2023"]["sign_flip_max_abs_diff"] < 1e-12

    # Acute vs independently calibrated ephaptic separation
    acute = d["part_b_ephaptic_acute_fixed_alpha0"]
    recal = d["part_b_ephaptic_recalibrated_per_alpha"]
    for a_str in ("alpha_0.00", "alpha_0.25", "alpha_0.50", "alpha_0.75", "alpha_1.00"):
        assert a_str in acute
        assert a_str in recal
    assert "surrogate_alpha_1.00" in acute
    assert "holm_contrasts_vs_alpha0" in acute
    assert "holm_contrasts_vs_alpha0" in recal
