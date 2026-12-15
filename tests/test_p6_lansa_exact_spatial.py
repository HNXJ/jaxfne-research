"""Mechanical verification tests for P6 exact 4,490-cell 3D spatial projection & ablation."""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P6_EXACT_SPATIAL_PROJECTION_AND_DECOMPOSITION_2026-12-15.md"
P6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p6_exact_spatial_and_ablation_v1.json"


def test_p6_spec_and_invariants() -> None:
    assert P6_JSON.exists(), f"Missing {P6_JSON}"
    d = json.loads(P6_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p6_exact_spatial_and_ablation_v1"
    assert d["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
    assert float(d["kirchhoff_max_err"]) < 1e-12
    assert int(d["n_total"]) == 5000
    assert int(d["n_e_exact"]) == 4490

    # Block 1: exact vs factorized + r0=0.05 & 0.10
    b1 = d["block1_exact_vs_factorized"]
    for key in ("exact_r0_0.10", "exact_r0_0.05"):
        obj = b1[key]
        assert float(obj["max_closure_rel_err"]) < 1e-5
        assert float(obj["scores_exact"]["r_ab"]["mean"]) > 0.90
        assert float(obj["scores_exact"]["r_gm40"]["mean"]) > 0.05
        assert float(obj["scores_exact"]["ssim_100"]["mean"]) > 0.20

    # Block 2: 2x2 delay rotation vs dispersion
    b2 = d["block2_delay_rotation_vs_dispersion"]
    assert set(b2.keys()) == {"D11_3d", "D00_det2", "D10_det48", "D01_disp2"}
    for obj in b2.values():
        assert float(obj["max_closure_rel_err"]) < 1e-5
        assert np.isfinite(float(obj["sd_cross_spectrum_sup"]["phase_gm_deg"]["mean"]))

    # Block 3: charge- & peak-matched kinetic x morphology x PV ablations
    b3 = d["block3_kinetic_morph_pv_ablations"]
    assert set(b3.keys()) == {"Baseline", "K_flat_charge", "K_flat_peak", "M_flat", "KM_flat_charge", "PV_cross"}
    for obj in b3.values():
        assert float(obj["max_closure_rel_err"]) < 1e-5

    # Block 4: spatial correlation length sweep & radial bins
    b4 = d["block4_spatial_scaling_and_covariance"]
    assert len(b4["radial_current_correlation"]["radial_bins"]) == 8
    sig = b4["sigma_xy_sweep"]
    assert set(sig.keys()) == {"sigma_0.10", "sigma_0.20", "sigma_0.40", "sigma_inf"}
    for obj in sig.values():
        assert float(obj["max_closure_rel_err"]) < 1e-5
        assert np.isfinite(float(obj["scaling_beta_ab"]))
        assert np.isfinite(float(obj["scaling_beta_gm"]))

    # Block 5: ephaptic sweep
    b5 = d["block5_ephaptic_covariance"]
    assert set(b5.keys()) == {"alpha_0.0", "alpha_1.0", "alpha_5.0"}
    for obj in b5.values():
        assert float(obj["max_closure_rel_err"]) < 1e-5
