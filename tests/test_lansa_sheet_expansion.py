"""Verification tests for LANSA P10 analytical infinite cortical-sheet expansion."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
P10_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p10_sheet_expansion_v1.json"
FIG_S13 = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "supplement_figures" / "figS13_infinite_sheet_expansion_and_convergence.png"


def test_p10_infinite_sheet_expansion_and_t5_invariance() -> None:
    assert P10_JSON.exists()
    assert FIG_S13.exists() and FIG_S13.stat().st_size > 20_000
    d = json.loads(P10_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa.p10_sheet_expansion.v1"
    assert d["kirchhoff_max_err"] < 1e-11

    exp_a = d["experiment_a_spatial_expansion"]
    for cname in ("O1_LSA_pia", "O3_Point_pia", "O1_LSA_gt", "O1_LSA_unipolar", "O1_LSA_pia_tilt45"):
        assert cname in exp_a
        rows = exp_a[cname]["radii"]
        assert rows[0]["R_mm"] == 0.20
        assert rows[-1]["R_mm"] == 100.0
        # Map L2 distance to R->inf must converge monotonically in the far field
        assert rows[-1]["map_l2_to_inf"] < rows[3]["map_l2_to_inf"]
        assert rows[-1]["omitted_power_frac"] < 0.01

    # Both vertical and azimuth-averaged tilted current-conserving dipoles decay faster than R^-2
    assert exp_a["O1_LSA_pia"]["far_field_decay_exponent"] > 3.5
    assert exp_a["O1_LSA_pia_tilt45"]["far_field_decay_exponent"] > 3.5

    # Mechanism 1: discrete spatial realizations exhibit near-probe sampling variance
    mech1 = d["mechanism1_realization_averaging"]
    assert len(mech1) == 3
    assert all(0.01 < m["ssim_sd"] < 0.10 for m in mech1)

    # Experiment B: exact Lean T5 normalized map invariance across 1x..200x density scaling
    exp_b = d["experiment_b_density_expansion"]
    assert len(exp_b) == 5
    base_ssim = exp_b[0]["ssim_fixed_kin"]
    for row in exp_b:
        assert math.isclose(row["ssim_fixed_kin"], base_ssim, abs_tol=1e-12)
        assert math.isclose(row["ssim_prop_kin"], base_ssim, abs_tol=1e-12)
