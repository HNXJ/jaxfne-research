"""Verification tests for LANSA Lean 4 formalization, Campbell anatomical robustness, and paired equations."""

from __future__ import annotations

import json
import math
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEAN_DIR = ROOT / "formal" / "lansa_lean"
CAMPBELL_JSON = ROOT / "results" / "lansa_divergence" / "lansa_campbell_anatomy_robustness_v1.json"
V5_TEX = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "main.tex"
FIG9 = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "figures" / "fig9_v5_campbell_anatomy_robustness.png"


def test_lean_formalization_integrity() -> None:
    assert (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip() == "leanprover/lean4:v4.28.0"
    lakefile = (LEAN_DIR / "lakefile.toml").read_text(encoding="utf-8")
    assert 'rev = "v4.28.0"' in lakefile

    lean_files = list((LEAN_DIR / "LansaLean").glob("*.lean"))
    assert len(lean_files) >= 3
    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        assert not re.search(r"\bsorry\b", txt), f"Forbidden sorry in {lf}"
        assert not re.search(r"\badmit\b", txt), f"Forbidden admit in {lf}"
        assert not re.search(r"^axiom\b", txt, flags=re.MULTILINE), f"Forbidden custom axiom in {lf}"

    receipt = (LEAN_DIR / "VERIFICATION_RECEIPT.md").read_text(encoding="utf-8")
    assert "Build completed successfully" in receipt
    assert "sorryAx" not in receipt
    for thm in (
        "LansaLean.nonoscillatory_spectral_crossover",
        "LansaLean.nonoscillatory_spectral_crossover_formula",
        "LansaLean.admissibleSLRegion_isOpen",
        "LansaLean.admissibleSLRegion_robust",
        "LansaLean.bandSpecific_spectral_crossover",
        "LansaLean.bandSLRegion_nonempty",
        "LansaLean.quadraticForm_nonneg_of_posSemidef",
        "LansaLean.covariance_layer_partition",
        "LansaLean.modal_projection_identity",
        "LansaLean.modal_observability_dominance_of_null",
        "LansaLean.modal_observability_dominance_exists",
        "LansaLean.independent_source_additivity",
        "LansaLean.normalized_density_scaling_invariance",
        "LansaLean.uniform_correlation_scaling",
        "LansaLean.participationRatio_bounds",
        "LansaLean.sampleCov_rank_le_min",
        "LansaLean.sampleCov_dimensionality_bound",
    ):
        assert f"'{thm}' depends on axioms: [propext, Classical.choice, Quot.sound]" in receipt

    readme = (LEAN_DIR / "README.md").read_text(encoding="utf-8")
    assert "Layer 1" in readme and "Layer 2" in readme and "Layer 3" in readme and "T8" in readme


def test_campbell_anatomy_and_v5_parity() -> None:
    assert CAMPBELL_JSON.exists()
    assert FIG9.exists() and FIG9.stat().st_size > 20_000
    d = json.loads(CAMPBELL_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa.campbell_anatomy_robustness.v1"

    p1 = d["part1_interventions"]
    assert len(p1) == 9
    for name, row in p1.items():
        for k in ("r_ab", "r_gm40", "ssim_100", "M_slope"):
            assert math.isfinite(float(row[k])), f"Non-finite {k} in {name}"

    p2 = d["part2_uncertainty_sweep"]
    assert p2["n_draws"] == 250
    assert abs(p2["pass_fractions"]["r_ab_gt_0_and_r_gm40_gt_0"] - 0.948) < 1e-6
    assert abs(p2["pass_fractions"]["direct_polarity_ds_gt_1_and_sd_gt_1"] - 0.048) < 1e-6

    p3 = d["part3_cross_area_zero_fit"]
    assert p3["n_areas"] == 9
    assert len(p3["areas"]) == 9
    assert abs(p3["common_v1_mean_ssim_100"] - 0.3102) < 1e-3

    tex = V5_TEX.read_text(encoding="utf-8")
    for tok in (
        "94.8\\%",
        "4.8\\%",
        "0.339",
        "0.293",
        "0.301",
        "0.310",
        "-0.201",
        "-0.117",
        "-0.089",
        "v4.28.0",
        "22",
        r"\tau_D=15\text{ ms}",
    ):
        assert tok in tex, f"Missing token {tok!r} in main.tex"

    # Paired symbolic-semantic equations present in Theory and Methods
    assert tex.count(r"\begin{equation*}") >= 10
    assert r"\text{Extracellular potential}" in tex
    assert r"\text{Extracellular power}" in tex
    assert r"\text{unique crossover frequency}" in tex
    assert r"\text{estimated susceptibility}" in tex
