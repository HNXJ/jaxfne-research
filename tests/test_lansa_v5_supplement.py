"""Verification tests for LANSA v5 Supplementary Information (supplement.pdf & figS01..figS12)."""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
V5_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v5"
SUPP_FIGS = V5_DIR / "supplement_figures"

EXPECTED_SUPP_FIGS = [
    "figS01_empirical_11area_sl_maps.png",
    "figS02_empirical_profiles_and_cross_area_matrix.png",
    "figS03_campbell_9_interventions_maps.png",
    "figS04_v5_firing_rate_distributions_log.png",
    "figS05_250draw_marginals_and_polarity.png",
    "figS06_observation_kernels_and_r0_sensitivity.png",
    "figS07_signed_covariance_and_12mode_spectra.png",
    "figS08_indegree_scaling_and_weight_regimes.png",
    "figS09_ablation_and_delay_isolation_per_seed.png",
    "figS10_driven_susceptibility_3x3_and_null_snr.png",
    "figS11_probe_angle_and_2x2x2_sweeps_detail.png",
    "figS12_lean4_proof_architecture_and_3layer_map.png",
    "figS13_infinite_sheet_expansion_and_convergence.png",
    "figS14_dendritic_arborization_and_expression.png",
]


def test_lansa_v5_supplement_assets_and_parity() -> None:
    supp_tex = V5_DIR / "supplement.tex"
    supp_pdf = V5_DIR / "supplement.pdf"
    assert supp_tex.exists()
    assert supp_pdf.exists() and supp_pdf.stat().st_size > 100_000

    for fn in EXPECTED_SUPP_FIGS:
        p = SUPP_FIGS / fn
        assert p.exists() and p.stat().st_size > 20_000, f"Missing/empty {p}"

    tex = supp_tex.read_text(encoding="utf-8")
    for tok in (
        "94.8\\%",
        "4.8\\%",
        "0.293",
        "0.310",
        "0.4389",
        "0.4401",
        "0.5595",
        "0.5607",
        "22",
        "R=12",
        "logarithmic",
    ):
        assert tok in tex, f"Missing token {tok!r} in supplement.tex"

    main_tex = (V5_DIR / "main.tex").read_text(encoding="utf-8")
    assert "Figures~S1--S14" in main_tex
