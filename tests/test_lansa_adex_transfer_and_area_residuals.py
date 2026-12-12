"""Read-only verification tests for LANSA AdEx transfer gap & cross-area residual attribution."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results" / "lansa_divergence" / "adex_transfer_and_area_residuals_v1.json"


def _load() -> dict:
    assert ARTIFACT.exists(), f"Missing artifact: {ARTIFACT}"
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_part1_transient_amplification_and_resolvent() -> None:
    d = _load()
    assert d["backend"] == "gpu"
    p1 = d["part1_transient_amplification_and_resolvent"]
    for gm in (0.5, 1.0, 2.0, 4.0):
        row = p1[f"G_max_{gm}"]
        assert row["spectral_abscissa_s_inv"] < -4.99
        assert row["M_peak_expm_2norm"] >= 1.0
        assert row["kreiss_constant_lb"] >= 1.0
        assert row["h2_amplification_ratio"] >= 1.0
        assert row["peak_resolvent_ab"] > 0.0 and row["peak_resolvent_gm40"] > 0.0


def test_part2_adex_susceptibilities_gain_and_eigenmodes() -> None:
    d = _load()
    p2 = d["part2_adex_mechanistic_transfer_gap"]
    chi = p2["open_loop_susceptibilities"]
    for ct in ("E", "PV", "SST"):
        assert chi[ct]["chi_mag_ab_hz_per_nA"] > 0.0
        assert chi[ct]["chi_mag_gm40_hz_per_nA"] > 0.0
        assert chi[ct]["f_3db_hz"] > 0.0

    arms = p2["closed_loop_adex_arms"]
    for arm in ("S0_baseline_L0", "S2_M0_pathway_transfer", "S3_M0_pathway_plus_M_local"):
        row = arms[arm]
        assert row["all_finite"] is True
        for f_lbl in ("20Hz", "60Hz"):
            g = row["effective_loop_gain"][f_lbl]
            assert math.isfinite(g["spectral_radius"]) and g["spectral_radius"] > 0.0
        for b_lbl in ("eigenmode_alignment_ab", "eigenmode_alignment_gm40"):
            eb = row[b_lbl]
            assert 0.0 <= eb["u1_overlap_sq"] <= 1.0 + 1e-9
            assert 0.0 <= eb["top3_subspace_overlap"] <= 1.0 + 1e-9
            assert math.isfinite(eb["frobenius_cosine_sim"])


def test_part3_cross_area_residuals_and_preserved_loao() -> None:
    d = _load()
    p3 = d["part3_cross_area_loao_residuals"]
    for area in ("V1_macaque", "V4_IT_macaque", "dlPFC_macaque"):
        assert area in p3["area_biological_divergence"]
        assert area in p3["counterfactual_residual_matrix_G2"]
    # Preserved failed LOAO holdout_V4_IT_macaque
    v4_loao = p3["preserved_sealed_loao_holdout_G2"]["holdout_V4_IT_macaque"]
    assert abs(v4_loao["r_ab"] - 0.23239656421574661) < 1e-6
    assert abs(v4_loao["r_gm40"] - 0.37602407189815756) < 1e-6
