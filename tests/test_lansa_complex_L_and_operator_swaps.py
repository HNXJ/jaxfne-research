"""Read-only verification tests for LANSA complex L(omega), biophysical sweep & controlled swaps."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results" / "lansa_divergence" / "complex_L_collective_modes_and_swaps_v1.json"


def _load() -> dict:
    assert ARTIFACT.exists(), f"Missing artifact: {ARTIFACT}"
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_part1_2_complex_L_and_biophysical_sweep() -> None:
    d = _load()
    assert d["backend"] == "gpu"
    p12 = d["part1_2_complex_L_and_biophysical_sweep"]
    expected = (
        "C0_baseline",
        "C1_no_adaptation",
        "C2_slow_inh_kinetics",
        "C3_balanced_high_rec",
        "C4_high_rec_no_adapt",
        "C5_laminar_asym_biophys",
    )
    assert set(p12.keys()) == set(expected)
    for cname in expected:
        row = p12[cname]
        assert row["all_finite"] is True
        lr = row["linear_response_L_omega"]
        assert lr["min_sigma_min_I_minus_L"] > 0.0
        assert lr["peak_resolvent_ab"] > 0.0 and lr["peak_resolvent_gm40"] > 0.0
        assert lr["det_min_mod"] > 0.0
        assert math.isfinite(row["V1_r_ab"]["mean"])
        assert math.isfinite(row["V1_r_gm40"]["mean"])
        assert 0.0 <= row["top1_var_frac_ab"]["mean"] <= 1.0
        assert 0.0 <= row["u1_overlap_LR_vs_AdEx_ab"]["mean"] <= 1.0 + 1e-9


def test_part3_controlled_swaps_and_shapley_exactness() -> None:
    d = _load()
    p3 = d["part3_controlled_cross_area_swaps"]
    swaps = p3["controlled_swaps_2x2x2_G2"]
    for k in ("V1_to_V4_IT_macaque", "V1_to_dlPFC_macaque"):
        sw = swaps[k]
        assert len(sw["cells_r_ab"]) == 8
        assert len(sw["cells_r_gm40"]) == 8
        assert sw["factorial_shapley_r_ab"]["shapley_sum_err"] < 1e-12
        assert sw["factorial_shapley_r_gm40"]["shapley_sum_err"] < 1e-12
    # Preserved failed LOAO
    v4_loao = p3["preserved_sealed_loao_holdout_G2"]["holdout_V4_IT_macaque"]
    assert abs(v4_loao["r_ab"] - 0.23239656421574661) < 1e-6
    assert abs(v4_loao["r_gm40"] - 0.37602407189815756) < 1e-6
