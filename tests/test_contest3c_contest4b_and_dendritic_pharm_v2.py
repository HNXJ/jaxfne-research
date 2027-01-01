"""Tests for Contest 4B, Contest 3C, and full-CSD dendritic pharmacology v2."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import pytest

from jomission.integrated.contest3c_pharm_v3 import (
    CONTEST3C_PUBLIC_SEEDS,
    validate_c3c_seeds,
)
from jomission.integrated.dendritic_pharmacology_v2 import (
    DENDRITIC_PHARM_V2_SEEDS,
    run_dendritic_pharmacology_v2_benchmark,
)
from jomission.integrated.fractal_contest4b import (
    CONTEST4B_PUBLIC_SEEDS,
    validate_contest4b_seeds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_round2_seed_firewalls() -> None:
    assert all(s >= 10400 for s in CONTEST4B_PUBLIC_SEEDS)
    assert all(s >= 10500 for s in CONTEST3C_PUBLIC_SEEDS)
    assert all(s >= 10600 for s in DENDRITIC_PHARM_V2_SEEDS)

    with pytest.raises(RuntimeError, match="forbidden"):
        validate_contest4b_seeds([10399])
    with pytest.raises(RuntimeError, match="forbidden"):
        validate_contest4b_seeds([2026])

    with pytest.raises(RuntimeError, match="forbidden"):
        validate_c3c_seeds([10499])
    with pytest.raises(RuntimeError, match="forbidden"):
        validate_c3c_seeds([9501])


def test_contest4b_receipt_honest_negative_and_warmup_drop() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4b_fractal_brains_v2.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest4b_fractal_brains_v2"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] is None
    assert data["finalists_selected"] == ["F2_Balanced_AI_FastPV"]
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(10410 <= s <= 10499 for s in data["hidden_seeds_hash_derived"])

    pub_pass = {r["name"] for r in data["public_results"] if r["passed"]}
    assert "F2_Balanced_AI_FastPV" in pub_pass
    assert "F5_Balanced_Dense_LocalPV_SOM" in pub_pass
    assert "F0_v1_Baseline_NegCtrl" not in pub_pass

    # Confirm stationary FF dropped drastically vs early 50..300 ms transient FF
    for rec in data["public_results"]:
        for sp in ("mouse", "macaque", "human"):
            ff_early = rec["species"][sp]["d3"]["mean_e_fano_early_50_300ms_diag"]
            ff_stat = rec["species"][sp]["d3"]["mean_e_fano_stationary_50ms"]
            assert ff_stat < ff_early * 0.2


def test_contest3c_receipt_honest_negative_and_non_collapse() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest3c_pharm_v3.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest3c_pharm_v3"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] is None
    assert data["top_public_candidate"] is None
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(10510 <= s <= 10599 for s in data["hidden_seeds_hash_derived"])

    by_name = {r["name"]: r for r in data["public_results"]}
    assert by_name["C0_C3B_P5_Carryover_Ctrl"]["gates"]["serotonin_bidirectional_non_collapse"] is False
    for cname in (
        "C1_NonCollapse_SoftGIRK",
        "C2_NonCollapse_StrongGamma",
        "C3_NonCollapse_WarmBasin",
        "C4_NonCollapse_TightHCN",
        "C5_Compact_NonCollapse",
    ):
        assert by_name[cname]["gates"]["serotonin_bidirectional_non_collapse"] is True
        assert by_name[cname]["gates"]["coadmin_interactions_live"] is True
        assert by_name[cname]["gates"]["physics_and_pk"] is True


def test_dendritic_pharmacology_v2_receipt_and_live_run() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "dendritic_pharmacology_v2.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema"] == "dendritic_pharmacology_v2"
    assert saved["empirical_omission_data_accessed"] is False
    assert saved["all_passed"] is True
    assert all(saved["checks"].values())
    assert len(saved["conditions"]) == 8

    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        live = run_dendritic_pharmacology_v2_benchmark(seeds=[10601, 10602])
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
    assert live["all_passed"] is True
    assert live["max_kirchhoff_error_nA"] < 1e-12
    assert live["radial_meg_eeg_check"]["max_abs_meg_radial_T_per_Am"] < 1e-15
    for cname, rec in live["conditions"].items():
        c2s = rec["cross_to_self_full_csd_float32"]
        assert c2s["all_finite"] is True, f"non-finite c2s in {cname}"
        assert c2s["M_shape"] == [9, 5]
