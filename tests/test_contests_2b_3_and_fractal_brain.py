"""Tests for Contest 2b (bistable DMS), Contest 3 (Ketamine/4-modality), and fractal multi-species brains."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.integrated.contest3_pharm_laminar import (
    CONTEST3_PUBLIC_SEEDS,
    derive_c3_hidden_seeds,
    score_pharm_genome_bytes,
)
from jomission.integrated.fractal_multi_species import (
    build_fractal_species_genome,
    compact_fractal_genome_bytes,
    verify_within_region_synapse_invariance,
)

ROOT = Path(__file__).resolve().parents[1]


def test_contest3_seed_derivation_and_bytes() -> None:
    b1, n1 = score_pharm_genome_bytes({"name": "x", "k_epv": 0.7, "w_pve": 1.3})
    b2, n2 = score_pharm_genome_bytes({"name": "much_longer", "k_epv": 0.7, "w_pve": 1.3})
    assert b1 == b2
    assert n1 == n2 == 2
    s1 = derive_c3_hidden_seeds([{"name": "p", "b": b1}], n_hidden=7)
    s2 = derive_c3_hidden_seeds([{"name": "p", "b": b1}], n_hidden=7)
    assert s1 == s2 and len(set(s1)) == 7
    assert all(9600 <= s <= 9699 for s in s1)
    assert 9501 in CONTEST3_PUBLIC_SEEDS


def test_fractal_multispecies_build_and_invariance() -> None:
    for sp in ("mouse", "macaque", "human"):
        g = build_fractal_species_genome(sp, d=3, region_levels=2)
        assert g.region_levels == 2
        assert compact_fractal_genome_bytes(g) > 100
    inv = verify_within_region_synapse_invariance("macaque")
    assert inv["exact_within_region_invariance"] is True
    assert inv["region0_d3_synapses"] > 0


def test_receipts_if_present() -> None:
    p2b = ROOT / "results" / "integrated_city" / "jdna_contest2b_dms_v2.json"
    if p2b.exists():
        r = json.loads(p2b.read_text(encoding="utf-8"))
        assert r["empirical_omission_data_accessed"] is False
        c0 = next(x for x in r["public_results"] if x["name"] == "C2B_0_NoWM_Control")
        c1 = next(x for x in r["public_results"] if x["name"] == "C2B_1_V1_C5_Baseline")
        assert c0["passed"] is False
        assert c1["passed"] is False

    p3 = ROOT / "results" / "integrated_city" / "jdna_contest3_pharm_v1.json"
    if p3.exists():
        r = json.loads(p3.read_text(encoding="utf-8"))
        assert r["empirical_omission_data_accessed"] is False
        p0 = next(x for x in r["public_results"] if x["name"] == "P0_CityV1_WeakNMDA_NegCtrl")
        assert p0["passed"] is False

    pf = ROOT / "results" / "integrated_city" / "fractal_multispecies_brain_v1.json"
    if pf.exists():
        r = json.loads(pf.read_text(encoding="utf-8"))
        assert r["empirical_omission_data_accessed"] is False
        assert r["within_region_invariance"]["exact_within_region_invariance"] is True
        assert r["all_zero_overflows"] is True
        assert r["all_finite"] is True
