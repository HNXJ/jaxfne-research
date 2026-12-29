"""Tests for Contest 4F: gcd-aligned local x inter-region E->PV feedforward inhibition."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.integrated.fractal_contest4d import CONTEST4D_FROZEN_GATES
from jomission.integrated.fractal_contest4f import (
    CONTEST4F_HIDDEN_HI,
    CONTEST4F_HIDDEN_LO,
    build_contest4f_candidates,
    summarize_interregion_edges_c4f,
    validate_contest4f_seeds,
    verify_c4f_within_region_invariance,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = ROOT / "works" / "integrated" / "data" / "jdna_contest4f_fractal_brains_v6.json"


def test_contest4f_seed_firewall() -> None:
    assert validate_contest4f_seeds([11401, 11402]) == [11401, 11402]
    for bad in ([11301], [11399], [12000], [12127], [10301]):
        with pytest.raises(RuntimeError, match="seed firewall"):
            validate_contest4f_seeds(bad)


def test_contest4f_within_region_invariance_k0_k4() -> None:
    cands = {c.name: c for c in build_contest4f_candidates()}
    for name in ("K0_C4E_J5_NoEPV_Baseline", "K4_J5_BothEPV36_w008_004"):
        inv = verify_c4f_within_region_invariance(cands[name], species="macaque", seed=11401)
        assert inv["exact_within_region_invariance"] is True
        assert inv["r0_edges_d3"] == inv["r0_edges_d4"]


def test_contest4f_compiled_epv_edge_counts() -> None:
    cands = {c.name: c for c in build_contest4f_candidates()}

    e0 = summarize_interregion_edges_c4f(cands["K0_C4E_J5_NoEPV_Baseline"], species="macaque", seed=11401)
    assert [e0["projections_e_to_pv"][f"R0->R{r}"]["n_edges"] for r in range(4)] == [0, 0, 0, 0]
    assert len(e0["epv_rules_kept"]) == 0

    e1 = summarize_interregion_edges_c4f(cands["K1_J5_LocalEPV36_w008"], species="macaque", seed=11401)
    assert [e1["projections_e_to_pv"][f"R0->R{r}"]["n_edges"] for r in range(4)] == [504, 0, 0, 0]
    assert len(e1["epv_rules_kept"]) == 1

    for name, expected_r0 in (
        ("K2_J5_InterEPV36_w004", 504),
        ("K3_J5_InterEPV36_w010", 504),
        ("K4_J5_BothEPV36_w008_004", 1008),
        ("K5_J5_BothEPV36_w012_010", 1008),
    ):
        for sp in ("mouse", "macaque", "human"):
            es = summarize_interregion_edges_c4f(cands[name], species=sp, seed=11401)
            counts = [es["projections_e_to_pv"][f"R0->R{r}"]["n_edges"] for r in range(4)]
            assert all(c > 0 for c in counts), f"{name} {sp} missing E->PV edges: {counts}"
            if sp == "macaque":
                assert counts == [expected_r0, 504, 259, 245]


def test_contest4f_receipt_integrity() -> None:
    assert RECEIPT_PATH.exists(), f"Missing Contest 4F receipt: {RECEIPT_PATH}"
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert rec["schema"] == "jdna_contest4f_fractal_brains_v6"
    assert rec["empirical_omission_data_accessed"] is False
    parts = tuple(int(t) for t in str(rec["jaxfne_version"]).split(".")[:3] if t.isdigit())
    assert parts >= (0, 5, 19)
    assert rec["frozen_gates"] == CONTEST4D_FROZEN_GATES
    assert len(rec["public_results"]) == 6
    assert len(rec["hidden_seeds"]) == 7
    assert all(CONTEST4F_HIDDEN_LO <= s <= CONTEST4F_HIDDEN_HI for s in rec["hidden_seeds"])
    if rec["winner"] is None:
        assert all(not r["passed"] for r in rec["hidden_results"])
    else:
        assert any(r["name"] == rec["winner"] and r["passed"] for r in rec["hidden_results"])
