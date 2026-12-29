"""Pre-execution and receipt verification tests for Contest 4G (fractal JDNA v7)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from jomission.integrated.fractal_contest4d import CONTEST4D_FROZEN_GATES
from jomission.integrated.fractal_contest4g import (
    CONTEST4G_FROZEN_GATES,
    CONTEST4G_PUBLIC_SEEDS,
    CONTEST4G_SPECIES,
    build_contest4g_candidates,
    summarize_compiled_rules_c4g,
    validate_contest4g_seeds,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "integrated" / "data" / "jdna_contest4g_fractal_brains_v7.json"


def test_c4g_seed_firewall():
    assert validate_contest4g_seeds(CONTEST4G_PUBLIC_SEEDS) == [11501, 11502, 11503, 11504]
    for bad in (11499, 11401, 11201, 10701, 12000):
        with pytest.raises(RuntimeError):
            validate_contest4g_seeds([bad])


def test_c4g_frozen_gates_exact_parity():
    assert CONTEST4G_FROZEN_GATES == CONTEST4D_FROZEN_GATES


def test_c4g_compile_genome_epv_and_coupled_shifts():
    cands = {c.name: c for c in build_contest4g_candidates()}
    # L0 baseline still drops E->PV in macaque and human
    l0_mac = summarize_compiled_rules_c4g(cands["L0_OrigCounts_J5_Baseline"], species="macaque")
    l0_hum = summarize_compiled_rules_c4g(cands["L0_OrigCounts_J5_Baseline"], species="human")
    assert len(l0_mac["epv_rules_kept"]) == 0
    assert len(l0_hum["epv_rules_kept"]) == 0

    # L3..L5 compile nonzero E->PV across ALL 3 species with expected lighter qi
    expected_local_qi = {
        "L3_GCDCounts_LocalOnly_k12_w012": {"mouse": 16, "macaque": 12, "human": 12},
        "L4_GCDCounts_Both_k12_w012_006": {"mouse": 16, "macaque": 12, "human": 12},
        "L5_GCDCounts_Both_k16_w012_010": {"mouse": 16, "macaque": 18, "human": 16},
    }
    for cname, exp_map in expected_local_qi.items():
        for sp in CONTEST4G_SPECIES:
            diag = summarize_compiled_rules_c4g(cands[cname], species=sp)
            assert len(diag["epv_rules_kept"]) >= 1, f"{cname} {sp} dropped E->PV!"
            assert diag["epv_rules_kept"][0]["qi"] == exp_map[sp], (
                f"{cname} {sp}: got qi={diag['epv_rules_kept'][0]['qi']}, expected {exp_map[sp]}"
            )
            assert sum(diag["module_counts"].values()) == 50


def test_c4g_receipt_invariants():
    if not RECEIPT.exists():
        pytest.skip("Contest 4G receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "jdna_contest4g_fractal_brains_v7"
    assert d["jaxfne_version"] == "0.5.19"
    assert d["empirical_omission_data_accessed"] is False
    assert d["frozen_gates"] == CONTEST4D_FROZEN_GATES
    assert d["public_seeds"] == [11501, 11502, 11503, 11504]
    assert len(d["public_results"]) == 6
    assert d["n_hidden_finalists"] == len(d["hidden_finalists"])
    if d["n_hidden_finalists"] == 0:
        assert d["winner"] is None
    for r in d["public_results"]:
        assert math.isfinite(r["evoked_multiregion_propagation"]["downstream_mean_delta_e_hz"])
        assert "compiled_rules_d3_by_species" in r
