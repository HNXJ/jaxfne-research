"""Unit tests for Tier 1 Lite Rung 6 (fixation fourglo)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.lite_r5_oglo import LITE_R5_V9_DEV_SEEDS_20
from jomission.omission_techtree.lite_r6_fourglo import (
    AAAB_HAB,
    FOURGLO_COND_NAMES,
    LITE_R6_DEV_SEEDS_20,
    LITE_R6_V2_DEV_SEEDS_20,
    LITE_R6_V3_DEV_SEEDS_20,
    LiteR6Params,
    build_fourglo_schedule,
    holm_bonferroni,
    run_adexeph_fourglo_trial,
)

ROOT = Path(__file__).resolve().parents[1]


def test_r6_seeds_disjoint_and_valid() -> None:
    validate_techtree_seeds(LITE_R6_DEV_SEEDS_20, "lite")
    validate_techtree_seeds(LITE_R6_V2_DEV_SEEDS_20, "lite")
    validate_techtree_seeds(LITE_R6_V3_DEV_SEEDS_20, "lite")
    assert len(LITE_R6_DEV_SEEDS_20) == 20
    assert len(LITE_R6_V2_DEV_SEEDS_20) == 20
    assert len(LITE_R6_V3_DEV_SEEDS_20) == 20
    assert LITE_R6_V3_DEV_SEEDS_20 == list(range(14361, 14381))
    assert not (set(LITE_R6_V3_DEV_SEEDS_20) & set(LITE_R6_DEV_SEEDS_20))
    assert not (set(LITE_R6_V3_DEV_SEEDS_20) & set(LITE_R6_V2_DEV_SEEDS_20))
    assert not (set(LITE_R6_V2_DEV_SEEDS_20) & set(LITE_R6_DEV_SEEDS_20))
    assert not (set(LITE_R6_V3_DEV_SEEDS_20) & set(LITE_R5_V9_DEV_SEEDS_20))
    assert not (set(LITE_R6_V3_DEV_SEEDS_20) & set(range(14127, 14135)))
    assert not (set(LITE_R6_V3_DEV_SEEDS_20) & set(range(14135, 14139)))


def test_r6_rejects_omission_tokens() -> None:
    with pytest.raises(RuntimeError, match="forbidden"):
        build_fourglo_schedule(AAAB_HAB, "AAA_")
    with pytest.raises(RuntimeError, match="forbidden"):
        build_fourglo_schedule(AAAB_HAB, "AAAX")


def test_r6_singleton_veto_and_zero_omission_invariant() -> None:
    p = LiteR6Params()
    assert p.g_om_pA == 0.0
    assert p.g_fb == 0.0
    assert p.th_rep > p.onset_gain


def test_holm_bonferroni_exact() -> None:
    adj = holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.50})
    assert adj["a"] == pytest.approx(0.04)
    assert adj["b"] == pytest.approx(0.06)
    assert adj["c"] == pytest.approx(0.08)
    assert adj["d"] == pytest.approx(0.50)


def test_r6_gctx_zero_and_repeat_determinism() -> None:
    net = build_adexeph_network("lite")
    r_a = run_adexeph_fourglo_trial(net, seed=14321, hab_seqs=AAAB_HAB, probe_seq="AAAB", g_ctx_pA=0.0)
    r_b = run_adexeph_fourglo_trial(net, seed=14321, hab_seqs=AAAB_HAB, probe_seq="AAAB", g_ctx_pA=0.0)
    assert r_a["completed"] and r_a["aborts"] == 0
    assert r_a["T_mat"] == [[0.0] * 4 for _ in range(4)]
    assert r_a["yhat_max_ev"] == 0.0
    assert r_a["eprev_sum_ev"] == 0.0
    assert r_a["ev"] == r_b["ev"]
    assert r_a["err"] == r_b["err"]


def test_r6_receipt_schema_if_present() -> None:
    for ver, exp_seeds in (("v1", LITE_R6_DEV_SEEDS_20), ("v2", LITE_R6_V2_DEV_SEEDS_20)):
        vp = ROOT / f"works/fixation-oglo/data/techtree_lite_r6_fourglo_{ver}.json"
        assert vp.exists(), f"Preserved {ver} negative receipt must remain present"
        vd = json.loads(vp.read_text(encoding="utf-8"))
        assert vd["passed"] is False
        assert vd["seeds"] == exp_seeds

    receipt_path = ROOT / "works/fixation-oglo/data/techtree_lite_r6_fourglo_v3.json"
    if not receipt_path.exists():
        pytest.skip("R6 v3 receipt not yet generated")
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "lite_r6_fourglo_v3"
    assert data["zero_omissions_verified"] is True
    assert data["empirical_omission_data_accessed"] is False
    assert data["seeds"] == LITE_R6_V3_DEV_SEEDS_20
    assert set(data["summaries"].keys()) == set(FOURGLO_COND_NAMES)
    assert len(data["gates"]) == 6
    assert data["passed"] == all(data["gates"].values())
