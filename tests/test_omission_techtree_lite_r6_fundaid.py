"""Unit tests for Lite R6 Fundaid (hybrid-to-zero) diagnostic module."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.lite_r6_fourglo import (
    AAAB_HAB,
    LITE_R6_DEV_SEEDS_20,
    LITE_R6_V2_DEV_SEEDS_20,
    LITE_R6_V3_DEV_SEEDS_20,
    run_adexeph_fourglo_trial,
)
from jomission.omission_techtree.lite_r6_fundaid import (
    FUNDAID_DIAG_SEEDS_8,
    FundaidConfig,
    run_adexeph_fourglo_fundaid_trial,
)


def test_fundaid_seeds_disjoint() -> None:
    validate_techtree_seeds(FUNDAID_DIAG_SEEDS_8, "lite")
    assert len(FUNDAID_DIAG_SEEDS_8) == 8
    used = set(LITE_R6_DEV_SEEDS_20) | set(LITE_R6_V2_DEV_SEEDS_20) | set(LITE_R6_V3_DEV_SEEDS_20)
    assert not (set(FUNDAID_DIAG_SEEDS_8) & used)
    assert not (set(FUNDAID_DIAG_SEEDS_8) & set(range(14127, 14135)))
    assert not (set(FUNDAID_DIAG_SEEDS_8) & set(range(14401, 14421)))


def test_fundaid_zero_exact_parity_with_v3() -> None:
    net = build_adexeph_network("lite")
    base = run_adexeph_fourglo_trial(net, seed=14381, hab_seqs=AAAB_HAB, probe_seq="AAAB", g_ctx_pA=360.0)
    zero = run_adexeph_fourglo_fundaid_trial(
        net, seed=14381, fundaid=FundaidConfig(0.0, 0.0, 0.0, 0.0), hab_seqs=AAAB_HAB, probe_seq="AAAB", g_ctx_pA=360.0
    )
    assert zero["completed"] == base["completed"]
    assert zero["aborts"] == base["aborts"]
    assert zero["ev"] == base["ev"]
    assert zero["v1_ch"] == base["v1_ch"]
    assert zero["T_mat"] == base["T_mat"]
    assert zero["err"] == base["err"]


def test_fundaid_rejects_omissions() -> None:
    net = build_adexeph_network("lite")
    with pytest.raises(RuntimeError, match="forbidden"):
        run_adexeph_fourglo_fundaid_trial(net, seed=14381, hab_seqs=AAAB_HAB, probe_seq="AAA_")
