"""Unit and contract tests for P0/P1 Fixation-GLO dual protocols, firewall, and emergent context."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: E402
from jomission.paradigm.glo_protocols import (  # noqa: E402
    GLO_PROTOCOLS,
    assert_omission_free,
    cluster_permutation_test_1d,
    extract_onset_latency_ms,
    generate_glo_block_sequences,
    get_glo_slot_durations,
)
from jomission.paradigm.spec import SLOT_DURATION_MS  # noqa: E402


def test_glo_protocols_timing_and_spec_parity() -> None:
    wx = GLO_PROTOCOLS["westerberg_xiong_500ms"]
    can = GLO_PROTOCOLS["canonical_531ms"]
    assert wx.p_ms == 500.0 and wx.d_ms == 500.0 and wx.total_trial_ms == 4500.0
    assert can.p_ms == float(SLOT_DURATION_MS["p1"]) == 531.0
    assert can.d_ms == float(SLOT_DURATION_MS["d1"]) == 500.0
    assert can.total_trial_ms == 4624.0
    d_wx = get_glo_slot_durations("westerberg_xiong_500ms")
    d_can = get_glo_slot_durations("canonical_531ms")
    assert d_wx["p4"] == 500.0 and d_can["p4"] == 531.0


def test_glo_omission_firewall_and_seed_2026_lock() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        generate_glo_block_sequences("main", 10, seed=2026)
    with pytest.raises(RuntimeError, match="OMISSION FIREWALL"):
        assert_omission_free([("A", "A", "A", "X")])
    with pytest.raises(RuntimeError, match="OMISSION FIREWALL"):
        assert_omission_free([("A", "A", "A", STIMULUS_OMITTED)])

    seqs_ctrl = generate_glo_block_sequences("xxxx_yyyy_50_50", 40, seed=2025)
    assert all(s in (("A", "A", "A", "A"), ("B", "B", "B", "B")) for s in seqs_ctrl)


def test_cluster_permutation_and_onset_latency_positive_and_null() -> None:
    rng = np.random.default_rng(42)
    ctrl = rng.normal(0.0, 1.0, size=(20, 50))
    main_pos = ctrl.copy()
    main_pos[:, 15:30] += 2.5
    res_pos = cluster_permutation_test_1d(main_pos, ctrl, n_perm=200, seed=1)
    assert res_pos["any_significant"] is True
    lat = extract_onset_latency_ms(main_pos, ctrl, dt_ms=10.0, min_contiguous_ms=30.0)
    assert lat is not None and 100.0 <= lat <= 200.0

    main_null = rng.normal(0.0, 1.0, size=(20, 50))
    res_null = cluster_permutation_test_1d(main_null, ctrl, n_perm=200, seed=2)
    assert res_null["any_significant"] is False


def test_p1_glo_emergent_context_receipt_invariants() -> None:
    p = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_emergent_context_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p1_emergent_context_v1"
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert 2026 not in d["dev_seeds_8"]
    assert "westerberg_xiong_500ms" in d["dual_protocol_westerberg_xiong"]
    assert "canonical_531ms" in d["dual_protocol_westerberg_xiong"]
    rev = d["deconfounded_8x8_reversal_and_ablations"]
    assert rev["M2_emergent_plastic"]["trial_to_trial_sd_hz"]["mean"] < 10.0
    assert d["active_fixation_t2_compatibility"]["zero_visual_mechanical_leakage"] is True
