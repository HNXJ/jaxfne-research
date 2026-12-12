"""Read-only verification tests for Fixation temporal representations, valley-free objectives & readout."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results" / "fixation_boat" / "stage1_temporal_representation_and_objectives_2025.json"


def _load() -> dict:
    assert ARTIFACT.exists(), f"Missing artifact: {ARTIFACT}"
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_provenance_seed_lock_and_no_oracle_or_vel_sensor() -> None:
    d = _load()
    assert d["seed"] == 2025
    assert d["held_out_seed_2026_untouched"] is True
    assert d["k_v"] == 0.0
    assert d["jit_equivalence"]["bit_identical"] is True
    assert d["fast_plant_parity_max_abs_err"] < 1e-5

    import sys
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import run_fixation_temporal_representation_and_objectives as mod
    src_body = inspect.getsource(mod._run_discriminating_bio_arm).split('"""', 2)[-1]
    for forbidden in ("oracle", "_u_vec_8", "normative_J"):
        assert forbidden not in src_body, f"Forbidden {forbidden!r} in _run_discriminating_bio_arm"


def test_part1_representations_and_constructive_T1() -> None:
    d = _load()
    p1 = d["part1_temporal_representations"]
    dec = p1["decoding_from_position_only"]
    assert dec["T1_fast_slow_syn_filters"]["R2_v_test"] > dec["T0_memoryless_LIF"]["R2_v_test"]
    assert dec["T1_fast_slow_syn_filters"]["R2_v_test"] > 0.30
    ctrl = p1["constructive_T1_fast_slow_control_kv0"]
    assert ctrl["sustained_fixation_rate"] >= 0.90


def test_part2_valley_free_and_part3_bio_arms() -> None:
    d = _load()
    p2 = d["part2_valley_free_objectives"]
    assert len(p2["grid_cells"]) == 25
    assert p2["valley_eliminated_O2"] is True
    assert p2["spearman_O2_shaped_vs_sust"] > 0.80
    assert p2["spearman_O3_lyap_dwell_vs_sust"] > 0.80

    p3 = d["part3_discriminating_bio_readout_arms"]
    for arm in ("B0_legacy_obj_fast_slow", "B1_shaped_obj_fast_slow", "B2_shaped_obj_local_node_pert"):
        row = p3[arm]
        for epk in ("ep40_eval", "ep60_eval"):
            assert math.isfinite(row[epk]["normative_J_mean"])
            assert 0.0 <= row[epk]["sustained_fixation_rate"] <= 1.0
