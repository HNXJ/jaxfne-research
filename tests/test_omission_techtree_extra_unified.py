"""Unit tests for Tier 4 Extra Unified theta*_Extra consolidation module."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.extra_r6_egm import EXTRA_R6_BASE_PARAMS
from jomission.omission_techtree.extra_r7_dms import EXTRA_R7_BASE_PARAMS
from jomission.omission_techtree.extra_r8_gdms import EXTRA_R8_BASE_PARAMS
from jomission.omission_techtree.extra_unified_theta import (
    EXTRA_UNIFIED_R6_BASE_PARAMS,
    QUIET_CLEAR_STEPS_DEFAULT,
    ObsClearState,
    assert_unified_param_identity,
    obs_event_clear_step,
    run_extra_unified_qualification,
    validate_unified_seed_blocks,
)
from jomission.omission_techtree.lite_r8_gdms import GDMSParams, GDMSState


def test_unified_param_identity() -> None:
    assert_unified_param_identity()
    assert EXTRA_UNIFIED_R6_BASE_PARAMS == EXTRA_R6_BASE_PARAMS
    assert EXTRA_UNIFIED_R6_BASE_PARAMS == EXTRA_R7_BASE_PARAMS
    assert EXTRA_UNIFIED_R6_BASE_PARAMS == EXTRA_R8_BASE_PARAMS


def test_unified_seed_blocks_disjoint_and_unlocked() -> None:
    blocks = validate_unified_seed_blocks()
    assert [len(blocks[k]) for k in ("r1", "r2", "r3", "r4", "r5", "continuity")] == [10, 10, 20, 20, 20, 20]
    all_s = [s for v in blocks.values() for s in v]
    assert len(all_s) == len(set(all_s)) == 100
    assert min(all_s) == 17551
    assert max(all_s) == 17650


def test_obs_event_clear_dwell_and_quiescence() -> None:
    gp = GDMSParams()
    gs = GDMSState.zeros(gp)
    gs.m_wm[:] = np.array([0.0, 0.0, 0.85, 0.0])
    cs = ObsClearState()

    # Isolated 1-step blip >= y_hi must NOT arm clearing (eliminates D180 fixational noise).
    assert not obs_event_clear_step(gs, 0.0, 0.55, 0.0, gp, cs)
    assert not cs.decision_armed
    for _ in range(180):
        assert not obs_event_clear_step(gs, 0.0, 0.0, 0.0, gp, cs)
    assert cs.clear_events == 0
    assert gs.m_wm[2] == pytest.approx(0.85)

    # Sustained 2-step comparison (>= y_hi) arms; 32 quiet steps (post-distractor gap) must NOT clear.
    assert not obs_event_clear_step(gs, 0.0, 0.70, 0.5, gp, cs)
    assert not obs_event_clear_step(gs, 0.0, 0.70, 0.5, gp, cs)
    assert cs.decision_armed
    for _ in range(32):
        assert not obs_event_clear_step(gs, 0.0, 0.0, 0.05, gp, cs)
    assert cs.clear_events == 0

    # Salient sensory event resets quiet_ctr.
    assert not obs_event_clear_step(gs, 0.0, 0.0, gp.y_hi, gp, cs)
    assert cs.quiet_ctr == 0

    # Full QUIET_CLEAR_STEPS_DEFAULT (50) quiet steps clear m_wm exactly once.
    cleared_count = 0
    for _ in range(QUIET_CLEAR_STEPS_DEFAULT):
        if obs_event_clear_step(gs, 0.0, 0.0, 0.05, gp, cs):
            cleared_count += 1
    assert cleared_count == 1
    assert cs.clear_events == 1
    assert np.all(gs.m_wm == 0.0)
    assert not cs.decision_armed


def test_permission_error_without_authorization(tmp_path) -> None:
    with pytest.raises(PermissionError):
        run_extra_unified_qualification(
            stage_dir=tmp_path / "stages",
            out_json=tmp_path / "out.json",
            fig_dir=tmp_path / "figs",
            owner_authorized_extra_unified=False,
        )


def test_safe_helpers_nan_safety() -> None:
    from jomission.omission_techtree.extra_unified_theta import _finite_tree, _nan_max, _safe_bacc, _safe_mean

    assert np.isnan(_safe_mean([1.0, float("nan")]))
    assert np.isnan(_safe_bacc([0.1, float("nan")], [0.2, 0.3])["balanced_acc"])
    assert np.isnan(_nan_max([0.0, float("nan"), 0.0]))
    assert _nan_max([0.0, 0.2, 0.1]) == pytest.approx(0.2)
    assert not _finite_tree({"a": [1.0, float("nan")]})
    assert not _finite_tree({"a": (np.float32("nan"),)})
    assert _finite_tree({"a": [1.0, True, "ok", (np.float32(0.5),)]})


def test_y_l2_matches_gdms_step_formula() -> None:
    from jomission.omission_techtree.extra_unified_theta import y_l2_from_r_ctx_f

    gp = GDMSParams()
    rng = np.random.default_rng(0)
    for _ in range(10):
        r = rng.uniform(0.0, 25.0, size=4)
        y_abs = np.clip(np.maximum(0.0, r - gp.r_ctx_base_hz) / gp.y_norm_hz, 0.0, 1.0)
        third_max = float(np.partition(y_abs, -3)[-3])
        y_vec = np.clip(np.maximum(0.0, y_abs - third_max - gp.bg_margin), 0.0, 1.0)
        assert y_l2_from_r_ctx_f(r, gp) == pytest.approx(float(np.linalg.norm(y_vec)), rel=0.0, abs=1e-15)


def test_extract_rung_summaries_against_sealed_receipts() -> None:
    import json
    from pathlib import Path
    from jomission.omission_techtree.extra_unified_theta import extract_rung_summaries

    root = Path(__file__).resolve().parents[1] / "works" / "fixation-oglo" / "data"
    load = lambda fn: json.loads((root / fn).read_text(encoding="utf-8"))
    out = extract_rung_summaries(
        load("techtree_extra_r1_fixation_v2.json"),
        load("techtree_extra_r2_flash_v1.json"),
        load("techtree_extra_r3_lthab_v3.json"),
        load("techtree_extra_r4_glo_v4.json"),
        load("techtree_extra_r5_oglo_v2.json"),
        load("techtree_extra_r6_fourglo_v2.json"),
        load("techtree_extra_r7_dms_v1.json"),
        load("techtree_extra_r8_gdms_v1.json"),
    )
    assert set(out) == {"R1", "R2", "R3", "R4", "R5", "R6_sealed_v2", "R7_sealed_v1", "R8_sealed_v1"}
    assert all(out[k]["passed"] is True for k in ("R1", "R2", "R3", "R4", "R5"))
    assert out["R1"]["summary"]["n_completed"] == 10
    assert out["R2"]["summary"]["n_completed"] == 10
    assert len(out["R2"]["summary"]["t20_by_area_ms"]) == 10
    assert out["R3"]["summary"]["total_aborts"] == 0
    assert out["R4"]["summary"]["total_aborts"] == 0
    assert out["R5"]["summary"]["total_aborts"] == 0
    assert np.isfinite(out["R5"]["summary"]["ao_minus_aaa_std_psf"])
    assert out["R7_sealed_v1"]["single_trial_y_d100_bacc"] >= 0.70
    assert out["R8_sealed_v1"]["single_trial_y_d100_bacc"] >= 0.70


def test_evaluate_continuity_receipt_smoke_and_nan() -> None:
    from jomission.omission_techtree.extra_unified_theta import evaluate_continuity_receipt

    seeds = list(range(17631, 17651))
    rows = []
    for s in seeds:
        rows.append({
            "seed": s,
            "dms": {
                "CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.87, "delta_px": -0.04},
                "CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.87, "delta_px": 0.04},
                "NoWM_CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.0, "delta_px": -0.01},
                "NoWM_CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.0, "delta_px": -0.01},
            },
            "gdms": {
                "C000": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": -0.7, "delta_px": -0.04},
                "C025": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": -0.2, "delta_px": -0.02},
                "C050": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.1, "delta_px": 0.01},
                "C075": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.6, "delta_px": 0.03},
                "C100": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.7, "delta_px": 0.04},
                "AC_AC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.99, "test_d_diff": -0.5, "delta_px": -0.03},
                "AC_BD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.99, "test_d_diff": 0.85, "delta_px": 0.05},
                "NoWM_CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoWM_CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoComp_CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoComp_CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.0, "delta_px": -0.01},
            },
            "two_trial": {
                "armA_AA": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 0, "clear_steps": [], "t1_end": 245, "s2_on": 315, "t2_cos_A": 0.28, "t2_cos_C": 0.96, "t2_d_diff": 0.28, "t2_delta_px": -0.05},
                "armA_AB": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 0, "clear_steps": [], "t1_end": 245, "s2_on": 315, "t2_cos_A": 0.28, "t2_cos_C": 0.96, "t2_d_diff": 0.42, "t2_delta_px": 0.01},
                "armB_AA": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 1, "clear_steps": [280], "t1_end": 245, "s2_on": 315, "t2_cos_A": 1.0, "t2_cos_C": 0.0, "t2_d_diff": -0.68, "t2_delta_px": -0.06},
                "armB_AB": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 1, "clear_steps": [280], "t1_end": 245, "s2_on": 315, "t2_cos_A": 1.0, "t2_cos_C": 0.0, "t2_d_diff": 0.70, "t2_delta_px": 0.03},
            },
            "non_interf": {
                nm: {"completed": True, "aborts": 0, "all_finite": True, "clear_events": 0, "parity_d_diff": 0.0, "parity_delta_px": 0.0, "parity_cos_ret": 0.0}
                for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
            },
        })
    ev = evaluate_continuity_receipt(rows, seeds)
    assert ev["u_g7_single_trial_no_iti"]["passed"] is True
    assert ev["u_g8_multitrial_continuity"]["passed"] is True
    assert ev["u_g8_multitrial_continuity"]["armB_aa_gap_timing_n"] == 20
    # Injecting a single NaN in parity must propagate NaN and fail U-G8.
    rows[3]["non_interf"]["D180_CC"]["parity_d_diff"] = float("nan")
    ev_nan = evaluate_continuity_receipt(rows, seeds)
    assert np.isnan(ev_nan["u_g8_multitrial_continuity"]["non_interference_max_parity_abs_diff"]["D180_CC"])
    assert ev_nan["u_g8_multitrial_continuity"]["passed"] is False


def test_plotting_smoke_atlas_and_continuity(tmp_path) -> None:
    import json
    from pathlib import Path
    from jomission.omission_techtree.extra_unified_theta import (
        _plot_unified_atlas,
        _plot_unified_continuity,
        evaluate_continuity_receipt,
        extract_rung_summaries,
    )

    root = Path(__file__).resolve().parents[1] / "works" / "fixation-oglo" / "data"
    load = lambda fn: json.loads((root / fn).read_text(encoding="utf-8"))
    rungs = extract_rung_summaries(
        load("techtree_extra_r1_fixation_v2.json"),
        load("techtree_extra_r2_flash_v1.json"),
        load("techtree_extra_r3_lthab_v3.json"),
        load("techtree_extra_r4_glo_v4.json"),
        load("techtree_extra_r5_oglo_v2.json"),
        load("techtree_extra_r6_fourglo_v2.json"),
        load("techtree_extra_r7_dms_v1.json"),
        load("techtree_extra_r8_gdms_v1.json"),
    )
    seeds = list(range(17631, 17651))
    rows = [
        {
            "seed": s,
            "dms": {
                "CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.87, "delta_px": -0.04},
                "CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.87, "delta_px": 0.04},
                "NoWM_CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.0, "delta_px": -0.01},
                "NoWM_CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_m_wm_sel": 0.0, "delta_px": -0.01},
            },
            "gdms": {
                "C000": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": -0.7, "delta_px": -0.04},
                "C025": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": -0.2, "delta_px": -0.02},
                "C050": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.1, "delta_px": 0.01},
                "C075": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.6, "delta_px": 0.03},
                "C100": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.7, "delta_px": 0.04},
                "AC_AC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.99, "test_d_diff": -0.5, "delta_px": -0.03},
                "AC_BD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.99, "test_d_diff": 0.85, "delta_px": 0.05},
                "NoWM_CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoWM_CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 0.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoComp_CC": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoComp_CD": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "delay_cos_ret": 1.0, "test_d_diff": 0.0, "delta_px": -0.01},
            },
            "two_trial": {
                "armA_AA": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 0, "clear_steps": [], "t1_end": 245, "s2_on": 315, "t2_cos_A": 0.28, "t2_cos_C": 0.96, "t2_d_diff": 0.28, "t2_delta_px": -0.05},
                "armA_AB": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 0, "clear_steps": [], "t1_end": 245, "s2_on": 315, "t2_cos_A": 0.28, "t2_cos_C": 0.96, "t2_d_diff": 0.42, "t2_delta_px": 0.01},
                "armB_AA": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 1, "clear_steps": [280], "t1_end": 245, "s2_on": 315, "t2_cos_A": 1.0, "t2_cos_C": 0.0, "t2_d_diff": -0.68, "t2_delta_px": -0.06},
                "armB_AB": {"completed": True, "aborts": 0, "all_finite": True, "max_r_50": 0.4, "clear_events": 1, "clear_steps": [280], "t1_end": 245, "s2_on": 315, "t2_cos_A": 1.0, "t2_cos_C": 0.0, "t2_d_diff": 0.70, "t2_delta_px": 0.03},
            },
            "non_interf": {
                nm: {"completed": True, "aborts": 0, "all_finite": True, "clear_events": 0, "parity_d_diff": 0.0, "parity_delta_px": 0.0, "parity_cos_ret": 0.0}
                for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
            },
        }
        for s in seeds
    ]
    cont = evaluate_continuity_receipt(rows, seeds)
    receipt = {
        "rungs": rungs,
        "continuity": cont,
        "gates": {
            "U-G1_r1_unified_theta": True,
            "U-G2_r2_unified_theta": True,
            "U-G3_r3_unified_theta": True,
            "U-G4_r4_unified_theta": True,
            "U-G5_r5_unified_theta": True,
            "U-G6_r6_r7_r8_exact_carryover_sha256": True,
            "U-G7_single_trial_bacc": True,
            "U-G8_multitrial_continuity": True,
        },
    }
    m = np.zeros((400, 4), dtype=np.float64)
    m[20:200, 2] = 0.85
    demo = {
        "armA_AA": {"m_wm": m, "meta": {"t1_end": 245, "s2_on": 315}},
        "armB_AA": {"m_wm": m, "meta": {"t1_end": 245, "s2_on": 315}},
    }
    p_atlas = tmp_path / "atlas.png"
    p_cont = tmp_path / "cont.png"
    _plot_unified_atlas(receipt, p_atlas)
    _plot_unified_continuity(receipt, demo, p_cont)
    assert p_atlas.exists() and p_atlas.stat().st_size > 10_000
    assert p_cont.exists() and p_cont.stat().st_size > 10_000
