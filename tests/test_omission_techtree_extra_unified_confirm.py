"""Unit tests for fail-closed Extra Unified prospective confirmation package (ZERO confirmatory runs)."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.extra_unified_confirm import (
    EXTRA_AREAS,
    EXTRA_CONF_SEEDS_8,
    FROZEN_UNIFIED_MODULE_SHA256,
    _plot_confirm_atlas,
    _verify_frozen_module_sha,
    evaluate_confirm_bundle,
    exact_sign_flip_n8,
    run_extra_unified_prospective_confirm,
)
from jomission.omission_techtree.extra_unified_theta import assert_unified_param_identity


def _synthetic_n8_rows() -> list[dict]:
    rows = []
    for s in EXTRA_CONF_SEEDS_8:
        t20 = {a: 10.0 + 9.0 * i + (s % 3) * 0.1 for i, a in enumerate(EXTRA_AREAS)}
        rows.append({
            "seed": s,
            "r1": {"completed": True, "n_incomplete": 0, "all_finite": True, "mean_active_error": 0.42, "mean_e_rate_hz": 5.5, "alpha0_parity_passed": True, "alpha0_max_dv_mv": 0.0, "alpha0_spike_diff": 0, "repeat_err_diff": 0.0},
            "r2": {"completed": True, "n_incomplete": 0, "t20_ms": t20, "evoked_e_hz": {a: 6.0 + 0.1 * (s % 4) for a in EXTRA_AREAS}},
            "r3": {
                "completed": True,
                "aborts": 0,
                "h_drop_sstd": {a: 4.5 + 0.2 * (s % 3) for a in EXTRA_AREAS},
                "h_drop_nostd": {a: 0.2 + 0.05 * (s % 3) for a in EXTRA_AREAS},
                "rec_sstd": {a: 4.0 + 0.2 * (s % 3) for a in EXTRA_AREAS},
            },
            "r4": {
                "full": {"completed": True, "aborts": 0, "v1_lo": 1.5 + 0.1 * (s % 3), "pfc_lo": 2.0, "v1_go": 0.2, "pfc_go": 2.8 + 0.1 * (s % 3), "hxo": 1.8 + 0.1 * (s % 3), "e_b_sep": 0.22, "e_a_sep": 0.10},
                "no_std": {"completed": True, "aborts": 0, "v1_lo": 0.1, "pfc_lo": 0.5, "v1_go": 0.2, "pfc_go": 2.5, "hxo": 0.5, "e_b_sep": 0.22, "e_a_sep": 0.10},
                "c0": {"completed": True, "aborts": 0, "v1_lo": 1.4, "pfc_lo": 1.5, "v1_go": 0.0, "pfc_go": 0.0, "hxo": 0.0, "e_b_sep": 0.22, "e_a_sep": 0.10},
            },
            "r5": {"completed": True, "aborts": 0, "nostim_ptemp": 0.001, "ao_ptemp": 0.55, "aaa_std_ptemp": 0.65, "ao_pfc": 8.0, "bo_pfc": 9.0, "ns_pfc": 4.0, "jit_pfc": 4.5, "coomit_pfc": 5.0, "aaa_std_pfc": 7.0, "id_flip_full": 25.0, "id_flip_c0": 0.5},
            "r6": {"completed": True, "aborts": 0, "max_r_50": 0.55, "t_sel": 0.55, "yhat_max_ev": 0.0, "expch_lo_v1_ch": 3.5, "expch_lo_nostd": 1.0, "rep_go_pfc": 4.0, "nov_go_pfc": 7.0, "rep_go_noctx": 0.2, "nov_go_noctx": 0.2},
            "r7": {"completed": True, "aborts": 0, "wm_d100": 0.87, "wm_dist": 0.81, "cc_d_diff": -0.68, "cd_d_diff": 0.69, "cc_dpx": -0.04, "cd_dpx": 0.04, "cac_dpx": -0.03, "cad_dpx": 0.03, "nw_cc_dpx": -0.01, "nw_cd_dpx": -0.01},
            "r8": {
                "C000": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": -0.65, "delta_px": -0.04},
                "C025": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": -0.25, "delta_px": -0.02},
                "C050": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": 0.15, "delta_px": 0.01},
                "C075": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": 0.60, "delta_px": 0.03},
                "C100": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": 0.70, "delta_px": 0.04},
                "AC_AC": {"completed": True, "aborts": 0, "delay_cos_ret": 0.97, "test_d_diff": -0.50, "delta_px": -0.03},
                "AC_BD": {"completed": True, "aborts": 0, "delay_cos_ret": 0.97, "test_d_diff": 0.85, "delta_px": 0.05},
                "NoWM_CC": {"completed": True, "aborts": 0, "delay_cos_ret": 0.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoWM_CD": {"completed": True, "aborts": 0, "delay_cos_ret": 0.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoComp_CC": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": 0.0, "delta_px": -0.01},
                "NoComp_CD": {"completed": True, "aborts": 0, "delay_cos_ret": 1.0, "test_d_diff": 0.0, "delta_px": -0.01},
            },
            "g8": {
                "armA_AA": {"completed": True, "aborts": 0, "clear_events": 0, "clear_steps": [], "t1_end": 245, "s2_on": 315, "t2_cos_A": 0.28, "t2_d_diff": 0.28, "t2_delta_px": -0.05},
                "armA_AB": {"completed": True, "aborts": 0, "clear_events": 0, "clear_steps": [], "t1_end": 245, "s2_on": 315, "t2_cos_A": 0.28, "t2_d_diff": 0.42, "t2_delta_px": 0.01},
                "armB_AA": {"completed": True, "aborts": 0, "clear_events": 1, "clear_steps": [280], "t1_end": 245, "s2_on": 315, "t2_cos_A": 1.0, "t2_d_diff": -0.68, "t2_delta_px": -0.06},
                "armB_AB": {"completed": True, "aborts": 0, "clear_events": 1, "clear_steps": [280], "t1_end": 245, "s2_on": 315, "t2_cos_A": 1.0, "t2_d_diff": 0.70, "t2_delta_px": 0.03},
                "non_interf": {
                    nm: {"completed": True, "aborts": 0, "clear_events": 0, "parity_d_diff": 0.0, "parity_delta_px": 0.0, "parity_cos_ret": 0.0}
                    for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
                },
            },
        })
    return rows


def test_fail_closed_guards(tmp_path) -> None:
    with pytest.raises(PermissionError):
        run_extra_unified_prospective_confirm(
            stage_dir=tmp_path / "stages",
            out_json=tmp_path / "out.json",
            fig_dir=tmp_path / "figs",
            owner_authorized_single_shot=False,
        )
    existing = tmp_path / "existing.json"
    existing.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_extra_unified_prospective_confirm(
            stage_dir=tmp_path / "stages",
            out_json=existing,
            fig_dir=tmp_path / "figs",
            owner_authorized_single_shot=True,
        )
    with pytest.raises(ValueError):
        run_extra_unified_prospective_confirm(
            stage_dir=tmp_path / "stages",
            seeds=[17127, 17128],
            out_json=tmp_path / "out.json",
            fig_dir=tmp_path / "figs",
            owner_authorized_single_shot=True,
        )


def test_seed_cohort_and_frozen_sha() -> None:
    assert EXTRA_CONF_SEEDS_8 == list(range(17127, 17135))
    assert_unified_param_identity()
    actual, ok = _verify_frozen_module_sha()
    assert ok, f"SHA mismatch: {actual} != {FROZEN_UNIFIED_MODULE_SHA256}"


def test_exact_sign_flip_n8_and_nan() -> None:
    res = exact_sign_flip_n8([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    assert res["n"] == 8
    assert res["p_sf_two_sided"] == pytest.approx(2.0 / 256.0)
    assert np.isfinite(res["ci95_low"]) and np.isfinite(res["ci95_high"])
    assert res["dz"] > 0.0
    bad = exact_sign_flip_n8([1.0, float("nan"), 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert np.isnan(bad["p_sf_two_sided"])


def test_evaluate_confirm_bundle_and_plot_smoke(tmp_path) -> None:
    rows = _synthetic_n8_rows()
    ev = evaluate_confirm_bundle(rows)
    assert ev["passed"] is True
    assert all(ev["gates"].values())
    assert ev["all_finite"] is True
    p = tmp_path / "confirm_atlas.png"
    _plot_confirm_atlas(ev, p)
    assert p.exists() and p.stat().st_size > 10_000

    rows[2]["g8"]["non_interf"]["D180_CC"]["parity_d_diff"] = float("nan")
    ev_bad = evaluate_confirm_bundle(rows)
    assert ev_bad["passed"] is False
    assert ev_bad["gates"]["C-G8_multitrial_continuity"] is False
    assert np.isnan(ev_bad["endpoints"]["C-G8"]["non_interf_max_parity"]["D180_CC"])
    assert len(ev["endpoints"]["C-R2"]["per_hop_t20"]) == 9
    assert "non_gating_ao_minus_aaa_std_ptemp" in ev["endpoints"]["C-R5"]


def test_sha_mismatch_guard_and_canonical_coomit(monkeypatch, tmp_path) -> None:
    import jomission.omission_techtree.extra_unified_confirm as mod
    from jomission.omission_techtree.lite_r5_oglo import OGLO_CONDITIONS

    cmap = {c[0]: (c[1], c[2]) for c in OGLO_CONDITIONS}
    assert cmap["AAAA_coomit"] == ("AAA_", "____")
    assert cmap["NoStim"] == ("____", "____")

    monkeypatch.setattr(mod, "FROZEN_UNIFIED_MODULE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        run_extra_unified_prospective_confirm(
            stage_dir=tmp_path / "stages",
            out_json=tmp_path / "out.json",
            fig_dir=tmp_path / "figs",
            owner_authorized_single_shot=True,
        )
