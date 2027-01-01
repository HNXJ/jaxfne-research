"""Regression tests for propofol XLA cache wiring and 0.5.20 mechanistic controls."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "works" / "propofol" / "info" / "reproduce_propofol_10seeds_0519.py"
RECEIPT = ROOT / "works" / "propofol" / "data" / "propofol_0520_xla_cache_and_control_check_v1.json"


def _reject_non_rfc8259(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant disallowed: {token}")


def _load_receipt() -> dict:
    assert RECEIPT.exists(), f"Missing receipt: {RECEIPT}"
    raw = RECEIPT.read_text(encoding="utf-8")
    low = raw.lower()
    for banned in ("/home/", "/mnt/", "hamed", "hamm"):
        assert banned not in low, f"Privacy leak token {banned!r} found in {RECEIPT}"
    return json.loads(raw, parse_constant=_reject_non_rfc8259)


def test_runner_wires_compile_cache_and_respects_opt_out(monkeypatch, tmp_path: Path) -> None:
    """Runner must expose opt-out flags and honor JOMISSION_ENABLE_XLA_CACHE=0."""
    from jomission.harness import compile_cache

    src = RUNNER.read_text(encoding="utf-8")
    assert "enable_xla_cache" in src
    assert "disable_xla_cache" in src
    assert "--no-xla-cache" in src
    assert "--xla-cache-dir" in src
    assert "has_cache_dir" in src

    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = compile_cache.enable_xla_cache(tmp_path / "xla_cache")
    assert info["enabled"] is False
    assert info["runtime_enabled"] is False
    assert info["status"] == "disabled"


def test_receipt_xla_cache_and_bit_identity() -> None:
    data = _load_receipt()
    assert data["schema"] == "propofol_0520_xla_cache_and_control_check_v1"
    assert data["work"] == "propofol"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["platform"] == "cpu"
    assert data["empirical_omission_data_accessed"] is False

    bench = data["xla_cache_benchmark"]
    assert bench["cold"]["xla_cache"]["enabled"] is True
    assert bench["cold"]["xla_cache"]["runtime_enabled"] is True
    assert bench["warm"]["xla_cache"]["enabled"] is True
    assert bench["warm"]["xla_cache"]["runtime_enabled"] is True
    assert bench["opt_out_env"]["xla_cache"]["enabled"] is False
    assert bench["opt_out_env"]["xla_cache"]["runtime_enabled"] is False
    assert bench["opt_out_cli"]["xla_cache"]["enabled"] is False
    assert bench["opt_out_cli"]["xla_cache"]["runtime_enabled"] is False
    assert bench["cold"]["cache_after"]["mode_octal"] == "0o700"
    assert bench["cold"]["cache_after"]["bytes"] > 0
    assert bench["cold"]["cache_after"]["files"] > 0
    assert bench["bit_identical_cold_warm"] is True
    assert bench["bit_identical_cold_opt_out_env"] is True
    assert bench["bit_identical_cold_opt_out_cli"] is True
    assert bench["speedup_wall_cold_over_warm"] > 1.0
    assert bench["speedup_batch_cold_over_warm"] > 1.0
    assert max(bench["max_abs_diff_0519_vs_0520"].values()) < 1e-11


def test_receipt_mechanistic_controls_and_honest_nulls() -> None:
    data = _load_receipt()
    ctrl = data["mechanistic_controls"]

    # Consistent allometry PK mass balance & zero-infusion null
    for exp_key in ("exp_0.25", "exp_0.50"):
        pk = ctrl["pk_mass_conservation_consistent_allometry"][exp_key]
        assert pk["non_conservation_norm_6p6kg"] < 1e-14
        assert pk["non_conservation_norm_13kg"] < 1e-14
        assert pk["cl_ratio_abs_err"] < 1e-12
    pk_np = ctrl["pk_zero_infusion_and_expm_rk4_parity"]
    assert pk_np["zero_infusion_max_abs_c_plasma"] == 0.0
    assert pk_np["zero_infusion_max_abs_c_eff"] == 0.0
    assert pk_np["expm_vs_rk4_dt1s_max_abs_c_eff"] < 1e-6

    # Zero-drug and zero-TC-gain exact null identities
    zn = ctrl["zero_drug_and_tc_null_identity"]
    assert zn["hill_occ_at_ce0_base"] == 0.0
    assert zn["hill_occ_at_ce0_perturbed"] == 0.0
    assert zn["ce0_perturbed_drug_params_max_abs_he"] == 0.0
    assert zn["ce0_perturbed_drug_params_max_abs_qe"] == 0.0
    assert zn["ce0_perturbed_drug_params_max_abs_xtc"] == 0.0
    assert zn["zero_tc_gain_vs_none_ce2_max_abs_he"] == 0.0
    assert zn["zero_tc_gain_vs_none_ce2_max_abs_qe"] == 0.0

    # Honest TC coupling null / tiny contrast findings preserved
    tc = ctrl["tc_coupling_comparison_10seed"]["paired_contrasts"]
    d_none_sw = tc["dynamic_minus_none"]["delta_slow_power"]
    assert d_none_sw["ci95_low"] < 0.0 < d_none_sw["ci95_high"]
    d_dc_tau = tc["dynamic_minus_matched_dc"]["delta_tau_ms"]
    assert d_dc_tau["ci95_low"] < 0.0 < d_dc_tau["ci95_high"]
    d_dc_sw = tc["dynamic_minus_matched_dc"]["delta_slow_power"]
    assert abs(d_dc_sw["mean"]) < 0.01  # <1% of cortical ~0.419 contrast

    # PK/PD AD-vs-FD agreement and FIM rank progression
    pk3 = ctrl["pkpd_ad_vs_fd_and_fim"]["pk_3param_3obs"]
    assert pk3["best_rel_frob_err"] < 1e-8
    assert pk3["fim"]["rank_rel_1e6"] == 3
    assert pk3["fim"]["silent_zero_cols"] == []
    assert math.isfinite(pk3["fim"]["log_det_fim"])

    pd_sweep = ctrl["pkpd_ad_vs_fd_and_fim"]["hill_pd_dose_sweep"]
    assert pd_sweep["null_ce_0"]["fim"]["rank_rel_1e6"] == 0
    assert pd_sweep["null_ce_0"]["fim"]["silent_zero_cols"] == ["ec50_ug_ml", "hill_n"]
    assert pd_sweep["null_ce_0"]["fim"]["condition_number"] is None
    assert pd_sweep["single_ce_2"]["fim"]["rank_rel_1e6"] == 1
    assert pd_sweep["single_ce_2"]["fim"]["condition_number"] is None
    assert pd_sweep["single_ce_2"]["fim"]["log_det_fim"] is None
    assert pd_sweep["two_dose_0p5_5p0"]["fim"]["rank_rel_1e6"] == 2
    assert pd_sweep["three_dose_0p5_2p0_5p0"]["fim"]["rank_rel_1e6"] == 2
    assert (
        pd_sweep["three_dose_0p5_2p0_5p0"]["fim"]["log_det_fim"]
        > pd_sweep["two_dose_0p5_5p0"]["fim"]["log_det_fim"]
    )


def test_live_zero_drug_and_zero_tc_null_identity() -> None:
    """Live jaxfne 0.5.20 check: Ce=0 is invariant to drug params and tc_gain=0 equals none."""
    jax = pytest.importorskip("jax")
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        import numpy as np

        from jomission.propofol_multiscale import (
            default_macaque_params,
            simulate_4region_nmm_with_tc,
        )

        p = default_macaque_params()
        p_pert = dict(p, ec50_ug_ml=4.5, hill_n=3.5, nmm_lambda_max_add=1.2, spm_max_add=5.0)
        ce0 = np.zeros(400, dtype=np.float64)
        r_a = simulate_4region_nmm_with_tc(ce0, p, dt_ms=0.5, tc_mode="dynamic_surrogate", seed=1001)
        r_b = simulate_4region_nmm_with_tc(ce0, p_pert, dt_ms=0.5, tc_mode="dynamic_surrogate", seed=1001)
        assert float(np.max(np.abs(r_a["he"] - r_b["he"]))) == 0.0
        assert float(np.max(np.abs(r_a["q_e"] - r_b["q_e"]))) == 0.0

        p_no_tc = dict(p, tc_to_cort_gain=0.0)
        ce2 = np.full(400, 2.0, dtype=np.float64)
        r_dyn = simulate_4region_nmm_with_tc(ce2, p_no_tc, dt_ms=0.5, tc_mode="dynamic_surrogate", seed=1001)
        r_none = simulate_4region_nmm_with_tc(ce2, p, dt_ms=0.5, tc_mode="none", seed=1001)
        assert float(np.max(np.abs(r_dyn["he"] - r_none["he"]))) == 0.0
        assert float(np.max(np.abs(r_dyn["q_e"] - r_none["q_e"]))) == 0.0
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
