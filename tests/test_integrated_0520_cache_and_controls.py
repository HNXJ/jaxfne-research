"""Regression tests for integrated XLA cache wiring and 0.5.20 mechanistic controls."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "works" / "integrated" / "info" / "reproduce_integrated_10seeds_0519.py"
RECEIPT = (
    ROOT / "works" / "integrated" / "data" / "integrated_0520_xla_cache_and_control_check_v1.json"
)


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
    """Runner helper must return path-free disabled dicts for CLI and env opt-out."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("reproduce_integrated_10seeds_0519", RUNNER)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)

    cli_summary = runner_mod._configure_xla_cache(
        no_xla_cache=True, xla_cache_dir=tmp_path / "cli_cache"
    )
    assert cli_summary == {
        "enabled": False,
        "already_enabled": False,
        "status": "disabled",
        "runtime_enabled": False,
        "has_cache_dir": False,
        "reason": "cli_no_xla_cache",
    }

    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    env_summary = runner_mod._configure_xla_cache(
        no_xla_cache=False, xla_cache_dir=tmp_path / "env_cache"
    )
    assert env_summary == {
        "enabled": False,
        "already_enabled": False,
        "status": "disabled",
        "runtime_enabled": False,
        "has_cache_dir": False,
        "reason": "JOMISSION_ENABLE_XLA_CACHE=0",
    }


def test_receipt_xla_cache_and_bit_identity() -> None:
    data = _load_receipt()
    assert data["schema"] == "integrated_0520_xla_cache_and_control_check_v1"
    assert data["work"] == "integrated"
    assert data["module"] == "jomission.integrated.dendritic_pharmacology_v4"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["platform"] == "cpu"
    assert data["empirical_omission_data_accessed"] is False
    assert data["all_finite_0520"] is True
    assert data["passed_0520"] is True
    assert len(data["checks_0520"]) == 10
    assert all(data["checks_0520"].values())
    assert data["repeat_run_check_0520"]["passed"] is True
    assert data["repeat_run_check_0520"]["max_rel_diff"] == 0.0

    bench = data["xla_cache_benchmark"]
    for mode in ("cold", "warm"):
        xc = bench[mode]["xla_cache"]
        assert xc["enabled"] is True
        assert xc["already_enabled"] is False
        assert xc["status"] == "enabled"
        assert xc["runtime_enabled"] is True
        assert xc["has_cache_dir"] is True
        assert "cache_dir" not in xc
        assert "runtime_cache_dir" not in xc
        ca = bench[mode]["cache_after"]
        assert ca["exists"] is True
        assert ca["mode_octal"] == "0o700"
        assert ca["bytes"] > 0
        assert ca["files"] > 0
    expected_reasons = {
        "opt_out_env": "JOMISSION_ENABLE_XLA_CACHE=0",
        "opt_out_cli": "cli_no_xla_cache",
    }
    for mode, expected_reason in expected_reasons.items():
        xc = bench[mode]["xla_cache"]
        assert xc["enabled"] is False
        assert xc["already_enabled"] is False
        assert xc["status"] == "disabled"
        assert xc["runtime_enabled"] is False
        assert xc["has_cache_dir"] is False
        assert xc["reason"] == expected_reason
        assert "cache_dir" not in xc
        assert "runtime_cache_dir" not in xc
        assert "not separately captured" in bench[mode]["cache_after_note"]

    assert bench["cold"]["cache_after"] == bench["warm"]["cache_after"]
    assert bench["bit_identical_cold_warm"] is True
    assert bench["bit_identical_cold_opt_out_env"] is True
    assert bench["bit_identical_cold_opt_out_cli"] is True
    assert bench["bit_identical_0519_vs_0520"] is True
    assert max(bench["max_abs_diff_cold_vs_warm"].values()) == 0.0
    assert max(bench["max_abs_diff_cold_vs_opt_out_env"].values()) == 0.0
    assert max(bench["max_abs_diff_cold_vs_opt_out_cli"].values()) == 0.0
    assert max(bench["max_abs_diff_0519_vs_0520"].values()) == 0.0
    assert math.isfinite(bench["speedup_wall_cold_over_warm"]) and bench["speedup_wall_cold_over_warm"] > 1.0
    assert math.isfinite(bench["speedup_batch_cold_over_warm"]) and bench["speedup_batch_cold_over_warm"] > 1.0
    assert "JOMISSION_JAX_CACHE=0" in bench["timing_note"]
    assert "repeat_elapsed_s" in bench["timing_note"]
    assert "shared-host CPU contention" in bench["timing_note"]


def test_receipt_mechanistic_controls_and_honest_uncertainty() -> None:
    data = _load_receipt()
    ctrl = data["mechanistic_controls"]

    zero14 = ctrl["zero_dose_14_receptors_identity"]
    assert zero14["count"] == 14
    assert zero14["all_exact_zero"] is True
    assert len(zero14["deltas"]) == 14
    assert all(v == 0.0 for v in zero14["deltas"].values())

    zero_sim = ctrl["zero_dose_simulation_identity_seed_1001"]
    expected_sim_keys = {
        "max_abs_diff_r_e",
        "max_abs_diff_r_pv",
        "max_abs_diff_v_d_mV",
        "max_abs_diff_v_s_mV",
        "max_abs_diff_i_ax_cell_nA",
    }
    for name in ("serotonin_5ht2a_0", "serotonin_5ht1a_0", "propofol_v2_0"):
        assert set(zero_sim[name].keys()) == expected_sim_keys
        assert all(v == 0.0 for v in zero_sim[name].values())

    rad = ctrl["radial_meg_nullity_and_eeg_sensitivity"]
    assert rad["radial_nullity_passed"] is True
    assert rad["eeg_sensitivity_passed"] is True
    assert rad["tangential_meg_sensitivity_passed"] is True
    assert rad["max_abs_meg_radial_T_per_Am"] < 1e-15

    assert ctrl["kirchhoff_conservation_10seed"]["passed"] is True
    assert ctrl["kirchhoff_conservation_10seed"]["max_kirchhoff_error_nA"] < 1e-12

    nc = ctrl["non_collinear_csd_10seed"]
    assert nc["n_condition_seeds"] == 40
    assert nc["all_c2s_finite"] is True
    assert nc["all_shapes_ok"] is True
    assert nc["passed"] is True
    assert nc["std_active_contacts_min"] > 1e-3

    # Honest uncertainty preserved for 5-HT1A dipole ratio CI spanning 1.0
    unc = ctrl["honest_uncertainty_summary"]
    lo, hi = unc["5ht1a_dipole_ratio_ci95"]
    assert lo < 1.0 < hi


def test_live_zero_dose_simulation_identity() -> None:
    """Live jaxfne 0.5.20 check: dose 0.0 receptor constructors match Baseline exactly."""
    jax = pytest.importorskip("jax")
    import numpy as np

    from jomission.integrated.dendritic_laminar_circuit import DendriticLaminarConfig
    from jomission.integrated.dendritic_pharmacology_v4 import _simulate_single_seed_v4
    from jomission.integrated.receptors_v3 import (
        ExtendedReceptorModulation,
        propofol_v2,
        serotonin_5ht1a_modulation,
        serotonin_5ht2a_modulation,
        verify_all_14_zero_dose_identity,
    )

    zero14 = verify_all_14_zero_dose_identity()
    assert zero14["count"] == 14
    assert zero14["all_exact_zero"] is True

    cfg = DendriticLaminarConfig(duration_ms=200.0, warmup_ms=40.0)
    key = jax.random.PRNGKey(1001)
    base = _simulate_single_seed_v4(key, cfg, ExtendedReceptorModulation.identity("Baseline"))
    for mod in (
        serotonin_5ht2a_modulation(0.0, label="5ht2a_0"),
        serotonin_5ht1a_modulation(0.0, label="5ht1a_0"),
        propofol_v2(0.0, label="propofol_0"),
    ):
        alt = _simulate_single_seed_v4(key, cfg, mod)
        for field in ("r_e", "r_pv", "v_d_mV", "v_s_mV", "i_ax_cell_nA"):
            assert float(np.max(np.abs(np.asarray(base[field]) - np.asarray(alt[field])))) == 0.0
