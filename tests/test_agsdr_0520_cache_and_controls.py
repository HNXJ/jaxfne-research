"""Regression tests for AGSDR XLA cache wiring and jaxfne 0.5.20 controls."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "agsdr_jcl1c_rerun.py"
REPRO = ROOT / "works" / "agsdr" / "info" / "reproduce_agsdr_10seeds_0519.py"
RECEIPT = ROOT / "works" / "agsdr" / "data" / "agsdr_0520_xla_cache_and_control_check_v1.json"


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
    """Runner must expose opt-out flags, fix REPO_ROOT import, and honor JOMISSION_ENABLE_XLA_CACHE=0."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("agsdr_jcl1c_rerun", RUNNER)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)

    cli_summary = runner_mod._configure_xla_cache(no_xla_cache=True, xla_cache_dir=str(tmp_path / "cli_cache"))
    assert cli_summary == {
        "enabled": False,
        "already_enabled": False,
        "status": "disabled",
        "runtime_enabled": False,
        "has_cache_dir": False,
        "reason": "cli_no_xla_cache",
    }

    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    env_summary = runner_mod._configure_xla_cache(no_xla_cache=False, xla_cache_dir=str(tmp_path / "env_cache"))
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
    assert data["schema"] == "agsdr_0520_xla_cache_and_control_check_v1"
    assert data["work"] == "agsdr"
    assert data["runner"] == "scripts/agsdr_jcl1c_rerun.py"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["jaxfne_0519_version"] == "0.5.19"
    assert data["jax_backend"] == "cpu"
    assert data["empirical_omission_data_accessed"] is False

    bench = data["xla_cache_benchmark"]
    assert bench["cold"]["xla_cache"]["enabled"] is True
    assert bench["cold"]["xla_cache"]["runtime_enabled"] is True
    assert bench["warm"]["xla_cache"]["enabled"] is True
    assert bench["warm"]["xla_cache"]["runtime_enabled"] is True
    assert bench["opt_out_env"]["xla_cache"]["enabled"] is False
    assert bench["opt_out_env"]["xla_cache"]["runtime_enabled"] is False
    assert bench["opt_out_env"]["xla_cache"]["status"] == "disabled"
    assert bench["opt_out_env"]["xla_cache"]["has_cache_dir"] is False
    assert bench["opt_out_env"]["xla_cache"]["reason"] == "JOMISSION_ENABLE_XLA_CACHE=0"
    assert bench["opt_out_cli"]["xla_cache"]["enabled"] is False
    assert bench["opt_out_cli"]["xla_cache"]["runtime_enabled"] is False
    assert bench["opt_out_cli"]["xla_cache"]["status"] == "disabled"
    assert bench["opt_out_cli"]["xla_cache"]["has_cache_dir"] is False
    assert bench["opt_out_cli"]["xla_cache"]["reason"] == "cli_no_xla_cache"
    assert bench["cold"]["cache_after"]["mode_octal"] == "0o700"
    assert bench["cold"]["cache_after"]["bytes"] > 0
    assert bench["cold"]["cache_after"]["files"] > 0
    assert bench["warm"]["cache_after"]["mode_octal"] == "0o700"
    assert bench["warm"]["cache_after"]["bytes"] > 0
    assert bench["warm"]["cache_after"]["files"] > 0
    assert bench["opt_out_env"]["cache_after"]["exists"] is False
    assert bench["opt_out_env"]["cache_after"]["bytes"] == 0
    assert bench["opt_out_cli"]["cache_after"]["exists"] is False
    assert bench["opt_out_cli"]["cache_after"]["bytes"] == 0
    assert bench["cold"]["stderr_warning_count"] == 0
    assert bench["warm"]["stderr_warning_count"] == 0
    assert bench["bit_identical_cold_warm"] is True
    assert bench["bit_identical_cold_opt_out_env"] is True
    assert bench["bit_identical_cold_opt_out_cli"] is True
    assert max(bench["max_abs_diff_cold_warm"].values()) == 0.0
    assert max(bench["max_abs_diff_cold_opt_out_env"].values()) == 0.0
    assert max(bench["max_abs_diff_cold_opt_out_cli"].values()) == 0.0
    assert bench["speedup_wall_cold_over_warm"] > 1.0
    assert bench["speedup_batch_cold_over_warm"] > 1.0
    assert bench["speedup_first_sim_cold_over_warm"] > 1.0
    assert bench["cold"]["repeat_elapsed_s"] > 0.0
    assert bench["warm"]["repeat_elapsed_s"] > 0.0
    assert "shared multi-session CPU host" in bench["timing_note"]
    assert "repeat_elapsed_s" in bench["timing_note"]


def test_receipt_jcl1c_controls_parity_and_honest_historical_drift() -> None:
    data = _load_receipt()
    jc = data["jcl1c_controls_and_parity"]
    assert jc["control_1_determinism_identical"] is True
    assert jc["control_2_zero_perturbation_identical"] is True
    assert all(jc["target_only_check"].values()) is True
    # Technical target-only precondition (scripts/agsdr_jcl1c_rerun.py:169), not a scientific verdict.
    target_only_ok = jc["pass"]
    assert target_only_ok is bool(all(jc["target_only_check"].values()))
    assert target_only_ok is True

    # 0.5.19 -> 0.5.20 CPU parity is bit-identical
    assert jc["bit_identical_0519_vs_0520_cpu"] is True
    assert max(jc["max_abs_diff_0519_vs_0520_cpu"].values()) == 0.0

    # Historical November 2026 (2026-11-04, commit 6dfaa01e) drift predates 0.5.19 and is preserved honestly
    assert "2026-11-04, commit 6dfaa01e" in jc["historical_drift_note"]
    hist_diff = jc["max_abs_diff_historical_vs_0520_cpu"]
    assert hist_diff["J_CL1C"] > 0.1
    assert hist_diff["baseline_rate_VIP"] > 50.0


def test_pure_numpy_reproducer_honesty_and_live_identity_controls() -> None:
    from jomission.agsdr_theory import NestedOptimizer, alpha_mse_opt, combined_mse

    assert REPRO.exists()
    data = _load_receipt()
    np_rep = data["pure_numpy_reproducer"]
    assert np_rep["runner"] == "works/agsdr/info/reproduce_agsdr_10seeds_0519.py"
    assert np_rep["xla_cache_applicable"] is False
    assert np_rep["cache_probe"]["exists"] is False
    assert np_rep["cache_probe"]["bytes"] == 0
    assert np_rep["cache_probe"]["files"] == 0
    assert np_rep["bit_identical_scientific_fields_0519_vs_0520"] is True
    assert np_rep["max_abs_diff_0519_vs_0520"] == 0.0
    assert np_rep["repeat_check_passed"] is True
    assert np_rep["controls"]["alpha_1_sgd_max_abs_diff_vs_supervised"] == 0.0
    assert np_rep["controls"]["alpha_1_adam_max_abs_diff_vs_supervised"] == 0.0
    assert np_rep["controls"]["alpha_0_sgd_max_abs_diff_vs_unsupervised"] == 0.0
    assert np_rep["controls"]["alpha_mse_opt_grid_abs_err"] < 1e-4

    # Live identity check on NestedOptimizer
    rng = np.random.default_rng(1001)
    dim = 16
    w0 = np.ones(dim, dtype=np.float64) * 1.5
    s_t = rng.normal(0.0, 1.0, size=dim)
    r_t = rng.normal(3.0, 2.0, size=dim)
    for opt_name in ("sgd", "adam"):
        ref = NestedOptimizer(opt_name, (dim,), lr=0.05).step(w0.copy(), s_t, np.zeros_like(s_t), 1.0)
        mix = NestedOptimizer(opt_name, (dim,), lr=0.05).step(w0.copy(), s_t, r_t, 1.0)
        assert np.array_equal(ref, mix)
    a_opt = float(alpha_mse_opt(0.60, 0.50, 0.25, 0.0))
    assert combined_mse(a_opt, 0.60, 0.50, 0.25, 0.0) < combined_mse(1.0, 0.60, 0.50, 0.25, 0.0)
