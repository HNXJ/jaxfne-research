"""Regression tests for AGSDR-P5b XLA cache wiring and jaxfne 0.5.20 controls."""

from __future__ import annotations

import importlib.util
import json
import math
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_agsdr_p5b_endogenous_ei.py"
RECEIPT = ROOT / "works" / "agsdr" / "data" / "agsdr_p5b_0520_xla_cache_check_v1.json"

_ENABLED_KEYS = frozenset(
    {"enabled", "already_enabled", "status", "runtime_enabled", "has_cache_dir"}
)
_DISABLED_KEYS = _ENABLED_KEYS | {"reason"}


def _reject_non_rfc8259(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant disallowed: {token}")


def _load_receipt() -> dict:
    assert RECEIPT.exists(), f"Missing receipt: {RECEIPT}"
    raw = RECEIPT.read_text(encoding="utf-8")
    low = raw.lower()
    for banned in ("/home/", "/mnt/", "hamed", "hamm"):
        assert banned not in low, f"Privacy leak token {banned!r} found in {RECEIPT}"
    return json.loads(raw, parse_constant=_reject_non_rfc8259)


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("run_agsdr_p5b_endogenous_ei", RUNNER)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)
    return runner_mod


def test_p5b_runner_wires_compile_cache_and_respects_opt_out(
    monkeypatch, tmp_path: Path
) -> None:
    """Runner helper must return exact path-free dicts for CLI, env opt-out, and opt-in."""
    from jomission.harness.compile_cache import disable_xla_cache

    runner_mod = _load_runner_module()
    try:
        cli_dir = tmp_path / "cli_cache"
        cli_summary = runner_mod._configure_xla_cache(
            no_xla_cache=True, xla_cache_dir=cli_dir
        )
        assert set(cli_summary.keys()) == _DISABLED_KEYS
        assert cli_summary == {
            "enabled": False,
            "already_enabled": False,
            "status": "disabled",
            "runtime_enabled": False,
            "has_cache_dir": False,
            "reason": "cli_no_xla_cache",
        }
        assert not cli_dir.exists()

        env_dir = tmp_path / "env_cache"
        monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
        env_summary = runner_mod._configure_xla_cache(
            no_xla_cache=False, xla_cache_dir=env_dir
        )
        assert set(env_summary.keys()) == _DISABLED_KEYS
        assert env_summary == {
            "enabled": False,
            "already_enabled": False,
            "status": "disabled",
            "runtime_enabled": False,
            "has_cache_dir": False,
            "reason": "JOMISSION_ENABLE_XLA_CACHE=0",
        }
        assert not env_dir.exists()

        monkeypatch.delenv("JOMISSION_ENABLE_XLA_CACHE", raising=False)
        en_dir = tmp_path / "enabled_cache"
        en_summary = runner_mod._configure_xla_cache(
            no_xla_cache=False, xla_cache_dir=en_dir
        )
        if en_summary["enabled"]:
            assert set(en_summary.keys()) == _ENABLED_KEYS
            assert en_summary == {
                "enabled": True,
                "already_enabled": False,
                "status": "enabled",
                "runtime_enabled": True,
                "has_cache_dir": True,
            }
            assert en_dir.exists()
            assert oct(stat.S_IMODE(en_dir.stat().st_mode)) == "0o700"
        else:
            assert en_summary["status"] == "skipped"
            assert "reason" in en_summary
    finally:
        disable_xla_cache(reason="test_cleanup")


def test_p5b_full_run_requires_optax_explicitly(monkeypatch, tmp_path: Path) -> None:
    """When optax is absent, full non-smoke run fails fast with a clear RuntimeError."""
    from jomission.harness.compile_cache import disable_xla_cache

    runner_mod = _load_runner_module()
    monkeypatch.setattr(runner_mod, "optax", None)
    try:
        with pytest.raises(RuntimeError, match="optax is required"):
            runner_mod.main(["--no-xla-cache", "--xla-cache-dir", str(tmp_path / "unused")])
    finally:
        disable_xla_cache(reason="test_cleanup")


def test_p5b_receipt_xla_cache_and_bit_identity() -> None:
    data = _load_receipt()
    assert data["schema"] == "agsdr_p5b_0520_xla_cache_check_v1"
    assert data["work"] == "agsdr"
    assert data["runner"] == "scripts/run_agsdr_p5b_endogenous_ei.py"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["jax_backend"] == "cpu"
    assert data["optax_installed_in_0520_venv"] is False
    assert data["seed"] == 7001
    assert data["empirical_omission_data_accessed"] is False
    assert data["temp_cache_cleaned_up"] is True

    bench = data["xla_cache_benchmark"]
    for mode in ("cold", "warm"):
        xc = bench[mode]["xla_cache"]
        assert set(xc.keys()) == _ENABLED_KEYS
        assert xc == {
            "enabled": True,
            "already_enabled": False,
            "status": "enabled",
            "runtime_enabled": True,
            "has_cache_dir": True,
        }
        ca = bench[mode]["cache_after"]
        assert ca["exists"] is True
        assert ca["mode_octal"] == "0o700"
        assert ca["bytes"] > 0
        assert ca["files"] > 0
        assert bench[mode]["stderr_warning_count"] == 0
        assert bench[mode]["repeat_elapsed_s"] > 0.0

    for mode, expected_reason in (
        ("opt_out_env", "JOMISSION_ENABLE_XLA_CACHE=0"),
        ("opt_out_cli", "cli_no_xla_cache"),
    ):
        xc = bench[mode]["xla_cache"]
        assert set(xc.keys()) == _DISABLED_KEYS
        assert xc == {
            "enabled": False,
            "already_enabled": False,
            "status": "disabled",
            "runtime_enabled": False,
            "has_cache_dir": False,
            "reason": expected_reason,
        }
        assert bench[mode]["cache_after"] == {
            "exists": False,
            "bytes": 0,
            "files": 0,
            "mode_octal": None,
        }
        assert bench[mode]["stderr_warning_count"] == 0
        assert bench[mode]["repeat_elapsed_s"] > 0.0

    assert bench["cold"]["cache_after"] == bench["warm"]["cache_after"]
    assert bench["bit_identical_cold_warm"] is True
    assert bench["bit_identical_cold_opt_out_env"] is True
    assert bench["bit_identical_cold_opt_out_cli"] is True
    for diff_key in (
        "max_abs_diff_cold_warm",
        "max_abs_diff_cold_opt_out_env",
        "max_abs_diff_cold_opt_out_cli",
    ):
        diffs = bench[diff_key]
        assert len(diffs) == 12
        assert all(v == 0.0 for v in diffs.values())

    for sp_key in (
        "speedup_wall_cold_over_warm",
        "speedup_batch_cold_over_warm",
        "speedup_first_sim_cold_over_warm",
    ):
        val = bench[sp_key]
        assert math.isfinite(val) and val > 1.0

    note = bench["timing_note"]
    assert "JOMISSION_JAX_CACHE=0" in note
    assert "repeat_elapsed_s" in note
    assert "shared multi-session CPU host" in note


def test_p5b_receipt_regime_controls() -> None:
    data = _load_receipt()
    ctrl = data["regime_controls_seed_7001"]
    assert ctrl["ping_plv_gt_ai_plv"] is True
    assert ctrl["ping_psd_peak_gt_5"] is True
    assert ctrl["repeat_ping_identical"] is True
    assert ctrl["ping"]["plv_r"] > ctrl["ai"]["plv_r"]
    assert ctrl["ping"]["peak_to_median_psd"] > 5.0
    diffs = ctrl["repeat_ping_max_abs_diff_cold"]
    assert len(diffs) == 11
    assert all(v == 0.0 for v in diffs.values())
