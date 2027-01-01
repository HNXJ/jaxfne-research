"""Regression tests for Fixation-OGLO XLA cache wiring and jaxfne 0.5.20 controls."""

from __future__ import annotations

import importlib.util
import json
import math
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "works" / "fixation-oglo" / "info" / "reproduce_fixation_oglo_10seeds_0519.py"
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "fixation_oglo_0520_xla_cache_check_v1.json"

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
    spec = importlib.util.spec_from_file_location("reproduce_fixation_oglo_10seeds_0519", RUNNER)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)
    return runner_mod


def test_fixation_oglo_runner_wires_compile_cache_and_respects_opt_out(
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


def test_fixation_oglo_runner_seed_and_smoke_guards() -> None:
    """Default 10-seed requirement and locked/confirmation seed bans remain fail-closed."""
    runner_mod = _load_runner_module()
    with pytest.raises(ValueError, match="at least 10 seeds"):
        runner_mod._validate_disjoint_seeds([1001, 1002])
    with pytest.raises(ValueError, match="Duplicate seeds"):
        runner_mod._validate_disjoint_seeds([1001, 1001], min_seeds=1)
    for forbidden in (
        int(runner_mod.OGLO_CONF_SEEDS_8[0]),
        int(runner_mod.OGLO5_CONF_SEEDS_8[0]),
        int(runner_mod.OGLO_7AREA_DEV_8[0]),
    ):
        with pytest.raises(ValueError, match="Forbidden reserved/dev/conf/spec seeds"):
            runner_mod._validate_disjoint_seeds([forbidden], min_seeds=1)
    with pytest.raises(ValueError, match="explicit --out"):
        runner_mod.main(["--smoke", "--seeds", "1001,1002", "--no-xla-cache"])


def test_fixation_oglo_receipt_xla_cache_and_bit_identity() -> None:
    data = _load_receipt()
    assert data["schema"] == "fixation_oglo_0520_xla_cache_check_v1"
    assert data["work"] == "fixation-oglo"
    assert data["arm"] == "A7_S6F_A3_SOA1200"
    assert data["runner"] == "works/fixation-oglo/info/reproduce_fixation_oglo_10seeds_0519.py"
    assert data["runner_sha256_pre_edit"] != data["runner_sha256_post_edit"]
    assert len(data["runner_sha256_pre_edit"]) == 64
    assert len(data["runner_sha256_post_edit"]) == 64
    assert data["jaxfne_version"] == "0.5.20"
    assert data["jax_backend"] == "cpu"
    assert data["seeds"] == [1001, 1002]
    assert data["empirical_omission_data_accessed"] is False
    assert data["use_is_stim_flag"] is False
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
        assert len(diffs) == 22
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


def test_fixation_oglo_receipt_0519_vs_0520_comparison() -> None:
    data = _load_receipt()
    repro = data["reproducibility_0520"]
    assert repro["all_finite"] is True
    assert repro["passed"] is True
    assert repro["repeat_run_check"]["passed"] is True
    assert repro["repeat_run_check"]["max_rel_diff"] == 0.0

    cmp = data["comparison_0519_vs_0520"]
    assert cmp["historical_jaxfne_version"] == "0.5.19"
    assert len(cmp["repeat_run_seed_1001_abs_diff"]) == 10
    assert all(math.isfinite(v) and v >= 0.0 for v in cmp["repeat_run_seed_1001_abs_diff"].values())
    assert math.isfinite(cmp["repeat_run_seed_1001_max_abs_diff"])
    assert cmp["repeat_run_seed_1001_max_abs_diff"] <= 1e-5
    assert cmp["per_seed_batch2_vs_batch10_max_abs_diff"] <= 1e-5
    assert set(cmp["per_seed_batch2_vs_batch10_abs_diff"].keys()) == {"1001", "1002"}
