"""Migration and contract tests for jaxfne>=0.5.20 and jomission compile cache helper."""

from __future__ import annotations

import importlib.util
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import jaxfne
import numpy as np
import pytest

from jomission.harness import compile_cache


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", ver.split("+", 1)[0].split("-", 1)[0])
    return tuple(int(p) for p in parts[:3])


@pytest.fixture(autouse=True)
def _clean_compile_cache_state(monkeypatch: pytest.MonkeyPatch) -> None:
    compile_cache.reset_cache_state()
    monkeypatch.delenv(compile_cache.ENABLE_ENV, raising=False)
    monkeypatch.delenv(compile_cache.CACHE_DIR_ENV, raising=False)
    yield
    compile_cache.reset_cache_state()


def test_jaxfne_version_at_least_0520() -> None:
    assert _parse_version_tuple(jaxfne.__version__) >= (0, 5, 20), (
        f"Expected jaxfne >= 0.5.20, got {jaxfne.__version__!r}"
    )
    assert callable(getattr(jaxfne, "enable_compilation_cache", None))


def test_compile_cache_creates_private_dir_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "xla_cache"
    calls: list[Path] = []
    real_enable = jaxfne.enable_compilation_cache

    def spy_enable(path, **kwargs):
        calls.append(Path(path))
        return real_enable(path, **kwargs)

    monkeypatch.setattr(jaxfne, "enable_compilation_cache", spy_enable)

    first = compile_cache.enable_xla_cache(target, max_size_bytes=1024 * 1024)
    assert first["enabled"] is True
    assert first["already_enabled"] is False
    assert first["status"] == "enabled"
    assert Path(first["cache_dir"]) == target.absolute()
    assert target.is_dir()
    if os.name == "posix":
        mode = stat.S_IMODE(os.stat(target).st_mode)
        assert mode == 0o700, f"Expected 0700, got {oct(mode)}"

    second = compile_cache.enable_xla_cache(target, max_size_bytes=1024 * 1024)
    assert second["enabled"] is True
    assert second["already_enabled"] is True
    assert len(calls) == 1

    # Different cache directory re-enables instead of reusing the prior memo.
    other = tmp_path / "xla_cache_2"
    third = compile_cache.enable_xla_cache(other, max_size_bytes=1024 * 1024)
    assert third["enabled"] is True
    assert third["already_enabled"] is False
    assert Path(third["cache_dir"]) == other.absolute()
    assert len(calls) == 2


@pytest.mark.parametrize("flag", ["0", "false", "no", "off", " FALSE "])
def test_compile_cache_opt_out_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    target = tmp_path / "should_not_exist"
    monkeypatch.setenv(compile_cache.ENABLE_ENV, flag)
    res = compile_cache.enable_xla_cache(target)
    assert res["enabled"] is False
    assert res["status"] == "disabled"
    assert res["cache_dir"] is None
    assert not target.exists()


def test_compile_cache_env_override_and_default_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_home))
    default_path = compile_cache.resolve_cache_dir()
    assert default_path == (fake_home / ".cache" / "jaxfne-xla").absolute()

    override = tmp_path / "custom_cache"
    monkeypatch.setenv(compile_cache.CACHE_DIR_ENV, str(override))
    assert compile_cache.resolve_cache_dir() == override.absolute()

    res = compile_cache.enable_xla_cache()
    assert res["enabled"] is True
    assert Path(res["cache_dir"]) == override.absolute()
    assert override.is_dir()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(override).st_mode) == 0o700


def test_compile_cache_graceful_fallback_without_filelock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "no_filelock_cache"
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None):
        if name == "filelock":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    res = compile_cache.enable_xla_cache(target)
    assert res["enabled"] is False
    assert res["status"] == "skipped"
    assert res["reason"] == "filelock_unavailable"
    assert not target.exists()


def test_compile_cache_graceful_fallback_on_unsafe_or_file_path(tmp_path: Path) -> None:
    file_path = tmp_path / "not_a_dir"
    file_path.write_text("x", encoding="utf-8")
    res_file = compile_cache.enable_xla_cache(file_path)
    assert res_file["enabled"] is False
    assert res_file["status"] == "skipped"
    assert res_file["reason"] == "cache_dir_unavailable"

    if os.name == "posix":
        unsafe = tmp_path / "world_writable"
        unsafe.mkdir()
        os.chmod(unsafe, 0o777)
        try:
            res_unsafe = compile_cache.enable_xla_cache(unsafe)
            assert res_unsafe["enabled"] is False
            assert res_unsafe["status"] == "skipped"
            assert res_unsafe["reason"] == "cache_dir_unavailable"
        finally:
            os.chmod(unsafe, 0o700)


def test_runtime_config_scan_unroll_and_edge_delivery() -> None:
    default_rt = jaxfne.RuntimeConfig()
    assert default_rt.scan_unroll == 1
    assert default_rt.edge_delivery == "all_edges"

    event_rt = jaxfne.RuntimeConfig(scan_unroll=4, edge_delivery="event")
    assert event_rt.scan_unroll == 4
    assert event_rt.edge_delivery == "event"

    with pytest.raises(ValueError, match="scan_unroll"):
        jaxfne.RuntimeConfig(scan_unroll=0)
    with pytest.raises(ValueError, match="scan_unroll"):
        jaxfne.RuntimeConfig(scan_unroll=True)
    with pytest.raises(ValueError, match="edge_delivery"):
        jaxfne.RuntimeConfig(edge_delivery="invalid")


def test_smoke_parity_scan_unroll_and_edge_delivery() -> None:
    """Minimal smoke simulation checking parity across scan_unroll and edge_delivery='event'."""
    cfg = jaxfne.suite2_net1_config(seed=0, n=16, duration_ms=20.0, dt_ms=0.5)
    model = jaxfne.construct(cfg)

    sim_ref = jaxfne.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jaxfne.RuntimeConfig(
            backend="cpu",
            recurrent_backend="edge_list",
            edge_delivery="all_edges",
            scan_unroll=1,
            seed=0,
        ),
    )
    sim_event = jaxfne.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jaxfne.RuntimeConfig(
            backend="cpu",
            recurrent_backend="edge_list",
            edge_delivery="event",
            scan_unroll=2,
            seed=0,
        ),
    )

    out_ref = model.simulate(sim_ref)
    out_event = model.simulate(sim_event)

    spk_ref = np.asarray(out_ref.get("spikes"))
    spk_event = np.asarray(out_event.get("spikes"))
    assert spk_ref.shape == spk_event.shape
    assert np.isfinite(spk_ref).all()
    assert np.isfinite(spk_event).all()
    assert np.array_equal(spk_ref, spk_event), (
        f"Mismatch between all_edges/unroll=1 and event/unroll=2: "
        f"diff_count={int(np.sum(spk_ref != spk_event))}"
    )


def _restore_jax_cache_state(prev: dict[str, object]) -> None:
    import jax
    from jax.experimental.compilation_cache import compilation_cache as _jax_cache

    jax.config.update("jax_enable_compilation_cache", bool(prev["jax_enable_compilation_cache"]))
    jax.config.update("jax_compilation_cache_dir", prev["jax_compilation_cache_dir"] or "")
    if prev["jax_compilation_cache_max_size"] is not None:
        jax.config.update("jax_compilation_cache_max_size", prev["jax_compilation_cache_max_size"])
    if prev["jax_persistent_cache_min_compile_time_secs"] is not None:
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs",
            prev["jax_persistent_cache_min_compile_time_secs"],
        )
    _jax_cache.reset_cache()


@pytest.mark.parametrize("flag", ["0", "false", "no", "off", " FALSE "])
def test_import_time_auto_cache_respects_enable_xla_cache_opt_out(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """JOMISSION_ENABLE_XLA_CACHE falsy values must disable import-time auto-cache."""
    env = os.environ.copy()
    env.pop("JOMISSION_JAX_CACHE", None)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    env["JOMISSION_ENABLE_XLA_CACHE"] = flag
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {repo_root!r}); "
        "import jomission, jax; "
        "print(repr(jax.config.jax_compilation_cache_dir))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip().splitlines()[-1]
    assert out in ("None", "''"), (
        f"Expected jax_compilation_cache_dir unset/None for "
        f"JOMISSION_ENABLE_XLA_CACHE={flag!r}, got {out}"
    )


def test_post_activation_opt_out_disables_live_jax_runtime_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setting JOMISSION_ENABLE_XLA_CACHE=0 after activation must disable live JAX config."""
    import jax

    prev_state = compile_cache.get_xla_cache_runtime_state()
    try:
        target = tmp_path / "xla_live"
        enabled = compile_cache.enable_xla_cache(target, max_size_bytes=1024 * 1024)
        assert enabled["enabled"] is True
        assert enabled["runtime_enabled"] is True
        assert enabled["runtime_cache_dir"] == str(target.absolute())
        assert bool(jax.config.jax_enable_compilation_cache) is True
        assert str(jax.config.jax_compilation_cache_dir) == str(target.absolute())

        # Now opt out after activation: live global JAX cache must be turned off.
        monkeypatch.setenv(compile_cache.ENABLE_ENV, "0")
        disabled = compile_cache.enable_xla_cache(target, max_size_bytes=1024 * 1024)
        assert disabled["enabled"] is False
        assert disabled["status"] == "disabled"
        assert disabled["runtime_enabled"] is False
        assert disabled["runtime_cache_dir"] == ""
        assert bool(jax.config.jax_enable_compilation_cache) is False
        assert str(jax.config.jax_compilation_cache_dir or "") == ""

        # Removing opt-out and re-enabling must re-activate (memo was cleared).
        monkeypatch.delenv(compile_cache.ENABLE_ENV, raising=False)
        reenabled = compile_cache.enable_xla_cache(target, max_size_bytes=1024 * 1024)
        assert reenabled["enabled"] is True
        assert reenabled["already_enabled"] is False
        assert reenabled["runtime_enabled"] is True
        assert bool(jax.config.jax_enable_compilation_cache) is True
    finally:
        _restore_jax_cache_state(prev_state)


def test_disable_xla_cache_and_runtime_state_inspector(tmp_path: Path) -> None:
    """disable_xla_cache clears live JAX state and get_xla_cache_runtime_state reflects it."""
    import jax

    prev_state = compile_cache.get_xla_cache_runtime_state()
    try:
        target = tmp_path / "xla_disable"
        compile_cache.enable_xla_cache(target, max_size_bytes=1024 * 1024)
        active = compile_cache.get_xla_cache_runtime_state()
        assert active["jax_enable_compilation_cache"] is True
        assert active["jax_compilation_cache_dir"] == str(target.absolute())

        res = compile_cache.disable_xla_cache(reason="test_shutdown")
        assert res["enabled"] is False
        assert res["status"] == "disabled"
        assert res["reason"] == "test_shutdown"
        assert res["runtime_enabled"] is False
        assert res["runtime_cache_dir"] == ""
        after = compile_cache.get_xla_cache_runtime_state()
        assert after["jax_enable_compilation_cache"] is False
        assert after["jax_compilation_cache_dir"] == ""
        assert bool(jax.config.jax_enable_compilation_cache) is False
    finally:
        _restore_jax_cache_state(prev_state)
