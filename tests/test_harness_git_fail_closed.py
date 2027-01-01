"""Unit tests for fail-closed git subprocess handling in jomission.harness."""

from __future__ import annotations

import atexit
import subprocess
from types import SimpleNamespace

import pytest

from jomission.harness import gates, operation
from jomission.harness import validate as v


def test_gate_blob_returns_exact_sha_on_real_file():
    path = gates.GATE_DIR / "v2_local_operation.json"
    expected = subprocess.run(
        ["git", "hash-object", str(path)], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert len(expected) == 40
    assert operation.gate_blob("v2_local_operation") == expected


def test_gate_blob_raises_on_nonzero_returncode(monkeypatch):
    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=128, stdout="", stderr="fatal: not a git repository")

    monkeypatch.setattr(operation.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"v2_local_operation\.json") as excinfo:
        operation.gate_blob("v2_local_operation")
    msg = str(excinfo.value)
    assert "128" in msg
    assert "fatal: not a git repository" in msg


def test_gate_blob_raises_on_empty_stdout(monkeypatch):
    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout="   \n", stderr="")

    monkeypatch.setattr(operation.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"returncode=0"):
        operation.gate_blob("v2_local_operation")


def test_validate_sealed_registry_raises_on_cat_file_failure(monkeypatch):
    reg = v.load("manifests/sealed_artifacts.json")

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["git", "cat-file"]:
            return SimpleNamespace(returncode=128, stdout="", stderr="fatal: cat-file boom")
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(v.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"cat-file") as excinfo:
        v.validate_sealed_registry(reg)
    msg = str(excinfo.value)
    assert "128" in msg
    assert "fatal: cat-file boom" in msg


def test_validate_sealed_registry_raises_on_hash_object_failure(monkeypatch):
    reg = v.load("manifests/sealed_artifacts.json")
    arts = reg["artifacts"]
    good_batch = "\n".join(e["blob"] for e in arts) + "\n"

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["git", "cat-file"]:
            return SimpleNamespace(returncode=0, stdout=good_batch, stderr="")
        if cmd[:2] == ["git", "hash-object"]:
            return SimpleNamespace(returncode=129, stdout="", stderr="fatal: hash-object boom")
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(v.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"hash-object") as excinfo:
        v.validate_sealed_registry(reg)
    msg = str(excinfo.value)
    assert "129" in msg
    assert "fatal: hash-object boom" in msg


def test_object_checker_cache_is_bounded_and_closes_cleanly():
    params = v._object_checker.cache_parameters()
    assert params["maxsize"] is not None and params["maxsize"] <= 8

    # Ensure cleanup helper exists and is functional.
    proc = v._object_checker(v.ROOT)
    assert v.commit_exists("HEAD")
    v._close_object_checkers()
    assert proc.poll() is not None
    assert proc.stdin.closed
    assert proc.stdout.closed
    assert v._object_checker.cache_info().currsize == 0

    # Verify reopening works after cleanup, and leave cache closed.
    assert v.commit_exists("HEAD")
    v._close_object_checkers()


def test_validate_registers_atexit_cleanup(monkeypatch):
    import importlib

    registered = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **kw: registered.append(fn) or fn)
    importlib.reload(v)
    try:
        assert v._close_object_checkers in registered
    finally:
        v._close_object_checkers()
