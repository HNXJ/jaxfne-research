"""Venv binding (jomission/harness/envbind.py): the pure rules, bind() against a fake interpreter, and bind() on the
interpreter that runs the tests when that interpreter imports this checkout's jomission.

A fake venv is a shell script that prints a canned probe, so the refusal paths need no jax. Nothing is written into
the checkout: bindings and pointers go to tmp_path.
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from jomission.harness import envbind

REPO = Path(__file__).resolve().parents[1]
OWN = REPO / "jomission" / "__init__.py"
VERS = {"jax": "0.10.2", "jaxlib": "0.10.2", "numpy": "2.5.5", "scipy": "1.18.1", "jaxfne": "0.5.8"}
BOUND_PY = "3.14.0"
REF = json.loads((REPO / envbind.REFERENCE).read_text(encoding="utf-8"))
REF_SHA = REF["digest"]


def current(versions=None, jaxfne_sha=REF_SHA, python=BOUND_PY, jomission_file=OWN):
    return {"python": python, "versions": dict(versions or VERS), "jaxfne_sha256": jaxfne_sha,
            "jomission_file": str(jomission_file)}


def bound_record(checkout, versions=None, jaxfne_sha=REF_SHA, python=BOUND_PY, adopted=True,
                 created="2026-12-05T00:00:00Z"):
    v = dict(versions or VERS)
    return {"schema": envbind.SCHEMA, "checkout": str(checkout), "python": python, "versions": v,
            "jaxfne_sha256": jaxfne_sha, "fingerprint": envbind.fingerprint(v), "adopted": adopted,
            "created": created}


def write_binding(venv, rec):
    venv.mkdir(parents=True, exist_ok=True)
    (venv / envbind.BINDING).write_text(json.dumps(rec), encoding="utf-8")


def fake_venv(root, *, jomission_file, versions=None, jaxfne_sha=REF_SHA, python=BOUND_PY, rel="bin/python"):
    """A venv whose interpreter (at `rel`) prints a canned probe; envbind.probe passes `-c PROBE`, which is ignored."""
    venv = root / "venv"
    py = venv / rel
    py.parent.mkdir(parents=True, exist_ok=True)
    canned = venv / "probe.json"
    canned.write_text(json.dumps({"python": python, "prefix": str(venv), "versions": dict(versions or VERS),
                                  "jaxfne_sha256": jaxfne_sha, "jomission_file": str(jomission_file)}),
                      encoding="utf-8")
    py.write_text(f"#!/bin/sh\ncat '{canned}'\n", encoding="utf-8")
    py.chmod(0o755)
    return venv


def checkout_at(root):
    ck = root / "ck"
    (ck / "jomission").mkdir(parents=True)
    return ck


def real_probe():
    """This interpreter's probe when it is a venv that imports this checkout's jomission, else None."""
    if sys.prefix == sys.base_prefix:
        return None
    try:
        probed = envbind.probe(Path(sys.executable))
    except RuntimeError:
        return None
    return probed if probed["jomission_file"] == str(OWN) else None


REAL_PROBE = real_probe()
REAL = pytest.mark.skipif(REAL_PROBE is None,
                          reason="sys.prefix is not a venv that imports this checkout's jomission")


@contextlib.contextmanager
def running(argv, **kw):
    proc = subprocess.Popen(argv, **kw)
    try:
        time.sleep(0.2)
        yield proc.pid
    finally:
        proc.kill()
        proc.wait()


def wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def dynload_module():
    """A compiled extension module of the base interpreter that is not built in: (path, name), or None. A venv's
    sysconfig points at the venv's own lib, so the base prefix is named directly."""
    d = Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "lib-dynload"
    if not d.is_dir():
        return None
    for so in sorted(d.glob("*.so"), key=lambda p: p.stat().st_size):
        name = so.name.split(".")[0]
        if name not in sys.builtin_module_names:
            return so, name
    return None


# --- fingerprint and differences ---------------------------------------------------------------------------

def test_fingerprint_is_order_free_and_sensitive_to_each_version():
    base = envbind.fingerprint(VERS)
    assert base == envbind.fingerprint(dict(reversed(list(VERS.items()))))
    for name in envbind.PACKAGES:
        assert envbind.fingerprint(dict(VERS, **{name: "9.9.9"})) != base, name
    assert envbind.fingerprint({k: v for k, v in VERS.items() if k != "scipy"}) != base


def test_differences_agree_when_nothing_moved():
    assert envbind.differences(bound_record("/x"), current()) == []


def test_differences_name_a_moved_package_and_a_changed_jaxfne_source():
    moved = envbind.differences(bound_record("/x"), current(dict(VERS, jax="0.11.0")))
    assert any(d.startswith("jax 0.10.2 bound, 0.11.0 running") for d in moved)
    src = envbind.differences(bound_record("/x"), current(jaxfne_sha="b" * 64))
    assert src == ["jaxfne sources differ from the binding"]


def test_differences_name_a_python_change():
    diffs = envbind.differences(bound_record("/x"), current(python="3.15.0"))
    assert diffs == ["python 3.14.0 bound, 3.15.0 running"]


def test_differences_catch_a_binding_whose_fingerprint_does_not_match_its_versions():
    rec = bound_record("/x")
    rec["fingerprint"] = "0" * 64
    assert "binding fingerprint does not match its own versions" in envbind.differences(rec, current())


def test_micro_release_is_micro_only_and_a_minor_change_is_not():
    assert envbind.micro_only("3.14.4", "3.14.5")
    assert not envbind.micro_only("3.14.4", "3.15.0")
    assert not envbind.micro_only("3.14.4", "3.14.4")


# --- binding_rows: the truth table for project_check -----------------------------------------------------

def binding_only(rows):
    """The venv-binding rows. The reference row reads the repository's own pin, so these tests skip it."""
    return [r for r in rows if r[0] == "venv binding"]


def test_no_binding_is_a_warning_with_the_adopt_command_not_a_failure(tmp_path):
    rows = binding_only(envbind.binding_rows(REPO, tmp_path, current(), None))
    assert [(r[0], r[1]) for r in rows] == [("venv binding", "warn")]
    assert "--adopt" in rows[0][2] and "scripts/bind_env.py" in rows[0][2]


def test_binding_to_this_checkout_with_matching_versions_is_ok(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    rows = binding_only(envbind.binding_rows(REPO, tmp_path, current(), None))
    assert [(r[0], r[1]) for r in rows] == [("venv binding", "ok")]


def test_binding_to_another_checkout_fails_and_names_both_paths(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    write_binding(tmp_path, bound_record(other.resolve()))
    rows = envbind.binding_rows(REPO, tmp_path, current(), None)
    assert rows[0][1] == "FAIL" and str(other.resolve()) in rows[0][2] and str(REPO.resolve()) in rows[0][2]


def test_version_drift_fails_and_names_the_package(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    rows = envbind.binding_rows(REPO, tmp_path, current(dict(VERS, numpy="2.6.0")), None)
    assert rows[0][1] == "FAIL" and "numpy" in rows[0][2]


def test_python_drift_fails_even_when_every_package_matches(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    rows = envbind.binding_rows(REPO, tmp_path, current(python="3.15.0"), None)
    assert rows[0][1] == "FAIL" and "python 3.14.0 bound, 3.15.0 running" in rows[0][2]


def test_micro_python_change_is_a_warning_and_a_minor_change_fails(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    micro = binding_only(envbind.binding_rows(REPO, tmp_path, current(python="3.14.5"), None))
    assert [(r[0], r[1]) for r in micro] == [("venv binding", "warn")]
    assert "micro release" in micro[0][2]
    assert envbind.binding_rows(REPO, tmp_path, current(python="3.15.0"), None)[0][1] == "FAIL"


@pytest.mark.parametrize("content", ["{not json", '{"schema": 1}', "[]"])
def test_unparseable_or_partial_binding_fails_closed(tmp_path, content):
    (tmp_path / envbind.BINDING).write_text(content, encoding="utf-8")
    rows = envbind.binding_rows(REPO, tmp_path, current(), None)
    assert rows[0][1] == "FAIL" and "does not parse" in rows[0][2]


def test_running_jomission_from_elsewhere_fails_even_with_a_matching_binding(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    rows = envbind.binding_rows(REPO, tmp_path, current(jomission_file="/elsewhere/jomission/__init__.py"), None)
    assert rows[0][1] == "FAIL" and "imports from /elsewhere" in rows[0][2]


def test_a_venv_that_does_not_import_this_checkout_is_told_the_pip_install_command(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    rows = envbind.binding_rows(REPO, tmp_path, current(jomission_file="/elsewhere/jomission/__init__.py"), None)
    assert 'pip install -e ".[dev]"' in rows[0][2] and "-m venv" not in rows[0][2], rows[0][2]


def test_running_copy_inside_the_checkout_venv_fails(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    copy = REPO / ".venv" / "lib" / "python3.14" / "site-packages" / "jomission" / "__init__.py"
    rows = envbind.binding_rows(REPO, tmp_path, current(jomission_file=copy), None)
    assert rows[0][1] == "FAIL"


def test_jomission_checkout_env_must_equal_this_checkout(tmp_path):
    write_binding(tmp_path, bound_record(REPO.resolve()))
    rows = envbind.binding_rows(REPO, tmp_path, current(), str(tmp_path))
    assert ("checkout env", "FAIL") in [(r[0], r[1]) for r in rows]
    assert all(r[1] != "FAIL" for r in envbind.binding_rows(REPO, tmp_path, current(), str(REPO)))


# --- jaxfne reference digest (RB3) -----------------------------------------------------------------------

def test_reference_manifest_names_the_pinned_version_with_full_digests():
    state = json.loads((REPO / "manifests" / "current_state.json").read_text(encoding="utf-8"))
    assert REF["jaxfne_version"] == state["jaxfne_version"], (
        f"no reference digest for the pinned jaxfne {state['jaxfne_version']} in {envbind.REFERENCE} (it names "
        f"{REF['jaxfne_version']}); repair: python scripts/bind_env.py --reference-from <wheel> > {envbind.REFERENCE}")
    fields = {"schema", "jaxfne_version", "source", "wheel_sha256", "py_files", "digest", "digest_algorithm",
              "computed"}
    assert fields <= set(REF)
    assert REF["jaxfne_version"] and len(REF["digest"]) == 64 and len(REF["wheel_sha256"]) == 64 and REF["py_files"] > 0
    assert re.fullmatch(r"[0-9a-f]{64}", REF["digest"]), REF["digest"]
    assert re.fullmatch(r"[0-9a-f]{64}", REF["wheel_sha256"]), REF["wheel_sha256"]


def test_equal_reference_prints_an_ok_row_with_the_digest_prefix(tmp_path):
    ck = checkout_at(tmp_path)
    state = {"jaxfne_version": REF["jaxfne_version"]}
    (ck / "manifests").mkdir()
    (ck / "manifests" / "current_state.json").write_text(json.dumps(state), encoding="utf-8")
    (ck / envbind.REFERENCE).parent.mkdir(parents=True)
    shutil.copyfile(REPO / envbind.REFERENCE, ck / envbind.REFERENCE)
    row = envbind.reference_row(ck, current(jaxfne_sha=REF_SHA))
    expected = ("jaxfne reference", "ok", f"running sources match {REF_SHA[:12]} (jaxfne {REF['jaxfne_version']})")
    assert row == expected, row


def test_changed_source_warns_and_names_the_reference(tmp_path):
    ck = checkout_at(tmp_path)
    (ck / "manifests").mkdir()
    (ck / "manifests" / "current_state.json").write_text(json.dumps({"jaxfne_version": REF["jaxfne_version"]}),
                                                         encoding="utf-8")
    (ck / envbind.REFERENCE).parent.mkdir(parents=True)
    shutil.copyfile(REPO / envbind.REFERENCE, ck / envbind.REFERENCE)
    write_binding(tmp_path, bound_record(ck.resolve(), jaxfne_sha="b" * 64))
    now = current(jaxfne_sha="b" * 64, jomission_file=ck / "jomission" / "__init__.py")
    rows = envbind.binding_rows(ck, tmp_path, now, None)
    assert [(r[0], r[1]) for r in rows] == [("venv binding", "ok"), ("jaxfne reference", "warn")], rows
    assert "differ from the reference" in rows[1][2] and envbind.REFERENCE in rows[1][2], rows[1]


def test_missing_reference_for_the_named_version_warns(tmp_path):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "current_state.json").write_text(json.dumps({"jaxfne_version": "9.9.9"}),
                                                               encoding="utf-8")
    row = envbind.reference_row(tmp_path, current())
    assert row[1] == "warn" and "9.9.9" in row[2]
    assert "no reference digest" in row[2] and "scripts/bind_env.py --reference-from" in row[2], row[2]
    (tmp_path / "manifests" / "harness").mkdir()
    (tmp_path / envbind.REFERENCE).write_text(json.dumps(dict(REF, jaxfne_version="0.5.8")), encoding="utf-8")
    assert envbind.reference_row(tmp_path, current())[1] == "warn"


def test_a_list_top_level_current_state_warns_instead_of_raising(tmp_path):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "current_state.json").write_text("[]", encoding="utf-8")
    row = envbind.reference_row(tmp_path, current())
    assert row[0] == "jaxfne reference" and row[1] == "warn", row


def test_a_missing_running_digest_is_unreadable_not_a_mismatch(tmp_path):
    ck = checkout_at(tmp_path)
    (ck / "manifests").mkdir()
    (ck / "manifests" / "current_state.json").write_text(json.dumps({"jaxfne_version": REF["jaxfne_version"]}),
                                                         encoding="utf-8")
    (ck / envbind.REFERENCE).parent.mkdir(parents=True)
    shutil.copyfile(REPO / envbind.REFERENCE, ck / envbind.REFERENCE)
    row = envbind.reference_row(ck, current(jaxfne_sha=None))
    assert row == ("jaxfne reference", "warn",
                   "jaxfne sources unreadable in the running environment (jaxfne did not import); not compared with "
                   f"the reference {REF_SHA[:12]} in {envbind.REFERENCE}"), row


def probe_tree(tree, cwd):
    """PROBE run by this interpreter with `tree` as the only jaxfne source on the path."""
    cwd.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(tree)
    r = subprocess.run([sys.executable, "-c", envbind.PROBE], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_probe_digest_orders_files_by_posix_string(tmp_path):
    tree, pkg = tmp_path / "tree", tmp_path / "tree" / "jaxfne"
    (pkg / "x").mkdir(parents=True)
    files = {"__init__.py": b"", "x.py": b"X = 1\n", "x/a.py": b"A = 2\n"}
    for rel, data in files.items():
        (pkg / rel).write_bytes(data)
    by_path = [p.relative_to(pkg).as_posix() for p in sorted(pkg.rglob("*.py"))]
    assert by_path != sorted(files), by_path  # precondition: the two orders differ on this tree
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{hashlib.sha256(files[rel]).hexdigest()}\n".encode())
    assert probe_tree(tree, tmp_path / "cwd")["jaxfne_sha256"] == h.hexdigest()


WHEEL_FILES = {"jaxfne/__init__.py": b"", "jaxfne/x.py": b"X = 1\n", "jaxfne/x/a.py": b"A = 2\n",
               "jaxfne/data.txt": b"not python\n"}


def build_wheel(path):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in WHEEL_FILES.items():
            z.writestr(name, data)
        z.writestr("jaxfne-9.9.9.dist-info/METADATA", "Metadata-Version: 2.1\nName: jaxfne\nVersion: 9.9.9\n")
    return path


def test_wheel_reference_matches_the_probe_over_the_unpacked_tree(tmp_path):
    wheel = build_wheel(tmp_path / "jaxfne-9.9.9-py3-none-any.whl")
    tree = tmp_path / "tree"
    for name, data in WHEEL_FILES.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_bytes(data)
    ref = envbind.wheel_reference(wheel)
    assert ref["jaxfne_version"] == "9.9.9" and ref["py_files"] == 3, ref
    assert ref["digest"] == probe_tree(tree, tmp_path / "cwd")["jaxfne_sha256"]


# --- write_decision: the refusal table (RB2) -------------------------------------------------------------

@pytest.mark.parametrize("bound, changed, rebind, accept, live, allowed", [
    (str(REPO.resolve()), False, False, False, [4242], True),  # unchanged: a no-op, even with a live process
    (str(REPO.resolve()), True, False, False, [], False),      # this checkout drifted, no --accept-drift
    (str(REPO.resolve()), True, False, True, [], True),       # with --accept-drift, nothing running
    (str(REPO.resolve()), True, False, True, [4242], False),  # drifted, a live process runs from the venv
    (str(REPO.resolve()), True, False, True, None, False),   # cannot list processes
    ("/elsewhere", True, False, False, [], False),           # another checkout needs --rebind, exists or not
    ("/elsewhere", True, True, False, [], True),             # --rebind, nothing running
    ("/elsewhere", True, True, False, [7], False),           # --rebind, live process
    ("/elsewhere", True, True, False, None, False),          # --rebind, cannot list processes
])
def test_write_decision_table(bound, changed, rebind, accept, live, allowed):
    ok, _ = envbind.write_decision(bound, REPO, changed=changed, rebind=rebind, accept_drift=accept,
                                   live_pids=live)
    assert ok is allowed


def test_write_decision_unknown_process_list_carries_the_manual_steps():
    ok, why = envbind.write_decision("/elsewhere", REPO, changed=True, rebind=True, accept_drift=False,
                                     live_pids=None, manual="MANUAL STEPS")
    assert not ok and "cannot list running processes" in why and "MANUAL STEPS" in why


# --- live processes ------------------------------------------------------------------------------------

@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
@pytest.mark.parametrize("mode", ["argv", "virtualenv", "open_file"])
def test_live_pids_finds_a_process_that_runs_from_the_venv(tmp_path, mode):
    venv = (tmp_path / "venv").resolve()
    (venv / "bin").mkdir(parents=True)
    kw = {}
    if mode == "argv":  # started by full path under the venv
        link = venv / "bin" / "sleep"
        link.symlink_to(shutil.which("sleep"))
        argv = [str(link), "30"]
    elif mode == "virtualenv":  # activated there: argv is relative, only the environment names the venv
        argv = ["sleep", "30"]
        kw["env"] = {"PATH": os.environ.get("PATH", ""), "VIRTUAL_ENV": str(venv)}
    else:  # argv and environment are plain; an open file under the venv is the only link
        argv = ["sleep", "30"]
        out = open(venv / "held.log", "w", encoding="utf-8")
        kw["stdout"] = out
    try:
        with running(argv, **kw) as pid:
            if mode == "open_file":
                out.close()
            assert pid in (envbind.live_pids_in(venv) or [])
        assert pid not in (envbind.live_pids_in(venv) or [])
    finally:
        if mode == "open_file" and not out.closed:
            out.close()


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_a_relative_start_with_a_compiled_import_is_found_by_its_maps(tmp_path):
    module = dynload_module()
    if module is None:
        pytest.skip("no non-builtin compiled module under lib-dynload")
    so, name = module
    venv = (tmp_path / "venv").resolve()
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    shutil.copy2(so, venv / so.name)  # under -c the cwd is sys.path[0], so the import maps the venv's copy
    argv = ["bin/python", "-c", f"import {name}, time; time.sleep(30)"]
    with running(argv, cwd=venv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as pid:
        assert wait_for(lambda: pid in (envbind.live_pids_in(venv) or [])), "relative start not listed"
        evidence = envbind._evidence(Path("/proc") / str(pid), str(venv))
        assert "mapped file" in evidence and "argv" not in evidence, evidence


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_unrelated_process_is_not_listed(tmp_path):
    venv = (tmp_path / "venv").resolve()
    venv.mkdir()
    with running(["sleep", "30"]) as pid:
        assert pid not in (envbind.live_pids_in(venv) or [])


# --- bind() against a fake interpreter ------------------------------------------------------------------

def test_bind_accepts_a_venv_that_imports_this_checkout(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=tmp_path / "bind", pointer_dir=ck, host="alpha")
    assert rc == 0, msgs
    assert json.loads((tmp_path / "bind" / envbind.BINDING).read_text())["checkout"] == str(ck.resolve())


def test_bind_refuses_a_copy_of_jomission_inside_the_checkout_venv(tmp_path):
    ck = checkout_at(tmp_path)
    copy = ck / ".venv" / "lib" / "python3.14" / "site-packages" / "jomission" / "__init__.py"
    venv = fake_venv(tmp_path, jomission_file=copy)
    rc, msgs = envbind.bind(ck, venv, binding_dir=tmp_path / "bind", pointer_dir=ck)
    assert rc == 2 and "not bound to this checkout" in msgs[0]
    assert not (tmp_path / "bind" / envbind.BINDING).exists()


def test_bind_refuses_missing_jaxfne(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py",
                     versions=dict(VERS, jaxfne=None))
    rc, msgs = envbind.bind(ck, venv, binding_dir=tmp_path / "bind", pointer_dir=ck)
    assert rc == 2 and "missing jaxfne" in msgs[0]


@pytest.mark.parametrize("content", ["{not json", '{"schema": 1}', "[]"])
def test_bind_refuses_an_unparseable_or_partial_existing_binding(tmp_path, content):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    bind_dir = tmp_path / "bind"
    bind_dir.mkdir()
    (bind_dir / envbind.BINDING).write_text(content, encoding="utf-8")
    rc, msgs = envbind.bind(ck, venv, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 2 and msgs[0].startswith(f"{bind_dir / envbind.BINDING} does not parse: "), msgs
    manual = f"confirm no run uses {venv.resolve()}, delete {bind_dir / envbind.BINDING}, then bind again"
    assert msgs[0].endswith(manual), msgs
    assert (bind_dir / envbind.BINDING).read_text(encoding="utf-8") == content


def test_bind_is_idempotent_on_bytes_and_keeps_recorded_created_and_adopted(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(ck.resolve(), adopted=False, created="2000-01-01T00:00:00Z"))
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 0, msgs
    rec = json.loads((bind_dir / envbind.BINDING).read_text(encoding="utf-8"))
    assert rec["created"] == "2000-01-01T00:00:00Z" and rec["adopted"] is False
    first = (bind_dir / envbind.BINDING).read_bytes(), (ck / envbind.POINTER).read_bytes()
    rc2, msgs2 = envbind.bind(ck, venv, binding_dir=bind_dir, pointer_dir=ck)
    assert rc2 == 0 and msgs2 and all(m.endswith("unchanged") for m in msgs2), msgs2
    assert ((bind_dir / envbind.BINDING).read_bytes(), (ck / envbind.POINTER).read_bytes()) == first


def test_adopt_on_a_binding_recorded_as_not_adopted_prints_one_line_and_keeps_its_record(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(ck.resolve(), adopted=False, created="2000-01-01T00:00:00Z"))
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=bind_dir, pointer_dir=ck)
    notes = [m for m in msgs if m.startswith("--adopt")]
    assert rc == 0 and notes == ["--adopt ignored: this binding records adopted false since 2000-01-01T00:00:00Z"], msgs
    rec = json.loads((bind_dir / envbind.BINDING).read_text(encoding="utf-8"))
    assert rec["adopted"] is False and rec["created"] == "2000-01-01T00:00:00Z"


def test_bind_dry_run_names_the_writes_and_writes_nothing(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    rc, msgs = envbind.bind(ck, venv, dry_run=True, binding_dir=tmp_path / "bind", pointer_dir=ck)
    assert rc == 0 and msgs and all(m.endswith("would write") for m in msgs), msgs
    assert not (tmp_path / "bind").exists() and not (ck / envbind.POINTER).exists()


def test_live_process_blocks_rebind_through_bind_until_it_stops(tmp_path, monkeypatch):
    ck = checkout_at(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(other.resolve()))
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    monkeypatch.setattr(envbind, "live_pids_in", lambda v: [4242] if v == venv.resolve() else [])
    rc, msgs = envbind.bind(ck, venv, rebind=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 2 and "live processes" in msgs[0], msgs
    monkeypatch.setattr(envbind, "live_pids_in", lambda v: [])
    rc2, msgs2 = envbind.bind(ck, venv, rebind=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc2 == 0, msgs2
    assert json.loads((bind_dir / envbind.BINDING).read_text())["checkout"] == str(ck.resolve())


def test_rebind_to_another_checkout_takes_the_time_of_the_rebind(tmp_path, monkeypatch):
    monkeypatch.setattr(envbind, "now", lambda: "2026-12-05T12:00:00Z")
    monkeypatch.setattr(envbind, "live_pids_in", lambda v: [])
    ck = checkout_at(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(other.resolve(), created="2000-01-01T00:00:00Z"))
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    rc, msgs = envbind.bind(ck, venv, rebind=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 0, msgs
    rec = json.loads((bind_dir / envbind.BINDING).read_text(encoding="utf-8"))
    assert rec["checkout"] == str(ck.resolve()) and rec["created"] == "2026-12-05T12:00:00Z", rec


def test_another_checkout_needs_rebind_even_when_it_no_longer_exists(tmp_path):
    ck = checkout_at(tmp_path)
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(tmp_path / "gone"))
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    before = (bind_dir / envbind.BINDING).read_bytes()
    rc, msgs = envbind.bind(ck, venv, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 2 and "--rebind" in msgs[0]
    assert (bind_dir / envbind.BINDING).read_bytes() == before


def test_same_checkout_drift_is_refused_and_lists_the_differences(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py",
                     versions=dict(VERS, numpy="2.6.0"))
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(ck.resolve(), adopted=False, created="2000-01-01T00:00:00Z"))
    before = (bind_dir / envbind.BINDING).read_bytes()
    rc, msgs = envbind.bind(ck, venv, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 2 and "--accept-drift" in msgs[0], msgs
    assert "versions.numpy: 2.5.5 -> 2.6.0" in msgs
    assert (bind_dir / envbind.BINDING).read_bytes() == before and not (ck / envbind.POINTER).exists()


def test_accept_drift_rewrites_this_checkout_and_prints_old_to_new(tmp_path, monkeypatch):
    monkeypatch.setattr(envbind, "live_pids_in", lambda v: [])
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py",
                     versions=dict(VERS, numpy="2.6.0"))
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(ck.resolve(), adopted=False, created="2000-01-01T00:00:00Z"))
    rc, msgs = envbind.bind(ck, venv, accept_drift=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 0, msgs
    assert "versions.numpy: 2.5.5 -> 2.6.0" in msgs
    rec = json.loads((bind_dir / envbind.BINDING).read_text(encoding="utf-8"))
    assert rec["versions"]["numpy"] == "2.6.0" and rec["created"] == "2000-01-01T00:00:00Z"
    assert rec["adopted"] is False and rec["fingerprint"] == envbind.fingerprint(rec["versions"])


def test_drift_is_refused_while_a_live_process_runs_from_the_venv(tmp_path, monkeypatch):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py",
                     versions=dict(VERS, numpy="2.6.0"))
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(ck.resolve()))
    monkeypatch.setattr(envbind, "live_pids_in", lambda v: [4242] if v == venv.resolve() else [])
    rc, msgs = envbind.bind(ck, venv, accept_drift=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 2 and "live processes" in msgs[0], msgs
    monkeypatch.setattr(envbind, "live_pids_in", lambda v: [])
    rc2, msgs2 = envbind.bind(ck, venv, accept_drift=True, binding_dir=bind_dir, pointer_dir=ck)
    assert rc2 == 0, msgs2


@pytest.mark.parametrize("rebind", [False, True])
def test_drift_is_refused_where_processes_cannot_be_listed_with_the_manual_steps(tmp_path, monkeypatch, rebind):
    monkeypatch.setattr(envbind, "live_pids_in", lambda venv: None)
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py",
                     versions=dict(VERS, numpy="2.6.0"))
    bind_dir = tmp_path / "bind"
    write_binding(bind_dir, bound_record(ck.resolve() if not rebind else tmp_path / "gone"))
    before = (bind_dir / envbind.BINDING).read_bytes()
    rc, msgs = envbind.bind(ck, venv, accept_drift=True, rebind=rebind, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 2 and "cannot list running processes" in msgs[0], msgs
    assert str(bind_dir / envbind.BINDING) in msgs[0] and "delete" in msgs[0] and "bind again" in msgs[0]
    assert (bind_dir / envbind.BINDING).read_bytes() == before


def test_an_unchanged_binding_is_a_no_op_without_consulting_the_process_table(tmp_path, monkeypatch):
    def refuse(venv):
        raise AssertionError("an unchanged binding must not consult the process table")

    monkeypatch.setattr(envbind, "live_pids_in", refuse)
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    bind_dir = tmp_path / "bind"
    bind_dir.mkdir()
    (bind_dir / envbind.BINDING).write_text(envbind.dumps(bound_record(ck.resolve())), encoding="utf-8")
    rc, msgs = envbind.bind(ck, venv, binding_dir=bind_dir, pointer_dir=ck)
    assert rc == 0 and msgs[0].endswith("unchanged"), msgs


def test_pointer_is_keyed_by_host_and_names_the_interpreter_found(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=tmp_path / "bind", pointer_dir=ck, host="alpha")
    assert rc == 0, msgs
    doc = json.loads((ck / envbind.POINTER).read_text(encoding="utf-8"))
    assert doc["schema"] == envbind.POINTER_SCHEMA and set(doc["hosts"]) == {"alpha"}
    assert doc["hosts"]["alpha"] == {"venv": str(venv.resolve()), "python": str(venv.resolve() / "bin" / "python")}


def test_a_scripts_interpreter_is_recorded_as_found(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py", rel="Scripts/python.exe")
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=tmp_path / "bind", pointer_dir=ck, host="alpha")
    assert rc == 0, msgs
    doc = json.loads((ck / envbind.POINTER).read_text(encoding="utf-8"))
    assert doc["hosts"]["alpha"]["python"] == str(venv.resolve() / "Scripts" / "python.exe")


def test_a_run_rewrites_only_its_own_hosts_entry(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    beta = {"venv": "/x/beta", "python": "/x/beta/bin/python"}
    (ck / envbind.POINTER).write_text(json.dumps({"schema": envbind.POINTER_SCHEMA, "hosts": {"beta": beta}}),
                                      encoding="utf-8")
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=tmp_path / "bind", pointer_dir=ck, host="alpha")
    assert rc == 0, msgs
    hosts = json.loads((ck / envbind.POINTER).read_text(encoding="utf-8"))["hosts"]
    assert hosts["beta"] == beta and set(hosts) == {"alpha", "beta"}


def test_a_legacy_flat_pointer_is_replaced_and_noted(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    (ck / envbind.POINTER).write_text(json.dumps({"python": "/old/bin/python", "schema": envbind.LEGACY_POINTER_SCHEMA,
                                                  "venv": "/old"}), encoding="utf-8")
    rc, msgs = envbind.bind(ck, venv, adopt=True, binding_dir=tmp_path / "bind", pointer_dir=ck, host="alpha")
    assert rc == 0 and any("legacy flat pointer" in m for m in msgs), msgs
    doc = json.loads((ck / envbind.POINTER).read_text(encoding="utf-8"))
    assert doc["schema"] == envbind.POINTER_SCHEMA and set(doc["hosts"]) == {"alpha"}


def test_an_unparseable_pointer_refuses_before_anything_is_written(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    (ck / envbind.POINTER).write_text("{not json", encoding="utf-8")
    rc, msgs = envbind.bind(ck, venv, binding_dir=tmp_path / "bind", pointer_dir=ck)
    assert rc == 2 and msgs[0].startswith(f"{ck / envbind.POINTER} does not parse: "), msgs
    assert msgs[0].endswith(f"delete {ck / envbind.POINTER}, then bind again"), msgs
    assert not (tmp_path / "bind" / envbind.BINDING).exists()
    assert (ck / envbind.POINTER).read_text(encoding="utf-8") == "{not json"


def test_a_venv_that_does_not_import_this_checkout_gets_the_pip_install_command_only(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file="/elsewhere/jomission/__init__.py")
    rc, msgs = envbind.bind(ck, venv, binding_dir=tmp_path / "bind", pointer_dir=ck)
    pip = f'cd {ck.resolve()} && {venv.resolve() / "bin" / "python"} -m pip install -e ".[dev]"'
    assert rc == 2 and msgs[-1] == pip and not any(" -m venv " in m for m in msgs), msgs
    assert "not bound to this checkout" in msgs[0], msgs
    assert not (tmp_path / "bind" / envbind.BINDING).exists() and not (ck / envbind.POINTER).exists()


def test_install_commands_print_only_the_pip_line_when_the_venv_has_an_interpreter(tmp_path):
    ck = checkout_at(tmp_path)
    venv = fake_venv(tmp_path, jomission_file=ck / "jomission" / "__init__.py")
    assert envbind.install_commands(venv, ck) == [f'cd {ck} && {venv / "bin" / "python"} -m pip install -e ".[dev]"']


def test_no_interpreter_refusal_gives_the_venv_creation_line_with_this_python(tmp_path):
    ck = checkout_at(tmp_path)
    venv = tmp_path / "venv"
    venv.mkdir()
    rc, msgs = envbind.bind(ck, venv, binding_dir=tmp_path / "bind", pointer_dir=ck)
    assert rc == 2 and msgs == [f"no interpreter under {venv.resolve()}",
                                f"{sys.executable} -m venv {venv.resolve()}"], msgs


def test_bind_cli_refuses_a_missing_venv_and_writes_nothing(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "bind_env.py"),
                        "--venv", str(tmp_path / "nope"), "--dry-run"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "no interpreter" in r.stdout


def test_reference_from_prints_the_manifest_shape_and_writes_nothing(tmp_path):
    wheel = build_wheel(tmp_path / "jaxfne-9.9.9-py3-none-any.whl")
    before = (REPO / envbind.REFERENCE).read_bytes()
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "bind_env.py"), "--reference-from", str(wheel)],
                       capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert set(doc) == set(REF) and doc["schema"] == REF["schema"], doc
    assert doc["jaxfne_version"] == "9.9.9" and doc["digest_algorithm"] == REF["digest_algorithm"], doc
    assert doc["digest"] == envbind.wheel_reference(wheel)["digest"]
    assert doc["wheel_sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert sorted(p.name for p in tmp_path.iterdir()) == [wheel.name]
    assert (REPO / envbind.REFERENCE).read_bytes() == before


# --- bind() on the interpreter running the tests ---------------------------------------------------------

@REAL
def test_bind_records_what_an_independent_probe_of_this_interpreter_reads(tmp_path):
    """Two real probes agree, so a rerun finds nothing changed; the no-op itself is
    test_bind_is_idempotent_on_bytes_and_keeps_recorded_created_and_adopted."""
    bind_dir, ptr = tmp_path / "bind", tmp_path / "ptr"
    rc, msgs = envbind.bind(REPO, Path(sys.prefix), adopt=True, binding_dir=bind_dir, pointer_dir=ptr)
    assert rc == 0, msgs
    rec = json.loads((bind_dir / envbind.BINDING).read_text(encoding="utf-8"))
    assert rec["checkout"] == str(REPO.resolve()) and rec["adopted"] is True
    assert envbind.differences(rec, REAL_PROBE) == [] and (ptr / envbind.POINTER).is_file()


def test_resolve_compat_env_and_explicit_conflict_rejection(tmp_path):
    a = tmp_path / "repo_a"
    b = tmp_path / "repo_b"
    a.mkdir()
    b.mkdir()
    assert envbind.resolve_compat_env("NEW_X", "OLD_X", default="d", environ={}) == ("d", None)
    assert envbind.resolve_compat_env("NEW_X", "OLD_X", environ={"NEW_X": "v1"}) == ("v1", "NEW_X")
    assert envbind.resolve_compat_env("NEW_X", "OLD_X", environ={"OLD_X": "v0"}) == ("v0", "OLD_X")
    assert envbind.resolve_compat_env("NEW_X", "OLD_X", environ={"NEW_X": "v1", "OLD_X": "v1"}) == ("v1", "NEW_X")
    assert envbind.resolve_compat_env(
        "NEW_P", "OLD_P", is_path=True, environ={"NEW_P": str(a), "OLD_P": str(a / "." )}
    ) == (str(a), "NEW_P")
    with pytest.raises(ValueError, match="conflicting NEW_X='v1' and OLD_X='v0'"):
        envbind.resolve_compat_env("NEW_X", "OLD_X", environ={"NEW_X": "v1", "OLD_X": "v0"})
    with pytest.raises(ValueError, match="conflicting NEW_P="):
        envbind.resolve_compat_env("NEW_P", "OLD_P", is_path=True, environ={"NEW_P": str(a), "OLD_P": str(b)})


def test_project_check_fails_explicitly_on_conflicting_compat_env(tmp_path):
    """One run with both conflicts: each has its own FAIL row, so neither can hide behind the other."""
    env = dict(os.environ, JAXFNE_RESEARCH_CHECKOUT=str(REPO), JOMISSION_CHECKOUT=str(tmp_path),
               JAXFNE_RESEARCH_REMOTE="git@github.com:HNXJ/jaxfne-research.git",
               JOMISSION_REMOTE="git@github.com:HNXJ/jomission.git")
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "project_check.py"), "--offline", "--no-tests"],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    for row in ("checkout env", "remote env"):
        assert re.search(rf"^\[FAIL\] {row}: conflicting ", r.stdout, re.M), (row, r.stdout[-2000:])
