"""scripts/archive_todo.py, jomission/harness/todo_store.py and the readers of the archive, run on copies of manifests/ or small fixture manifests under tmp_path.

The real manifests are never written. Imports of the new modules sit inside the tests so each test fails on its own.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("archive_todo", ROOT / "scripts" / "archive_todo.py")
at = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(at)
FINISHED = set(at.FINISHED)


def _copy(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "manifests", base / "manifests")
    return base


def _raw(text: str) -> list[bytes]:
    return [text[s:e].encode("utf-8") for s, e, _ in at.raw_items(text)]


def _snapshot(root: Path) -> tuple[bytes, bytes | None]:
    done = root / at.DONE_FILE
    return (root / at.TODO).read_bytes(), (done.read_bytes() if done.exists() else None)


def _quiet(_line: str) -> None:
    return None


def _applied(tmp_path: Path) -> Path:
    root = _copy(tmp_path)
    assert at.run(root, apply=True, out=_quiet) == 0
    return root


def test_archive_items_are_byte_identical_and_complete(tmp_path):
    root = _fixture(tmp_path)
    before = (root / at.TODO).read_bytes().decode("utf-8")
    lines: list[str] = []
    assert at.run(root, apply=True, out=lines.append) == 0
    live_text = (root / at.TODO).read_bytes().decode("utf-8")
    done_text = (root / at.DONE_FILE).read_bytes().decode("utf-8")
    live_raw, done_raw = _raw(live_text), _raw(done_text)
    original = _raw(before)
    # live + archive, concatenated, are the original items byte for byte (as a multiset: order interleaves)
    assert Counter(live_raw + done_raw) == Counter(original)
    assert len(live_raw) + len(done_raw) == len(original) > 0
    # every archived item is a verbatim slice of the original file
    assert all(raw in before.encode("utf-8") for raw in done_raw)
    # every finished item is archived; no live item is finished
    done_items = json.loads(done_text)["items"]
    assert all(i["status"] in FINISHED for i in done_items)
    assert not [i for i in json.loads(live_text)["items"] if i["status"] in FINISHED]
    assert len({i["id"] for i in done_items}) == len(done_items)
    assert any(f"sum={len(original)}" in line for line in lines if line.startswith("COUNTS before"))


def test_second_run_changes_nothing(tmp_path):
    root = _applied(tmp_path)
    first = _snapshot(root)
    lines: list[str] = []
    assert at.run(root, apply=True, out=lines.append) == 0
    assert _snapshot(root) == first
    assert "no change: nothing to move" in lines


def test_check_mode_writes_nothing(tmp_path):
    root = _fixture(tmp_path)
    before = _snapshot(root)
    lines: list[str] = []
    assert at.run(root, apply=False, out=lines.append) == 1
    assert _snapshot(root) == before
    assert any(line.startswith("would move") for line in lines)


def test_refuses_when_next_task_is_finished(tmp_path):
    root = _fixture(tmp_path)
    todo = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    finished = next(i["id"] for i in todo["items"] if i["status"] in FINISHED)
    state_path = root / at.STATE
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["next_authorized_task"] = finished
    state_path.write_text(json.dumps(state), encoding="utf-8")
    before = _snapshot(root)
    lines: list[str] = []
    assert at.run(root, apply=True, out=lines.append) == 2
    assert _snapshot(root) == before
    assert any(f"next_authorized_task {finished}" in line and "REFUSED" in line for line in lines)


def test_reference_in_another_manifest_does_not_pin(tmp_path):
    # Pins are gone: a finished item named by another manifest still moves to the archive.
    root = _fixture(tmp_path)
    todo = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    finished = next(i["id"] for i in todo["items"] if i["status"] in FINISHED)
    (root / "manifests" / "scratch_reference.md").write_text(f"names {finished}.\n", encoding="utf-8")
    assert at.run(root, apply=True, out=_quiet) == 0
    live_ids = {i["id"] for i in json.loads((root / at.TODO).read_text(encoding="utf-8"))["items"]}
    done_ids = {json.loads(r)["id"] for r in _raw((root / at.DONE_FILE).read_text(encoding="utf-8"))}
    assert finished not in live_ids and finished in done_ids


def test_unknown_status_is_refused(tmp_path):
    root = _copy(tmp_path)
    todo_path = root / at.TODO
    todo = json.loads(todo_path.read_text(encoding="utf-8"))
    todo["items"][0]["status"] = "MAYBE"
    todo_path.write_text(json.dumps(todo, indent=1), encoding="utf-8")
    before = _snapshot(root)
    assert at.run(root, apply=True, out=_quiet) == 2
    assert _snapshot(root) == before


def test_interrupted_move_recovers_without_duplicates(tmp_path, monkeypatch):
    # D-1: the archive is written, the live write fails. The rerun removes the already-archived items
    # from live, appends nothing again, and ends byte-equal to a one-shot apply.
    fresh = _applied_fixture(tmp_path / "fresh")
    root = _fixture(tmp_path / "interrupted")
    live_before = (root / at.TODO).read_bytes()
    real_replace = os.replace

    def fail_live(src, dst):
        if Path(dst).name == "todo.json":
            raise OSError("interrupted before the live write")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_live)
    with pytest.raises(OSError):
        at.run(root, apply=True, out=_quiet)
    monkeypatch.setattr(os, "replace", real_replace)
    assert (root / at.DONE_FILE).exists()
    assert (root / at.TODO).read_bytes() == live_before
    assert at.run(root, apply=True, out=_quiet) == 0
    assert (root / at.TODO).read_bytes() == (fresh / at.TODO).read_bytes()
    assert (root / at.DONE_FILE).read_bytes() == (fresh / at.DONE_FILE).read_bytes()
    assert at.run(root, apply=True, out=_quiet) == 0


def test_error_returns_3_and_changes_nothing(tmp_path, monkeypatch):
    # D-2: any exception inside run() is printed and mapped to exit 3; nothing is written.
    root = _copy(tmp_path)
    (root / at.TODO).write_text('{"statuses": [', encoding="utf-8")
    before = _snapshot(root)
    monkeypatch.setattr(at, "ROOT", root)
    assert at.main(["--check"]) == 3
    assert at.main(["--apply"]) == 3
    assert _snapshot(root) == before


def test_after_apply_validators_return_no_errors(tmp_path):
    # R4: on the applied fixture, validate_todo, validate_current_state and the archive validation are clean.
    from jomission.harness import todo_store
    from jomission.harness import validate as v

    root = _applied_fixture(tmp_path)
    todo = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    state = json.loads((root / at.STATE).read_text(encoding="utf-8"))
    archived = todo_store.items(root)
    assert archived and sorted(i["id"] for i in todo["items"] + archived) == sorted(FIXTURE_IDS)
    assert v.validate_todo(todo, root=root) == []
    assert v.validate_current_state(state, todo, root=root) == []
    assert todo_store.validate_archive(root, todo["items"], v.TODO_KEYS) == []


def test_id_in_both_files_is_an_error(tmp_path):
    from jomission.harness import todo_store
    from jomission.harness import validate as v

    root = _applied(tmp_path)
    todo = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    dup = copy.deepcopy(todo_store.items(root)[0])
    todo["items"].append(dup)
    assert any(dup["id"] in e and "both" in e for e in v.validate_todo(todo, root=root))
    assert any(dup["id"] in e and "both" in e
               for e in todo_store.validate_archive(root, todo["items"], v.TODO_KEYS))


def test_route_to_id_in_neither_file_is_an_error(tmp_path):
    from jomission.harness import validate as v

    root = _applied(tmp_path)
    todo = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    state = json.loads((root / at.STATE).read_text(encoding="utf-8"))
    state["open_uncertainties"] = [{"item": "probe", "route": "NO-SUCH-TODO-ID"}]
    errs = v.validate_current_state(state, todo, root=root)
    assert [e for e in errs if "NO-SUCH-TODO-ID" in e] == ["open uncertainty routed to unknown NO-SUCH-TODO-ID"]


def test_archive_validation_rejects_bad_schema_status_and_missing_key(tmp_path):
    # R2c: schema string, FINISHED statuses, required keys.
    from jomission.harness import todo_store
    from jomission.harness import validate as v

    root = _applied(tmp_path)
    live = json.loads((root / at.TODO).read_text(encoding="utf-8"))["items"]
    doc = json.loads((root / at.DONE_FILE).read_text(encoding="utf-8"))

    def errors_after(mutate):
        d = copy.deepcopy(doc)
        mutate(d)
        (root / at.DONE_FILE).write_text(json.dumps(d), encoding="utf-8")
        return todo_store.validate_archive(root, live, v.TODO_KEYS)

    assert any("schema" in e for e in errors_after(lambda d: d.__setitem__("schema", "jomission.todo_done.v0")))
    assert any("FINISHED" in e for e in errors_after(lambda d: d["items"][0].__setitem__("status", "OPEN")))
    assert any("missing goal" in e for e in errors_after(lambda d: d["items"][0].pop("goal")))
    assert errors_after(lambda d: None) == []


def test_dashboard_todo_rows_unchanged_by_apply(tmp_path, monkeypatch):
    # R3: build_dash.todo() rows, as a multiset, are the same before and after the apply.
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_dash

    root = _copy(tmp_path)
    monkeypatch.setattr(build_dash, "ROOT", root)
    before = Counter(json.dumps(r, sort_keys=True) for r in build_dash.todo())
    assert at.run(root, apply=True, out=_quiet) == 0
    after = Counter(json.dumps(r, sort_keys=True) for r in build_dash.todo())
    assert after == before and sum(before.values()) > 0


def test_series_dashboard_todo_rows_unchanged_by_apply(tmp_path, monkeypatch):
    # R3 for the series dashboard: its todo page, status counts and HDP rows read the whole list.
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_series_dashboard as bsd

    root = _copy(tmp_path)
    monkeypatch.setattr(bsd, "ROOT", root)
    before = Counter(json.dumps(r, sort_keys=True) for r in bsd.todo_items())
    assert at.run(root, apply=True, out=_quiet) == 0
    after = Counter(json.dumps(r, sort_keys=True) for r in bsd.todo_items())
    assert after == before and sum(before.values()) > 0


def test_warn_line_when_archive_would_move(tmp_path):
    # R5: the warn line names the count and the command; it is absent once applied.
    sys.path.insert(0, str(ROOT / "scripts"))
    import project_check as pc

    root = _fixture(tmp_path)
    todo = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    n = sum(1 for i in todo["items"] if i["status"] in FINISHED)
    assert n > 0
    assert pc.archive_warn(root) == (
        f"[warn] todo archive: {n} finished items in manifests/todo.json; python scripts/archive_todo.py --apply"
    )
    assert at.run(root, apply=True, out=_quiet) == 0
    assert pc.archive_warn(root) is None


def test_warn_never_changes_exit_status(monkeypatch, capsys):
    # R5: the warn line is the only difference between the two runs: same status, same rows. Comparing the rows
    # keeps the check able to fail on a checkout whose project_check already returns 1. The interpreter probe runs
    # once and the lineage registry is left to tests/test_harness_guards.py.
    sys.path.insert(0, str(ROOT / "scripts"))
    import project_check as pc

    from jomission.harness import envbind, validate

    probed = envbind.probe(Path(sys.executable))
    monkeypatch.setattr(envbind, "probe", lambda py: probed)
    monkeypatch.setattr(validate, "validate_lineage", lambda rec: [])
    monkeypatch.setattr(sys, "argv", ["project_check.py", "--offline", "--no-tests", "--allow-dirty"])
    monkeypatch.setattr(pc, "archive_warn", lambda root: None)
    capsys.readouterr()
    rc_quiet = pc.main()
    quiet = capsys.readouterr().out.splitlines()
    line = "[warn] todo archive: 1 finished items in manifests/todo.json"
    monkeypatch.setattr(pc, "archive_warn", lambda root: line)
    rc_warn = pc.main()
    warned = capsys.readouterr().out.splitlines()
    assert rc_warn == rc_quiet
    assert warned.count(line) == 1 and [x for x in warned if x != line] == quiet


# D2-F1: the dashboard builders load todo_store by path. Importing the jomission package imports jaxfne,
# which the Pages build (pages.yml: bare setup-python, no install) does not have.
BUILDERS = [("build_dash.py", "todo"), ("build_series_dashboard.py", "todo_items")]
NO_JAX_PROBE = '''\
import importlib.util
import json
import sys

BLOCKED = {"jax", "jaxlib", "jaxfne"}


class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked for the builder check: " + name)
        return None


sys.meta_path.insert(0, _Block())
spec = importlib.util.spec_from_file_location("builder_under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(json.dumps(len(getattr(mod, sys.argv[2])())))
'''


@pytest.mark.parametrize("script, fn", BUILDERS)
def test_builder_todo_loader_runs_without_jax(tmp_path, script, fn):
    from jomission.harness import todo_store

    probe = tmp_path / "no_jax_probe.py"
    probe.write_text(NO_JAX_PROBE, encoding="utf-8")
    run = subprocess.run([sys.executable, str(probe), str(ROOT / "scripts" / script), fn],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-400:]
    live = json.loads((ROOT / at.TODO).read_text(encoding="utf-8"))["items"]
    expected = len(live) + len(todo_store.items(ROOT))
    assert expected > 0 and json.loads(run.stdout.strip().splitlines()[-1]) == expected


def test_todo_store_imports_only_the_standard_library():
    # Guard: the module the builders load by path needs no jomission package and no third-party module.
    tree = ast.parse((ROOT / "jomission/harness/todo_store.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in todo_store.py"
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names), sorted(names - set(sys.stdlib_module_names))


@pytest.mark.parametrize("script", ["build_dash.py", "build_series_dashboard.py"])
def test_dashboard_builders_do_not_import_the_jomission_package(script):
    tree = ast.parse((ROOT / "scripts" / script).read_text(encoding="utf-8"))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [a.name for a in node.names if a.name.split(".")[0] == "jomission"]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "jomission":
            hits.append(node.module)
    assert hits == [], f"{script} imports the jomission package: {hits}"


# Fixture manifests: five items, small enough that the tests hold before and after the real apply (T3).
STATUSES = ["DONE", "OPEN", "OPEN_AFTER_HARNESS", "BLOCKED", "LOCKED", "RETIRED", "SUPERSEDED", "VOID"]
LIST_KEYS = {"required_inputs", "frozen", "artifacts_expected", "downstream_unlock"}


def _item(item_id, status, **extra):
    """A todo item with every TODO_KEYS field, so the validators see a complete record."""
    from jomission.harness import validate as v

    item = {k: ([] if k in LIST_KEYS else f"{k} of {item_id}") for k in v.TODO_KEYS}
    item.update(id=item_id, status=status, **extra)
    return item


def _fixture(base: Path, archive: str | None = None, next_task: str = "T-OPEN") -> Path:
    """manifests/ under base: five todo items, the real current_state with three overrides, an optional archive text."""
    items = [
        _item("T-OPEN", "OPEN", downstream_unlock=["T-DONE-NAMED"]),
        _item("T-BLOCKED", "BLOCKED", blocked_by=["T-DONE-NAMED"]),
        _item("T-DONE-NAMED", "DONE"),  # named only in T-BLOCKED's blocked_by
        _item("T-DONE-B", "DONE"),
        _item("T-RETIRED", "RETIRED"),
    ]
    state = json.loads((ROOT / "manifests/current_state.json").read_text(encoding="utf-8"))
    state.update(next_authorized_task=next_task, locked_gates=[],
                 open_uncertainties=[{"item": "fixture route to a finished id", "route": "T-DONE-NAMED"}])
    man = base / "manifests"
    man.mkdir(parents=True, exist_ok=True)
    (man / "todo.json").write_text(json.dumps({"statuses": STATUSES, "items": items}, indent=1) + "\n",
                                   encoding="utf-8")
    (man / "current_state.json").write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    if archive is not None:
        (man / "todo_done.json").write_text(archive, encoding="utf-8")
    return base


FIXTURE_IDS = ["T-OPEN", "T-BLOCKED", "T-DONE-NAMED", "T-DONE-B", "T-RETIRED"]


def _applied_fixture(base: Path) -> Path:
    root = _fixture(base)
    assert at.run(root, apply=True, out=_quiet) == 0
    return root


def test_append_keeps_extra_top_level_keys_byte_for_byte(tmp_path):
    # D2-F2: an existing archive's head and tail (its extra top-level keys) survive an append, byte for byte.
    head = '{\n "schema": "jomission.todo_done.v1",\n "note": "keep this line",\n "items": [\n  '
    tail = '\n ],\n "trailer": "keep this too"\n}\n'
    root = _fixture(tmp_path, archive=head + json.dumps({"id": "T-OLD-DONE", "status": "RETIRED"}) + tail)
    assert at.run(root, apply=True, out=_quiet) == 0
    after = (root / at.DONE_FILE).read_text(encoding="utf-8")
    assert after.startswith(head), after[:300]
    assert after.endswith(tail), after[-300:]
    assert [i["id"] for i in json.loads(after)["items"]] == ["T-OLD-DONE", "T-DONE-NAMED", "T-DONE-B", "T-RETIRED"]


@pytest.mark.parametrize("archive, key, value", [
    ('{\n "schema": "jomission.todo_done.v1",\n "note": "keep this line",\n "items": []\n}\n', "note", "keep this line"),
    ('{\n "schema": "jomission.todo_done.v1",\n "items": [],\n "trailer": "keep this too"\n}\n', "trailer", "keep this too"),
    ('{\n "schema": "jomission.todo_done.v1",\n "note": "items",\n "items": []\n}\n', "note", "items"),
], ids=["key-before-items", "key-after-items", "value-is-items"])
def test_empty_archive_keeps_extra_top_level_keys(tmp_path, archive, key, value):
    # D2-F2, empty-archive branch: the moved items go in, the extra top-level key survives, validators are clean.
    from jomission.harness import todo_store
    from jomission.harness import validate as v

    root = _fixture(tmp_path, archive=archive)
    assert at.run(root, apply=True, out=_quiet) == 0
    doc = json.loads((root / at.DONE_FILE).read_text(encoding="utf-8"))
    assert doc[key] == value and doc["schema"] == at.SCHEMA
    assert [i["id"] for i in doc["items"]] == ["T-DONE-NAMED", "T-DONE-B", "T-RETIRED"]
    live = json.loads((root / at.TODO).read_text(encoding="utf-8"))
    assert todo_store.validate_archive(root, live["items"], v.TODO_KEYS) == []
    assert v.validate_todo(live, root=root) == []
