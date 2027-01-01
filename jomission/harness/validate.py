"""Validators for harness manifests: current state, TODO, lineage registry,
sealed-artifact registry, estimator metadata, and project skills.

Each validator returns a list of error strings (empty == valid). Artifact
references are "path" (working tree) or "ref:path" (git object).
"""

from __future__ import annotations

import atexit
import functools
import json
import math
import re
import subprocess
from pathlib import Path

from jomission.harness import todo_store

ROOT = Path(__file__).resolve().parents[2]

ESTIMATOR_FIELDS = ("bin_width_ms", "aggregation", "baseline", "sign")
QUALIFICATION_STAGES = ("configured", "realized", "executed", "effective")
CURRENT_STATE_KEYS = (
    "scientific_head",
    "execution_authority",
    "jaxfne_version",
    "current_program",
    "current_gate",
    "latest_verdict",
    "open_scientific_question",
    "next_authorized_task",
    "locked_gates",
    "retired_axes",
    "active_invariants",
    "required_artifacts",
    "handoff_path",
)
TODO_KEYS = (
    "id",
    "status",
    "trigger",
    "goal",
    "parent_authority",
    "principal_delta",
    "required_inputs",
    "frozen",
    "procedure",
    "acceptance",
    "stop_condition",
    "artifacts_expected",
    "downstream_unlock",
)
LINEAGE_KEYS = (
    "lineage_id",
    "parent",
    "principal_delta",
    "preexecution_spec",
    "authority",
    "inputs",
    "frozen",
    "executed",
    "observations",
    "derived",
    "inferred",
    "verdict",
    "acceptance",
    "fail_boundary",
    "supersedes",
    "retired",
    "artifacts",
    "tests",
    "commit",
)
SKILL_MAX_LINES = 80
REQUIRED_PROJECT_SKILLS = (
    "fixation-boat-jaxfne",
    "jaxfne-cortical-laminar-microcircuit",
    "jomission-gate-runner",
    "jomission-lineage-review",
    "jomission-pree-gdss",
)


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


_OBJECT_CHECKERS: list[subprocess.Popen] = []


def _close_object_checker(proc: subprocess.Popen) -> None:
    for stream in (proc.stdin, proc.stdout):
        if stream is not None and not stream.closed:
            try:
                stream.close()
            except OSError:
                pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _close_object_checkers() -> None:
    first_err: BaseException | None = None
    try:
        while _OBJECT_CHECKERS:
            proc = _OBJECT_CHECKERS.pop()
            try:
                _close_object_checker(proc)
            except Exception as exc:
                if first_err is None:
                    first_err = exc
    finally:
        _object_checker.cache_clear()
    if first_err is not None:
        raise first_err


@functools.lru_cache(maxsize=8)
def _object_checker(root):
    proc = subprocess.Popen(["git", "cat-file", "--batch-check=%(objecttype)"], cwd=root, encoding="utf-8",
                            bufsize=1, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    _OBJECT_CHECKERS.append(proc)
    return proc


atexit.register(_close_object_checkers)


def _object_exists(spec: str) -> bool:
    """`git cat-file -e spec`, answered by one long-lived process instead of one process per question."""
    if not spec or any(c in spec for c in "\n\r\0"):  # each would break the one-line-per-question protocol
        return False
    p = _object_checker(ROOT)
    p.stdin.write(spec + "\n")
    p.stdin.flush()
    reply = p.stdout.readline().strip()
    if not reply:
        raise RuntimeError(f"git cat-file --batch-check gave no answer for {spec!r}")
    return reply in ("blob", "tree", "commit", "tag")


def load(rel):
    return json.load(open(ROOT / rel, encoding="utf-8"))


def vocabulary():
    v = load("manifests/vocabulary.json")
    return v["evidence_classes"], v["status_labels"]


def artifact_exists(ref: str) -> bool:
    if ":" in ref and not re.match(r"^[A-Za-z]:[\\/]", ref):
        rev, path = ref.split(":", 1)
        return _object_exists(f"{rev}:{path}")
    return (ROOT / ref).exists()


def commit_exists(c: str) -> bool:
    return _object_exists(f"{c}^{{commit}}")


def is_ancestor(a: str, b: str) -> bool:
    return _git("merge-base", "--is-ancestor", a, b).returncode == 0


def validate_current_state(state: dict, todo: dict, root: Path | None = None) -> list[str]:
    """root selects the todo archive (default ROOT); artifact paths always resolve against ROOT."""
    err = [f"current_state missing {k}" for k in CURRENT_STATE_KEYS if k not in state]
    if err:
        return err
    _, labels = vocabulary()
    head = state["scientific_head"]["main"]
    if not commit_exists(head):
        err.append(f"scientific_head {head} not a commit")
    elif not is_ancestor(head, "HEAD"):
        err.append(f"scientific_head {head} is not an ancestor of HEAD")
    for br, c in state["scientific_head"].get("unmerged_scientific_branches", {}).items():
        r = _git("rev-parse", "--short=7", br)
        if r.returncode != 0 or not r.stdout.strip().startswith(c[:7]):
            err.append(f"branch {br} does not point at {c}")
    for name, v in state["latest_verdict"].items():
        if v["status"] not in labels:
            err.append(f"latest_verdict {name}: status {v['status']} not in vocabulary")
        if not artifact_exists(v["evidence"]):
            err.append(f"latest_verdict {name}: evidence {v['evidence']} missing")
            continue
        err += [
            f"latest_verdict {name}: {e}" for e in _verdict_semantics(v, state["latest_verdict"])
        ]
    if state["current_gate"]["status"] not in labels:
        err.append("current_gate status not in vocabulary")
    if not artifact_exists(state["current_gate"]["definition"]):
        err.append("current_gate definition missing")
    for ref in state["required_artifacts"]:
        if not artifact_exists(ref):
            err.append(f"required artifact missing: {ref}")
    if not artifact_exists(state["handoff_path"]):
        err.append("handoff_path missing")
    items = {i["id"]: i for i in todo["items"]}
    known = set(items) | {i["id"] for i in todo_store.items(ROOT if root is None else root)}
    live = [i for i in todo["items"] if i["status"] in ("OPEN", "OPEN_AFTER_HARNESS")]
    if live:
        nxt = items.get(state["next_authorized_task"])
        if nxt is None or nxt["status"] not in ("OPEN", "OPEN_AFTER_HARNESS"):
            err.append(
                f"next_authorized_task {state['next_authorized_task']} is not an OPEN TODO item"
            )
    else:
        if state["next_authorized_task"] is not None:
            err.append(
                f"next_authorized_task {state['next_authorized_task']} is set but no TODO item is OPEN"
            )
    locked_ids = {
        i["id"].replace("-", "_").replace(".", "_").upper()
        for i in todo["items"]
        if i["status"] == "LOCKED"
    }
    for g in state["locked_gates"]:
        if g.replace("-", "_").replace(".", "_").upper() not in locked_ids:
            err.append(f"locked gate {g} has no LOCKED TODO item")
    for u in state.get("open_uncertainties", []):
        r = u["route"]
        if not (r in known or r == "record only" or r.split(" ")[0] in state["retired_axes"]):
            err.append(f"open uncertainty routed to unknown {r}")
    src = ROOT / "docs" / "project-sources" / "SUBSTRATE_PROGRAM.md"
    text = src.read_text(encoding="utf-8") if src.exists() else ""
    for axis in state["retired_axes"]:
        if f"`{axis}`" not in text:
            err.append(
                f"retired axis {axis} not defined in docs/project-sources/SUBSTRATE_PROGRAM.md"
            )
    for inv in state["active_invariants"]:
        if f"`{inv}`" not in text:
            err.append(f"invariant {inv} not defined in docs/project-sources/SUBSTRATE_PROGRAM.md")
    return err


def read_artifact(ref: str) -> str:
    if ":" in ref and not re.match(r"^[A-Za-z]:[\\/]", ref):
        return _git("show", ref).stdout
    return (ROOT / ref).read_text(encoding="utf-8")


def _verdict_semantics(entry: dict, all_entries: dict) -> list[str]:
    """Result-vs-test semantics: a gate status comes from the evidence verdict, not pytest."""
    scope = entry.get("scope")
    if scope == "component":
        return (
            []
            if entry.get("component_of") in all_entries
            else ["component entry without known component_of"]
        )
    if scope != "gate":
        return ["scope must be gate or component"]
    try:
        label = json.loads(read_artifact(entry["evidence"])).get("verdict")
    except (json.JSONDecodeError, AttributeError):
        return ["gate evidence is not a JSON object with a verdict"]
    if not isinstance(label, str):
        return ["gate evidence has no verdict field"]
    ov = entry.get("review_override")
    if ov:
        missing = [
            k
            for k in ("evidence_reads", "held_status", "reason", "authority", "lift")
            if not ov.get(k)
        ]
        if missing:
            return [f"review_override missing {missing}"]
        if ov["evidence_reads"] != label:
            return [
                f"review_override.evidence_reads {ov['evidence_reads']} != evidence verdict {label}"
            ]
        return (
            []
            if ov["held_status"] == entry["status"]
            else ["review_override.held_status != status"]
        )
    return (
        []
        if label.endswith("_" + entry["status"])
        else [f"status {entry['status']} contradicts evidence verdict {label}"]
    )


def validate_todo(todo: dict, root: Path | None = None) -> list[str]:
    """Live items plus the archive: ids resolve against both files. root selects the archive only."""
    root = ROOT if root is None else root
    err = []
    statuses = set(todo["statuses"])
    archived = todo_store.items(root)
    every = [i.get("id") for i in todo["items"]] + [i.get("id") for i in archived]
    if len(every) != len(set(every)):
        err.append("duplicate TODO ids")
    known = set(every)
    for it in todo["items"]:
        for k in TODO_KEYS:
            if k not in it:
                err.append(f"{it.get('id')}: missing {k}")
        if it.get("status") not in statuses:
            err.append(f"{it.get('id')}: bad status {it.get('status')}")
        for d in it.get("downstream_unlock", []):
            if d not in known:
                err.append(f"{it['id']}: downstream {d} unknown")
        if it.get("status") in ("OPEN", "OPEN_AFTER_HARNESS", "BLOCKED"):
            for ref in it.get("required_inputs", []):
                if "/" in ref and not artifact_exists(ref.split(" ")[0]):
                    err.append(f"{it['id']}: required input missing {ref}")
    for it in archived:
        for d in it.get("downstream_unlock", []):
            if d not in known:
                err.append(f"{it.get('id')}: downstream {d} unknown")
    err += todo_store.validate_archive(root, todo["items"], TODO_KEYS)
    return err


def validate_estimator(stat: dict) -> list[str]:
    est = stat.get("estimator") or {}
    return [
        f"transient statistic missing estimator.{f}"
        for f in ESTIMATOR_FIELDS
        if est.get(f) in (None, "")
    ]


def visualization_contract() -> dict:
    return load("manifests/visualization_contract.json")


def validate_visualization(rec: dict, contract: dict | None = None) -> list[str]:
    """VISUALIZATION_CONTRACT: construct -> schematic -> initial raster -> work -> final raster -> atlas.

    Additive. Lineages listed as grandfathered ran before the contract and are never reopened.
    """
    contract = contract or visualization_contract()
    lid = rec.get("lineage_id", "?")
    if lid in contract["enforcement"]["grandfathered"] or not rec.get("executed"):
        return []
    field = contract["lineage_field"]
    viz = rec.get(field)
    if viz is None:
        return [f"{lid}: missing {field}; see manifests/visualization_contract.json"]
    if isinstance(viz, dict) and viz.get("exempt"):
        if viz["exempt"] != contract["exemption"]["shape"]["exempt"]:
            return [f"{lid}: unknown {field} exemption {viz['exempt']!r}"]
        if not viz.get("reason"):
            return [f"{lid}: {field} exemption without a reason"]
        # Premise (OPEN-51): no driver ran, declared as a driver_provenance path starting "none", or the
        # lineage is a listed historical exemption at its own commit (never inherited by a child or rerun).
        hist = contract.get("historical_exemptions", {}).get("lineages", {}).get(lid)
        if hist is not None and hist.get("commit") == rec.get("commit"):
            return []
        dp = rec.get("driver_provenance")
        driver = str(dp.get("path", "")) if isinstance(dp, dict) else ""
        if driver == "none" or driver.startswith("none:"):
            return []
        return [f"{lid}: {field} exemption premise unmet: driver_provenance must declare that no driver "
                f"ran ('none: ...'), or the lineage must be listed in historical_exemptions at {rec.get('commit')}"]
    if not isinstance(viz, dict):
        return [f"{lid}: {field} must be an object of stage -> path"]
    err = []
    for stage in contract["order"]:
        path = viz.get(stage)
        if not path:
            err.append(
                f"{lid}: {field} missing stage {stage} ({contract['stages'][stage]['artifact']})"
            )
        elif not artifact_exists(f"{rec['commit']}:{path}"):
            err.append(f"{lid}: {field}.{stage} {path} absent at {rec['commit']}")
    return err


def _json_pointer(doc, pointer: str):
    cur = doc
    for tok in pointer.lstrip("/").split("/"):
        tok = tok.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(tok)]
        else:
            cur = cur[tok]
    return cur


def _observation_check(rec: dict, o: dict) -> list[str]:
    """Optional per-observation `check` {path, json_pointer, expected, tol}: the receipt
    value at the pointer, read at the record's commit, must equal expected within tol."""
    chk = o.get("check")
    if not chk:
        return []
    lid = rec.get("lineage_id", "?")
    keys = ("path", "json_pointer", "expected", "tol")
    missing = [k for k in keys if k not in chk]
    if missing:
        return [f"{lid}: check missing {missing}"]
    if not isinstance(chk, dict) or set(chk) - set(keys):
        return [f"{lid}: check has unknown keys {sorted(set(chk) - set(keys))}"]
    if isinstance(chk["expected"], bool) or not isinstance(chk["expected"], (int, float)) or not math.isfinite(chk["expected"]):
        return [f"{lid}: check expected must be a finite number"]
    if isinstance(chk["tol"], bool) or not isinstance(chk["tol"], (int, float)) or not math.isfinite(chk["tol"]) or chk["tol"] < 0:
        return [f"{lid}: check tol must be a finite non-negative number"]
    ref = f"{rec['commit']}:{chk['path']}"
    try:
        doc = json.loads(read_artifact(ref))
    except (json.JSONDecodeError, OSError):
        return [f"{lid}: check path {chk['path']} unreadable or not JSON at {rec['commit']}"]
    try:
        got = _json_pointer(doc, chk["json_pointer"])
    except (KeyError, IndexError, ValueError, TypeError):
        return [f"{lid}: check pointer {chk['json_pointer']} does not resolve in {chk['path']}"]
    if isinstance(got, bool) or not isinstance(got, (int, float)):
        return [f"{lid}: check pointer {chk['json_pointer']} is not numeric"]
    if not math.isfinite(got):
        return [f"{lid}: check {chk['json_pointer']} = {got} is not finite"]
    if abs(got - chk["expected"]) > chk["tol"]:
        return [
            f"{lid}: check {chk['json_pointer']} = {got} contradicts expected {chk['expected']} (tol {chk['tol']})"
        ]
    return []


def validate_lineage(rec: dict) -> list[str]:
    classes, labels = vocabulary()
    lid = rec.get("lineage_id", "?")
    err = [f"{lid}: missing {k}" for k in LINEAGE_KEYS if k not in rec]
    if err:
        return err
    spec = rec["preexecution_spec"]
    if spec is not None:
        if not (commit_exists(spec["commit"]) and commit_exists(rec["commit"])):
            err.append(f"{lid}: pre-execution or result commit missing")
        elif spec["commit"] == rec["commit"] or not is_ancestor(spec["commit"], rec["commit"]):
            err.append(
                f"{lid}: pre-execution spec {spec['commit']} does not strictly precede {rec['commit']}"
            )
        elif not artifact_exists(f"{spec['commit']}:{spec['path']}"):
            err.append(f"{lid}: spec {spec['path']} absent at {spec['commit']}")
        for p in rec["artifacts"]:
            if not artifact_exists(f"{rec['commit']}:{p}"):
                err.append(f"{lid}: artifact {p} absent at {rec['commit']}")
    elif rec["executed"]:
        err.append(f"{lid}: executed lineage without pre-execution spec")
    for key, want in (
        ("observations", "OBSERVED"),
        ("derived", "DERIVED"),
        ("inferred", "INFERRED"),
    ):
        for o in rec[key]:
            if o.get("evidence_class") not in classes:
                err.append(
                    f"{lid}: {key} entry with unknown evidence class {o.get('evidence_class')}"
                )
            elif o["evidence_class"] != want:
                err.append(f"{lid}: {key} entry labelled {o['evidence_class']} (expected {want})")
            if want == "OBSERVED" and not (
                o.get("receipt") and artifact_exists(f"{rec['commit']}:{o['receipt']}")
            ):
                err.append(f"{lid}: OBSERVED claim without resolvable receipt: {o.get('claim')}")
            if o.get("kind") == "transient":
                err += [f"{lid}: {e}" for e in validate_estimator(o)]
            err += _observation_check(rec, o)
    if rec["verdict"].get("status") not in labels:
        err.append(f"{lid}: verdict status {rec['verdict'].get('status')} not in vocabulary")
    q = rec.get("qualification")
    if q is None and rec.get("introduces_mechanism") and rec["executed"]:
        err.append(
            f"{lid}: executed mechanism lineage without configured/realized/executed/effective qualification"
        )
    if q is not None:
        err += [
            f"{lid}: qualification missing stage {s}" for s in QUALIFICATION_STAGES if s not in q
        ]
    err += validate_visualization(rec)
    return err


def results_coverage(paths: list[str] | None = None) -> list[str]:
    """Every tracked results/*.json is in the sealed registry or named by a lineage record."""
    if paths is None:
        out = _git("ls-files", "results/").stdout.split()
        paths = [p for p in out if p.endswith(".json")]
    reg_text = json.dumps(load("manifests/lineage_registry.json"))
    sealed = {e["path"] for e in load("manifests/sealed_artifacts.json")["artifacts"]}
    return [
        f"unregistered result {p} (not in sealed registry, not named by a lineage record)"
        for p in paths
        if p not in sealed and p not in reg_text
    ]


def validate_sealed_registry(reg: dict) -> list[str]:
    err = []
    arts = reg["artifacts"]
    batch_res = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectname)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        input="".join(f"{e['sealed_in']}:{e['path']}\n" for e in arts),
    )
    if batch_res.returncode != 0:
        stderr = (batch_res.stderr or "").strip()
        raise RuntimeError(
            f"git cat-file --batch-check failed (returncode={batch_res.returncode}): {stderr}"
        )
    batch = batch_res.stdout.splitlines()
    if len(batch) != len(arts):
        return ["sealed registry: git cat-file batch failed"]
    for e, at in zip(arts, batch):
        if at.strip() != e["blob"]:
            err.append(f"sealed {e['path']}: registry blob != {e['sealed_in']}:{e['path']}")
    present = [e for e in reg["artifacts"] if (ROOT / e["path"]).is_file()]
    err += [
        f"sealed {e['path']}: missing from working tree"
        for e in reg["artifacts"]
        if e not in present
    ]
    if present:
        wt_res = subprocess.run(
            ["git", "hash-object", "--stdin-paths"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            input="\n".join(e["path"] for e in present) + "\n",
        )
        if wt_res.returncode != 0:
            stderr = (wt_res.stderr or "").strip()
            raise RuntimeError(
                f"git hash-object --stdin-paths failed (returncode={wt_res.returncode}): {stderr}"
            )
        wt = wt_res.stdout.split()
    else:
        wt = []
    if len(wt) != len(present):
        return err + ["sealed registry: hash-object failed"]
    err += [
        f"sealed {e['path']}: working tree differs from sealed blob"
        for e, h in zip(present, wt)
        if h != e["blob"]
    ]
    return err


def validate_skills(
    skills_dir: Path | None = None,
    required_skills: tuple[str, ...] | None = None,
) -> list[str]:
    err = []
    using_default = skills_dir is None
    skills_dir = skills_dir or ROOT / ".claude" / "skills"
    if not skills_dir.is_dir():
        return [f"skills directory missing: {skills_dir}"]
    skill_dirs = sorted(p for p in skills_dir.glob("*") if p.is_dir())
    if not skill_dirs:
        return [f"skills directory contains no skills: {skills_dir}"]
    req = (
        REQUIRED_PROJECT_SKILLS
        if (required_skills is None and using_default)
        else (required_skills or ())
    )
    for name in req:
        if not (skills_dir / name / "SKILL.md").is_file():
            err.append(f"required project skill missing: {name}")
    sha = re.compile(r"\b[0-9a-f]{7,40}\b")
    state_tokens = re.compile(
        r"V2_LOCAL_OPERATION_(PASS|FAIL|UNRESOLVED)|INTRINSIC_HETEROGENEITY_|low_sm\dp\d"
    )
    for sk in skill_dirs:
        f = sk / "SKILL.md"
        if not f.exists():
            err.append(f"{sk.name}: SKILL.md missing")
            continue
        text = f.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if not m:
            err.append(f"{sk.name}: frontmatter missing")
            continue
        fm = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
        if fm.get("name", "").strip() != sk.name:
            err.append(f"{sk.name}: frontmatter name mismatch")
        if len(fm.get("description", "").strip()) < 40:
            err.append(f"{sk.name}: description too short to trigger")
        if len(text.splitlines()) > SKILL_MAX_LINES:
            err.append(f"{sk.name}: SKILL.md over {SKILL_MAX_LINES} lines")
        if sha.search(text) or state_tokens.search(text):
            err.append(f"{sk.name}: SKILL.md contains project state (commit id or verdict)")
        for ref in re.findall(r"\(references/([^)]+)\)", text):
            if not (sk / "references" / ref).exists():
                err.append(f"{sk.name}: missing reference {ref}")
    return err
