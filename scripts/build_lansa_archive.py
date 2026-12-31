#!/usr/bin/env python3
"""Make the LANSA-only archive (code, results, proofs, manuscript v6.2) that HN can publish on Zenodo.

The files come from one commit, not from the working tree. The scripts are those of the programmes the
manuscript reports, plus every repository module they import and every tracked data file or sealed plan
they name. manifests/current_state.json is cut down to the one field the scripts read. The
tables in WITHHELD have no licence this project can pass on, so they are left out. Nothing is uploaded.

    python scripts/build_lansa_archive.py OUT_DIR [--commit REV]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_SCRIPTS = re.compile(
    r"scripts/((run|analyze)_lansa_(p\d|v5_)|explore_lansa_p\d|build_lansa_(v[56]|main_|older_)|generate_(lansa_v5|p[4-8]_)|verify_lansa_v6"
    r"|import_lansa_|allen_v1_import|extract_chen2023)\w*\.py")
WHOLE_FOLDERS = ("results/lansa_divergence/", "formal/lansa_lean/", "works/lansa/paper/")
SINGLE_FILES = ("LICENSE", "THIRD_PARTY.md", "pyproject.toml", "manifests/environment.json",
                "manifests/harness/jaxfne_reference.json",
                "scripts/build_lansa_archive.py", "scripts/build_lansa_biorxiv_upload.py")
WITHHELD = {
    "docs/laminar_motif/data/lansa_lfp_Y.json",
    "docs/laminar_motif/data/lansa_density_X.json",
    "results/anatomy/macaque_population_tensor.json",
    "results/anatomy/chen2023_summary.json",
    "results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json",
}
# Plans that also cover the omission and fixation studies. Their scripts need them, so those do not finish here.
MIXED_PLANS = {f"docs/programme/SPEC_{n}_2026-12-14.md" for n in (
    "P0_P1_REFERENCE_REORIENTATION", "P1B_MECHANISTIC_RESOLUTION", "P2_HERRERA_AND_MULTIAREA_GLO")} | {
    "docs/laminar_motif/SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"}
NAMED = re.compile(r"docs/laminar_motif/(data/|SPEC_)|docs/programme/SPEC_|results/(anatomy|lansa_nulls)/")
README = "works/lansa/info/biorxiv/ARCHIVE_README.md"


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def imported(source: str, tracked: set[str], path: str) -> set[str]:
    """Repository files that this Python source imports, package __init__ files included."""
    package = path.rsplit("/", 1)[0].split("/")
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            stem = ".".join([*base, *([node.module] if node.module else [])])
            names |= {stem} | {f"{stem}.{a.name}" for a in node.names}
    out: set[str] = set()
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            p = "/".join(parts[:i])
            out |= {f"{p}.py", f"{p}/__init__.py", f"scripts/{p}.py"} & tracked
    return out


def select(tracked: set[str], read: dict[str, str] | None = None, commit: str = "HEAD") -> list[str]:
    """The archive's file list at a commit."""
    cache = {} if read is None else read

    def text(p: str) -> str:
        if p not in cache:
            cache[p] = git("show", f"{commit}:{p}").decode("utf-8")
        return cache[p]

    code: set[str] = set()
    todo = {p for p in tracked if ROOT_SCRIPTS.fullmatch(p)}
    while todo:
        p = todo.pop()
        code.add(p)
        todo |= imported(text(p), tracked, p) - code
    said = "\n".join(text(p) for p in code)
    # A name shared by several files, such as summary.json, says nothing about which one is meant.
    shared = Counter(p.rsplit("/", 1)[-1] for p in tracked)
    data = {p for p in tracked if NAMED.match(p) and p.endswith((".json", ".md"))
            and shared[p.rsplit("/", 1)[1]] == 1 and p.rsplit("/", 1)[1] in said}
    whole = {p for p in tracked if p.startswith(WHOLE_FOLDERS)}
    missing = set(SINGLE_FILES) - tracked
    if missing:
        raise SystemExit(f"not in the commit: {sorted(missing)}")
    return sorted((code | data | whole | set(SINGLE_FILES)) - WITHHELD - MIXED_PLANS)


def build(out_dir: Path, commit: str) -> Path:
    sha = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    tracked = set(git("ls-tree", "-r", "--name-only", sha).decode().splitlines())
    paths = select(tracked, commit=sha)
    blobs = {p: git("show", f"{sha}:{p}") for p in paths}
    pointers = [p for p, b in blobs.items() if b.startswith(b"version https://git-lfs")]
    if pointers:
        raise SystemExit(f"LFS pointers instead of content: {pointers}")
    blobs["README.md"] = git("show", f"{sha}:{README}").decode("utf-8").replace("{COMMIT}", sha).encode()
    version = json.loads(git("show", f"{sha}:manifests/current_state.json"))["jaxfne_version"]
    blobs["manifests/current_state.json"] = (json.dumps({"jaxfne_version": version}) + "\n").encode()
    blobs["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {p}\n" for p, b in sorted(blobs.items())).encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "LANSA_v6_2_code_and_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(blobs):  # fixed dates, so one commit always gives one archive
            z.writestr(zipfile.ZipInfo(f"LANSA_v6_2/{p}", (2026, 1, 1, 0, 0, 0)), blobs[p], zipfile.ZIP_DEFLATED)
    print(f"{out}\n{len(blobs)} files, {out.stat().st_size / 1e6:.1f} MB, commit {sha}\nsha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--commit", default="HEAD")
    a = ap.parse_args()
    build(a.out_dir, a.commit)
