"""Build the proposed M4 archive manifest from a clean clone at the candidate commit (stdlib + git only).

Usage: make_m4_manifest.py CLONE_DIR PAPER_SUBDIR MANIFEST_FILE PROVENANCE_TSV OUT_TSV EXCLUDE_TXT
- CLONE_DIR: a clone checked out at the candidate commit, LFS content downloaded.
- PAPER_SUBDIR: paper/jomission_lansa (relative to the clone root), used only to locate data/.
- MANIFEST_FILE: the 281-file hash manifest ("sha256  path").
- PROVENANCE_TSV: code rows (row, path, commit_of_last_change, blob_sha1).
- EXCLUDE_TXT: paths that must not be proposed for the archive (restricted candidates), one per line.
Output: one row per proposed path. Rights are never inferred: rights_status is UNKNOWN for every row.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

clone, _paper, manifest, prov, out, excl = sys.argv[1:7]
clone = Path(clone)


def git(*args):
    return subprocess.run(["git", "-C", str(clone), *args], check=True, capture_output=True, text=True).stdout


def sha256(path):
    h = hashlib.sha256()
    with (clone / path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


manifest_rows = []
for line in Path(manifest).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    digest, path = line.split("  ", 1)
    manifest_rows.append((path, digest))
manifest_paths = {p for p, _ in manifest_rows}
expected = dict(manifest_rows)

prov_rows = []
for line in Path(prov).read_text(encoding="utf-8").splitlines()[1:]:
    r, path, commit, blob = line.split("\t")
    prov_rows.append((r, path, commit, blob))
prov_paths = {p for _, p, _, _ in prov_rows}

lfs_paths = set()
for line in git("lfs", "ls-files", "-l").splitlines():
    parts = line.split()
    lfs_paths.add(parts[2])

excluded = {x.strip() for x in Path(excl).read_text(encoding="utf-8").splitlines() if x.strip()}
all_paths = sorted((manifest_paths | prov_paths | lfs_paths) - excluded)
ls_s = {}
for line in git("ls-files", "-s").splitlines():
    meta, path = line.split("\t", 1)
    mode, oid, _stage = meta.split()
    ls_s[path] = (mode, oid)

rows = []
bad = []
for p in all_paths:
    mode, blob = ls_s.get(p, ("NA", "NA"))
    if mode == "120000":
        cls, digest = "symlink", "NA"
        target = git("show", f"HEAD:{p}").strip()
        note = "symlink to " + target
    elif p in lfs_paths:
        cls = "lfs-object"
        digest = sha256(p)
        note = ""
    else:
        cls = "regular"
        digest = sha256(p) if (clone / p).exists() else "MISSING"
        note = ""
    if p in expected:
        if digest != expected[p] and cls != "symlink":
            bad.append((p, digest, expected[p]))
        in_manifest = "Y"
    else:
        in_manifest = "N"
    if p in prov_paths:
        commit = next(c for _, q, c, _ in prov_rows if q == p)
        cls = cls if cls != "regular" else "code-commit"
        note = (note + " code-provenance row; expect blob " + next(b for _, q, _, b in prov_rows if q == p)).strip()
    else:
        commit = git("log", "-1", "--format=%H", "--", p).strip() or "NA"
    rows.append((p, cls, in_manifest, digest, mode, blob, commit, "proposed", "UNKNOWN-owner-decision", note))

with open(out, "w", encoding="utf-8") as fh:
    fh.write("path\tclass\tin_hash_manifest\tsha256\tgit_mode\tgit_blob\tcommit_of_last_change\tarchive_status\trights_status\tnote\n")
    for r in rows:
        fh.write("\t".join(r) + "\n")

from collections import Counter
print("rows", len(rows))
print("classes", dict(Counter(r[1] for r in rows)))
print("in_hash_manifest", dict(Counter(r[2] for r in rows)))
print("hash mismatches vs manifest", len(bad))
for b in bad[:5]:
    print("  MISMATCH", b)
print("excluded", sorted(excluded))
