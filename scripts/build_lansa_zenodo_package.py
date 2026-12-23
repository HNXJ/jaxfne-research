#!/usr/bin/env python3
"""D5: Build and verify local Zenodo Class-A staging package (hold publication & access terms)."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "_archive" / "jomission_lansa"
STAGING = Path("/home/hamm/.cache/claude-tmp/lansa_zenodo_staging")
RECEIPT = ROOT / "docs" / "receipts" / "zenodo_staging_2026-12-04.md"

CLASS_B_EXCLUDED = {
    "docs/laminar_motif/data/lansa_density_X.json",
    "docs/laminar_motif/data/lansa_lfp_Y.json",
}
MANIFESTS = [
    PAPER / "data" / "sources_sha256.txt",
    PAPER / "data" / "o38s_sha256.txt",
    PAPER / "data" / "outside_d6_sha256.txt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True, exist_ok=True)

    entries: dict[str, str] = {}
    for mf in MANIFESTS:
        for line in mf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            h, rel = line.split(None, 1)
            rel = rel.strip()
            if rel in CLASS_B_EXCLUDED:
                continue
            entries[rel] = h

    # Also include provenance & metadata files (Class A)
    extra = [
        "pyproject.toml",
        "manifests/environment.json",
        "paper/_archive/jomission_lansa/data/code_provenance.tsv",
        "paper/_archive/jomission_lansa/data/m4_dependencies.md",
        "paper/_archive/jomission_lansa/data/m4_access_terms_template.md",
        "paper/_archive/jomission_lansa/data/zenodo_metadata_draft.json",
        "paper/_archive/jomission_lansa/data/sources_sha256.txt",
        "paper/_archive/jomission_lansa/data/o38s_sha256.txt",
        "paper/_archive/jomission_lansa/data/outside_d6_sha256.txt",
    ]
    for rel in extra:
        entries[rel] = sha256_file(ROOT / rel)

    # Stage & verify
    manifest_rows = ["path\tclass\tsha256\tarchive_status\trights_status"]
    verified = 0
    for rel in sorted(entries):
        assert rel not in CLASS_B_EXCLUDED, f"Class B leaked: {rel}"
        src = ROOT / rel
        dst = STAGING / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        got = sha256_file(dst)
        assert got == entries[rel], f"Staged SHA mismatch for {rel}"
        verified += 1
        manifest_rows.append(f"{rel}\tA\t{got}\tstaged_local\t[OWNER]")

    # Explicitly confirm Class B absent
    for cb in CLASS_B_EXCLUDED:
        assert not (STAGING / cb).exists()

    (PAPER / "data" / "m4_archive_manifest.tsv").write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in STAGING.rglob("*") if p.is_file())
    lines = [
        "# Receipt: Local Zenodo Class-A Staging Package (2026-12-04)",
        "",
        "- **Status:** Staged and verified locally in `/home/hamm/.cache/claude-tmp/lansa_zenodo_staging` (publication and access-term declarations held per owner decision D5).",
        f"- **Class A files staged & SHA-256 verified:** **{verified}**",
        f"- **Total staged size:** **{total_bytes / (1024 * 1024):.2f} MiB** (`{total_bytes}` bytes)",
        "- **Class B exclusion check:** `0` Class B files (`lansa_density_X.json`, `lansa_lfp_Y.json`) present in staging tree.",
        "- **Metadata draft:** `paper/_archive/jomission_lansa/data/zenodo_metadata_draft.json` (`[OWNER]` placeholders preserved).",
        "- **Archive manifest updated:** `paper/_archive/jomission_lansa/data/m4_archive_manifest.tsv`.",
    ]
    RECEIPT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.rmtree(STAGING)
    print(f"ZENODO_STAGING_PASS: verified={verified}, bytes={total_bytes}, class_b=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
