#!/usr/bin/env python3
"""Independent verification script for Fixation v3 manuscript & frozen Fixation v1/v2 PDFs."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V3_DIR = ROOT / "paper" / "_archive" / "jomission_fixation_v3"
FROZEN_SHA256 = {
    "paper/_archive/jomission_fixation_v1/main.pdf": "849e7d4feafe0992eb63849ce2c21500b5c078b0f471288d01c35a67021d5ef4",
    "paper/_archive/jomission_fixation_v2/main.pdf": "cbda5ea75b9b4f4b93484c42a89fe92c88a15e9900eca0a7b4d14569294cfeb1",
}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    errors: list[str] = []

    for rel, expected in FROZEN_SHA256.items():
        p = ROOT / rel
        if not p.exists():
            errors.append(f"Missing frozen artifact: {rel}")
        else:
            got = _sha256(p)
            if got != expected:
                errors.append(f"Frozen SHA mismatch for {rel}: expected {expected}, got {got}")

    tr_json = ROOT / "results" / "fixation_boat" / "stage1_temporal_representation_and_objectives_2025.json"
    if not tr_json.exists():
        errors.append(f"Missing required JSON receipt: {tr_json.relative_to(ROOT)}")
    else:
        d = json.loads(tr_json.read_text(encoding="utf-8"))
        if d.get("seed") != 2025 or d.get("held_out_seed_2026_untouched") is not True:
            errors.append(f"Seed 2026 lock invariant violated in {tr_json.name}")

    main_tex = V3_DIR / "main.tex"
    main_pdf = V3_DIR / "main.pdf"
    refs_bib = V3_DIR / "refs.bib"
    for req in (main_tex, main_pdf, refs_bib):
        if not req.exists():
            errors.append(f"Missing required v3 file: {req.relative_to(ROOT)}")

    figs = sorted((V3_DIR / "figures").glob("*.png")) if (V3_DIR / "figures").exists() else []
    for req_fig in (
        "fig_fixation_v3_temporal_representation_and_objectives.png",
        "fig_fixation_v3_bio_readout_learning.png",
    ):
        if not (V3_DIR / "figures" / req_fig).exists():
            errors.append(f"Missing required v3 figure: {req_fig}")

    if main_tex.exists():
        mtxt = main_tex.read_text(encoding="utf-8")
        for f in figs:
            if f.name not in mtxt:
                errors.append(f"Figure not referenced in main.tex: {f.name}")
        if re.search(r"(?<!\^)(?<!\{)\*\*", mtxt):
            errors.append("Stray Markdown '**' found in main.tex")
        for req_str in ("0.410", "84.67", "0.897", "0.935", "seed 2026"):
            if req_str not in mtxt:
                errors.append(f"Missing required v3 number/phrase {req_str!r} in main.tex")
        for pat in (r"/mnt/", r"/home/"):
            if re.search(pat, mtxt):
                errors.append(f"Forbidden path {pat!r} found in main.tex")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"VERIFY_FIXATION_V3_PASS (2 frozen PDFs verified; {len(figs)} figs; "
        f"main.pdf={main_pdf.stat().st_size} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
