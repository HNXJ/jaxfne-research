#!/usr/bin/env python3
"""Independent verification script for Fixation v4 manuscript & frozen Fixation v1/v2/v3 PDFs."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V4_DIR = ROOT / "paper" / "_archive" / "jomission_fixation_v4"
FROZEN_SHA256 = {
    "paper/_archive/jomission_fixation_v1/main.pdf": "849e7d4feafe0992eb63849ce2c21500b5c078b0f471288d01c35a67021d5ef4",
    "paper/_archive/jomission_fixation_v2/main.pdf": "cbda5ea75b9b4f4b93484c42a89fe92c88a15e9900eca0a7b4d14569294cfeb1",
    "paper/_archive/jomission_fixation_v3/main.pdf": "3a177b42489520fca3478d5167a2bd1b97d806529a796ef2a982b4aa53a42ed0",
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

    acq_json = ROOT / "results" / "fixation_boat" / "stage1_acquisition_vs_retention_2025.json"
    if not acq_json.exists():
        errors.append(f"Missing required JSON receipt: {acq_json.relative_to(ROOT)}")
    else:
        d = json.loads(acq_json.read_text(encoding="utf-8"))
        if d.get("seed") != 2025 or d.get("held_out_seed_2026_untouched") is not True:
            errors.append(f"Seed 2026 lock invariant violated in {acq_json.name}")

    main_tex = V4_DIR / "main.tex"
    main_pdf = V4_DIR / "main.pdf"
    refs_bib = V4_DIR / "refs.bib"
    for req in (main_tex, main_pdf, refs_bib):
        if not req.exists():
            errors.append(f"Missing required v4 file: {req.relative_to(ROOT)}")

    figs = sorted((V4_DIR / "figures").glob("*.png")) if (V4_DIR / "figures").exists() else []
    for req_fig in (
        "fig_fixation_v3_temporal_representation_and_objectives.png",
        "fig_fixation_v3_bio_readout_learning.png",
        "fig_fixation_v4_acquisition_vs_retention.png",
    ):
        if not (V4_DIR / "figures" / req_fig).exists():
            errors.append(f"Missing required v4 figure: {req_fig}")

    if main_tex.exists():
        mtxt = main_tex.read_text(encoding="utf-8")
        for f in figs:
            if f.name not in mtxt:
                errors.append(f"Figure not referenced in main.tex: {f.name}")
        if re.search(r"(?<!\^)(?<!\{)\*\*", mtxt):
            errors.append("Stray Markdown '**' found in main.tex")
        for req_str in ("5.033", "3.559", "2.516", "B4\\_annealed\\_eta", "B6\\_local\\_synaptic\\_consolidation", "seed 2026"):
            if req_str not in mtxt:
                errors.append(f"Expected Fixation v4 content missing in main.tex: {req_str!r}")

    if main_pdf.exists() and main_pdf.stat().st_size < 100000:
        errors.append(f"main.pdf suspiciously small: {main_pdf.stat().st_size} bytes")

    if errors:
        print("VERIFY_FIXATION_V4_FAIL")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"VERIFY_FIXATION_V4_PASS: {len(figs)} figures, all 3 frozen PDFs verified, "
        f"main.pdf={main_pdf.stat().st_size} bytes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
