#!/usr/bin/env python3
"""Independent verification script for Fixation v2 manuscript & frozen Fixation v1 PDF."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "paper" / "_archive" / "jomission_fixation_v2"
V1_PDF = ROOT / "paper" / "_archive" / "jomission_fixation_v1" / "main.pdf"
V1_SHA256 = "849e7d4feafe0992eb63849ce2c21500b5c078b0f471288d01c35a67021d5ef4"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    errors: list[str] = []

    if not V1_PDF.exists():
        errors.append("Missing frozen paper/_archive/jomission_fixation_v1/main.pdf")
    else:
        got = _sha256(V1_PDF)
        if V1_SHA256 != "TBD" and got != V1_SHA256:
            errors.append(f"Frozen v1 PDF SHA mismatch: expected {V1_SHA256}, got {got}")

    bio_json = ROOT / "results" / "fixation_boat" / "stage1_oracle_convergence_and_bio_plasticity_2025.json"
    diag_json = ROOT / "results" / "fixation_boat" / "stage1_diagnostic_oracle_and_5factor_audit_2025.json"
    for p in (bio_json, diag_json):
        if not p.exists():
            errors.append(f"Missing required JSON receipt: {p.relative_to(ROOT)}")
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("seed") != 2025 or d.get("held_out_seed_2026_untouched") is not True:
                errors.append(f"Seed 2026 lock invariant violated in {p.name}")

    main_tex = V2_DIR / "main.tex"
    main_pdf = V2_DIR / "main.pdf"
    refs_bib = V2_DIR / "refs.bib"
    for req in (main_tex, main_pdf, refs_bib):
        if not req.exists():
            errors.append(f"Missing required v2 file: {req.relative_to(ROOT)}")

    figs = sorted((V2_DIR / "figures").glob("*.png")) if (V2_DIR / "figures").exists() else []
    for req_fig in ("fig_fixation_v2_oracle_cost_landscape.png", "fig_fixation_v2_five_factor_decomposition.png"):
        if not (V2_DIR / "figures" / req_fig).exists():
            errors.append(f"Missing required v2 figure: {req_fig}")

    if main_tex.exists():
        mtxt = main_tex.read_text(encoding="utf-8")
        for f in figs:
            if f.name not in mtxt:
                errors.append(f"Figure not referenced in main.tex: {f.name}")
        if re.search(r"(?<!\^)(?<!\{)\*\*", mtxt):
            errors.append("Stray Markdown '**' found in main.tex")
        for req_str in ("577.67", "167.21", "90.0", "0.410", "-0.288", "0.571", "seed 2026"):
            if req_str not in mtxt:
                errors.append(f"Missing required v2 number/phrase {req_str!r} in main.tex")
        for pat in (r"/mnt/", r"/home/"):
            if re.search(pat, mtxt):
                errors.append(f"Forbidden path {pat!r} found in main.tex")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"VERIFY_FIXATION_V2_PASS (frozen v1 PDF verified; {len(figs)} figs; "
        f"main.pdf={main_pdf.stat().st_size} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
