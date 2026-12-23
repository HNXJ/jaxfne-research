#!/usr/bin/env python3
"""Independent verification script for LANSA v2.5 candidate & 11 frozen baseline PDFs."""
from __future__ import annotations

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V25_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_5"

FROZEN_SHA256 = {
    "paper/_archive/jomission_lansa/main.pdf": "abb150e591655215baf69b32583e7332a62866cc5933d0305bbcc488a841d8f4",
    "paper/_archive/jomission_lansa_v2/main.pdf": "41d535be717f2a4db975c8115b0257b6c31243fa2df3aaf9d9e970fca5c6467a",
    "paper/_archive/jomission_lansa_v2/supplement.pdf": "8babc06f73afda144a296442430832bbc0b12997f75172f17a64381c380a8c93",
    "paper/_archive/jomission_lansa_v2_1/main.pdf": "c594c09f102b263eee99437f36fff238d5dcd9c37a851ca902b8921dff67081c",
    "paper/_archive/jomission_lansa_v2_1/supplement.pdf": "513a8301abb321cfefce6668f6d8c0b3bc9431a26d64b3e7c69f58b94834e8d3",
    "paper/_archive/jomission_lansa_v2_2/main.pdf": "8d51757dfeeded7e9f562163e21c9f313465dca7ca0f5e810f72340709ca0bfd",
    "paper/_archive/jomission_lansa_v2_2/supplement.pdf": "633b8734dfbaa4019b19fa9a31efeebf5ac4f605d9b9a9d01c7ed6352ff82606",
    "paper/_archive/jomission_lansa_v2_3/main.pdf": "6f928f1923abdc6909093d495b8b60b827d28f0b82ce30780fe3f01c60ca3cae",
    "paper/_archive/jomission_lansa_v2_3/supplement.pdf": "8377797cbba2fc07827df705950b9666a579f776a6e0e8fe741721a474cf3304",
    "paper/_archive/jomission_lansa_v2_4/main.pdf": "a19453d1a6ad4c03047d6e3eab3c7bf52f70fddaa5c2a3444f3f4f41a94a4c7c",
    "paper/_archive/jomission_lansa_v2_4/supplement.pdf": "6ddcc0bbcf7dc9859a4f30f7dc184f9d0f64ec4548713fa4c757132db502f4d8",
}

FORBIDDEN_CODENAMES = [
    r"\bNode\s*0[bc]?\b",
    r"\bCL1\b",
    r"\bRoute\s*A\b",
    r"\bH_CL1_T[34]\b",
    r"\bStage\s*2[AB]\b",
    r"\bO38s\b",
    r"\bEPH1\b",
    r"\bT8B\b",
    r"\bPVE-KIN-1b\b",
    r"\bKTM\b",
]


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
                errors.append(f"Frozen hash mismatch for {rel}: expected {expected}, got {got}")

    main_tex = V25_DIR / "main.tex"
    supp_tex = V25_DIR / "supplement.tex"
    main_pdf = V25_DIR / "main.pdf"
    supp_pdf = V25_DIR / "supplement.pdf"

    for req in [main_tex, supp_tex, V25_DIR / "refs.bib", main_pdf, supp_pdf]:
        if not req.exists():
            errors.append(f"Missing required v2.5 file: {req.relative_to(ROOT)}")

    main_figs = sorted((V25_DIR / "figures").glob("fig*.png")) if (V25_DIR / "figures").exists() else []
    supp_figs = sorted((V25_DIR / "supplement_figures").glob("figS*.png")) if (V25_DIR / "supplement_figures").exists() else []
    if len(main_figs) != 7:
        errors.append(f"Expected 7 main figures, found {len(main_figs)}")
    if len(supp_figs) != 26:
        errors.append(f"Expected 26 supplementary figures, found {len(supp_figs)}")

    if main_tex.exists():
        mtxt = main_tex.read_text(encoding="utf-8")
        for f in main_figs:
            if f.name not in mtxt:
                errors.append(f"Main figure not referenced in main.tex: {f.name}")
        if "**" in mtxt:
            errors.append("Markdown '**' typo found in main.tex")
        if "[OWNER\\_METADATA\\_PENDING" not in mtxt:
            errors.append("Missing [OWNER_METADATA_PENDING] placeholder in main.tex")
        if "R_a \\in \\{75, 150, 300\\}" not in mtxt:
            errors.append("Missing R_a unit precision correction in Methods of main.tex")
        for pat in FORBIDDEN_CODENAMES + [r"/mnt/", r"/home/"]:
            if re.search(pat, mtxt):
                errors.append(f"Forbidden pattern {pat!r} found in main.tex")

    if supp_tex.exists():
        stxt = supp_tex.read_text(encoding="utf-8")
        for f in supp_figs:
            if f.name not in stxt:
                errors.append(f"Supplement figure not referenced in supplement.tex: {f.name}")
        if "**" in stxt:
            errors.append("Markdown '**' typo found in supplement.tex")
        for pat in FORBIDDEN_CODENAMES + [r"/mnt/", r"/home/"]:
            if re.search(pat, stxt):
                errors.append(f"Forbidden pattern {pat!r} found in supplement.tex")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"VERIFY_LANSA_V2_5_PASS (11 frozen PDFs verified; 7 main + 26 supplement figs; main.pdf={main_pdf.stat().st_size} B, supplement.pdf={supp_pdf.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
