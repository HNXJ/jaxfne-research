#!/usr/bin/env python3
"""Independent verification script for LANSA v2.12 publication candidate & 25 frozen historical PDFs."""
from __future__ import annotations

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V212_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_12"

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
    "paper/_archive/jomission_lansa_v2_5/main.pdf": "a2677914ea50eb583ca529873df4aae28bc6e5c5562b204a364d3ec767e75a23",
    "paper/_archive/jomission_lansa_v2_5/supplement.pdf": "6e43e1af5b47aca040239260398e8bc1c07019489b720cb2f3e92796437efaf5",
    "paper/_archive/jomission_lansa_v2_6/main.pdf": "16a3becc4b4665819fe1a4d0a31c8fe24c8379fab15f8e56e8aa878940f4b7ff",
    "paper/_archive/jomission_lansa_v2_6/supplement.pdf": "0268b7e87087933067f5b28eeaf9ace938dcd15f7dd746e3b5278da9059f5d03",
    "paper/_archive/jomission_lansa_v2_7/main.pdf": "05beab0ed91320fded4c726e3b94dc5886da00577e310ef935ed33adbc54498f",
    "paper/_archive/jomission_lansa_v2_7/supplement.pdf": "030aa47ae8edfd812170e3f79c671180342044cb63e35a9df4788dcf59b5de05",
    "paper/_archive/jomission_lansa_v2_8/main.pdf": "36bb17f451dcada0c8c4a317bfe005930a902372d98a116af6fa11e81e42e1da",
    "paper/_archive/jomission_lansa_v2_8/supplement.pdf": "87b5b414cd4bad86698303c9c5daa18e88a2d3b7407981d79dccc8022768bc2c",
    "paper/_archive/jomission_lansa_v2_9/main.pdf": "01df46f0cf1cd897031c0ce80ee71a66caf81460e9ceebf91afef0fe17a73a9a",
    "paper/_archive/jomission_lansa_v2_9/supplement.pdf": "3ca0919efccae144dacd4a544a12fd0499e86016524c268f164d73d7cc23e9e3",
    "paper/_archive/jomission_lansa_v2_10/main.pdf": "954bf9a3ac809ff5bd3eec51bacb7a20d6701675e7a2ce8381c5521cc37afcf3",
    "paper/_archive/jomission_lansa_v2_10/supplement.pdf": "1f6e7769d6fd661b881d55d7e583cb0297ba3cf1c615afdc83482441545c942a",
    "paper/_archive/jomission_lansa_v2_11/main.pdf": "817f4d259d7ffefce90e65366bc5265269a6acae5a4bd8e88e171fec02c3457e",
    "paper/_archive/jomission_lansa_v2_11/supplement.pdf": "7e3384a570f16b0cbeea2011dafa19aaa3eaa7ce6e53dc88ab6d2e55714a6fa7",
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

    ms_json = ROOT / "results" / "lansa_divergence" / "mode_selective_and_ephaptic_sweep_v1.json"
    if not ms_json.exists():
        errors.append(f"Missing required JSON receipt: {ms_json.relative_to(ROOT)}")

    main_tex = V212_DIR / "main.tex"
    supp_tex = V212_DIR / "supplement.tex"
    refs_bib = V212_DIR / "refs.bib"
    main_pdf = V212_DIR / "main.pdf"
    supp_pdf = V212_DIR / "supplement.pdf"

    for req in [main_tex, supp_tex, refs_bib, main_pdf, supp_pdf]:
        if not req.exists():
            errors.append(f"Missing required v2.12 file: {req.relative_to(ROOT)}")

    main_figs = sorted((V212_DIR / "figures").glob("fig*.png")) if (V212_DIR / "figures").exists() else []
    supp_figs = sorted((V212_DIR / "supplement_figures").glob("figS*.png")) if (V212_DIR / "supplement_figures").exists() else []
    if len(main_figs) != 12:
        errors.append(f"Expected 12 main figures, found {len(main_figs)}")
    if len(supp_figs) != 32:
        errors.append(f"Expected 32 supplementary figures, found {len(supp_figs)}")

    if main_tex.exists():
        mtxt = main_tex.read_text(encoding="utf-8")
        for f in main_figs:
            if f.name not in mtxt:
                errors.append(f"Main figure not referenced in main.tex: {f.name}")
        if "**" in mtxt or "`" in mtxt:
            errors.append("Stray Markdown '**' or backtick '`' found in main.tex")
        for req_phrase in ("9.24", "6.68", "0.394", "1.733", "0.8880", "2.656", "unstructured singular-value margin"):
            if req_phrase not in mtxt:
                errors.append(f"Missing required v2.12 phrase {req_phrase!r} in main.tex")
        for pat in FORBIDDEN_CODENAMES + [r"/mnt/", r"/home/"]:
            if re.search(pat, mtxt):
                errors.append(f"Forbidden pattern {pat!r} found in main.tex")

    if supp_tex.exists():
        stxt = supp_tex.read_text(encoding="utf-8")
        for f in supp_figs:
            if f.name not in stxt:
                errors.append(f"Supplement figure not referenced in supplement.tex: {f.name}")
        if "**" in stxt or "`" in stxt:
            errors.append("Stray Markdown '**' or backtick '`' found in supplement.tex")
        for pat in FORBIDDEN_CODENAMES + [r"/mnt/", r"/home/"]:
            if re.search(pat, stxt):
                errors.append(f"Forbidden pattern {pat!r} found in supplement.tex")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"VERIFY_LANSA_V2_12_PASS: {len(main_figs)} main figs, {len(supp_figs)} supp figs, "
        f"25 frozen PDFs intact, main.pdf={main_pdf.stat().st_size}B, supplement.pdf={supp_pdf.stat().st_size}B"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
