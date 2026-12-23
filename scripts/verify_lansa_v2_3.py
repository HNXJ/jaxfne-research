#!/usr/bin/env python3
"""Verify integrity, disciplinary alignment, and frozen baselines for LANSA v2.3."""
from __future__ import annotations

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V23_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_3"

FROZEN_SHA256 = {
    "paper/_archive/jomission_lansa/main.pdf": "abb150e591655215baf69b32583e7332a62866cc5933d0305bbcc488a841d8f4",
    "paper/_archive/jomission_lansa_v2/main.pdf": "41d535be717f2a4db975c8115b0257b6c31243fa2df3aaf9d9e970fca5c6467a",
    "paper/_archive/jomission_lansa_v2/supplement.pdf": "8babc06f73afda144a296442430832bbc0b12997f75172f17a64381c380a8c93",
    "paper/_archive/jomission_lansa_v2_1/main.pdf": "c594c09f102b263eee99437f36fff238d5dcd9c37a851ca902b8921dff67081c",
    "paper/_archive/jomission_lansa_v2_1/supplement.pdf": "513a8301abb321cfefce6668f6d8c0b3bc9431a26d64b3e7c69f58b94834e8d3",
    "paper/_archive/jomission_lansa_v2_2/main.pdf": "8d51757dfeeded7e9f562163e21c9f313465dca7ca0f5e810f72340709ca0bfd",
    "paper/_archive/jomission_lansa_v2_2/supplement.pdf": "633b8734dfbaa4019b19fa9a31efeebf5ac4f605d9b9a9d01c7ed6352ff82606",
}

FIGURES = [
    "fig1_phenomenon_and_circuit.png",
    "fig2_spiking_spectra_and_lfp.png",
    "fig3_proxy_vs_biophysical_lfp.png",
    "fig4_circuit_perturbations.png",
    "fig5_dipole_geometry_and_areas.png",
    "fig6_identifiability_and_synthesis.png",
]

FORBIDDEN_CODENAMES = [
    r"\bNode\s*0[bc]?\b",
    r"\bCL1\b",
    r"\bRoute\s*A\b",
    r"\bH_CL1_T[34]\b",
    r"\bStage\s*2B\b",
    r"\bO38s\b",
    r"\bEPH1\b",
    r"\bT8B\b",
    r"\bPVE-KIN-1b\b",
    r"\bKTM\b",
]

REQUIRED_NUMBERS = [
    "0.8595",
    "0.3651",
    "0/324",
    "0.6485",
    "0.6766",
    "0/64",
    "4.98",
    "0.0156",
    "12.822",
    "50.27",
    "0.0234",
    "0.3034",
    "535.82",
    "14.86",
    "0.2005",
]


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    # 1. Frozen baselines untouched
    for rel, expected in FROZEN_SHA256.items():
        p = ROOT / rel
        assert p.exists(), f"Missing frozen baseline: {rel}"
        actual = sha256(p)
        assert actual == expected, f"Frozen baseline mutated: {rel} ({actual} != {expected})"

    # 2. v2.3 files & 6 figures exist
    main_tex = (V23_DIR / "main.tex").read_text()
    supp_tex = (V23_DIR / "supplement.tex").read_text()
    bib_tex = (V23_DIR / "refs.bib").read_text()
    for fname in ["main.pdf", "supplement.pdf"]:
        assert (V23_DIR / fname).exists(), f"Missing {fname}"
    for fig in FIGURES:
        fp = V23_DIR / "figures" / fig
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing/empty figure: {fig}"
        assert fig in main_tex, f"Figure not referenced in main.tex: {fig}"

    # 3. Zero internal codenames or local filesystem paths
    for label, txt in [("main.tex", main_tex), ("supplement.tex", supp_tex), ("refs.bib", bib_tex)]:
        for pat in FORBIDDEN_CODENAMES:
            assert not re.search(pat, txt), f"Forbidden internal codename {pat!r} in {label}"
        assert "/mnt/" not in txt and "/home/" not in txt, f"Path leak in {label}"

    # 4. Pillars cited and present
    assert "Bastos2020" in main_tex and "Bastos2020" in bib_tex, "Missing Bastos2020"
    assert "Herrera2026" in main_tex and "Herrera2026" in bib_tex, "Missing Herrera2026"
    assert "OWNER\\_METADATA\\_PENDING" in main_tex, "Anonymous metadata placeholder missing"

    # 5. Sealed numbers preserved
    for num in REQUIRED_NUMBERS:
        assert num in main_tex, f"Missing sealed value {num!r} in main.tex"

    print("VERIFY_LANSA_V2_3_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
