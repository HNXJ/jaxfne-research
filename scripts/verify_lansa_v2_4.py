#!/usr/bin/env python3
"""Verify integrity, scientific-claim corrections, and frozen baselines for LANSA v2.4."""
from __future__ import annotations

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
V24_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_4"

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
}

FIGURES = [
    "fig1_phenomenon_and_anatomy.png",
    "fig2_spiking_and_laminar_spectra.png",
    "fig3_measurement_models_and_lfp_divergence.png",
    "fig4_compartment_perturbations.png",
    "fig5_apical_geometry_and_macaque_areas.png",
    "fig6_source_identifiability_and_csd.png",
    "fig7_integrative_model.png",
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


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    for rel, expected in FROZEN_SHA256.items():
        p = ROOT / rel
        assert p.exists(), f"Missing frozen baseline: {rel}"
        actual = sha256(p)
        assert actual == expected, f"Frozen baseline mutated: {rel} ({actual} != {expected})"

    main_tex = (V24_DIR / "main.tex").read_text()
    supp_tex = (V24_DIR / "supplement.tex").read_text()
    bib_tex = (V24_DIR / "refs.bib").read_text()

    for fname in ["main.pdf", "supplement.pdf"]:
        assert (V24_DIR / fname).exists(), f"Missing {fname}"
    for fig in FIGURES:
        fp = V24_DIR / "figures" / fig
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing/empty figure: {fig}"
        assert fig in main_tex, f"Figure not referenced in main.tex: {fig}"

    for label, txt in [("main.tex", main_tex), ("supplement.tex", supp_tex), ("refs.bib", bib_tex)]:
        for pat in FORBIDDEN_CODENAMES:
            assert not re.search(pat, txt), f"Forbidden codename {pat!r} in {label}"
        assert "/mnt/" not in txt and "/home/" not in txt, f"Path leak in {label}"

    # Scientific-claim corrections
    assert "CSD disambiguation" not in main_tex and "CSD disambiguation" not in supp_tex
    assert "sealed_artifacts.json" not in supp_tex and "Table S4" not in supp_tex
    assert "0.9512" in supp_tex and "19/21" in supp_tex
    assert "Bastos2020" in main_tex and "Bastos2020" in bib_tex
    assert "Herrera2026" in main_tex and "Herrera2026" in bib_tex
    assert "OWNER\\_METADATA\\_PENDING" in main_tex

    print("VERIFY_LANSA_V2_4_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
