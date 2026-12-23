#!/usr/bin/env python3
"""Verify paper/_archive/jomission_lansa_v2_2/{main,supplement}.tex against numerical receipts, frozen baselines, and jargon rules."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from verify_lansa_v2_m3 import _extract_bib_keys, _extract_cited_keys, _tex_plain  # noqa: E402

FROZEN_SHA256 = {
    "paper/_archive/jomission_lansa_v2/main.pdf": "41d535be717f2a4db975c8115b0257b6c31243fa2df3aaf9d9e970fca5c6467a",
    "paper/_archive/jomission_lansa_v2/supplement.pdf": "8babc06f73afda144a296442430832bbc0b12997f75172f17a64381c380a8c93",
    "paper/_archive/jomission_lansa/main.pdf": "abb150e591655215baf69b32583e7332a62866cc5933d0305bbcc488a841d8f4",
    "paper/_archive/jomission_lansa_v2_1/main.pdf": "c594c09f102b263eee99437f36fff238d5dcd9c37a851ca902b8921dff67081c",
    "paper/_archive/jomission_lansa_v2_1/supplement.pdf": "513a8301abb321cfefce6668f6d8c0b3bc9431a26d64b3e7c69f58b94834e8d3",
}

FORBIDDEN_JARGON = (
    "Node 0",
    "CL1",
    "H_CL1",
    "OPEN-",
    "PVE-KIN",
    "Route A",
    "T4-A",
    "T4-B",
    "P-SST-1",
    "errata",
    "Paper-2",
    "v2.1",
    "SOM",
    "agent choice",
)


def verify() -> list[str]:
    errors: list[str] = []
    for rel, expected in FROZEN_SHA256.items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"Frozen artifact modified: {rel} ({actual} != {expected})")

    v22_dir = ROOT / "paper/_archive/jomission_lansa_v2_2"
    for req in ("main.tex", "main.pdf", "supplement.tex", "supplement.pdf", "refs.bib"):
        if not (v22_dir / req).exists():
            errors.append(f"Missing v2.2 artifact: {v22_dir / req}")

    main_tex = (v22_dir / "main.tex").read_text(encoding="utf-8")
    supp_tex = (v22_dir / "supplement.tex").read_text(encoding="utf-8")
    bib_text = (v22_dir / "refs.bib").read_text(encoding="utf-8")
    plain_main = _tex_plain(main_tex)
    plain_supp = _tex_plain(supp_tex)

    if "Physical Constraints on the Generation of Spectrolaminar Motifs in Cortical Circuits" not in main_tex:
        errors.append("Missing calibrated title in v2.2 main.tex")

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, flags=re.DOTALL)
    if not m_abs:
        errors.append("Missing abstract in v2.2 main.tex")
    else:
        n_words = len(m_abs.group(1).split())
        if n_words > 260:
            errors.append(f"v2.2 abstract too long: {n_words} > 260 words")

    for bad in FORBIDDEN_JARGON:
        if bad in plain_main or bad in main_tex:
            errors.append(f"Forbidden internal codename/jargon '{bad}' in v2.2 main.tex")

    missing_bib = sorted(_extract_cited_keys(main_tex) - _extract_bib_keys(bib_text))
    if missing_bib:
        errors.append(f"Cited keys missing in v2.2 refs.bib: {missing_bib}")

    for tok in (
        "0.8595",
        "0.6485",
        "0.6766",
        "0.0736",
        "4.98",
        "50.27",
        "887.60",
        "707.35",
        "0.200458",
        "165.8",
        "1708.7",
        "22.3\\%",
        "not be interpreted as evidence of absence",
        "V3d",
        "PMD",
        "g_{\\mathrm{eff},0}=10.0",
        "C_d=100.0",
    ):
        if tok not in main_tex:
            errors.append(f"Missing required numerical/scientific token '{tok}' in v2.2 main.tex")

    for tok_s in ("887.60", "707.35", "0.200458", "0.9427"):
        if tok_s not in plain_supp:
            errors.append(f"Missing required supplement token '{tok_s}' in v2.2 supplement.tex")

    return errors


def main() -> int:
    errs = verify()
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("VERIFY_LANSA_V2_2_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
