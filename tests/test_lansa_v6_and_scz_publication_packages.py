"""Deterministic publication-package verification tests for LANSA v6 and LANSA-SCZ."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_lansa_v6_publication_package import verify_lansa_v6
from verify_scz_publication_package import verify_scz


def test_lansa_v6_publication_package_passes() -> None:
    res = verify_lansa_v6(write_manifest=False)
    assert res["status"] == "PASS", f"LANSA v6 package errors: {res['errors']}"
    assert res["zero_type3_fonts_verified"] is True
    assert res["zero_json_leaks_in_main_tex"] is True
    assert res["figure_refs_in_main_tex"] >= 12


def test_scz_publication_package_passes() -> None:
    res = verify_scz(write_manifest=False)
    assert res["status"] == "PASS", f"SCZ package errors: {res['errors']}"
    assert res["zero_type3_fonts_verified"] is True
    assert res["zero_json_leaks_in_main_tex"] is True
    assert res["scz_m2b_verdict_preserved"] == "NULL_OR_INCONCLUSIVE"
    assert res["figure_refs_in_main_tex"] >= 4
