"""Unit and receipt tests for SCZ-M2b read-only power/TOST audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "works" / "lansa-scz" / "info" / "run_scz_m2b_power_mde.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("run_scz_m2b_power_mde", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mde_calculator_matches_propofol_n5_receipt():
    mod = _load_mod()
    prop = json.loads((REPO_ROOT / "works" / "propofol" / "data" / "propofol_session_ci_and_pac_mde_v1.json").read_text())
    ref = prop["part2_pac_mde_and_expansion"]["published_n5_mde_audit"]["part_a1_a2_closed_loop_gain_0p06"]["contrasts"]["M5_minus_M4_open_loop_biophys_tc"]
    ncp80 = mod._two_sided_ncp(df=4, power=0.80, alpha=0.05)
    ncp90 = mod._two_sided_ncp(df=4, power=0.90, alpha=0.05)
    assert ncp80 == pytest.approx(ref["ncp_80"], rel=1e-6)
    assert ncp90 == pytest.approx(ref["ncp_90"], rel=1e-6)
    assert ncp80 * ref["se_diff"] == pytest.approx(ref["mde_80_mi"], rel=1e-6)
    assert ncp90 * ref["se_diff"] == pytest.approx(ref["mde_90_mi"], rel=1e-6)


def test_scz_m2b_power_receipt_integrity():
    out = REPO_ROOT / "works" / "lansa-scz" / "data" / "scz_m2b_power_mde_v1.json"
    assert out.is_file()
    data = json.loads(out.read_text())
    assert data["preserved_verdict"] == "NULL_OR_INCONCLUSIVE"
    assert data["n_seeds"] == 5
    assert data["exact_sign_flip_floor"] == pytest.approx(0.0625)
    assert data["empirical_omission_data_accessed"] is False
    for metric, rows in data["metrics"].items():
        for cname, r in rows.items():
            assert r["frozen_mean_diff_abs_err"] < 1e-12
            assert r["mde_80"] > 0.0
            assert r["tost_90_min_equiv_bound"] > 0.0
