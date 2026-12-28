"""LANSA-SCZ P0E on made-up values; no value from the workbook appears here."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p0e", ROOT / "scripts/run_lansa_scz_p0e.py")
p0e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p0e)


def rows(sup, deep, n=6, se=0.2, jitter=0.02, cb=0.0):
    out = []
    for i in range(n):
        base = {"study": str(i), "cohort": f"c{i}", "bias": "Low", "area": "PFC", "se": se}
        j = jitter * (-1) ** i
        for lay, g in (("L2", sup), ("L3", sup), ("L4", sup), ("L5", deep), ("L6", deep), ("all", sup)):
            out.append({**base, "layer": lay, "marker": "PV", "g": g + j})
        for m in ("CB", "CR"):
            out.append({**base, "layer": "all", "marker": m, "g": cb})
    return out


def test_pool_matches_hand_calculation():
    r = p0e.pool({"a": (-1.0, 0.5), "b": (0.0, 0.5), "c": (1.0, 0.5)})
    # w = 4 each: Q = 8, tau2 = (8 - 2) / (12 - 4) = 0.75; variance 1, so SE = 1/sqrt(3)
    assert r["pooled"] == pytest.approx(0) and r["tau2"] == pytest.approx(0.75)
    assert r["se"] == pytest.approx(1 / math.sqrt(3)) and r["high"] == pytest.approx(4.302653 / math.sqrt(3))
    assert p0e.pool({"a": (0, 1), "b": (0, 1)})["pooled"] is None


def test_pool_agrees_with_the_sealed_estimator():
    from jomission.lansa_scz import StudyRecord, fit_hierarchical_lrr
    recs = [StudyRecord(str(i), "PV", "S", 100.0, 20.0, 10, m, 20.0, 12) for i, m in enumerate((60.0, 95.0, 80.0, 120.0))]
    v = {r.cohort_id: (math.log(r.scz_mean / r.hc_mean),
                       math.sqrt(r.scz_sd**2 / (r.scz_n * r.scz_mean**2) + r.hc_sd**2 / (r.hc_n * r.hc_mean**2))) for r in recs}
    a, b = p0e.pool(v), fit_hierarchical_lrr(recs)
    assert a["pooled"] == pytest.approx(b["pooled_lrr"]) and a["tau2"] == pytest.approx(b["tau2"]) and a["low"] == pytest.approx(b["hksj_ci95_low"])


def test_holm():
    assert p0e.holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_superficial_only_change_is_found_and_equal_change_is_not():
    f = p0e.analyse(rows(-1.0, 0.0))["final"]
    assert f == {"Q1": {"superficial": "lower", "middle": "lower", "deep": "not settled"}, "Q2": "larger in superficial than deep", "Q3": "larger for PV"}
    f = p0e.analyse(rows(-1.0, -1.0, cb=-1.0))["final"]
    assert f["Q1"]["deep"] == "lower" and f["Q2"] == f["Q3"] == "not settled"
    f = p0e.analyse(rows(1.0, 0.0))["final"]
    assert set(f["Q1"].values()) == {"not settled"} and f["Q2"] == f["Q3"] == "not settled"


def test_verdict_that_depends_on_the_assumed_correlation_is_not_settled():
    r = p0e.analyse(rows(-0.25, 0.0, jitter=0.0))
    assert r["main"]["Q2"]["verdict"] != r["rho"]["0.0"]["Q2"]["verdict"] and r["final"]["Q2"] == "not settled"


def test_averaging_and_cohorts():
    v = p0e.cohorts({("1", "Stanley", "PFC"): (-1.0, 0.2), ("2", "Stanley", "PFC"): (0.0, 0.4), ("3", "x", "PFC"): (0.5, 0.1)})
    assert v == {"Stanley": pytest.approx((-0.5, 0.3)), "x": pytest.approx((0.5, 0.1))}
    d = p0e.difference({"k": (1.0, 0.3), "only": (0, 1)}, {"k": (0.0, 0.4)}, 0.5)
    assert d == {"k": pytest.approx((1.0, math.sqrt(0.13)))}
    assert p0e.cohort("4", "Stanley Medical Research Institute") == "Stanley"
    assert p0e.cohort("4", "Harvard Brain Tissue Resource Center; another bank") == "study 4"
    assert p0e.cohort("4", "Harvard bank, Stanley bank") == p0e.cohort("4", "Not specified") == "study 4"


def test_refuses_other_workbook_and_output_inside_repository(tmp_path, monkeypatch):
    f = tmp_path / "x.xlsx"
    f.write_bytes(b"other")
    monkeypatch.setattr(sys, "argv", ["x", str(f), str(tmp_path / "o.json")])
    with pytest.raises(SystemExit, match="not the one"):
        p0e.main()
    monkeypatch.setattr(p0e, "SHA", p0e.hashlib.sha256(b"other").hexdigest())
    monkeypatch.setattr(sys, "argv", ["x", str(f), str(ROOT / "o.json")])
    with pytest.raises(SystemExit, match="outside"):
        p0e.main()
