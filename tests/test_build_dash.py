"""Checks for scripts/build_dash.py (interactive dashboard, dashboards/jomission/index.html)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "dashboards/jomission/index.html"
sys.path.insert(0, str(ROOT / "scripts"))
import build_dash  # noqa: E402


def embedded() -> dict:
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', PAGE.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))


def test_firewall_pattern():
    for s in ("results/omission_x.json", "OXM gate", "blind test", "Omission onset"):
        assert build_dash.FIREWALL.search(s)
    for s in ("results/laminar_e2_motif.json", "jomission repository", "Jomission"):
        assert not build_dash.FIREWALL.search(s)


def test_firewall_withholds_every_section(monkeypatch):
    bad = "omission onset response 3.1 sd"
    monkeypatch.setattr(build_dash, "results_inventory", lambda: [
        {"path": "results/a.json", "verdict": bad, "sealed": False, "bytes": 1},
        {"path": "results/b.json", "verdict": "PASS", "sealed": True, "bytes": 2}])
    monkeypatch.setattr(build_dash, "open_stack", lambda: [
        {"id": "OPEN-1", "status": "open", "open": bad, "decides": "-"},
        {"id": "OPEN-2", "status": "open", "open": "fine", "decides": "-"}])
    monkeypatch.setattr(build_dash, "todo", lambda: [
        {"id": "task-a", "status": "OPEN", "goal": bad, "blocked_by": ""},
        {"id": "task-b", "status": "OPEN", "goal": "fine", "blocked_by": ""}])
    st = build_dash.state()
    st["verdicts"] = [{"id": "v1", "status": "PASS", "scope": bad, "evidence": "-"},
                      {"id": "v2", "status": "PASS", "scope": "fine", "evidence": "-"}]
    st["question"] = build_dash.WITHHELD
    monkeypatch.setattr(build_dash, "state", lambda: st)
    d = build_dash.data()
    assert [r["path"] for r in d["results"]] == ["results/b.json"]
    assert [r["id"] for r in d["open"]] == ["OPEN-2"]
    assert [r["id"] for r in d["todo"]] == ["task-b"]
    assert [r["id"] for r in d["state"]["verdicts"]] == ["v2"]
    h = d["firewall"]["hidden"]
    assert (h["results"], h["open"], h["todo"], h["verdicts"]) == (1, 1, 1, 1)
    assert not build_dash.hit({k: v for k, v in d.items() if k not in ("built", "firewall")})


def test_state_text_withheld(monkeypatch):
    real = build_dash.jload

    def fake(rel):
        s = real(rel)
        if rel == "manifests/current_state.json":
            s["open_scientific_question"] = "does the blind omission response survive?"
        return s

    monkeypatch.setattr(build_dash, "jload", fake)
    assert build_dash.state()["question"] == build_dash.WITHHELD


def test_missing_review_anchor_fails(monkeypatch):
    monkeypatch.setattr(build_dash, "REVIEWS", [("r9", "Neon", 99, "anchor text absent from the design doc")])
    with pytest.raises(ValueError, match="review anchor missing"):
        build_dash.reviews()


def test_cost_total_equals_stage_sum():
    c = build_dash.cost()
    assert c[-1]["stage"] == "total"
    assert c[-1]["text"].startswith(f"{sum(r['runs'] for r in c[:-1])} runs")


def test_m3_counts_match_readme_table():
    readme = (ROOT / "docs/receipts/m3_trace_2026-12-03/README.md").read_text(encoding="utf-8")
    keys = ["MATCH", "DERIVED-OK", "STATED-UNAVAILABLE", "MISMATCH", "UNTRACED"]
    rows = {m.group(1): [int(x) for x in m.group(2, 3, 4, 5, 6, 7)] for m in re.finditer(
        r"^\| ([A-D]) \(.*?\|.*?\| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", readme, re.M)}
    lanes = build_dash.m3()
    assert sorted(rows) == sorted(r["lane"] for r in lanes) and len(rows) == 4
    for r in lanes:
        assert [r["n"]] + [r["classes"].get(k, 0) for k in keys] == rows[r["lane"]], r["lane"]


def test_page_is_fresh():
    page, now = embedded(), build_dash.data()
    page.pop("built"), now.pop("built")
    assert page == now, "dashboards/jomission/index.html is stale: run python scripts/build_dash.py"


def test_page_is_self_contained():
    html = PAGE.read_text(encoding="utf-8")
    assert 'src: "../jaxfne_fixation_boat/index.html"' in html
    assert (ROOT / "dashboards/jaxfne_fixation_boat/index.html").is_file()
    assert not re.search(r'<(script|link|img|iframe)[^>]+(src|href)="https?:', html)


def test_propofol_and_ecosystem_embedded():
    d = embedded()
    assert len(d["ecosystem"]) == 3
    assert d["propofol"]["v8_commit"] == "519fa1cf"
    assert d["propofol"]["checks"]["m5b_zero_null"] == 0.0
    assert not build_dash.hit(d["propofol"])
    assert not build_dash.hit(d["ecosystem"])
