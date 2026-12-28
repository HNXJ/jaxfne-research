#!/usr/bin/env python3
"""LANSA-SCZ P0E: pool interneuron effect sizes by layer and marker (docs/programme/SPEC_LANSA_SCZ_P0E_EFFECT_SIZES.md).

Usage: run_lansa_scz_p0e.py WORKBOOK OUT.json   (OUT must lie outside the repository)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SHA = "2732cfcf2b471524467f3844723925997d56fbdbc86635514a25f3ed5f80173c"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
MARKERS = {"AJ": "PV", "AK": "CB", "AL": "CR", "AM": "SST"}
PRIMARY = ("PFC",)
SECONDARY = ("PFC", "BrA", "ACC", "PCC", "A1", "PT", "V1", "V2")
EXCLUDED = ("EC", "Sub", "PrS", "PaS", "CA1", "CA2", "CA3", "CA4", "DG", "Amy", "CN", "Put", "VSt", "TRN", "IC")
GROUPS = {"superficial": ("L2", "L3"), "middle": ("L4",), "deep": ("L5", "L6"), "all": ("all",)}
BANKS = ("Stanley", "Corsellis", "Allegheny", "Harvard", "New South Wales")
CELL = re.compile(r"^(\S+)(?:\s*\((L\d)\))?:\s*([-−]?[\d.]+)\s*±\s*([\d.]+)$")
RHO = 0.5
MIN_COHORTS = 3


def cohort(study: str, source: str) -> str:
    """Bank name if the source names exactly one collection, else the study itself."""
    hits = [b for b in BANKS if b in source]
    return hits[0] if len(hits) == 1 and ";" not in source else f"study {study}"


def read(path: Path) -> list[dict]:
    """Every density effect: study, cohort, bias, area, layer, marker, g, se."""
    z = zipfile.ZipFile(path)
    text = lambda e: "".join(t.text or "" for t in e.iter(NS + "t"))  # noqa: E731
    shared = [text(s) for s in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))] if "xl/sharedStrings.xml" in z.namelist() else []
    out, study = [], {}
    for row in ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(NS + "row"):
        cells = {}
        for c in row.findall(NS + "c"):
            v = c.find(NS + "v")
            x = text(c) if c.get("t") == "inlineStr" else "" if v is None else shared[int(v.text)] if c.get("t") == "s" else v.text
            if x:
                cells[re.sub(r"\d", "", c.get("r"))] = x
        if row.get("r") == "1":
            continue
        if "A" in cells:
            study = cells
        if cells.get("F", study.get("F")) != "protein_density":
            continue
        for col, marker in MARKERS.items():
            for line in filter(None, (s.strip() for s in cells.get(col, "").splitlines())):
                if line == "NA":
                    continue
                m = CELL.match(line)
                if not m:
                    raise ValueError(f"row {row.get('r')}: cannot read {line!r}")
                if m[1] not in SECONDARY + EXCLUDED:
                    raise ValueError(f"row {row.get('r')}: unknown area {m[1]!r}")
                out.append({"study": study["A"], "cohort": cohort(study["A"], study.get("N", "")), "bias": study.get("AH", ""),
                            "area": m[1], "layer": m[2] or "all", "marker": marker, "g": float(m[3].replace("−", "-")), "se": float(m[4])})
    return out


def mean(pairs) -> tuple[float, float]:
    """Average value and average SE (full dependence)."""
    g, se = zip(*pairs)
    return float(np.mean(g)), float(np.mean(se))


def by_area(rows: list[dict], marker: str, group: str) -> dict:
    """(study, cohort, area) -> averaged value of one marker in one layer group."""
    d = defaultdict(list)
    for r in rows:
        if r["marker"] == marker and r["layer"] in GROUPS[group]:
            d[r["study"], r["cohort"], r["area"]].append((r["g"], r["se"]))
    return {k: mean(v) for k, v in d.items()}


def difference(a: dict, b: dict, rho: float) -> dict:
    """a minus b within study and area, for SEs with correlation rho."""
    return {k: (a[k][0] - b[k][0], float(np.sqrt(a[k][1] ** 2 + b[k][1] ** 2 - 2 * rho * a[k][1] * b[k][1]))) for k in a if k in b}


def cohorts(values: dict) -> dict:
    """Average areas within study, then studies within cohort."""
    st, co = defaultdict(list), defaultdict(list)
    for (study, coh, _), v in values.items():
        st[study, coh].append(v)
    for (_, coh), v in st.items():
        co[coh].append(mean(v))
    return {c: mean(v) for c, v in co.items()}


def pool(values: dict) -> dict:
    """DerSimonian-Laird with the truncated Hartung-Knapp SE."""
    k = len(values)
    if k < MIN_COHORTS:
        return {"cohorts": k, "pooled": None}
    y, s = (np.array(v) for v in zip(*values.values()))
    w = 1 / s**2
    q = float((w * (y - (w * y).sum() / w.sum()) ** 2).sum())
    tau2 = max(0.0, (q - k + 1) / float(w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (s**2 + tau2)
    g = float((w * y).sum() / w.sum())
    se = float(np.sqrt(max(1.0, float((w * (y - g) ** 2).sum()) / (k - 1)) / w.sum()))
    h = float(stats.t.ppf(0.975, k - 1)) * se
    return {"cohorts": k, "pooled": g, "se": se, "low": g - h, "high": g + h, "p": float(2 * stats.t.sf(abs(g / se), k - 1)), "tau2": tau2}


def holm(p: list[float]) -> list[float]:
    order, out, top = np.argsort(p), [0.0] * len(p), 0.0
    for i, j in enumerate(order):
        top = max(top, min(1.0, (len(p) - i) * p[j]))
        out[j] = top
    return out


def verdict_family(res: dict, passed: str) -> None:
    """Holm over the pooled members; an unpooled member counts as p = 1."""
    keys = list(res)
    for k, p in zip(keys, holm([res[k].get("p", 1.0) for k in keys])):
        res[k]["p_holm"] = p
        res[k]["verdict"] = passed if res[k]["pooled"] is not None and res[k]["pooled"] < 0 and p < 0.05 else "not settled"


def questions(rows: list[dict], areas: tuple, rho: float = RHO, drop: str | None = None) -> dict:
    rows = [r for r in rows if r["area"] in areas]

    def fit(values):
        return pool({c: v for c, v in cohorts(values).items() if c != drop})

    layer = {g: by_area(rows, "PV", g) for g in GROUPS}
    q1 = {g: fit(layer[g]) for g in ("superficial", "middle", "deep")}
    verdict_family(q1, "lower")
    q2 = fit(difference(layer["superficial"], layer["deep"], rho))
    q2["verdict"] = "larger in superficial than deep" if q2["pooled"] is not None and q2["high"] < 0 else "not settled"
    q3 = {f"PV-{m}": fit(difference(layer["all"], by_area(rows, m, "all"), rho)) for m in ("CB", "CR")}
    verdict_family(q3, "larger for PV")
    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q3_verdict": "larger for PV" if all(v["verdict"] == "larger for PV" for v in q3.values()) else "not settled"}


def analyse(rows: list[dict]) -> dict:
    main = questions(rows, PRIMARY)
    rho = {str(r): questions(rows, PRIMARY, r) for r in (0.0, 0.8)}
    names = sorted({r["cohort"] for r in rows if r["area"] in PRIMARY and r["marker"] == "PV"})
    final = {"Q1": {g: v["verdict"] for g, v in main["Q1"].items()}}
    for q, get in (("Q2", lambda x: x["Q2"]["verdict"]), ("Q3", lambda x: x["Q3_verdict"])):
        final[q] = get(main) if all(get(x) == get(main) for x in rho.values()) else "not settled"
    return {"status": "exploratory", "final": final, "main": main, "rho": rho,
            "secondary_areas": questions(rows, SECONDARY),
            "without_high_bias": questions([r for r in rows if r["bias"] != "High"], PRIMARY),
            "leave_one_out": {c: questions(rows, PRIMARY, drop=c) for c in names}}


def main() -> int:
    book, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    if hashlib.sha256(book.read_bytes()).hexdigest() != SHA:
        raise SystemExit("workbook is not the one named in the plan")
    if out.is_relative_to(ROOT):
        raise SystemExit("results stay outside the repository until HN allows it")
    out.write_text(json.dumps(analyse(read(book)), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
