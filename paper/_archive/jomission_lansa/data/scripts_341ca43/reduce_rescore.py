"""Deterministic reduction of the rescore under the frozen rubric (quality_rubric.md, 6f0e51c). Stdlib only.

Usage: reduce_rescore.py OUT_DIR NUMBERS_TSV BATCH_INDEX_JSON GATES_JSON
Reads: trace1_bNNN.json, trace2_bNNN.json (rows), crit_<C>_<A|B>.json (items), gates in GATES_JSON.
Writes: OUT_DIR/reduction.json and prints the table. Missing outputs are UNKNOWN, never dropped.

Measurement rules (recorded as decisions, not rubric changes):
- A numeric row is PASS only if both blind traces say PASS. Any DEFECT with no PASS is DEFECT.
  PASS against DEFECT, or NA against a value, is DISPUTED. Anything else is UNKNOWN. DISPUTED scores 0 and is listed.
- C1 items are the three groups of the rubric's Items column: text numbers, table cells, caption numbers.
  A group is PASS only if every non-NA row is PASS and there is at least one row.
- A criterion item is PASS only if both scorers say PASS. DEFECT if any scorer says DEFECT with no PASS.
- Gates: M3 uses the rubric's scope (abstract, results, discussion, tables, captions). M1, M2, M4, M5 come from
  GATES_JSON (M2 and M5 from the scorer runs; M1 and M4 from the deterministic checks at the same SHA).
- Cap: any gate DEFECT caps the score at 49; any UNKNOWN caps it at 89.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

out_dir, numbers_tsv, index_json, gates_json = (Path(a) for a in sys.argv[1:5])
index = json.loads(index_json.read_text(encoding="utf-8"))
gates = json.loads(gates_json.read_text(encoding="utf-8"))

# id -> zone, from the batch files (batch rows carry id, file, line, token, zone)
row_meta = {}
for b in index["batches"]:
    p = out_dir.parent / "batches_341ca43" / b["batch"]
    for line in p.read_text(encoding="utf-8").splitlines()[1:]:
        rid, f, n, tok, zone, ctx = line.split("\t")
        row_meta[rid] = {"file": f, "line": n, "token": tok, "zone": zone}


def load(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def combine_row(v1, v2):
    if v1 is None or v2 is None:
        return "UNKNOWN"
    if v1 == "NA" and v2 == "NA":
        return "NA"
    if (v1 == "NA") != (v2 == "NA"):
        return "DISPUTED"
    if v1 == "PASS" and v2 == "PASS":
        return "PASS"
    if "DEFECT" in (v1, v2):
        return "DISPUTED" if "PASS" in (v1, v2) else "DEFECT"
    return "UNKNOWN"


final = {}
missing_batches = []
for b in index["batches"]:
    name = b["batch"].replace(".tsv", ".json")
    t1 = load(out_dir / ("trace1_" + name))
    t2 = load(out_dir / ("trace2_" + name))
    if t1 is None or t2 is None:
        missing_batches.append((b["batch"], t1 is None, t2 is None))
    m1 = {r["id"]: r["verdict"] for r in (t1 or {}).get("rows", [])}
    m2 = {r["id"]: r["verdict"] for r in (t2 or {}).get("rows", [])}
    ids = [line.split("\t")[0] for line in
           (out_dir.parent / "batches_341ca43" / b["batch"]).read_text(encoding="utf-8").splitlines()[1:]]
    for rid in ids:
        final[rid] = combine_row(m1.get(rid), m2.get(rid))


def group_status(rows):
    if not rows:
        return "UNKNOWN", 0
    vals = [final[r] for r in rows]
    non_na = [v for v in vals if v != "NA"]
    if not non_na:
        return "UNKNOWN", 0
    if "DEFECT" in non_na:
        return "DEFECT", len(non_na)
    if all(v == "PASS" for v in non_na):
        return "PASS", len(non_na)
    return "UNKNOWN", len(non_na)


c1_groups = {"text": [], "table": [], "caption": []}
m3_scope = []
for rid, meta in row_meta.items():
    z = meta["zone"]
    if z in ("table",):
        c1_groups["table"].append(rid)
    elif z in ("caption",):
        c1_groups["caption"].append(rid)
    else:
        c1_groups["text"].append(rid)
    if z in ("abstract", "results", "discussion", "table", "caption"):
        m3_scope.append(rid)

c1_status = {g: group_status(rs) for g, rs in c1_groups.items()}
m3_status = group_status(m3_scope)
counts = Counter(final.values())
non_na_total = sum(v for k, v in counts.items() if k != "NA")
pass_total = counts.get("PASS", 0)
m3_counts = Counter(final[r] for r in m3_scope)

# criteria
ITEMS = {
    "C2": ["C2.1", "C2.2", "C2.3"],
    "C3": ["C3.1", "C3.2", "C3.3", "C3.4"],
    "C4": ["C4.1", "C4.2", "C4.3", "C4.4"],
    "C5": ["C5.1", "C5.2", "C5.3", "C5.4", "C5.5"],
    "C6": ["fig:schema", "fig:reference", "fig:scorer", "fig:scatter", "fig:weights", "fig:t8", "fig:readout",
           "fig:csd", "fig:s-reference", "fig:seeds", "fig:s-ladder", "fig:t1"],
    "C7": ["Model", "Linear-response framework", "Single-module tests E0 and E1", "Readouts", "Shared scorer",
           "Readout ceilings", "Readout capacity", "Finite-size ladder", "Test designs", "Unplanned runs",
           "Data and code"],
    "C8": ["abstract", "introduction", "methods", "results", "discussion", "supplement", "backmatter"],
}
WEIGHT = {"C1": 25, "C2": 20, "C3": 15, "C4": 15, "C5": 10, "C6": 5, "C7": 5, "C8": 5}

# Scorers may append a label to the item key ("C4.1 code", "C5.1 text agrees ..."): match by key.
# Items with no key of their group are kept under their own name (M2 is one item per scorer).
def canon(grp, name):
    for key in ITEMS.get(grp, []):
        if name == key or name.startswith(key + " "):
            return key
    return name


crit_files = sorted(out_dir.glob("crit_*_*.json"))
crit = defaultdict(dict)
for p in crit_files:
    d = load(p)
    grp = p.stem.split("_")[1]
    scorer = p.stem.split("_")[2]
    for it in d.get("items", []):
        crit[(grp, canon(grp, it["item"]))][scorer] = it["verdict"]

crit_status = {}
for g, items in ITEMS.items():
    res = []
    for it in items:
        sc = crit.get((g, it), {})
        a, b = sc.get("A"), sc.get("B")
        if a is None or b is None:
            res.append(("UNKNOWN", it))
        elif a == "PASS" and b == "PASS":
            res.append(("PASS", it))
        elif "DEFECT" in (a, b):
            res.append(("DEFECT" if "PASS" not in (a, b) else "DISPUTED", it))
        else:
            res.append(("UNKNOWN", it))
    crit_status[g] = res

m2 = {}
for (g, _name), sc in crit.items():
    if g == "M2":
        m2.update(sc)
m2_gate = "PASS" if m2.get("A") == "PASS" and m2.get("B") == "PASS" else (
    "DEFECT" if "DEFECT" in (m2.get("A"), m2.get("B")) else "UNKNOWN")

# scores
score_parts = {}
c1_pass = sum(1 for g in c1_status.values() if g[0] == "PASS")
score_parts["C1"] = (25 * c1_pass / 3, f"{c1_pass}/3 groups")
for g, items in ITEMS.items():
    p = sum(1 for s, _ in crit_status[g] if s == "PASS")
    score_parts[g] = (WEIGHT[g] * p / len(items), f"{p}/{len(items)} items")
raw = sum(v[0] for v in score_parts.values())

gate_status = {
    "M1": gates["M1"]["status"],
    "M2": gates.get("M2", m2_gate),
    "M3": m3_status[0],
    "M4": gates["M4"]["status"],
    "M5": gates["M5"]["status"],
}
if any(v == "DEFECT" for v in gate_status.values()):
    cap = 49
elif any(v == "UNKNOWN" for v in gate_status.values()):
    cap = 89
else:
    cap = 100
score = min(raw, cap)

coverage = sum(WEIGHT[g] for g in WEIGHT if (g == "C1" and all(c1_status[k][0] != "UNKNOWN" for k in c1_status))
               or (g != "C1" and all(s in ("PASS", "DEFECT") for s, _ in crit_status[g])))

disputed = sorted(rid for rid, v in final.items() if v == "DISPUTED")
unknown_rows = sorted(rid for rid, v in final.items() if v == "UNKNOWN")
defect_rows = sorted(rid for rid, v in final.items() if v == "DEFECT")

result = {
    "rows_total": len(final),
    "rows_NA": counts.get("NA", 0),
    "rows_non_NA": non_na_total,
    "rows_PASS": pass_total,
    "rows_DEFECT": counts.get("DEFECT", 0),
    "rows_UNKNOWN": counts.get("UNKNOWN", 0),
    "rows_DISPUTED": counts.get("DISPUTED", 0),
    "evidence_coverage_PASS_fraction_of_non_NA": round(pass_total / non_na_total, 4) if non_na_total else None,
    "M3_scope_counts": dict(m3_counts),
    "C1_groups": {g: {"status": s, "non_NA": n} for g, (s, n) in c1_status.items()},
    "criteria": {g: [{"item": it, "status": s} for s, it in v] for g, v in crit_status.items()},
    "M2_gate": m2_gate,
    "gates": gate_status,
    "score_parts": {k: {"points": round(v[0], 2), "items": v[1]} for k, v in score_parts.items()},
    "raw_score": round(raw, 2),
    "cap": cap,
    "score": round(score, 2),
    "coverage_weight": coverage,
    "missing_batches": missing_batches,
    "DEFECT_rows": defect_rows,
    "UNKNOWN_rows": unknown_rows,
    "DISPUTED_rows": disputed,
}
(out_dir / "reduction.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print(json.dumps({k: result[k] for k in (
    "rows_total", "rows_NA", "rows_non_NA", "rows_PASS", "rows_DEFECT", "rows_UNKNOWN", "rows_DISPUTED",
    "evidence_coverage_PASS_fraction_of_non_NA", "M3_scope_counts", "gates", "score_parts", "raw_score", "cap",
    "score", "coverage_weight")}, indent=1))
print("missing_batches", len(missing_batches))
