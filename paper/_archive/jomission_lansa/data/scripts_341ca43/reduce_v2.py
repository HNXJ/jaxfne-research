"""Adjudicated reduction of the 341ca43 rescore (v2). Stdlib only.

Usage: reduce_v2.py V2_DIR ADJ_DIR RESCORE_DIR GATES_V2_JSON OUT_DIR

Inputs
  V2_DIR/population.tsv      tokenization-corrected population (make_corrections.py): t1_post, t2_post
  V2_DIR/queue_key.json      queue ids with their pre-adjudication verdicts (not shown to adjudicators)
  ADJ_DIR/rows/<id>.json     blind third verdict per queued row
  ADJ_DIR/crit/<g>_<slug>.json  blind third verdict per disputed criterion item
  RESCORE_DIR/crit_*_{A,B}.json  the two original criterion scorers (unchanged)
  GATES_V2_JSON              gate statuses set outside the row reduction (M1, M2, M4, M5), with evidence

Rules (the frozen rubric has only PASS, DEFECT, UNKNOWN; NA is a reducer category; DISPUTED is removed here)
  Row, queued:   majority of three votes (t1_post, t2_post, adjudicator); a value with two votes wins; else UNKNOWN.
  Row, not queued: post-correction combined verdict (PASS, NA or UNKNOWN; the queue holds every DEFECT and DISPUTED).
  Criterion, disputed (A and B disagree): majority of three (A, B, third blind scorer); else UNKNOWN.
  Criterion, agreed: the agreed verdict (as the original reducer).
  C1 groups: PASS only if every non-NA row in the group is PASS and there is at least one row (as the original).
  M3: DEFECT if any row in scope is DEFECT; UNKNOWN if any row is UNKNOWN; PASS otherwise.
  Gates: as GATES_V2_JSON for M1, M2, M4, M5. Cap: any DEFECT caps 49; any UNKNOWN caps 89.
  Sensitivity (NOT the rule, reported separately): C1 per number = 25 * PASS / non-NA rows.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

v2, adj, rescore, gates_path, out = (Path(a) for a in sys.argv[1:6])
out.mkdir(parents=True, exist_ok=True)
gates_in = json.loads(gates_path.read_text(encoding="utf-8"))


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# rows
pop = []
for line in (v2 / "population.tsv").read_text(encoding="utf-8").splitlines()[1:]:
    rid, f, n, zone, tok, t1, t2, comb, rule = line.split("\t")
    pop.append({"id": rid, "zone": zone, "t1": t1, "t2": t2, "comb": comb, "file": f, "line": n, "tok": tok})
key = json.loads((v2 / "queue_key.json").read_text(encoding="utf-8"))


def majority(votes):
    c = Counter(v for v in votes if v)
    for val, k in c.most_common():
        if k >= 2:
            return val
    return "UNKNOWN"


final = {}
queued = {}
missing_adj = []
for r in pop:
    rid = r["id"]
    if rid in key:
        a = load(adj / "rows" / f"{rid}.json")
        av = a["verdict"] if a else None
        if av is None:
            missing_adj.append(rid)
        queued[rid] = {"t1": r["t1"], "t2": r["t2"], "adj": av, "final": majority([r["t1"], r["t2"], av])}
        final[rid] = queued[rid]["final"]
    else:
        if r["comb"] in ("DISPUTED", "DEFECT"):
            raise SystemExit("unqueued row with " + r["comb"] + ": " + rid)
        final[rid] = r["comb"]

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


def canon(grp, name):
    keys = ITEMS.get(grp, [])
    for k in keys:
        if name == k or name.startswith(k + " "):
            return k
    hits = [k for k in keys if k in name]
    if hits:
        return max(hits, key=len)
    return name


orig = defaultdict(dict)
for p in sorted(rescore.glob("crit_*_*.json")):
    d = load(p)
    grp, scorer = p.stem.split("_")[1], p.stem.split("_")[2]
    for it in d.get("items", []):
        orig[(grp, canon(grp, it["item"]))][scorer] = it["verdict"]

third = {}
for p in sorted((adj / "crit").glob("*.json")):
    d = load(p)
    grp = p.stem.split("_")[0]
    third[(grp, canon(grp, d["item"]))] = d["verdict"]

crit_final = {}
disputed_items = []
for g, items in ITEMS.items():
    res = []
    for it in items:
        sc = orig.get((g, it), {})
        a, b = sc.get("A"), sc.get("B")
        if a == b and a in ("PASS", "DEFECT"):
            v = a
        elif (g, it) in third:
            v = majority([a, b, third[(g, it)]])
            disputed_items.append({"group": g, "item": it, "A": a, "B": b, "third": third[(g, it)], "final": v})
        else:
            v = "UNKNOWN"
            disputed_items.append({"group": g, "item": it, "A": a, "B": b, "third": None, "final": v})
        res.append((v, it))
    crit_final[g] = res

# groups and gates
c1 = {"text": [], "table": [], "caption": []}
m3 = []
for r in pop:
    rid = r["id"]
    z = r["zone"]
    g = "table" if z == "table" else ("caption" if z == "caption" else "text")
    c1[g].append(rid)
    if z in ("abstract", "results", "discussion", "table", "caption"):
        m3.append(rid)


def group_status(rids):
    vals = [final[x] for x in rids]
    non = [v for v in vals if v != "NA"]
    if not non:
        return "UNKNOWN", 0
    if "DEFECT" in non:
        return "DEFECT", len(non)
    if all(v == "PASS" for v in non):
        return "PASS", len(non)
    return "UNKNOWN", len(non)


c1_status = {g: group_status(rs) for g, rs in c1.items()}
m3_status = group_status(m3)
counts = Counter(final.values())
non_na = sum(v for k, v in counts.items() if k != "NA")

gates = {"M1": gates_in["M1"], "M2": gates_in["M2"], "M3": m3_status[0],
         "M4": gates_in["M4"], "M5": gates_in["M5"]}
if any(v == "DEFECT" for v in gates.values()):
    cap = 49
elif any(v == "UNKNOWN" for v in gates.values()):
    cap = 89
else:
    cap = 100

parts = {}
parts["C1"] = (25 * sum(1 for g in c1_status.values() if g[0] == "PASS") / 3, "groups")
for g, items in ITEMS.items():
    p = sum(1 for s, _ in crit_final[g] if s == "PASS")
    parts[g] = (WEIGHT[g] * p / len(items), f"{p}/{len(items)}")
raw = sum(v[0] for v in parts.values())
score = min(raw, cap)

coverage = sum(WEIGHT[g] for g in WEIGHT if (
    g == "C1" and all(c1_status[k][0] != "UNKNOWN" for k in c1_status)) or (
    g != "C1" and all(s in ("PASS", "DEFECT") for s, _ in crit_final[g])))

pc_sens = 25 * counts.get("PASS", 0) / non_na if non_na else 0.0

result = {
    "rows_population": len(final),
    "rows_queued_adjudicated": len(queued),
    "missing_adjudications": missing_adj,
    "row_counts_final": dict(Counter(final.values())),
    "row_counts_pre_adjudication_population": dict(Counter(r["comb"] for r in pop)),
    "queued_summary": dict(Counter(q["final"] for q in queued.values())),
    "C1_groups": {g: {"status": s, "non_NA": n} for g, (s, n) in c1_status.items()},
    "M3_scope_counts": dict(Counter(final[x] for x in m3)),
    "criteria": {g: [{"item": it, "status": s} for s, it in v] for g, v in crit_final.items()},
    "disputed_criteria": disputed_items,
    "gates": gates,
    "gate_basis": gates_in.get("basis", {}),
    "score_parts": {k: {"points": round(v[0], 2), "items": v[1]} for k, v in parts.items()},
    "raw": round(raw, 2),
    "cap": cap,
    "score": round(score, 2),
    "coverage_weight": coverage,
    "sensitivity_C1_per_number_not_rule": round(pc_sens, 2),
    "sensitivity_raw_with_C1_per_number_not_rule": round(raw - parts["C1"][0] + pc_sens, 2),
}
(out / "reduction_v2.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
with (out / "rows_final.tsv").open("w", encoding="utf-8") as fh:
    fh.write("id\tzone\tfile\tline\ttoken\tt1_post\tt2_post\tadj\tfinal\n")
    for r in pop:
        q = queued.get(r["id"])
        fh.write("\t".join([r["id"], r["zone"], r["file"], r["line"], r["tok"], r["t1"], r["t2"],
                            (q["adj"] or "") if q else "", final[r["id"]]]) + "\n")
print(json.dumps({k: result[k] for k in ("rows_population", "rows_queued_adjudicated", "row_counts_final",
                                          "queued_summary", "C1_groups", "M3_scope_counts", "gates", "raw",
                                          "cap", "score", "coverage_weight",
                                          "sensitivity_raw_with_C1_per_number_not_rule")}, indent=1))
print("missing_adjudications", missing_adj)
