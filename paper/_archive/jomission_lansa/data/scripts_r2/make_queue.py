"""Build the adjudication queue for the 39ddfed rescore. Stdlib only.

Usage: make_queue.py V2_DIR RESCORE_DIR OUT_DIR BATCH_DIR

Reads V2_DIR/population.tsv (make_corrections.py output) and RESCORE_DIR/crit_<group>_{A,B}.json.
Writes:
  OUT_DIR/queue_key.json    queued row ids: every row whose post-correction combined verdict is DEFECT or DISPUTED
                            (the reducer raises if an unqueued row carries either). Values hold the pre-adjudication
                            verdicts, which adjudicators never see.
  OUT_DIR/queue_rows.json   the queued rows with file, line, token, zone and context (what an adjudicator sees).
  OUT_DIR/crit_disputed.json  criterion items where scorer A and scorer B do not both give PASS or both DEFECT.
Criterion item names are canonicalised with the same rule as reduce_v2.py.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

v2, rescore, out, batch = (Path(a) for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)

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


def canon(grp, name):
    keys = ITEMS.get(grp, [])
    for k in keys:
        if name == k or name.startswith(k + " "):
            return k
    hits = [k for k in keys if k in name]
    if hits:
        return max(hits, key=len)
    return name


queue = {}
rows = []
for line in (v2 / "population.tsv").read_text(encoding="utf-8").splitlines()[1:]:
    rid, f, n, zone, tok, t1, t2, comb, rule = line.split("\t")
    if comb in ("DEFECT", "DISPUTED"):
        queue[rid] = {"t1": t1, "t2": t2, "comb": comb}
        rows.append({"id": rid, "file": f, "line": n, "zone": zone, "token": tok, "combined": comb})

# context from the batch files
ctx_of = {}
index = json.loads((batch / "index.json").read_text(encoding="utf-8"))
for b in index["batches"]:
    for ln in (batch / b["batch"]).read_text(encoding="utf-8").splitlines()[1:]:
        rid, f, n, tok, zone, ctx = ln.split("\t")
        ctx_of[rid] = ctx
for r in rows:
    r["context"] = ctx_of.get(r["id"], "")

orig = defaultdict(dict)
for p in sorted(rescore.glob("crit_*_*.json")):
    grp, scorer = p.stem.split("_")[1], p.stem.split("_")[2]
    if grp not in ITEMS:
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    for it in d.get("items", []):
        orig[(grp, canon(grp, it["item"]))][scorer] = it["verdict"]

disputed = []
for grp, items in ITEMS.items():
    for it in items:
        sc = orig.get((grp, it), {})
        a, b = sc.get("A"), sc.get("B")
        if a == b and a in ("PASS", "DEFECT"):
            continue
        disputed.append({"group": grp, "item": it, "A": a, "B": b})

(out / "queue_key.json").write_text(json.dumps(queue, indent=1), encoding="utf-8")
(out / "queue_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
(out / "crit_disputed.json").write_text(json.dumps(disputed, indent=1), encoding="utf-8")
from collections import Counter
print("queued rows", len(queue), dict(Counter(q["comb"] for q in queue.values())))
print("disputed criterion items", len(disputed))
