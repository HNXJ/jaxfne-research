"""List every DEFECT, DISPUTED and UNKNOWN numeric row with both blind traces side by side.

Usage: make_disputes.py RESCORE_DIR BATCH_DIR OUT_TSV
Reads reduction.json (row lists), batch tsv files (row meta), trace1/trace2 json (verdicts).
Writes one TSV row per listed id. Stdlib only. Tabs and newlines inside fields become spaces.
"""
import json
import sys
from pathlib import Path

rescore = Path(sys.argv[1])
batch_dir = Path(sys.argv[2])
out = Path(sys.argv[3])

red = json.loads((rescore / "reduction.json").read_text(encoding="utf-8"))
index = json.loads((batch_dir / "index.json").read_text(encoding="utf-8"))

wanted = {}
for key in ("DEFECT_rows", "DISPUTED_rows", "UNKNOWN_rows"):
    for rid in red[key]:
        wanted[rid] = key.replace("_rows", "")

meta = {}
batch_of = {}
for b in index["batches"]:
    name = b["batch"]
    for line in (batch_dir / name).read_text(encoding="utf-8").splitlines()[1:]:
        rid, f, n, tok, zone, ctx = line.split("\t")
        meta[rid] = (f, n, tok, zone, ctx)
        batch_of[rid] = name.replace(".tsv", ".json")


def clean(s):
    return str(s).replace("\t", " ").replace("\n", " ").strip()


def trace_row(kind, rid):
    path = rescore / f"{kind}_{batch_of[rid]}"
    data = json.loads(path.read_text(encoding="utf-8"))
    for r in data.get("rows", []):
        if r.get("id") == rid:
            return r
    return None


header = ["id", "final", "zone", "file", "line", "token", "context",
          "t1_verdict", "t1_source", "t1_note", "t2_verdict", "t2_source", "t2_note"]
rows = []
for rid in sorted(wanted):
    f, n, tok, zone, ctx = meta[rid]
    t1 = trace_row("trace1", rid) or {}
    t2 = trace_row("trace2", rid) or {}
    rows.append([rid, wanted[rid], zone, f, n, tok, ctx,
                 t1.get("verdict", "MISSING"), t1.get("source", ""), t1.get("note", ""),
                 t2.get("verdict", "MISSING"), t2.get("source", ""), t2.get("note", "")])

with out.open("w", encoding="utf-8") as fh:
    fh.write("\t".join(header) + "\n")
    for r in rows:
        fh.write("\t".join(clean(x) for x in r) + "\n")

from collections import Counter
print("rows", len(rows), dict(Counter(r[1] for r in rows)))
print("zones", dict(Counter((r[1], r[2]) for r in rows)))
