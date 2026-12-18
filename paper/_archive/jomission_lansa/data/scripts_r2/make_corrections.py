"""Deterministic tokenization correction for the 341ca43 numeric rescore. Stdlib only.

Usage: make_corrections.py BATCH_DIR TRACE_DIR PROVENANCE_TSV OUT_DIR

Rules (each one recorded per row; the baseline reduction.json is not touched):
  MERGE  A run of 3-digit tokens joined to the previous digit token by ',' or '\\,' inside the same
         file and line is one number (1,330 -> "1" + "330"). The lead row carries the literal; members
         are removed from the population. Per-trace verdict of the literal = worst of its pieces:
         DEFECT > UNKNOWN > PASS > NA.
  R2a    Dotted version fragment ("0.5" or "8" of 0.5.8): not a measured value -> NA in both traces.
  R2b    Date fragment (2026 / 11 / 09 of 2026-11-09) -> NA.
  R2c    Short git commit id of a provenance row (2575673, 8e74375) -> NA.
  R2d    Hyphenated label (SHA-1, S-4): the digit is part of a label -> NA.
  R2e    Numerator of a fraction 1/10,001 (token "1" directly followed by "/10" in every occurrence in the
         window): a tokenization fragment, not a claim -> NA in both traces. Added for the 39ddfed rescore.
Outputs (OUT_DIR): corrections.tsv (every changed row), population.tsv (every row, post-correction
verdicts and combined verdict), summary.json (counts).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

batch_dir, trace_dir, prov, out_dir = (Path(a) for a in sys.argv[1:5])
out_dir.mkdir(parents=True, exist_ok=True)

index = json.loads((batch_dir / "index.json").read_text(encoding="utf-8"))
rows = []
for b in index["batches"]:
    for line in (batch_dir / b["batch"]).read_text(encoding="utf-8").splitlines()[1:]:
        rid, f, n, tok, zone, ctx = line.split("\t")
        rows.append({"id": rid, "file": f, "line": n, "token": tok, "zone": zone, "ctx": ctx,
                     "batch": b["batch"].replace(".tsv", ".json")})
rows.sort(key=lambda r: int(r["id"][1:]))

v1, v2 = {}, {}
for name in sorted({r["batch"] for r in rows}):
    for kind, store in (("trace1", v1), ("trace2", v2)):
        data = json.loads((trace_dir / f"{kind}_{name}").read_text(encoding="utf-8"))
        for r in data["rows"]:
            store[r["id"]] = r["verdict"]

shas = set()
for line in prov.read_text(encoding="utf-8").splitlines()[1:]:
    parts = line.split("\t")
    if len(parts) >= 3 and re.fullmatch(r"[0-9a-f]{40}", parts[2]):
        shas.add(parts[2][:7])


def combine_row(a, b):
    if a is None or b is None:
        return "UNKNOWN"
    if a == "NA" and b == "NA":
        return "NA"
    if (a == "NA") != (b == "NA"):
        return "DISPUTED"
    if a == "PASS" and b == "PASS":
        return "PASS"
    if "DEFECT" in (a, b):
        return "DISPUTED" if "PASS" in (a, b) else "DEFECT"
    return "UNKNOWN"


def worst(vals):
    vals = ["UNKNOWN" if v is None else v for v in vals]
    for v in ("DEFECT", "UNKNOWN", "PASS"):
        if v in vals:
            return v
    return "NA"


def occurrences(tok, ctx):
    return [m.start() for m in re.finditer(r"(?<!\d)" + re.escape(tok) + r"(?!\d)", ctx)]


def covered(tok, ctx, spans):
    occ = occurrences(tok, ctx)
    if not occ or not spans:
        return None
    ok = all(any(a <= s and s + len(tok) <= b for a, b in spans) for s in occ)
    return ok


def ident_rule(tok, ctx):
    """Return (rule, ambiguous). A rule fires only when every occurrence of the token in the window
    is inside the identifier pattern; otherwise the case is logged as AMBIG and not changed."""
    versions = [m.span() for m in re.finditer(r"\d+(?:\.\d+)+", ctx)
                if len(m.group(0).split(".")) >= 3]
    dates = [m.span() for m in re.finditer(r"\d{4}-\d{2}-\d{2}", ctx)]
    res = covered(tok, ctx, versions)
    if res:
        return "R2a-version", False
    if res is False:
        amb = "R2a-version"
    else:
        amb = None
    res = covered(tok, ctx, dates)
    if res:
        return "R2b-date", False
    if res is False:
        amb = amb or "R2b-date"
    if tok in shas and tok in ctx:
        return "R2c-commit", False
    occ = occurrences(tok, ctx)
    if occ and all(s >= 2 and ctx[s - 1] == "-" and ctx[s - 2].isalpha() for s in occ):
        return "R2d-label", False
    if occ and amb is None and any(s >= 2 and ctx[s - 1] == "-" and ctx[s - 2].isalpha() for s in occ):
        amb = "R2d-label"
    return (None, amb) if amb else (None, None)


def frac_numerator(tok, ctx):
    """R2e: token "1" in a window that holds the fraction 1/10\\,001 (or 1/10,001). The window cannot say which
    "1" is the row's own, so every "1" in such a window is NA; the side effect is the formula constants
    (k+1), (N+1) written in the same sentence, which are not measured values either."""
    return tok == "1" and re.search(r"(?<![\d.])1/10(?=\\?,\d{3})", ctx) is not None


# MERGE pass
member_of = {}      # member id -> lead id
literal = {}        # lead id -> literal string
members = {}        # lead id -> [ids]
i = 0
while i < len(rows):
    r = rows[i]
    if r["token"].isdigit() and i + 1 < len(rows):
        lit, chain, j = r["token"], [r["id"]], i
        while j + 1 < len(rows):
            nx = rows[j + 1]
            if nx["file"] != r["file"] or nx["line"] != r["line"]:
                break
            if not (nx["token"].isdigit() and len(nx["token"]) == 3):
                break
            hit = None
            for sep in (",", "\\,"):
                cand = lit + sep + nx["token"]
                if cand in rows[j]["ctx"] or cand in nx["ctx"]:
                    hit = sep
                    break
            if hit is None:
                break
            lit = lit + hit + nx["token"]
            chain.append(nx["id"])
            j += 1
        if len(chain) > 1:
            literal[r["id"]] = lit
            members[r["id"]] = chain[1:]
            for m in chain[1:]:
                member_of[m] = r["id"]
            i = j + 1
            continue
    i += 1

corr = []
post1, post2, rule_of, counted = {}, {}, {}, {}
for r in rows:
    rid = r["id"]
    if rid in member_of:
        continue
    if rid in literal:
        ids = [rid] + members[rid]
        p1 = worst([v1.get(x) for x in ids])
        p2 = worst([v2.get(x) for x in ids])
        lit_tok = literal[rid]
        rule = "MERGE"
    else:
        p1, p2 = v1.get(rid), v2.get(rid)
        lit_tok = r["token"]
        rule = ""
    ident, amb = ident_rule(lit_tok, r["ctx"])
    if not ident and frac_numerator(lit_tok, r["ctx"]):
        ident = "R2e-fraction-numerator"
    if ident:
        p1 = p2 = "NA"
        rule = (rule + "+" if rule else "") + ident
    elif amb:
        rule = (rule + "+" if rule else "") + "AMBIG:" + amb
    post1[rid], post2[rid], rule_of[rid] = p1, p2, rule
    pre = combine_row(v1.get(rid), v2.get(rid))
    counted[rid] = (lit_tok, pre, combine_row(p1, p2))
    if rule or lit_tok != r["token"]:
        corr.append([rid, r["file"], r["line"], r["zone"], r["token"], lit_tok, rule,
                     str(v1.get(rid)), str(v2.get(rid)), str(p1), str(p2),
                     pre, combine_row(p1, p2)])

with (out_dir / "corrections.tsv").open("w", encoding="utf-8") as fh:
    fh.write("\t".join(["id", "file", "line", "zone", "token_pre", "token_post", "rule",
                        "t1_pre", "t2_pre", "t1_post", "t2_post", "combined_pre", "combined_post"]) + "\n")
    for c in corr:
        fh.write("\t".join(c) + "\n")

with (out_dir / "population.tsv").open("w", encoding="utf-8") as fh:
    fh.write("\t".join(["id", "file", "line", "zone", "token", "t1_post", "t2_post", "combined_post", "rule"]) + "\n")
    for r in rows:
        if r["id"] in member_of:
            continue
        rid = r["id"]
        tok = counted[rid][0]
        fh.write("\t".join([rid, r["file"], r["line"], r["zone"], tok, str(post1[rid]), str(post2[rid]),
                            counted[rid][2], rule_of[rid]]) + "\n")

baseline = Counter(combine_row(v1.get(r["id"]), v2.get(r["id"])) for r in rows)
post = Counter(c[2] for c in counted.values())
summary = {
    "rows_raw": len(rows),
    "members_merged_away": len(member_of),
    "literals_merged": len(literal),
    "population_post": len(counted),
    "rule_counts": dict(Counter(x for x in rule_of.values() if x)),
    "baseline_over_all_raw_rows": dict(baseline),
    "post_over_population": dict(post),
}
(out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
