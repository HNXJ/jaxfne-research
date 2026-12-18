"""Split the numeric inventory into fixed batches for the blind trace, and list figures for C6.

Usage: make_batches.py NUMBERS_TSV BATCH_DIR PAPER_DIR BATCH_SIZE
Deterministic: rows sorted by (file, line, token order), batch i = rows[i*B:(i+1)*B].
"""
import json
import re
import sys
from pathlib import Path

src, out_dir, paper, bsize = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
with src.open(encoding="utf-8") as fh:
    next(fh)
    for i, line in enumerate(fh):
        f, n, tok, zone, ctx = line.rstrip("\n").split("\t")
        rows.append({"file": f, "line": int(n), "token": tok, "zone": zone, "context": ctx, "seq": i})
rows.sort(key=lambda r: (r["file"], r["line"], r["seq"]))
for r_i, r in enumerate(rows):
    r["id"] = f"N{r_i + 1:04d}"
batches = []
for b in range(0, len(rows), bsize):
    chunk = rows[b:b + bsize]
    name = f"b{b // bsize + 1:03d}.tsv"
    with (out_dir / name).open("w", encoding="utf-8") as fh:
        fh.write("id\tfile\tline\ttoken\tzone\tcontext\n")
        for r in chunk:
            fh.write(f"{r['id']}\t{r['file']}\t{r['line']}\t{r['token']}\t{r['zone']}\t{r['context']}\n")
    batches.append({"batch": name, "first": chunk[0]["id"], "last": chunk[-1]["id"], "n": len(chunk)})
(out_dir / "index.json").write_text(json.dumps({"n_rows": len(rows), "batches": batches}, indent=1), encoding="utf-8")

# figures: each figure environment, its label and its includegraphics paths
figs = []
for f in sorted((paper / "sections").glob("*.tex")) + sorted((paper / "tables").glob("*.tex")):
    txt = f.read_text(encoding="utf-8")
    for m in re.finditer(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", txt, re.S):
        body = m.group(1)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        inc = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
        cap = re.search(r"\\caption(?:\[[^\]]*\])?\{(.*)\}", body, re.S)
        figs.append({"file": f.relative_to(paper).as_posix(), "line": txt[:m.start()].count("\n") + 1,
                     "label": lab.group(1) if lab else None, "graphics": inc,
                     "caption_chars": len(cap.group(1)) if cap else 0})
for f in sorted((paper / "sections").glob("*.tex")):
    txt = f.read_text(encoding="utf-8")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", txt):
        if not any(m.group(1) in fg["graphics"] for fg in figs if fg["file"] == f.relative_to(paper).as_posix()):
            figs.append({"file": f.relative_to(paper).as_posix(), "line": txt[:m.start()].count("\n") + 1,
                         "label": None, "graphics": [m.group(1)], "caption_chars": 0, "note": "outside figure env"})
(out_dir / "figures.json").write_text(json.dumps(figs, indent=1), encoding="utf-8")
print("rows", len(rows), "batches", len(batches), "figures", len(figs))
