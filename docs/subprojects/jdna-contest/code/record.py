"""Recomputes the standings, the seeds of the final and the figure from the published data. Needs only the standard library (matplotlib for --figure).

usage: record.py [--figure figures/progress.png] [--table PROGRESS.md]
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
AGENTS = ("opus", "hydrogen", "helium", "sonnet", "haiku", "neon")


def seeds_of(raw: bytes):
    """the seeds of the final: the sha256 of the ledger cut into numbers, parity alternating"""
    h = hashlib.sha256(raw).hexdigest()
    n = [int(h[8 * k: 8 * k + 8], 16) % 1_000_000 for k in range(7)]
    s = [x - x % 2 + k % 2 for k, x in enumerate(n)]
    return h, [["base", x] for x in s[:5]] + [["grown", x] for x in s[5:]]


def order(e):
    return e["result"]["bytes"], e["result"]["numbers"], e["arrived"]


def records(ledger):
    """every genome that passed with fewer bytes than all that passed before it"""
    out = []
    for e in ledger:
        if e["result"].get("passed") and (not out or e["result"]["bytes"] < out[-1]["result"]["bytes"]):
            out.append(e)
    return out


def duplicates(ledger):
    """a genome equal to one that arrived before: the credit stays with the first (rule 4)"""
    first, out = {}, {}
    for e in sorted((e for e in ledger if "canonical" in e["result"]), key=lambda e: e["arrived"]):
        if e["result"]["canonical"] in first:
            out[e["id"]] = first[e["result"]["canonical"]]
        else:
            first[e["result"]["canonical"]] = e["id"]
    return out


def three_each(passes):
    return [e for k, e in enumerate(passes) if sum(x["agent"] == e["agent"] for x in passes[:k]) < 3]


def ancestry(ledger, ident):
    by, chain = {e["id"]: e for e in ledger}, []
    while ident in by and ident not in chain:
        chain.append(ident)
        ident = by[ident].get("parent")
    return [by[x] for x in chain]


def minutes(e, clock):
    return (e["done"] - clock["start"]) / 60


def figure(ledger, clock, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, accent, pale = "#191919", "#666666", "#e6e6e6", "#257de0", "#cfcfcf"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft})
    shown = [e for e in ledger if "bytes" in e["result"]]
    rec = records(ledger)
    end = max(60.0, max(minutes(e, clock) for e in shown))
    x = [minutes(rec[0], clock)] + [t for e in rec[1:] for t in [minutes(e, clock)] * 2] + [end]
    y = [v for e in rec for v in [e["result"]["bytes"]] * 2]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True, sharey=True)
    for ax, who in zip(axes.flat, AGENTS):
        ax.grid(True, color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.plot(x, y, color=pale, lw=2, zorder=1)
        mine = [e for e in shown if e["agent"] == who]
        bad = [e for e in mine if not e["result"]["passed"]]
        good = [e for e in mine if e["result"]["passed"]]
        ax.scatter([minutes(e, clock) for e in bad], [e["result"]["bytes"] for e in bad], s=26, facecolor="white", edgecolor=accent, lw=1.0, zorder=2)
        ax.scatter([minutes(e, clock) for e in good], [e["result"]["bytes"] for e in good], s=46, facecolor=accent, edgecolor="white", lw=1.0, zorder=3)
        best = min(good, key=order)["result"]["bytes"] if good else None
        ax.set_title(f"{who}: " + (f"smallest pass {best} bytes" if best else "no pass"), loc="left", fontsize=10, color=ink)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(pale)
        ax.tick_params(length=0)
    ax = axes[0, 0]
    ax.set_xlim(0, 65)
    fig.supxlabel("minutes since the opening", fontsize=9, color=soft)
    fig.supylabel("size of the genome (bytes)", fontsize=9, color=soft)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, mfc=accent, mec="white", label="passed on the public seeds"),
               plt.Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=accent, label="failed"),
               plt.Line2D([], [], color=pale, lw=2, label="record (smallest pass so far, any contestant)")]
    fig.legend(handles=handles, loc="upper center", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def table(ledger, clock, path):
    """every tested genome in the order of the results, in the words of its author"""
    best, out = {e["id"] for e in records(ledger)}, [
        "# The hour, test by test", "",
        "All tested genomes in the order of their results; made from [data/ledger.jsonl](data/ledger.jsonl) by `code/record.py --table`. The notes are the contestants' own words,",
        "written before the test, so they hold expectations and may be wrong. **Bold**: the smallest pass so far. A test stops at the first failure."]
    for e in ledger:
        m, r = minutes(e, clock), e["result"]
        if m >= 10 * (sum(x.startswith("## ") for x in out)):
            k = int(m // 10)
            out += ["", f"## Minute {10 * k} to {10 * k + 10}", "", "| minute | genome | bytes | result | started from | note |", "|---|---|---|---|---|---|"]
        size, name = str(r.get("bytes", "")), e["id"]
        if e["id"] in best:
            size, name = f"**{size}**", f"**{name}**"
        note = " ".join(e["note"].split())
        for a, b in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ("|", "&#124;"), ("*", "&#42;"), ("_", "&#95;"), ("~", "&#126;"), ("`", "&#96;")):
            note = note.replace(a, b)
        out.append(f"| {m:.1f} | {name} | {size} | {'passed' if r['passed'] else 'failed: ' + '; '.join(r.get('failed', ['refused']))} | {e.get('parent') or ''} | {note} |")
    path.write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--figure", type=Path)
    ap.add_argument("--table", type=Path)
    a = ap.parse_args()
    raw = (a.data / "ledger.jsonl").read_bytes()
    clock = json.loads((a.data / "clock.json").read_text())
    ledger = [json.loads(x) for x in raw.decode().splitlines()]
    h, plan = seeds_of(raw)
    every = sorted((e for e in ledger if e["result"].get("passed")), key=order)
    same = duplicates(ledger)
    ok = [e for e in every if e["id"] not in same]
    print(f"ledger {h[:16]}: {len(ledger)} entries, {len(every)} passed on the public seeds; the same genome twice: {same}")
    final = json.loads((a.data / "final.json").read_text()) if (a.data / "final.json").exists() else None
    if final:
        assert final["ledger_sha256"] == h and [list(x) for x in final["plan"]] == plan, "the seeds of the final do not follow from this ledger"
        assert [r["id"] for r in final["rows"]] == [e["id"] for e in three_each(every)], "the finalists are not the three smallest passes of every contestant"
        extra = json.loads((a.data / "final_replacement.json").read_text())
        assert extra["ledger_sha256"] == h and [list(x) for x in extra["plan"]] == plan
        rows = [r for r in final["rows"] if r["id"] not in same] + extra["rows"]
        final["rows"] = sorted(rows, key=lambda r: [e["id"] for e in ok].index(r["id"]))
        assert [r["id"] for r in final["rows"]] == [e["id"] for e in three_each(ok)], "the replacement of the duplicate is not the next smallest pass"
        for r in final["rows"]:
            assert r["holds"] == all(all(x["ok"].values()) for x in r["runs"]) and len(r["runs"]) == len(plan)
        print("seeds and finalists of the final follow from the ledger:", plan)
    print("\ncontestant  tested  passed  smallest pass      final")
    for who in AGENTS:
        mine, good = [e for e in ledger if e["agent"] == who], [e for e in ok if e["agent"] == who]
        rows = [r for r in final["rows"] if r["agent"] == who] if final else []
        hold = next((r for r in rows if r["holds"]), None)
        print(f"{who:10s}  {len(mine):6d}  {len(good):6d}  {good[0]['id'] + ' ' + str(good[0]['result']['bytes']) if good else '-':17s}  "
              + (f"{hold['id']} holds, {hold['bytes']} bytes" if hold else "none holds" if rows else "-"))
    print("\nrecords in order")
    for e in records(ledger):
        print(f"{minutes(e, clock):5.1f} min  {e['result']['bytes']} bytes  {e['id']}  (from {e.get('parent') or 'nothing'})")
    if final:
        win = next((r for r in final["rows"] if r["holds"]), None)
        for r in final["rows"]:
            print(f"{'holds' if r['holds'] else 'falls'}  {r['bytes']}  {r['id']:14s} " + " ".join("+" if all(x["ok"].values()) else "-" for x in r["runs"]))
        if win:
            print("\nwinner:", win["id"], win["bytes"], "bytes; ancestry:", " <- ".join(f"{e['id']} ({e['result'].get('bytes', '?')})" for e in ancestry(ledger, win["id"])))
    if a.figure:
        figure(ledger, clock, a.figure)
    if a.table:
        table(ledger, clock, a.table)


if __name__ == "__main__":
    main()
