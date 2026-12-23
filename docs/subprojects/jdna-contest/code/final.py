"""The final of the contest: new seeds from the closed ledger, each contestant's three smallest passing genomes, smallest first.

usage: final.py --workers N
The seeds are sha256(LEDGER.jsonl) cut into numbers, so nobody could know them before the contest closed. Five at the genome's own depth (parities
alternate, so that both halves of the network are trained), two one level deeper. A genome holds when every run passes every criterion.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

C = Path(__file__).resolve().parent
PUBLIC = C / "arena/public"


def one(job):
    import sys

    sys.path.insert(0, str(C))
    from bench import experiment, judge
    from jaxfne.experimental_hpc import fractal_jdna as fj

    ident, text, size, seed = job
    g = fj.FractalGenome.from_json(text)
    if size == "grown":
        g = g.with_depth(g.d + 1)
    return ident, {"size": size, "seed": seed, **judge(experiment(g, seed))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if not (PUBLIC / "CLOSED").exists():
        raise SystemExit("the contest is still open")
    raw = (PUBLIC / "LEDGER.jsonl").read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    n = [int(h[8 * k: 8 * k + 8], 16) % 1_000_000 for k in range(7)]
    seeds = [x - x % 2 + k % 2 for k, x in enumerate(n)]  # even, odd, even, ...
    plan = [("base", s) for s in seeds[:5]] + [("grown", s) for s in seeds[5:]]
    ledger = [json.loads(x) for x in raw.decode().splitlines()]
    ok = sorted((e for e in ledger if e["result"].get("passed")), key=lambda e: (e["result"]["bytes"], e["result"]["numbers"], e["arrived"]))
    chosen = [e for k, e in enumerate(ok) if sum(x["agent"] == e["agent"] for x in ok[:k]) < 3]
    print(f"ledger {h[:16]}; seeds {plan}; {len(chosen)} genomes in the final", flush=True)
    jobs = [(e["id"], json.dumps(e["genome"]), size, seed) for e in chosen for size, seed in plan]
    got = {e["id"]: [] for e in chosen}
    with ProcessPoolExecutor(a.workers) as pool:
        for ident, r in pool.map(one, jobs):
            got[ident].append(r)
            bad = [k for k, v in r["ok"].items() if not v]
            print(f"{ident} {r['size']} seed {r['seed']}: {'ok' if not bad else 'FAILS ' + ', '.join(bad)}; B {r['B_before']:.1f}->{r['B_after']:.1f}, D {r['D_after']:.1f} Hz, "
                  f"t {r['t']:.1f}, E {r['rate_E'][0]:.2f}->{r['rate_E'][1]:.2f}, I {r['rate_I'][0]:.2f}->{r['rate_I'][1]:.2f}", flush=True)
    rows = [{"id": e["id"], "agent": e["agent"], "bytes": e["result"]["bytes"], "numbers": e["result"]["numbers"], "parent": e.get("parent"), "canonical": e["result"]["canonical"],
             "runs": got[e["id"]], "holds": all(all(r["ok"].values()) for r in got[e["id"]])} for e in chosen]
    (C / "final.json").write_text(json.dumps({"ledger_sha256": h, "plan": plan, "rows": rows}, indent=1) + "\n")
    for r in rows:
        print(f"{'HOLDS' if r['holds'] else 'falls'}  {r['bytes']:4d} bytes  {r['id']}  ({sum(all(x['ok'].values()) for x in r['runs'])} of {len(r['runs'])} runs)")
    win = next((r for r in rows if r["holds"]), None)
    print("WINNER:", f"{win['id']}, {win['bytes']} bytes" if win else "none")


if __name__ == "__main__":
    main()
