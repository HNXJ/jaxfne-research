"""Exploratory (development seeds 4 to 6), nothing is tested: the protecting rule at 57 inputs with all levels built.

HK57 with c = 4 bytes, full rate only at a source trace >= 1.0, else 0.001. ROUNDS of paired cues, 1 s of rest, then 400 single cues in
random order, one every 600 ms with plasticity on. Readings on a frozen copy: before (sd only), trained, after 100 and after 400 cues.
Started again, it goes on from the last save. Exit code 75: the time budget is used up, start it again.

usage: full8.py SEED OUT.json [--depth 14] [--rounds 240] [--cues 100 400] [--budget 6600]"""
import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path

STUDY = Path("RESEARCH/docs/subprojects/jdna-learning-scale")
sys.path.insert(0, str(STUDY))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import drift as dr  # noqa: E402
import resting as rt  # noqa: E402
import spacing as sp  # noqa: E402
import stage1 as s1  # noqa: E402
import strict as sc  # noqa: E402
import trained as tr  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("seed", type=int)
p.add_argument("out", type=Path)
p.add_argument("--depth", type=int, default=14)
p.add_argument("--rounds", type=int, default=240)
p.add_argument("--cues", type=int, nargs="+", default=[100, 400])
p.add_argument("--budget", type=float, default=6600)
a = p.parse_args()
assert a.seed in (4, 5, 6), "development seeds only"
START, EVERY, CHUNK = time.time(), 120, 4  # 8 until 2026-12-29 21:30; only the size of the pieces

g = dataclasses.replace(tr.genome("HK57").with_depth(a.depth), a_plus=0.1 * 4 / 255, instar_source=1.0, instar_slow=0.001)
bench = tr.load_bench()
lab = bench.Lab(g, a.seed)
fz = bench.Lab(dataclasses.replace(lab.g, a_plus=0.0, a_minus=0.0, instar_rate=0.0, instar_source=0.0, instar_slow=1.0), a.seed)
trials = dr.trials_of(a.seed)
order = np.random.default_rng(23000 + a.seed).permutation(list("ABCD") * (max(a.cues) // 4))
stages = [("before", [""] * bench.WARM), ("trained", list(sp.PAIRED) * a.rounds + [""] * 20)]
done = 0
for n in a.cues:
    stages.append((f"after_{n}", [q for cue in order[done:n] for q in [""] * 11 + [str(cue)]] + [""] * 20))
    done = n

head = {"seed": a.seed, "depth": a.depth, "rounds": a.rounds, "cues": a.cues, "genome": json.loads(lab.g.to_json())}
kept = a.out.with_suffix(".state")
host = lambda st: jax.tree.map(np.asarray, st)  # noqa: E731
gpu = lambda st: jax.tree.map(jnp.asarray, st)  # noqa: E731
if kept.exists():
    s = pickle.loads(kept.read_bytes())
    assert s["head"] == head, "the save belongs to another run"
    lab.lost, lab.finite, fz.lost, fz.finite = s["count"]
else:
    s = {"head": head, "stage": 0, "n": 0, "st": host(lab.sim.init()), "live": [], "read": None, "res": {}}


def keep():
    s["count"] = (lab.lost, lab.finite, fz.lost, fz.finite)
    new = kept.with_suffix(".new")
    new.write_bytes(pickle.dumps(s))
    new.replace(kept)
    if time.time() - START > a.budget:
        print("budget used up", s["stage"], s["n"], flush=True)
        sys.exit(75)


while s["stage"] < len(stages):
    name, windows = stages[s["stage"]]
    if s["n"] < len(windows):
        st = gpu(s["st"])
        while s["n"] < len(windows):
            for cue in windows[s["n"]:s["n"] + EVERY]:
                st, counts = lab.run(st, cue)
                s["live"].append([round(lab.rate(counts, k), 3) for k in "ABCD"])
            s["n"] = min(s["n"] + EVERY, len(windows))
            s["st"] = host(st)
            if s["n"] % (EVERY * 4) == 0 or s["n"] == len(windows):
                b = rt.byte_means(lab, st)
                s1.say(f"{name} {s['n']}/{len(windows)}: " + ", ".join(f"{k} {b[k]:.3f}" for k in ("in_group", "A_B", "C_D", "cross")) + f", {time.time() - START:.0f} s")
            keep()
        st = None
    if s["read"] is None:
        x = dr.settle(fz, gpu(s["st"]))
        free = dr.short(s1.watch(fz, tr.copy(x)))
        s["read"] = {"free": free, "x": host(x), "n": 0, "probe": {"A": [], "C": [], "sham": []}}
        x = None
        s1.say(f"{name}: sd {free['sd_hz']:.3f} Hz, E {free['rate_E']:.2f}, PV {free['rate_I']:.2f}")
        keep()
    r = s["read"]
    while name != "before" and r["n"] < len(trials):
        end = []
        got = sp.probe(fz, gpu(r["x"]), trials[r["n"]:r["n"] + CHUNK], end)
        for k in r["probe"]:
            r["probe"][k] += got[k]
        r.update(x=host(end[0]), n=r["n"] + CHUNK)
        end = None
        keep()
    row = {"free": r["free"], "bytes": rt.byte_means(lab, gpu(s["st"])), "live": s["live"]}
    if name != "before":
        row["probe"] = r["probe"]
        q = sc.recall(r["probe"])
        s1.say(f"{name}: B {q['B']:.2f}, D {q['D']:.2f}, " + ", ".join(f"{k} {row['bytes'][k]:.3f}" for k in ("in_group", "A_B", "C_D", "into_B", "cross")))
    s["res"][name] = row
    s.update(stage=s["stage"] + 1, n=0, live=[], read=None)
    peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9
    whole = {**head, "lost": int(lab.lost + fz.lost), "finite": bool(lab.finite and fz.finite), "peak_GB": peak, "finished": s["stage"] == len(stages), **s["res"]}
    a.out.write_text(json.dumps(whole) + "\n")
    keep()
print("finished", a.out, "lost", lab.lost + fz.lost, "finite", lab.finite and fz.finite, flush=True)
