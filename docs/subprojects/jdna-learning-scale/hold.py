"""Test 15 (SPEC_DEPTH.md): does a pair stored in a billion plastic synapses survive 400 single cues? All 14 levels built, on the GPU.

A run saves its state every 120 windows of 50 ms, after every sd and after every 4 cues of a readout. Started again, it goes on from there.
"live" holds the E rates of A, B, C and D of the learning network itself in windows of 50 ms; it is reported only.

usage: hold.py run ARM SEED --dir FOLDER [--budget S]      ARM: paired | onerate | unpaired. Exit code 75: the budget is used up, start it again
       hold.py verdict FOLDER --out OUT.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import deep
import depth
import drift as dr
import resting as rt
import spacing as sp
import stage1 as s1
import strict as sc
import trained as tr

DEPTH, ROUNDS, SINGLE = 14, 240, 400  # levels, rounds of cues, single cues (one every 600 ms)
ARMS = {"paired": ("HK57P", sp.PAIRED), "onerate": ("HK57R", sp.PAIRED), "unpaired": ("HK57P", sp.UNPAIRED)}
NETWORKS = {"paired": (116, 117, 118), "onerate": (116,), "unpaired": (116,)}
READOUTS = ("before", "trained", "after_1", "after_32")  # the last two: s without cues after the single cues
EVERY, CHUNK = 120, 4  # windows and cues of a readout between two saves
KEPT, UNPAIRED_SHARE, LOST = 0.9, 0.25, 0.5  # shares of the trained A-B byte: kept at least, C-D at most, left to the control at most
LEARNED_BYTE = 1.0  # trained A-B byte the control must have, or there was nothing to lose
SIMULATOR = "15b67353"  # jaxfne, the first commit with the protecting rule


def windows(name: str, cues, seed: int, rounds: int, single: int, warm: int) -> list:
    if name == "before":
        return [""] * warm
    if name == "trained":
        return list(cues) * rounds + [""] * 20
    if name == "after_32":
        return [""] * (20 * 31)
    order = np.random.default_rng(23000 + seed).permutation(list("ABCD") * (single // 4))
    return [q for cue in order for q in [""] * 11 + [str(cue)]] + [""] * 20


def run(arm: str, seed: int, folder: Path, levels: int = DEPTH, rounds: int = ROUNDS, single: int = SINGLE, budget: float = np.inf, halt: int | None = None) -> None:
    started, commits, (name, cues) = time.time(), depth.source(), ARMS[arm]
    assert commits["jaxfne"].startswith(SIMULATOR), "another version of the simulator"
    bench = tr.load_bench()
    lab = bench.Lab(tr.genome(name).with_depth(levels), seed)
    fz = bench.Lab(dataclasses.replace(lab.g, a_plus=0.0, a_minus=0.0, instar_rate=0.0, instar_source=0.0, instar_slow=1.0), seed)
    trials, out, kept = dr.trials_of(seed), folder / f"{arm}_{seed}.json", folder / f"{arm}_{seed}.state"
    head = {"arm": arm, "seed": seed, "depth": levels, "rounds": rounds, "single_cues": single, "genome": json.loads(tr.genome(name).to_json()), "source": commits, "share": tr.SHARE,
            "cells": lab.sim.net.n_cells, "synapses": lab.sim.net.n_synapses}
    host, gpu, saves = lambda x: jax.tree.map(np.asarray, x), lambda x: jax.tree.map(jnp.asarray, x), 0
    if kept.exists():
        s = pickle.loads(kept.read_bytes())
        assert s["head"] == head, "the saved state belongs to another run"
        lab.lost, lab.finite, fz.lost, fz.finite = s["count"]
    else:
        assert not out.exists(), f"{out} exists without a state; move it aside, never overwrite a run"
        s = {"head": head, "stage": 0, "n": 0, "st": host(lab.sim.init()), "live": [], "read": None, "rows": {}, "peak": 0.0}

    def result() -> dict:
        return {**head, **s["rows"], "lost": int(lab.lost + fz.lost), "finite": bool(lab.finite and fz.finite), "finished": s["stage"] == len(READOUTS), "peak_GB": round(max(s["peak"], deep.peak()), 3)}

    def keep() -> None:
        nonlocal saves
        assert depth.source() == commits, "the code changed during the run"
        s.update(count=(lab.lost, lab.finite, fz.lost, fz.finite), peak=max(s["peak"], deep.peak()))
        deep.save(kept, pickle.dumps(s))
        saves += 1
        if s["stage"] < len(READOUTS) and (saves == halt or time.time() - started > budget):
            print(f"stopped at a save: readout {READOUTS[s['stage']]}, window {s['n']}", flush=True)
            sys.exit(75)

    while s["stage"] < len(READOUTS):
        at = READOUTS[s["stage"]]
        plan = windows(at, cues, seed, rounds, single, bench.WARM)
        st = gpu(s["st"]) if s["n"] < len(plan) else None
        while s["n"] < len(plan):
            for cue in plan[s["n"] : s["n"] + EVERY]:
                st, counts = lab.run(st, cue)
                s["live"].append([round(lab.rate(counts, k), 3) for k in "ABCD"])
            s.update(n=min(s["n"] + EVERY, len(plan)), st=host(st))
            keep()
        st = None  # a readout holds two states on the GPU; a third would not leave room
        if s["read"] is None:
            x = dr.settle(fz, gpu(s["st"]))
            free = dr.short(s1.watch(fz, tr.copy(x)))
            s["read"], x = {"free": free, "x": host(x), "n": 0, "probe": {"A": [], "C": [], "sham": []}}, None
            keep()
        r = s["read"]
        while r["n"] < len(trials):
            end = []
            got = sp.probe(fz, gpu(r["x"]), trials[r["n"] : r["n"] + CHUNK], end)
            for k in r["probe"]:
                r["probe"][k] += got[k]
            r.update(x=host(end.pop()), n=r["n"] + CHUNK)
            keep()
        s["rows"][at] = {"free": r["free"], "probe": r["probe"], "bytes": rt.byte_means(lab, gpu(s["st"])), "live": s["live"]}
        q, b = sc.recall(r["probe"]), s["rows"][at]["bytes"]
        s.update(stage=s["stage"] + 1, n=0, live=[], read=None)
        s1.say(f"d {levels} {arm} {seed} {at}: sd {r['free']['sd_hz']:.2f} Hz, E {r['free']['rate_E']:.2f}, PV {r['free']['rate_I']:.2f}, B {q['B']:.2f}, D {q['D']:.2f}, bytes "
               + ", ".join(f"{k} {v:.3f}" for k, v in b.items() if k != "levels") + f", lost {lab.lost + fz.lost}")
        deep.save(out, (json.dumps(result()) + "\n").encode())  # after every readout, so that a burst is on record if the run dies later
        keep()


def valid(r: dict) -> bool:
    """Finished with every readout and every cue, no spike lost, all voltages finite."""
    whole = all(at in r and all(len(r[at]["probe"][k]) == 8 for k in ("A", "C", "sham")) for at in READOUTS)
    return bool(whole and r["finished"] and not r["lost"] and r["finite"])


def loud(r: dict) -> bool:
    """An sd above the limit in a readout after learning; in a valid run an sd that is not a number counts too."""
    sd = [r[at]["free"]["sd_hz"] for at in READOUTS[1:] if at in r]
    return any(x > rt.QUIET_HZ for x in sd) or valid(r) and not all(x <= rt.QUIET_HZ for x in sd)


def answers(r: dict) -> tuple[float, float]:
    """B and D, averaged over the two readouts after the single cues."""
    q = [sc.recall(r[at]["probe"]) for at in READOUTS[2:]]
    return tuple(float(np.mean([x[k] for x in q])) for k in "BD")


def failed(r: dict) -> list:
    """Limits that one valid paired network misses."""
    x, one, end = (r[at] for at in READOUTS[1:])
    before, (B, D), e0, link = sc.recall(r["before"]["probe"]), answers(r), r["before"]["free"]["rate_E"], x["bytes"]["A_B"]
    gain = sc.strict(r["before"]["probe"], end["probe"], end["free"]["sd_hz"], {"ok": {"alive": True, "calm": True}})
    limits = {
        "quiet": not loud(r),
        "rates": all(0.5 <= p["free"][k] <= 30 for p in (x, one, end) for k in ("rate_E", "rate_I")) and all(e0 / 1.5 <= p["free"]["rate_E"] <= 1.5 * e0 for p in (x, one, end)),
        "learned": sc.recall(x["probe"])["B"] >= 2,
        "kept": all(p["bytes"]["A_B"] >= KEPT * link for p in (one, end)),
        "unpaired_link_low": all(p["bytes"]["C_D"] <= UNPAIRED_SHARE * link for p in (x, one, end)),
        "held": all(abs(end["bytes"][k] - one["bytes"][k]) <= rt.HELD * link for k in ("in_group", "A_B", "C_D")),
        "recall": B >= 2 and B >= 3 * before["B"],
        "gain": gain["gain_lower_bound"] > 0,
        "D_at_most_half_B": abs(D) <= B / 2,
    }
    return [k for k, ok in limits.items() if not ok]


def control_ok(r: dict) -> bool:
    """The unpaired network neither learned nor recalls the pair, at any readout after learning."""
    return all(r[at]["bytes"][k] <= rt.UNPAIRED_BYTE for at in READOUTS[1:] for k in ("A_B", "into_B")) and all(sc.recall(r[at]["probe"])["B"] <= rt.UNPAIRED_B_HZ for at in READOUTS[1:])


def challenged(r: dict) -> bool:
    """The network with one rate was quiet, learned the link and lost at least half of it to the single cues."""
    link = r["trained"]["bytes"]["A_B"]
    return bool(not loud(r) and link >= LEARNED_BYTE and r["after_1"]["bytes"]["A_B"] <= LOST * link)


def verdict(runs: list) -> dict:
    by, wanted = {(r["arm"], r["seed"]): r for r in runs}, {(a, s) for a, seeds in NETWORKS.items() for s in seeds}
    assert len(by) == len(runs) and set(by) <= wanted, "a network is given twice or is not part of the test"
    assert all((r["depth"], r["rounds"], r["single_cues"]) == (DEPTH, ROUNDS, SINGLE) and r["genome"] == json.loads(tr.genome(ARMS[r["arm"]][0]).to_json()) for r in runs), "a run of another depth, schedule or genome"
    assert len({json.dumps(r["source"], sort_keys=True) for r in runs}) <= 1, "runs of different commits"
    ok = {k: valid(r) for k, r in by.items()}
    misses = {f"{a} {s}": failed(by[a, s]) if a == "paired" and ok[a, s] else ["quiet"] if loud(by[a, s]) else [] for a, s in sorted(by) if a != "onerate"}  # not valid but loud: failed
    failures = sum(map(bool, misses.values()))
    if failures >= 2:
        label = "refuted"
    elif not all(ok.get(k) for k in wanted):
        label = "no verdict: networks are missing or not valid"
    elif not control_ok(by["unpaired", 116]):
        label = "no verdict: the unpaired network learned the pair"
    elif not challenged(by["onerate", 116]):
        label = "no verdict: the network with one rate does not show that the cues are a challenge"
    else:
        label = ("supported", "undetermined")[failures]
    kept = {f"{a} {s}": [r[at]["bytes"]["A_B"] / r["trained"]["bytes"]["A_B"] for at in READOUTS[2:]] for (a, s), r in by.items() if ok[a, s] and r["trained"]["bytes"]["A_B"] > 0}
    return {"verdict": label, "missed": misses, "kept": kept, "B_D": {f"{a} {s}": answers(r) for (a, s), r in by.items() if ok[a, s]},
            "valid": {f"{a} {s}": ok[a, s] for a, s in by}, "peak_GB": {f"{a} {s}": r["peak_GB"] for (a, s), r in by.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "verdict"))
    p.add_argument("what", nargs="+")
    p.add_argument("--dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--budget", type=float, default=np.inf, help="stop at the first save after this many seconds")
    p.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    for name, value in (("depth", DEPTH), ("rounds", ROUNDS), ("single", SINGLE), ("halt", None)):
        p.add_argument(f"--{name}", type=int, default=value, help="for checks only")
    a = p.parse_args()
    if a.mode == "verdict":
        runs = [json.loads(f.read_text()) for f in sorted(Path(a.what[0]).glob("*.json"))]
        v = verdict(runs)
        print(json.dumps(v, indent=1))
        a.out.write_text(json.dumps({**v, "runs": runs}) + "\n")
        return
    arm, seed = a.what[0], int(a.what[1])
    assert (seed in NETWORKS[arm]) == ((a.depth, a.rounds, a.single) == (DEPTH, ROUNDS, SINGLE)), "the seeds of the test belong to its settings, and only they"
    tr.SHARE = a.share
    a.dir.mkdir(parents=True, exist_ok=True)
    run(arm, seed, a.dir, a.depth, a.rounds, a.single, a.budget, a.halt)


if __name__ == "__main__":
    main()
