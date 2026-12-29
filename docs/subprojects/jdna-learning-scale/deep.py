"""Tests 12 and 14 (SPEC_DEPTH.md): the settings of tests 10 and 13 with all 14 levels built, 1,327,104 cells, on the GPU.

Cues, readouts and limits are those of test 9 (resting.py), without its single cues. A run saves its state after every readout, and
inside a stage after the learning, after the sd and after every 8 cues of the readout. Started again, it goes on from there.
"live" holds the E rates of A, B, C and D of the learning network itself in windows of 50 ms; it is reported only.

usage: deep.py run ARM SEED --dir FOLDER [--depth 14] [--stop STAGE] [--halt N] [--test 12]      ARM: paired | unpaired | old (test 12) | even (test 14)
       deep.py verdict FOLDER --out OUT.json [--test 12]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import depth
import drift as dr
import resting as rt
import spacing as sp
import stage1 as s1
import strict as sc
import trained as tr

DEPTH, TIMES, CHUNK = 14, (1, 8, 32), 8  # levels, readouts (s), cues of a readout between two saves
TESTS = {  # genome and cues of a round; seeds. The last arm of a test is reported only
    12: ({"paired": ("HG45", sp.PAIRED), "unpaired": ("HG45", sp.UNPAIRED), "old": ("HG", sp.PAIRED)}, {"paired": (95, 96, 97), "unpaired": (95,), "old": (95,)}),
    14: ({"paired": ("HK57", sp.PAIRED), "unpaired": ("HK57", sp.UNPAIRED), "even": ("HK57E", sp.PAIRED)}, {"paired": (113, 114, 115), "unpaired": (113,), "even": (113,)}),
}
ARMS, NETWORKS = TESTS[14]


def save(path: Path, data: bytes) -> None:
    """Write beside the file and rename, so that a stop in between leaves the old file whole."""
    new = path.with_suffix(path.suffix + ".new")
    new.write_bytes(data)
    new.replace(path)


def peak() -> float:
    """Largest GPU memory of this process so far (GB); 0 on the CPU."""
    return (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9


def run(arm: str, seed: int, folder: Path, levels: int, stop: int | None, halt: int | None = None) -> None:
    commits = depth.source()
    name, cues = ARMS[arm]
    bench = tr.load_bench()
    lab = bench.Lab(tr.genome(name).with_depth(levels), seed)
    fz = bench.Lab(dataclasses.replace(lab.g, a_plus=0.0, a_minus=0.0, instar_rate=0.0), seed)
    trials, out, kept = dr.trials_of(seed), folder / f"{arm}_{seed}.json", folder / f"{arm}_{seed}.state"
    head = {"arm": arm, "seed": seed, "depth": levels, "genome": json.loads(tr.genome(name).to_json()), "source": commits, "share": tr.SHARE}
    if kept.exists():
        done, row, st = pickle.loads(kept.read_bytes())
        assert {k: row[k] for k in head} == head, "the saved state belongs to another run"
        st = jax.tree.map(jnp.asarray, st)
        lab.lost, lab.finite = row["lost"], row["finite"]
        save(out, (json.dumps(row) + "\n").encode())  # a stop may have come between the two files
    else:
        assert not out.exists(), f"{out} exists without a state; move it aside, never overwrite a run"
        done, st = 0, lab.sim.init()
        row = {**head, "cells": lab.sim.net.n_cells, "synapses": lab.sim.net.n_synapses, "after": [], "lost": 0, "finite": True, "finished": False}

    piece, saves = folder / f"{arm}_{seed}.part", 0

    def keep(part: dict) -> None:
        nonlocal saves
        assert depth.source() == commits, "the code changed during the run"
        part["peak"] = max(part.get("peak", 0), peak())
        save(piece, pickle.dumps({**part, "head": head, "count": (lab.lost, lab.finite, fz.lost, fz.finite)}))
        saves += 1
        if saves == halt:
            raise SystemExit(f"halted after {halt} saves inside a stage")

    def resume(stage: int) -> dict | None:
        """What an interrupted run of this stage left behind."""
        if not piece.exists():
            return None
        part = pickle.loads(piece.read_bytes())
        assert part["head"] == head, "the saved part belongs to another run"
        if part["stage"] != stage:
            return None
        lab.lost, lab.finite, fz.lost, fz.finite = part["count"]
        return part

    def read(part: dict) -> dict:
        """sd and answers of a frozen copy: one continuous run over all cues, cut into pieces only to save it."""
        if "free" not in part:
            x = dr.settle(fz, jax.tree.map(jnp.asarray, part["st"]))
            part.update(free=dr.short(s1.watch(fz, tr.copy(x))), x=jax.tree.map(np.asarray, x), n=0, ms=0,
                        probe={"A": [], "C": [], "sham": [], "onset_ms": {"A": [], "C": [], "sham": []}})
            del x  # frees its GPU memory; the pieces below load their own copy
            keep(part)
        while part["n"] < len(trials):
            some, end = trials[part["n"]:part["n"] + CHUNK], []
            got = sp.probe(fz, jax.tree.map(jnp.asarray, part["x"]), some, end)
            for k in ("A", "C", "sham"):
                part["probe"][k] += got[k]
                part["probe"]["onset_ms"][k] += [part["ms"] + ms for ms in got["onset_ms"][k]]
            part.update(x=jax.tree.map(np.asarray, end[0]), n=part["n"] + len(some), ms=part["ms"] + 10 * sum(gap + 5 for _, gap in some))
            keep(part)
        return {"free": part["free"], "probe": part["probe"], "bytes": rt.byte_means(lab, jax.tree.map(jnp.asarray, part["st"]))}

    for stage in range(done, 1 + len(TIMES)):
        if stage == stop:
            return
        part = resume(stage)
        if not part:
            windows = list(cues) * rt.ROUNDS if stage == 1 else []
            windows += [""] * (20 * (TIMES[stage - 1] - (0, *TIMES)[stage - 1]) if stage else bench.WARM)
            live = []
            for cue in windows:
                st, counts = lab.run(st, cue)
                live.append([round(lab.rate(counts, k), 3) for k in "ABCD"])
            part = {"stage": stage, "st": jax.tree.map(np.asarray, st), "live": live}
            keep(part)
        st = None  # a readout holds two states on the GPU; a third would not leave room at 57 inputs
        r = {**read(part), "live": part["live"]}
        st = jax.tree.map(jnp.asarray, part["st"])
        if stage:
            row["after"].append({"s": TIMES[stage - 1], **r})
        else:
            row["before"] = r
        row.update(lost=int(lab.lost + fz.lost), finite=bool(lab.finite and fz.finite), finished=stage == len(TIMES),
                   peak_GB=round(max(row.get("peak_GB", 0), part["peak"], peak()), 3))
        lab.lost, fz.lost = row["lost"], 0
        assert depth.source() == commits, "the code changed during the run"
        save(kept, pickle.dumps((stage + 1, row, jax.tree.map(np.asarray, st))))
        save(out, (json.dumps(row) + "\n").encode())
        piece.unlink()
        q = sc.recall(r["probe"])
        s1.say(f"d {levels} {arm} {seed} stage {stage}: sd {r['free']['sd_hz']:.2f} Hz, E {r['free']['rate_E']:.2f}, PV {r['free']['rate_I']:.2f}, B {q['B']:.2f}, D {q['D']:.2f}, bytes "
               + ", ".join(f"{k} {v:.3f}" for k, v in r["bytes"].items() if k != "levels") + f", lost {row['lost']}, peak {row['peak_GB']:.2f} GB")


def valid(r: dict) -> bool:
    """Finished with every readout and every cue, no spike lost, all voltages finite."""
    whole = [p["s"] for p in r["after"]] == list(TIMES) and all(len(p["probe"][k]) == 8 for p in (r["before"], *r["after"]) for k in ("A", "C", "sham"))
    return bool(whole and r["finished"] and not r["lost"] and r["finite"])


def loud(r: dict) -> bool:
    return any(not p["free"]["sd_hz"] <= rt.QUIET_HZ for p in r["after"])


def before(r: dict) -> dict:
    """B before learning and its standard error."""
    b, s = (np.array(r["before"]["probe"][k])[:, 1] for k in ("A", "sham"))
    return {"B": float(b.mean() - s.mean()), "se": float(np.sqrt(b.var(ddof=1) / len(b) + s.var(ddof=1) / len(s)))}


def verdict(runs: list) -> dict:
    by, wanted = {(r["arm"], r["seed"]): r for r in runs}, {(a, s) for a, seeds in NETWORKS.items() for s in seeds}
    assert len(by) == len(runs) and set(by) <= wanted, "a network is given twice or is not part of the test"
    assert all(r["depth"] == DEPTH and r["genome"] == json.loads(tr.genome(ARMS[r["arm"]][0]).to_json()) for r in runs), "a run of another depth or genome"
    assert len({json.dumps(r["source"], sort_keys=True) for r in runs}) <= 1, "runs of different commits"
    misses, extra = {}, list(ARMS)[-1]
    for (arm, seed), r in sorted(by.items()):
        if arm == "paired" and valid(r):  # the limits of test 9; there is no readout after single cues here, so the last one stands in for it
            misses[f"{arm} {seed}"] = [m for m in rt.failed({**r, "live": r["after"][-1]}) if m != "quiet_after_single_cues"]
        elif arm != extra:
            misses[f"{arm} {seed}"] = ["quiet"] if loud(r) else []
    failures = sum(map(bool, misses.values()))
    if failures >= 2:
        label = "refuted"
    elif any(k not in by or not valid(by[k]) for k in wanted if k[0] != extra):
        label = "no verdict: networks are missing or not valid"
    elif not all(rt.control(by["unpaired", s]) for s in NETWORKS["unpaired"]):
        label = "no verdict: an unpaired network learned the pair"
    else:
        label = ("supported", "undetermined")[failures]
    other = by.get((extra, NETWORKS[extra][0]))
    return {"verdict": label, "missed": misses, "B_D": {f"{a} {s}": rt.answers(r) for (a, s), r in by.items() if r["after"]},
            "B_before": {f"{a} {s}": before(r) for (a, s), r in by.items()},
            f"{extra}_setting_sd": [p["free"]["sd_hz"] for p in other["after"]] if other else None,
            "valid": {f"{a} {s}": valid(r) for (a, s), r in by.items()}, "peak_GB": {f"{a} {s}": r.get("peak_GB") for (a, s), r in by.items()}}


def main() -> None:
    global ARMS, NETWORKS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "verdict"))
    p.add_argument("what", nargs="+")
    p.add_argument("--dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--depth", type=int, default=DEPTH)
    p.add_argument("--stop", type=int, help="end before this stage (for tests)")
    p.add_argument("--halt", type=int, help="end after this many saves inside a stage (for tests)")
    p.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    p.add_argument("--test", type=int, choices=tuple(TESTS), default=14)
    a = p.parse_args()
    ARMS, NETWORKS = TESTS[a.test]
    if a.mode == "verdict":
        runs = [json.loads(f.read_text()) for f in sorted(Path(a.what[0]).glob("*.json"))]
        v = verdict(runs)
        print(json.dumps(v, indent=1))
        return a.out.write_text(json.dumps({**v, "runs": runs}) + "\n") and None
    arm, seed = a.what[0], int(a.what[1])
    assert (seed in NETWORKS[arm]) == (a.depth == DEPTH), "the seeds of the test belong to 14 levels, and only they"
    tr.SHARE = a.share
    a.dir.mkdir(parents=True, exist_ok=True)
    run(arm, seed, a.dir, a.depth, a.stop, a.halt)


if __name__ == "__main__":
    main()
