"""Why do the answers of a larger network vary more from cue to cue? The spontaneous spike count of a whole group, before and after learning.

usage: fluctuation.py GENOME.json --depths 4 8 12 [--seeds 1] --out OUT.json

A group is a quarter of the network. Independent cells give a count whose variance over 50 ms windows is at most about its mean (Fano factor 1), at any size.
Cells that fire together give a Fano factor that grows with the number of cells.

Written before the first run:
P1  Before learning the Fano factor of a group is below 3 at every size.
P2  After learning it grows with the size: at depth 12 it is more than 30 times that at depth 4 (256 times the cells).
If P1 holds and P2 fails, common fluctuations of the groups are not the reason. If P1 fails, they are there without learning.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("genome", type=Path)
ap.add_argument("--depths", type=int, nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1])
ap.add_argument("--windows", type=int, default=60, help="windows of 50 ms without a cue")
ap.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()


def simulator(genome, plasticity):
    most = max(c.count for c in genome.module) * genome.b**genome.d
    return fj.FractalSim(genome, fj.SimConfig(plasticity=plasticity, v_init="spread", max_spikes=max(256, int(a.share * most)), block=64))


bench.simulator = simulator
g = fj.FractalGenome.from_json(a.genome.read_text())


def watch(lab, st):
    """group E counts in ``windows`` windows on a copy of the network: Fano factor per group and mean E rate"""
    st, counts = lab.copy(st), []
    for _ in range(a.windows):
        st, c = lab.run(st)
        counts.append([c[m][:, lab.exc].sum() for m in lab.members])
    x = np.array(counts, float)
    cells = lab.n // 4 * lab.size[lab.exc].sum()
    return {"fano": (x.var(0, ddof=1) / x.mean(0)).tolist(), "rate_E": float(x.mean() / cells / (bench.UNIT_MS * 1e-3)),
            "sd_rate_hz": (x.std(0, ddof=1) / cells / (bench.UNIT_MS * 1e-3)).tolist()}


rows = []
for d in a.depths:
    for seed in a.seeds:
        lab = bench.Lab(g.with_depth(d), seed)
        st = lab.sim.init()
        for _ in range(bench.WARM):
            st, _ = lab.run(st)
        before = watch(lab, st)
        for _ in range(bench.TRAIN_TRIALS):
            for cue in ("AB", "", "C", "", "D", ""):
                st, _ = lab.run(st, cue)
        for _ in range(bench.REST):
            st, _ = lab.run(st)
        after = watch(lab, st)
        assert lab.lost == 0 and lab.finite
        rows.append({"depth": d, "seed": seed, "cells": int(lab.n * lab.size.sum()), "group_E_cells": int(lab.n // 4 * lab.size[lab.exc].sum()), "before": before, "after": after})
        print(f"d {d} seed {seed}: {rows[-1]['cells']:,} cells; group counts, Fano factor of A B C D before {np.round(before['fano'], 2)}, after {np.round(after['fano'], 2)}; "
              f"sd of the group rate after {np.round(after['sd_rate_hz'], 2)} Hz; E {before['rate_E']:.2f}, {after['rate_E']:.2f} Hz", flush=True)
        a.out.write_text(json.dumps({"genome": bench.canonical(g), "windows": a.windows, "rows": rows}, indent=1) + "\n")
