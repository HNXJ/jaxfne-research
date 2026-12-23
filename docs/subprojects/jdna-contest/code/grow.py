"""Grow one contest genome by more levels and give it the same learning test (a demonstration outside the contest rules).

usage: grow_demo.py GENOME.json --depths 9 11 13 [--seed 1] [--share 0.25] [--block 64] --out OUT.json
``share``: how many of the cells of a type may spike in one 0.1 ms step before spikes are dropped (dropped spikes are counted and fail the run).
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench  # noqa: E402

import jax  # noqa: E402

from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("genome", type=Path)
ap.add_argument("--depths", type=int, nargs="+", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--share", type=float, default=0.25)
ap.add_argument("--block", type=int, default=64)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()


def simulator(genome, plasticity):
    most = max(c.count for c in genome.module) * genome.b**genome.d
    return fj.FractalSim(genome, fj.SimConfig(plasticity=plasticity, v_init="spread", max_spikes=max(256, int(a.share * most)), block=a.block))


bench.simulator = simulator
g = fj.FractalGenome.from_json(a.genome.read_text())
rows = []
for d in a.depths:
    big = g.with_depth(d)
    net = fj.compile_genome(dataclasses.replace(big, seed=a.seed))
    t0 = time.time()
    r = bench.judge(bench.experiment(big, a.seed, lambda *x: print(*x, flush=True)))
    mem = jax.local_devices()[0].memory_stats() or {}
    row = {"depth": d, "cells": net.n_cells, "synapses": net.n_synapses, "plastic": int(sum(x.total for x in net.rules if x.plastic)), "seed": a.seed,
           "wall_s": round(time.time() - t0, 1), "peak_GB": round(mem.get("peak_bytes_in_use", 0) / 1e9, 3), "device": str(jax.local_devices()[0]), **r}
    rows.append(row)
    print(f"d {d}: {row['cells']:,} cells, {row['synapses']:,} synapses, {row['plastic']:,} plastic; {row['wall_s']} s, peak {row['peak_GB']} GB; "
          f"B {r['B_before']:.2f}->{r['B_after']:.2f}, D {r['D_after']:.2f} Hz, t {r['t']:.1f}, E {r['rate_E'][0]:.2f}->{r['rate_E'][1]:.2f}; {r['ok']}", flush=True)
    a.out.write_text(json.dumps({"genome": bench.canonical(g), "bytes": len(bench.canonical(g)), "rows": rows}, indent=1) + "\n")
