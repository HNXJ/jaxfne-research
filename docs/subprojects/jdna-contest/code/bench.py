"""JDNA contest 1, "cue recall": does a network grown from a genome learn that two things belong together?

usage: bench.py GENOME.json --seeds 1 2 [--out RESULT.json] [--no-growth] [--quiet]

The genome is compiled by jaxfne.experimental_hpc.fractal_jdna and nothing else: no code, no weights, no fitted state. Its modules are cut
into four equal groups A, B, C, D in the order of their numbers. Two of them, A and B, are cued together again and again; C and D are cued
as often, but never together. Afterwards A is cued alone and C is cued alone. A network that has learned answers in B, not in D.

A cue is +200 pA into every excitatory cell of a group for 50 ms. Everything below is fixed; only the genome is the contestant's.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

CUE_PA, UNIT_MS = 200.0, 50.0
WARM, REST = 12, 20  # units of 50 ms: 0.6 s to settle, 1 s without cues between learning and test
TEST_TRIALS, TRAIN_TRIALS = 8, 20
MIN_CELLS, MAX_CELLS, MAX_SYNAPSES, MAX_GROWN_CELLS = 1000, 2000, 1_000_000, 8000


# ---------------------------------------------------------------- the genome and its size
def _short(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return [_short(v) for v in x]
    return int(x) if float(x).is_integer() and abs(x) < 1e15 else float(x)


def canonical(genome) -> str:
    """Compact JSON without what costs nothing: the names, the seed and every value equal to its default. Its length is the score."""
    from jaxfne.experimental_hpc import fractal_jdna as fj

    def fields(obj, cls, skip):
        out = {}
        for f in dataclasses.fields(cls):
            v = getattr(obj, f.name)
            if f.name in skip or (f.default is not dataclasses.MISSING and _short(v) == _short(f.default)):
                continue
            out[f.name] = _short(v)
        return out

    index = {c.name: k for k, c in enumerate(genome.module)}
    top = fields(genome, fj.FractalGenome, ("name", "seed", "module", "conns"))
    top["module"] = [fields(c, fj.CellType, ("name",)) for c in genome.module]
    top["conns"] = [{**fields(c, fj.Conn, ("src", "dst")), "src": index[c.src], "dst": index[c.dst]} for c in genome.conns]
    return json.dumps(top, separators=(",", ":"), sort_keys=True)


def count_numbers(text: str) -> int:
    def walk(x):
        if isinstance(x, dict):
            return sum(walk(v) for k, v in x.items() if k not in ("src", "dst"))
        if isinstance(x, list):
            return sum(map(walk, x))
        return int(isinstance(x, (int, float)) and not isinstance(x, bool))

    return walk(json.loads(text))


def check_shape(g, net, grown_net) -> list[str]:
    bad = []
    if g.dt_ms != 0.1:
        bad.append("dt_ms has to stay 0.1")
    if net.n_modules % 4:
        bad.append(f"{net.n_modules} modules cannot be cut into four equal groups (b = 2 with d >= 2, or b = 4 with d >= 1, works)")
    if not MIN_CELLS <= net.n_cells <= MAX_CELLS:
        bad.append(f"{net.n_cells} cells; allowed {MIN_CELLS} to {MAX_CELLS}")
    if net.n_synapses > MAX_SYNAPSES:
        bad.append(f"{net.n_synapses} synapses; allowed {MAX_SYNAPSES}")
    if grown_net.n_cells > MAX_GROWN_CELLS:
        bad.append(f"one level deeper there are {grown_net.n_cells} cells; allowed {MAX_GROWN_CELLS}")
    if grown_net.n_synapses > 5 * MAX_SYNAPSES:
        bad.append(f"one level deeper there are {grown_net.n_synapses} synapses; allowed {5 * MAX_SYNAPSES}")
    inh = sum(c.count for c in g.module if not c.excitatory) / sum(c.count for c in g.module)
    if not 0.1 <= inh <= 0.3:
        bad.append(f"{inh:.0%} of the cells are inhibitory; allowed 10 to 30 %")
    return bad


# ---------------------------------------------------------------- one network, one seed
def simulator(genome, plasticity: str):
    """every cell may spike in one step; small blocks are fast for few spikes and give the same result as large ones"""
    from jaxfne.experimental_hpc import fractal_jdna as fj

    most = max(c.count for c in genome.module) * genome.b**genome.d
    return fj.FractalSim(genome, fj.SimConfig(plasticity=plasticity, v_init="spread", max_spikes=most, block=4))


class Lab:
    def __init__(self, genome, seed: int):
        import jax
        import jax.numpy as jnp

        self.jax, self.jnp = jax, jnp
        self.g = dataclasses.replace(genome, seed=seed)
        self.sim = simulator(self.g, "byte")
        net = self.sim.net
        self.n, self.types = net.n_modules, len(net.type_count)
        self.exc = np.array([c.excitatory for c in self.g.module])
        self.size = np.array(net.type_count)
        group = np.repeat(np.arange(4), self.n // 4)  # module -> group
        pair = (0, 1, 2, 3) if seed % 2 == 0 else (2, 3, 0, 1)  # which two groups are cued together
        self.members = [group == p for p in pair]  # A, B, C, D as masks over modules
        self.base = np.asarray(self.sim.i_ext, np.float32)
        self.unit = int(round(UNIT_MS / self.g.dt_ms))
        self.lost, self.finite = 0, True

    def current(self, groups) -> np.ndarray:
        on = np.zeros(self.n, bool)
        for k in groups:
            on |= self.members["ABCD".index(k)]
        cell = np.repeat(on[:, None], self.size.sum(), axis=1)
        exc = np.concatenate([np.full(c, e) for c, e in zip(self.size, self.exc)])
        return (self.base + CUE_PA * (cell & exc[None, :]).ravel()).astype(np.float32)

    def run(self, st, groups=""):
        """50 ms with the groups cued; returns the state and the spikes ``(module, type)``"""
        st = {**st, "i_ext": self.jnp.asarray(self.current(groups))}
        before = np.asarray(st["mod_counts"])
        st, out = self.sim.run(st, self.unit)
        self.lost += int(np.asarray(out["overflow_spikes"]).sum() + np.asarray(out["overflow_range"]).sum())
        self.finite &= bool(np.isfinite(np.asarray(st["V"])).all())
        return st, np.asarray(st["mod_counts"]) - before

    def copy(self, st):
        return self.jax.tree.map(lambda x: self.jnp.array(x, copy=True), st)

    def rate(self, counts, group=None, excitatory=True) -> float:
        pick = self.members["ABCD".index(group)] if group else np.ones(self.n, bool)
        kind = self.exc if excitatory else ~self.exc
        cells = pick.sum() * self.size[kind].sum()
        return float(counts[pick][:, kind].sum() / cells / (UNIT_MS * 1e-3))

    def test(self, st) -> dict:
        """cue A alone and C alone, eight times each, on a copy of the network; the answers of B and D"""
        st = self.copy(st)
        got = {"A": [], "C": []}
        rest = []
        for _ in range(TEST_TRIALS):
            for cue, answer in (("A", "B"), ("C", "D")):
                st, _ = self.run(st)
                st, before = self.run(st)
                st, during = self.run(st, cue)
                got[cue].append(self.rate(during, answer) - self.rate(before, answer))
                rest.append(before)
        silent = [float(np.sum(rest, 0)[:, k].sum()) for k in range(self.types)]
        return {"B_to_A": got["A"], "D_to_C": got["C"], "rate_E": self.rate(np.mean(rest, 0)), "rate_I": self.rate(np.mean(rest, 0), None, False),
                "rate_by_type": [s / len(rest) / (self.n * c) / (UNIT_MS * 1e-3) for s, c in zip(silent, self.size)]}


def experiment(genome, seed: int, log=lambda *_: None) -> dict:
    lab = Lab(genome, seed)
    st = lab.sim.init()
    for _ in range(WARM):
        st, _ = lab.run(st)
    before = lab.test(st)
    log(f"   before: B {np.mean(before['B_to_A']):+.2f} Hz, D {np.mean(before['D_to_C']):+.2f} Hz, rates {np.round(before['rate_by_type'], 2)}")
    for _ in range(TRAIN_TRIALS):  # 300 ms: A and B together; C 100 ms and D 200 ms later
        for cue in ("AB", "", "C", "", "D", ""):
            st, _ = lab.run(st, cue)
    for _ in range(REST):
        st, _ = lab.run(st)
    after = lab.test(st)
    log(f"   after:  B {np.mean(after['B_to_A']):+.2f} Hz, D {np.mean(after['D_to_C']):+.2f} Hz, rates {np.round(after['rate_by_type'], 2)}")
    return {"seed": seed, "before": before, "after": after, "lost": lab.lost, "finite": lab.finite}


def without_inhibition(genome, seed: int) -> tuple[float, float]:
    """excitatory rate with and without inhibitory synapses, plasticity off, 0.5 s after 0.25 s"""
    inh = {c.name for c in genome.module if not c.excitatory}
    rates = []
    for g in (genome, dataclasses.replace(genome, conns=tuple(c for c in genome.conns if c.src not in inh))):
        sim = simulator(dataclasses.replace(g, seed=seed), "off")
        st, _ = sim.run(sim.init(), 2500)
        c0 = np.asarray(st["mod_counts"])
        st, _ = sim.run(st, 2500)
        st, _ = sim.run(st, 2500)
        exc = np.array([c.excitatory for c in g.module])
        rates.append(float((np.asarray(st["mod_counts"]) - c0)[:, exc].sum() / (sim.net.n_modules * np.array(sim.net.type_count)[exc].sum()) / 0.5))
    return rates[0], rates[1]


# ---------------------------------------------------------------- the criteria
def judge(r: dict) -> dict:
    """The learning criteria of one run. Every threshold is fixed."""
    b, a = r["before"], r["after"]
    B0, B1, D1 = np.mean(b["B_to_A"]), np.mean(a["B_to_A"]), np.mean(a["D_to_C"])
    diff = np.array(a["B_to_A"]) - np.array(a["D_to_C"])
    t = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(diff.size) + 1e-9))
    ok = {
        "alive": all(0.5 <= x <= 30 for x in b["rate_by_type"] + a["rate_by_type"]) and r["finite"] and r["lost"] == 0,
        "recall": bool(B1 >= 2.0 and B1 >= 3 * max(D1, 0) and B1 >= 3 * max(B0, 0) and t >= 4),
        "calm": bool(a["rate_E"] <= 1.5 * b["rate_E"] and a["rate_E"] >= b["rate_E"] / 1.5),
    }
    return {"B_before": float(B0), "B_after": float(B1), "D_after": float(D1), "t": t, "rate_E": [b["rate_E"], a["rate_E"]], "rate_I": [b["rate_I"], a["rate_I"]], "ok": ok}


def evaluate(text: str, seeds, growth=True, log=lambda *_: None, grown_seeds=None, stop_early=True) -> dict:
    """shape, inhibition, every seed at the genome's own depth, then one level deeper; ``stop_early`` ends at the first failure"""
    from jaxfne.experimental_hpc import fractal_jdna as fj

    t0 = time.time()
    g = fj.FractalGenome.from_json(text)
    grown = g.with_depth(g.d + 1)
    can = canonical(g)
    net, gnet = fj.compile_genome(dataclasses.replace(g, seed=0)), fj.compile_genome(dataclasses.replace(grown, seed=0))
    res = {"bytes": len(can.encode()), "numbers": count_numbers(can), "canonical": can, "cells": net.n_cells, "synapses": net.n_synapses,
           "plastic": int(sum(r.total for r in net.rules if r.plastic)), "grown_cells": gnet.n_cells, "grown_synapses": gnet.n_synapses,
           "shape": check_shape(g, net, gnet), "runs": [], "passed": False}
    if res["shape"]:
        res["failed"] = ["shape"]
        return res
    e0, e1 = without_inhibition(g, int(seeds[0]))
    res["inhibition"] = {"rate_E": e0, "rate_E_without": e1, "ok": bool(e1 >= 1.2 * e0)}
    log(f"inhibition: E {e0:.2f} Hz, without it {e1:.2f} Hz")
    failed = [] if res["inhibition"]["ok"] else [f"inhibition: E {e0:.2f} Hz, {e1:.2f} Hz without it"]
    plan = [("base", g, s) for s in seeds] + ([("grown", grown, s) for s in (grown_seeds or seeds[:1])] if growth else [])
    for k, (size, genome, s) in enumerate(plan):
        if k and failed and stop_early:
            res["not_run"] = [f"{x}/seed {z}" for x, _, z in plan[k:]]
            break
        log(f"{size}, seed {s}")
        r = {"size": size, "seed": int(s), **judge(experiment(genome, int(s), log))}
        res["runs"].append(r)
        failed += [f"{size}/seed {s}: {name}" for name, ok in r["ok"].items() if not ok]
    res.update(failed=failed, passed=not failed, wall_s=round(time.time() - t0, 1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("genome", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-growth", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    res = evaluate(a.genome.read_text(), a.seeds, not a.no_growth, (lambda *_: None) if a.quiet else (lambda *x: print(*x, flush=True)))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{'PASS' if res['passed'] else 'FAIL'}  {res['bytes']} bytes, {res['numbers']} numbers, {res['cells']} cells, {res['synapses']} synapses; "
          f"{res['shape'] or res['failed'] or 'all criteria met'}; {res.get('wall_s', 0)} s")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
