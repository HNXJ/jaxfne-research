"""How does a genome without any plasticity constant learn? Weights by connection group, and a replay of the rule with and without the floor at 0.

usage: mechanism.py GENOME.json --seeds 21 22 23 --out OUT.json

The winning genome uses the default rule: +0.002 w_max per pre-before-post spike pair, -0.0021 w_max per post-before-pre pair (times a trace of 20 ms),
in weights of one byte that start at byte 0. Taken alone this rule is almost balanced and slightly depressing. The contestant that found it (102-opus)
explained the learning by the floor: at 0 a depression is lost and a potentiation is not. The replay tests that. It feeds the spikes of the learning phase,
recorded once, to the same rule outside the network, so that the activity is identical, from byte 0 (as in the network) and from byte 128 (floor and
ceiling out of reach).

Written before the first run:
P1  From byte 0 the replay gives the mean weight of the A-B connections in the network within 10 % (the replay is right).
P2  From byte 128 the mean change of the A-B connections is less than 20 % of the mean change from byte 0 (the floor does the learning).
If P1 holds and P2 fails, the order of the spikes does the learning and the explanation is wrong.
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
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
raw = json.loads(a.genome.read_text())
genome = fj.FractalGenome.from_dict({"name": "g", "seed": 0, **raw.get("genome", raw)})
bench.simulator = lambda g, plasticity: fj.FractalSim(g, fj.SimConfig(plasticity=plasticity, v_init="spread", max_spikes=max(256, 2 * max(c.count for c in g.module) * g.b**g.d), record_spikes=True))


def learning_phase(seed):
    """the spikes of the settling, learning and rest phases, and the weights at the end"""
    lab = bench.Lab(genome, seed)
    st, spikes = lab.sim.init(), []
    plan = [""] * bench.WARM + [c for _ in range(bench.TRAIN_TRIALS) for c in ("AB", "", "C", "", "D", "")] + [""] * bench.REST
    for cue in plan:
        st, out = lab.sim.run({**st, "i_ext": lab.jnp.asarray(lab.current(cue))}, lab.unit)
        assert int(np.asarray(out["overflow_spikes"]).sum()) == 0
        spikes.append(np.asarray(out["spikes"]))
    return lab, np.concatenate(spikes), {k: np.asarray(v).astype(float) for k, v in st["W"].items()}


def replay(spikes, pre, post, start, g, rng):
    """the byte rule of the kernel on recorded spikes: depression at presynaptic, then potentiation at postsynaptic spikes; stochastic rounding"""
    n, w = spikes.shape[1], np.full(pre.size, float(start))
    order_pre, order_post = np.argsort(pre, kind="stable"), np.argsort(post, kind="stable")
    at_pre, at_post = np.searchsorted(pre[order_pre], np.arange(n + 1)), np.searchsorted(post[order_post], np.arange(n + 1))
    keep, x = np.exp(-g.dt_ms / g.tau_trace_ms), np.zeros(n)
    for row in spikes:
        x *= keep
        ids = np.flatnonzero(row)
        if ids.size:
            for sign, order, at, other in ((-g.a_minus, order_pre, at_pre, post), (g.a_plus, order_post, at_post, pre)):
                s = np.concatenate([order[at[i]: at[i + 1]] for i in ids])
                w[s] = np.clip(w[s] + np.floor(sign * 255.0 * x[other[s]] + rng.random(s.size)), 0, 255)
            x[ids] += 1.0
    return w


rows = []
for seed in a.seeds:
    lab, spikes, W = learning_phase(seed)
    net, parts = lab.sim.net, []
    for r in (r for r in net.rules if r.plastic):
        ids = np.arange(net.n_cells, dtype=np.uint32)
        src = ids[(ids % r.n_mod >= r.offA) & (ids % r.n_mod < r.offA + r.nA)]
        with np.errstate(over="ignore"):
            syn, partner, ok = fj.outgoing(r, src, np)
            first = np.asarray(fj.initial_weight_units(r, syn.reshape(-1), np)) // r.byte_scale
        assert ok.all()
        parts.append((np.repeat(src, syn.shape[1]).astype(int), partner.reshape(-1).astype(int), W[r.rid][syn.reshape(-1).astype(int)], first.astype(float)))
        step = r.byte_scale * 2.0**-genome.frac_bits
    pre, post, w, first = (np.concatenate(x) for x in zip(*parts))
    which = np.argmax(np.array(lab.members), axis=0)  # module -> 0..3 for A..D
    p, q = which[pre // net.n_mod], which[post // net.n_mod]
    groups = {"A-B": (p != q) & (p < 2) & (q < 2), "C-D": (p != q) & (p >= 2) & (q >= 2), "within A or B": (p == q) & (p < 2),
              "within C or D": (p == q) & (p >= 2), "between the halves": (p < 2) != (q < 2)}
    rng = np.random.default_rng(seed)
    low, mid = replay(spikes, pre, post, 0, genome, rng), replay(spikes, pre, post, 128, genome, rng)
    for name, m in groups.items():
        rows.append({"seed": seed, "group": name, "synapses": int(m.sum()), "start_byte": float(first[m].mean()), "network": float(w[m].mean()), "replay_from_0": float(low[m].mean()),
                     "replay_from_128_change": float((mid[m] - 128).mean()), "replay_from_128_sd": float((mid[m] - 128).std()), "nS_per_byte": step})
        x = rows[-1]
        print(f"seed {seed} {name:20s} n {x['synapses']:5d}  start {x['start_byte']:.2f}  network {x['network']:6.2f} bytes ({x['network'] * step:5.2f} nS)  replay from 0 {x['replay_from_0']:6.2f}  "
              f"from 128 {x['replay_from_128_change']:+6.2f} (sd {x['replay_from_128_sd']:.2f})", flush=True)
ab = [r for r in rows if r["group"] == "A-B"]
net_, low_, mid_ = (float(np.mean([r[k] for r in ab])) for k in ("network", "replay_from_0", "replay_from_128_change"))
p1, p2 = abs(low_ / net_ - 1) <= 0.10, abs(mid_) < 0.20 * low_
print(f"A-B: network {net_:.2f}, replay from 0 {low_:.2f}, change from 128 {mid_:+.2f} bytes; P1 {'holds' if p1 else 'fails'}, P2 {'holds' if p2 else 'fails'}")
a.out.write_text(json.dumps({"genome": bench.canonical(genome), "rows": rows, "P1": bool(p1), "P2": bool(p2)}, indent=1) + "\n")
