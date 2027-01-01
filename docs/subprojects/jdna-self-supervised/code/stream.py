"""Stage 1: the stream of six transitions in a circuit grown from a genome, with four local rules.

The genome (genome.json) grows 64 modules of 72 E and 9 PV cells. Eight consecutive modules form a group. Every E cell gets 4 learned
inputs from its module and one from each of the other seven groups (k0 1/16, rho 2, first level 4: 1, 2, 4 inputs at levels 4, 5, 6).

usage: stream.py run RULE ORDER SEED --out OUT.json [--trials N]     RULE: pair | target | source | once    ORDER: ordered | permuted
           [--stream contrast | choice] [--strong PA]    PA: cue current of D and G
       stream.py look SEED --out FOLDER                              schematic, and a raster of the first second, untrained
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import jaxfne
from jaxfne.experimental_hpc import fractal_jdna as fj

HERE = Path(__file__).resolve().parent
NAMES = "ABCDEFGH"
A, B, C, D, E, F, G, H = range(8)
LINKS = [(A, D), (B, D), (C, D), (E, F), (E, G), (E, H)]
CHOICE = [(A, D)] * 2 + [(A, F)] + [(B, D)] * 4 + [(E, G)] * 2 + [(E, H)] + [(C, G)] * 4  # A: D twice as often as F; yet F comes only from A
STREAMS = {"contrast": LINKS, "choice": CHOICE}
FIRST, SECOND = [A, B, C, E], [D, F, G, H]
GROUP_MODULES = 8
RULE = {"frozen": -1, "pair": 0, "target": 1, "source": 2, "once": 3}
CEILING_NS = 2.35  # a gated rule draws a weight to this times the capped trace, as in test 8 of jdna-learning-scale
STEP, GATE = 0.02, 0.2  # h; own trace a spike needs
ITEM, GAP = 10, 40  # ticks of 5 ms: 50 ms per item, 200 ms between trials
DRIVE_PA = 400.0
PAUSE = 1000  # steps of 0.1 ms
SECOND_TICKS = 200


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def library(folder: str):
    so = Path(folder) / "stream.so"
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(HERE / "stream.c"), "-lm"], check=True)
    return ctypes.CDLL(str(so))


class Net:
    def __init__(self, lib, seed: int):
        raw = json.loads((HERE / "genome.json").read_text())
        g = fj.FractalGenome.from_dict({**raw, "seed": seed})
        sim = fj.FractalSim(g, fj.SimConfig(plasticity="byte", v_init="spread", max_spikes=256, block=64))
        net, rules = sim.net, {r.rid: r for r in sim.net.rules}
        self.lib, self.N, self.genome = lib, net.n_cells, g
        ed = fj.enumerate_edges(g)
        ed = {k: v[np.argsort(ed["pre"], kind="stable")] for k, v in ed.items()}
        per_rule = {k: np.array([getattr(rules[q], k) for q in ed["rule"]]) for k in ("plastic", "byte_scale", "wkey", "conn")}
        plastic, scale = per_rule["plastic"].astype(bool), per_rule["byte_scale"]
        module = np.arange(self.N) // net.n_mod
        label = np.random.default_rng(700 + seed).permutation(8)[module // GROUP_MODULES]
        exc = np.array([c.excitatory for c in g.module])[np.asarray(sim.type_index)]

        def ints(a):
            return np.ascontiguousarray(a).astype(np.int32)

        rows = np.flatnonzero(plastic)
        into = rows[np.argsort(ed["post"][rows], kind="stable")]
        self.L = int(ed["delay_steps"].max()) + 1
        self.edges = [
            ints(np.r_[0, np.cumsum(np.bincount(ed["pre"], minlength=self.N))]), ints(ed["post"]), ints(ed["receptor"]), ints(ed["delay_steps"]),
            ints(np.where(plastic, scale, ed["weight_units"])), ints(np.where(plastic, np.cumsum(plastic) - 1, -1)),
            ed["synapse"].astype(np.uint32), per_rule["wkey"].astype(np.uint32),
            ints(np.r_[0, np.cumsum(np.bincount(ed["post"][into], minlength=self.N))]), ints(into), ints(ed["pre"][into]),
        ]
        self.W0 = (ed["weight_units"][plastic] // scale[plastic]).astype(np.uint8)
        self.byte_nS = float(scale[plastic][0]) * 2.0**-g.frac_bits
        assert (scale[plastic] == scale[plastic][0]).all()
        col = sim._param_cols
        self.par = np.concatenate([np.asarray(col[k], np.float32) for k in ("Delta_mV", "a_nS", "b_pA")])
        self.base, self.V0 = np.asarray(sim.i_ext, np.float32), np.asarray(sim.init()["V"], np.float32)
        self.grp, self.bin = ints(np.where(exc, label, -1)), ints(label + 8 * ~exc)
        self.sizes = np.bincount(self.bin, minlength=16)
        self.src, self.dst = label[ed["pre"][plastic]], label[ed["post"][plastic]]
        self.cross = per_rule["conn"][plastic] == 3
        self.label, self.exc, self.module, self.in_degrees = label, exc, module, net.in_degrees
        self.trace = float(np.exp(-g.dt_ms / g.tau_trace_ms))

    def init(self) -> dict:
        def zero(t=np.float32):
            return np.zeros(self.N, t)

        return dict(V=self.V0.copy(), w=zero(), ref=zero(np.int32), ge=zero(), gi=zero(), x=zero(),
                    last=np.full(self.N, -PAUSE, np.int32),
                    ring=np.zeros(self.L * 2 * self.N, np.int32), t=np.zeros(1, np.int32), W=self.W0.copy())

    def go(self, st: dict, codes, rule: str, log: int = 0, strong: float = DRIVE_PA):
        """One cue code per 5 ms. Returns the new state, the rates (Hz) of 8 E groups and their PV cells, and up to ``log`` spikes."""
        st, codes = {k: v.copy() for k, v in st.items()}, np.array(codes, np.int32)
        count, spikes, n, f = np.zeros((len(codes), 16), np.int32), np.zeros((max(log, 1), 2), np.int32), np.zeros(1, np.int64), ctypes.c_float
        drive = np.full(8, DRIVE_PA, np.float32)
        drive[[D, G]] = strong
        ap, am = (0.002, 0.0021) if rule == "pair" else (STEP * CEILING_NS / self.byte_nS / 255, 0.0)
        self.lib.run(self.N, self.L, len(codes), ptr(codes), RULE[rule], ptr(drive), ptr(self.par), ptr(self.base), ptr(self.grp),
                     ptr(self.bin), *map(ptr, self.edges), f(np.exp(-0.1 / 5.0)), f(self.trace), f(ap), f(am), f(STEP), f(GATE),
                     PAUSE, ptr(st["last"]),
                     *(ptr(st[k]) for k in ("V", "w", "ref", "ge", "gi", "x", "ring", "t", "W")), ptr(count),
                     ptr(spikes), ctypes.c_int64(log), ptr(n))
        assert np.isfinite(st["V"]).all()
        return st, count / (self.sizes * 0.005), spikes[: min(int(n[0]), log)]

    def links(self, st: dict) -> np.ndarray:
        """Mean weight (nS) [source group, target group]; the diagonal holds the inputs from the own module."""
        out = np.zeros((8, 8))
        for i in range(8):
            for j in range(8):
                out[i, j] = st["W"][(self.src == i) & (self.dst == j) & (self.cross == (i != j))].mean() * self.byte_nS
        return out


def sequence(order: str, seed: int, trials: int, stream: str = "contrast") -> np.ndarray:
    rng = np.random.default_rng(9000 + seed)
    kinds = np.array(STREAMS[stream])
    t = kinds[rng.permutation(np.repeat(np.arange(len(kinds)), trials // len(kinds)))]
    if order == "permuted":
        t[:, 1] = rng.permutation(t[:, 1])
    return t


def codes_of(trials) -> list:
    return [c for i, j in trials for c in [1 << int(i)] * ITEM + [1 << int(j)] * ITEM + [0] * GAP]


def state_of(net: Net, st: dict) -> dict:
    """Frozen copy, no cues: 2 s to settle, then over 3 s the rates and the sd of the group rates in 50 ms and in 5 ms bins."""
    st, _, _ = net.go(st, [0] * 2 * SECOND_TICKS, "frozen")
    _, y, _ = net.go(st, [0] * 3 * SECOND_TICKS, "frozen")
    return dict(E=float(y[:, :8].mean()), PV=float(y[:, 8:].mean()), sd=float(y[:, :8].reshape(-1, 10, 8).mean(1).std(0).mean()),
                sd_5ms=float(y[:, :8].std(0).mean()))


def simulate(net: Net, rule: str, order: str, seed: int, trials: int, stream: str = "contrast", strong: float = DRIVE_PA) -> dict:
    seq = sequence(order, seed, trials, stream)
    st, _, _ = net.go(net.init(), [0] * SECOND_TICKS, rule)
    out = dict(rule=rule, order=order, seed=seed, trials=len(seq), stream=stream, strong=strong, jaxfne=jaxfne.__version__, byte_nS=net.byte_nS, before=state_of(net, st), course=[])
    table = np.zeros((8, 8))
    for part in np.array_split(seq, 10):
        st, y, _ = net.go(st, codes_of(part), rule, strong=strong)
        np.add.at(table, (part[:, 0], part[:, 1]), 1)
        z = y.reshape(len(part), 2 * ITEM + GAP, 16)
        item1 = np.mean([z[n, :ITEM, i].mean() for n, i in enumerate(part[:, 0])])
        item2 = np.mean([z[n, ITEM : 2 * ITEM, j].mean() for n, j in enumerate(part[:, 1])])
        out["course"].append(dict(links=net.links(st).tolist(), item1=float(item1), item2=float(item2), gap=float(z[:, 2 * ITEM + 10 :, :8].mean())))
    out["count"] = table.tolist()
    out["links"] = np.mean([c["links"] for c in out["course"][5:]], axis=0).tolist()  # mean of the second half
    out["after"] = state_of(net, st)
    rest, _, _ = net.go(st, [0] * 30 * SECOND_TICKS, rule)  # 30 s with plasticity and without cues
    out["rest_links"], out["rest"] = net.links(rest).tolist(), state_of(net, rest)
    return out


def ratio(links) -> float:
    m = np.array(links)
    return float(np.mean([m[q] for q in LINKS[:3]]) / max(np.mean([m[q] for q in LINKS[3:]]), 1e-9))


def contrast(links) -> float:
    """X: order in the weights (nS). Zero for both gated rules if the second item does not depend on the first."""
    m, s, t = np.array(links), [A, B, C], [F, G, H]
    return float(m[s, D].mean() - m[np.ix_(s, t)].mean() - m[E, D] + m[E, t].mean())


def choice(links) -> float:
    """Q: weight to the likelier successor over weight to the rarer one, in A and E of the stream ``choice``. Forward 2, backward 1/3."""
    m = np.array(links)
    return float((m[A, D] + m[E, G]) / (m[A, F] + m[E, H]))


def look(net: Net, seed: int, folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set(xlim=(0, 10), ylim=(0, 4.6))
    ax.axis("off")

    def box(x, y, text, color):
        ax.text(x, y, text, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.5", fc=color, ec="black"))

    def arrow(a, b, text, xy, color, dash="-"):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=dash))
        ax.text(*xy, text, ha="center", va="center", fontsize=8, color=color)

    box(0.9, 2.3, "x: cue current\n+400 pA to E\nof one group", "white")
    box(4.0, 3.3, "E, 576 cells\n(8 modules of 72)", "#cfe2f3")
    box(4.0, 1.1, "PV, 72 cells\n(8 modules of 9)", "#f4cccc")
    box(8.0, 3.3, "E cells of each of\nthe 7 other groups", "#cfe2f3")
    box(8.9, 1.1, "y: E spikes and\nlearned weights", "white")
    arrow((1.8, 2.5), (3.0, 3.1), "", (0, 0), "black")
    arrow((3.7, 2.8), (3.7, 1.6), "E to PV\n24 x 0.3 nS", (2.9, 2.15), "#1f4e9c")
    arrow((4.3, 1.6), (4.3, 2.8), "PV to E\n5 x 9 nS", (5.0, 2.15), "#b02020")
    arrow((6.7, 3.5), (5.2, 3.5), "learned, 1 input per cell\nand source group", (5.95, 4.0), "#2e7d32", "--")
    arrow((5.2, 3.1), (6.7, 3.1), "", (0, 0), "#2e7d32", "--")
    arrow((8.6, 2.8), (8.9, 1.7), "", (0, 0), "black")
    ax.text(2.6, 4.2, "learned inside the module, 4 inputs per cell", fontsize=8, color="#2e7d32", ha="center")
    ax.set_title("One of 8 groups (A to H) of the grown circuit: one area, no layers, 5,184 cells", fontsize=10)
    fig.savefig(folder / "V0_schematic.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    _, y, spikes = net.go(net.init(), [0] * SECOND_TICKS, "frozen", log=400_000)
    order = np.lexsort((np.arange(net.N), ~net.exc, net.label))
    row = np.empty(net.N, int)
    row[order] = np.arange(net.N)
    fig, ax = plt.subplots(figsize=(9, 5))
    e = net.exc[spikes[:, 1]]
    for pick, color, name in ((e, "#1f4e9c", "E"), (~e, "#b02020", "PV")):
        ax.plot(spikes[pick, 0] * 0.1, row[spikes[pick, 1]], ",", color=color)
        ax.plot([], [], "s", color=color, label=name)
    ax.set(xlim=(0, 1000), ylim=(0, net.N), xlabel="Time (ms)", ylabel="Cells by group, E then PV",
           title=f"Untrained circuit, first second, no cues (seed {seed}): E {y[:, :8].mean():.1f} Hz, PV {y[:, 8:].mean():.1f} Hz")
    ax.set_yticks([(k + 0.5) * net.N / 8 for k in range(8)], list(NAMES))
    ax.legend(loc="upper right")
    fig.savefig(folder / "V1_raster_initial.png", dpi=150, bbox_inches="tight")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "look"))
    p.add_argument("what", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--trials", type=int, default=1200)
    p.add_argument("--stream", choices=STREAMS, default="contrast")
    p.add_argument("--strong", type=float, default=DRIVE_PA)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        net = Net(library(folder), int(a.what[-1]))
        if a.mode == "look":
            look(net, int(a.what[0]), Path(a.out))
            return
        out = simulate(net, a.what[0], a.what[1], int(a.what[2]), a.trials, a.stream, a.strong)
    Path(a.out).write_text(json.dumps(out))
    last = out["course"][-1]
    print(*a.what, a.stream, a.strong, f"Q {choice(out['links']):.2f} R {ratio(out['links']):.2f} X {contrast(out['links']):.2f} X at rest {contrast(out['rest_links']):.2f}", {k: {q: round(v, 2) for q, v in out[k].items()} for k in ("before", "after", "rest")},
          {k: round(last[k], 1) for k in ("item1", "item2", "gap")})


if __name__ == "__main__":
    main()
