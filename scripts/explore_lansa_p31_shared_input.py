"""Exploratory: which part of the wiring gives the difference between the bands when presynaptic cells fire independently?

P31 found the difference in the power of independent Poisson cells that act through the connections of the unchanged circuit. Nothing is simulated
here: the power follows from the connections, the cables and fixed rates. No rule was set beforehand, and seeds of P31 are used again.
Usage: python scripts/explore_lansa_p31_shared_input.py {seed N | collect}
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
from scipy import sparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p31_correlated_currents as p31  # noqa: E402

p20, p21, p22, p24, p25, p27, p28, p30 = p31.p20, p31.p21, p31.p22, p31.p24, p31.p25, p31.p27, p31.p28, p31.p30
OUT_DIR = ROOT / "results" / "lansa_divergence" / "p31_shared"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p31_shared_input_exploratory_v1.json"
SEEDS = (2101, 2102, 2103)
RATES = {"S_E": 2.0, "M_E": 4.0, "D_E": 5.0, "S_PV": 15.0, "M_PV": 18.0, "D_PV": 16.0, "S_SST": 6.0, "M_SST": 7.0, "D_SST": 8.0, "S_VIP": 8.0, "M_VIP": 6.0, "D_VIP": 5.0}  # targets


def edges(sp):
    pre, post, cls, amp, tau, delay = p31.inputs_to_e(sp)
    return {"pre": pre, "post": post, "cls": cls, "amp": amp, "tau": tau, "delay": delay}


def wirings(sp, seed):
    """The connections of the circuit and versions with one property removed."""
    e, rng = edges(sp), np.random.default_rng(90_000_000 + seed)
    pop = np.concatenate([np.full(sl.stop - sl.start, i) for i, sl in enumerate(sp["pop_slices"].values())])
    n = np.cumsum([0, *(sp["counts"][f"{lay}_E"] for lay in p20.em.LAYERS)])
    layer = np.searchsorted(n, e["post"], side="right") - 1
    yield "full", e
    yield "no_delays", {**e, "delay": np.zeros_like(e["delay"])}
    yield "own_cell_per_connection", {**e, "source": np.arange(e["pre"].size)}
    shuffled = e["post"].copy()  # targets exchanged between presynaptic cells of one population, within the layer of the target
    key = pop[e["pre"]] * 3 + layer
    for k in np.unique(key):
        i = np.flatnonzero(key == k)
        shuffled[i] = shuffled[rng.permutation(i)]
    yield "targets_anywhere_in_layer", {**e, "post": shuffled}
    # one target layer per presynaptic cell: the share of a cell's field that reaches other layers is given to a cell of its own
    yield "one_layer_per_source", {**e, "source": e["pre"] * 3 + layer}
    yield "one_class_per_source", {**e, "source": e["pre"] * 4 + e["cls"]}
    charge = e["amp"] / (1 - np.exp(-1 / e["tau"]))
    yield "one_time_course", {**e, "tau": np.full_like(e["tau"], 6.0), "amp": charge * (1 - np.exp(-1 / 6.0))}


def transfer(geo, o):
    """Potential of a unit input [F, cell, class, probe, depth]."""
    n = np.cumsum([0, *(geo[lay]["z"].size for lay in p20.em.LAYERS)])
    n_z, n_f = p20.CHANNELS.size + len(p28.REFS), p20.FREQS.size
    h = np.zeros((n_f, n[-1], 4, len(p21.PROBES), n_z), dtype=np.complex64)
    for li, idx, im, lead in p31.cells(geo, p28.REFS):
        unit = im.reshape(idx.size, p20.N_SEG, -1)
        for pi, probe in enumerate(p21.PROBES):
            h[:, n[li] + idx[0]:n[li] + idx[-1] + 1, :, pi] = np.matmul(lead(probe, o), unit).reshape(idx.size, n_z, 4, n_f).transpose(3, 0, 2, 1)
    return h


def power(h, e, hz, group, n_group):
    """Power per montage and presynaptic group [group, probe, contact, F]; `source` (default: the cell) says which connections share their spikes."""
    src = np.unique(e.get("source", e["pre"]), return_inverse=True)[1]
    n = src.max() + 1
    rate, grp = np.zeros(n), np.zeros(n, dtype=int)
    rate[src], grp[src] = hz[e["pre"]], group[e["pre"]]
    member = sparse.csr_matrix((rate, (grp, np.arange(n))), shape=(n_group, n))
    n_e, n_p, n_z = h.shape[1], h.shape[3], h.shape[4]
    out = {m: np.zeros((n_group, n_p, w.shape[0], p20.FREQS.size)) for m, w in p31.MONTAGES.items()}
    for fi, f in enumerate(p20.FREQS):
        gain = e["amp"] * np.exp(-2j * np.pi * f * e["delay"] / 1000) / (1 - np.exp(-1 / e["tau"] - 2j * np.pi * f / 1000))
        a = sparse.csr_matrix((gain, (src, e["post"] * 4 + e["cls"])), shape=(n, 4 * n_e))
        phi = (a @ h[fi].reshape(4 * n_e, -1)).reshape(n, n_p, n_z)
        for m, w in p31.MONTAGES.items():
            d = phi @ w.T
            out[m][..., fi] = (member @ (d.real**2 + d.imag**2).reshape(n, -1)).reshape(n_group, n_p, -1)
    return out


def score(p):
    s = p31.scores(p)
    return {k: round(s[k], 4) for k in ("contrast", "slope", "tilt", "r_ab", "r_gm40")}


def run_seed(seed):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    found, maps, start = {}, {}, time.time()
    circuits = {a: p27.build(a, seed) for a in ("base", "equal_counts")} | {"mouse": p22.build("mouse", seed)}
    base, x, y = p24.build_base(seed)
    for a in ("both_kept", "layer_lost"):
        circuits[a] = p24.rewire(base, x, y, seed, layer=p24.KEPT[a][0], distance=p24.KEPT[a][1])
    for name in p31.MEDIA:
        with p28.medium(name):
            for o in p20.OPERATORS:
                for arm in ("base", "same_dendrites", "both_kept", "layer_lost", "equal_counts", "mouse"):
                    sp = circuits["base" if arm == "same_dendrites" else arm]
                    if arm not in ("both_kept", "layer_lost"):
                        with p22.same_soma(arm == "same_dendrites"):
                            h = transfer(p22.geometry(sp, seed, arm == "same_dendrites"), o)
                    elif arm == "both_kept":  # the rewired circuits have the cells of base
                        h = transfer(p22.geometry(sp, seed), o)
                    group = np.concatenate([np.full(sl.stop - sl.start, i) for i, sl in enumerate(sp["pop_slices"].values())])
                    hz = np.array([RATES[p] * 1e-3 for p in sp["pop_slices"]])[group]
                    for w, e in wirings(sp, seed) if arm == "base" else (("full", edges(sp)),):
                        for m, v in power(h, e, hz, group, 12).items():
                            tag = f"{arm}/{w}/{name}/{m}/{o}"
                            found[tag] = score(v.sum(axis=0))
                            maps[tag] = (v if w in ("full", "own_cell_per_connection") and arm == "base" else v.sum(axis=0, keepdims=True)).mean(axis=1).astype(np.float32)
                    print(f"{time.time() - start:6.0f} s {seed} {name} {o} {arm}", flush=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **maps)
    (OUT_DIR / f"seed{seed}.json").write_text(json.dumps(found) + "\n", encoding="utf-8")


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    mean = {t: {k: round(float(np.mean([r[t][k] for r in runs])), 3) for k in runs[0][t]} for t in runs[0]}
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P31-SharedInput-Exploratory", "seeds": SEEDS, "rates_hz": RATES, "mean": mean}, indent=1) + "\n", encoding="utf-8")
    for t, v in mean.items():
        if t.endswith("lsa"):
            print(f"{t:58s}" + " ".join(f"{k}={x:+.2f}" for k, x in v.items()))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]))
    else:
        collect()
