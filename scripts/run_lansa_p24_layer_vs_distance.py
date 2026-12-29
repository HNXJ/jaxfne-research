"""LANSA P24: do the inputs of excitatory cells shape the motif by their layer or by their horizontal distance?

Spec: docs/programme/SPEC_LANSA_P24_LAYER_VS_DISTANCE.md.
Usage: python scripts/run_lansa_p24_layer_vs_distance.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402
import run_lansa_p23_factor_list as p23  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p24"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p24_layer_vs_distance_v1.json"
VIZ = ROOT / "results" / "viz" / "LANSA-P24"
SEEDS = tuple(range(1301, 1309))
KEPT = {"both_kept": (True, True), "layer_lost": (False, True), "distance_lost": (True, False), "both_lost": (False, False)}  # (layer, distance)
ARMS = ("base", *KEPT)
RING_MM = 0.05
SWEEPS = 4000  # with rings; the share of inputs from the own layer is steady from 2,000 on
RATE_LIMIT = 0.10
CONTRASTS = {  # name: (arms added, arms subtracted)
    "repeat": (("both_lost",), ("base",)),
    "identity": (("both_kept",), ("base",)),
    "layer": (("layer_lost",), ("both_kept",)),
    "distance": (("distance_lost",), ("both_kept",)),
    "both": (("both_lost",), ("both_kept",)),
    "layer_minus_distance": (("layer_lost",), ("distance_lost",)),
    "interaction": (("both_lost", "both_kept"), ("layer_lost", "distance_lost")),
}


def build_base(seed):
    """The base circuit of P22 with the lateral positions of its cells."""
    with p22.deep_layers():
        sp, x, y, _ = p22.p6.build_p6_spec(sigma_xy_mm=0.20, seed=seed)
    return sp, x, y


def rewire(sp, x, y, seed, *, layer, distance, sweeps=SWEEPS):
    """Swap the sources of pairs of synapses of one receptor onto excitatory cells.

    `layer`: both sources lie in one layer, so every target keeps its inputs per layer. `distance`: both synapses stay in
    their ring of horizontal distance. Every target keeps its inputs per receptor, every source its outputs per receptor;
    weights and delays stay with the synapse. No swap gives a cell itself or the same source twice as input.
    """
    rng = np.random.default_rng(25_000_000 + 10 * seed + 2 * layer + distance)
    n = int(sp["n_total"])
    lay = np.unique(np.asarray(sp["neuron_layer"]), return_inverse=True)[1]
    pre, post, rec = (np.array(sp[k]) for k in ("edge_pre", "edge_post", "edge_receptor"))
    m = np.flatnonzero(np.asarray(sp["neuron_ctype"])[post] == "E")
    a, b, r = pre[m].astype(np.int64), post[m].astype(np.int64), rec[m].astype(np.int64)
    ring = np.floor(np.hypot(x[a] - x[b], y[a] - y[b]) / RING_MM).astype(int)
    group = r * 3 + lay[a] if layer else r
    for _ in range(sweeps if distance else 200):  # without rings nearly every swap is accepted
        o = rng.permutation(m.size)
        o = o[np.argsort(group[o], kind="stable")]
        i, j = o[:-1:2], o[1::2]
        ok = (group[i] == group[j]) & (a[i] != a[j]) & (a[j] != b[i]) & (a[i] != b[j])
        i, j = i[ok], j[ok]
        if distance:
            ok = np.floor(np.hypot(x[a[j]] - x[b[i]], y[a[j]] - y[b[i]]) / RING_MM).astype(int) == ring[i]
            ok &= np.floor(np.hypot(x[a[i]] - x[b[j]], y[a[i]] - y[b[j]]) / RING_MM).astype(int) == ring[j]
            i, j = i[ok], j[ok]
        new = np.concatenate([a[j] * n + b[i], a[i] * n + b[j]])
        _, inv, count = np.unique(new, return_inverse=True, return_counts=True)
        bad = np.isin(new, a * n + b) | (count[inv] > 1)
        ok = ~(bad[: i.size] | bad[i.size:])
        i, j = i[ok], j[ok]
        a[i], a[j] = a[j], a[i]
    pre[m] = a
    return {**sp, "edge_pre": pre}


def wiring(sp, x, y, ref):
    """What an arm kept and lost, over the synapses onto excitatory cells."""
    pre, post = np.asarray(sp["edge_pre"]), np.asarray(sp["edge_post"])
    m = np.asarray(sp["neuron_ctype"])[post] == "E"
    lay = np.asarray(sp["neuron_layer"])
    d = np.hypot(x[pre] - x[post], y[pre] - y[post])[m]
    return {"same_layer": float((lay[pre] == lay[post])[m].mean()), "distance_mm": float(d.mean()), "within_0.2_mm": float((d < 0.2).mean()),
            "source_changed": float((pre != np.asarray(ref["edge_pre"]))[m].mean())}


def run_seed(seed, smoke):
    import jax
    import jaxfne

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive

    if smoke == (seed in SEEDS):
        raise SystemExit("a scored seed runs in full; a smoke run uses another seed")
    if not smoke and (OUT_DIR / f"seed{seed}.json").exists():
        raise SystemExit(f"seed {seed} is finished and is not repeated")
    t0 = time.time()
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(),
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "arms": {}}
    base, x, y = build_base(seed)
    for arm in ARMS:
        sp = base if arm == "base" else rewire(base, x, y, seed, layer=KEPT[arm][0], distance=KEPT[arm][1])
        wired = wiring(sp, x, y, base)
        print(f"{time.time() - t0:6.0f} s seed {seed} {arm} " + " ".join(f"{k}={v:.3f}" for k, v in wired.items()), flush=True)
        hz = calibrate_rate_matched_drive(sp, n_iters=1 if smoke else 8)
        cur, rates, spikes = p21.simulate(sp, hz, seed, 0.2, duration_ms=2000 if smoke else 5000)
        scores = p23.observe(sp, p21.taper_spectra(cur), seed)
        res["arms"][arm] = {"wiring": wired, "rates_hz": rates, "drive_hz": hz, "n_edges": int(sp["edge_pre"].size), "scores": scores}
        s = scores["network/lsa/pia"]
        print(f"{time.time() - t0:6.0f} s seed {seed} {arm} " + " ".join(f"{k}={s[k]:+.3f}" for k in p23.SCORES), flush=True)
        if seed == SEEDS[0]:
            p21.plot_raster(spikes, sp, VIZ / f"raster_{arm}.png")
        del cur, spikes
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    res["seconds"] = time.time() - t0
    if smoke:
        print(json.dumps({a: r["rates_hz"] for a, r in res["arms"].items()}))
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def reading(verdict, contrast):
    """What the gamma verdicts say about layer and distance; the rules were fixed before the first scored seed."""
    g = {c: [contrast[c][op]["r_gm40"]["mean"] for op in p20.OPERATORS] for c in contrast}

    def lowers(c):
        return verdict[c]["verdict"] == "matters" and max(g[c]) < 0

    def carries(c):
        return lowers(c) and max(g[c]) < -p23.MARGIN

    if not lowers("repeat"):
        return "P23 not repeated; the split is not interpreted"
    if not carries("both"):
        return "the rewiring itself accounts for the change; layer and distance cannot be separated" if carries("identity") else "not settled"
    found = [c for c in ("layer", "distance") if carries(c)]
    if len(found) == 2:
        return "each loss alone lowers gamma"
    if found:
        return f"{found[0]} carries the effect"
    if any(verdict[c]["verdict"].startswith("no reliable") for c in ("layer", "distance")):
        return "not settled"
    return "either cue is enough; only losing both lowers gamma by more than the limit"


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if len({(r["jaxfne"], r["backend"], r["script_sha256"]) for r in runs}) != 1:
        raise SystemExit("the seeds were not run with one engine, processor and script")

    def vals(arm, op, q):
        return np.array([r["arms"][arm]["scores"][f"network/{op}/pia"][q] for r in runs])

    table = {a: {op: {q: p22.interval(vals(a, op, q)) for q in p23.SCORES} for op in p20.OPERATORS} for a in ARMS}
    contrast, verdict = {}, {}
    for name, (plus, minus) in CONTRASTS.items():
        contrast[name] = {op: {q: p23.effect(sum(vals(a, op, q) for a in plus), sum(vals(a, op, q) for a in minus)) for q in p23.SCORES}
                          for op in p20.OPERATORS}
        if len(plus) > 1:  # the share of variance has no meaning for a difference of differences
            for op in p20.OPERATORS:
                for q in p23.SCORES:
                    del contrast[name][op][q]["variance_share"]
    for q in p23.SCORES:
        adj = p22.holm([contrast[c]["lsa"][q]["p"] for c in CONTRASTS])
        verdict[q] = {c: {"p_holm": float(p), "verdict": p23.factor_verdict(contrast[c]["lsa"][q], contrast[c]["point"][q], p)} for c, p in zip(CONTRASTS, adj)}
    wired = {a: {k: float(np.mean([r["arms"][a]["wiring"][k] for r in runs])) for k in runs[0]["arms"]["base"]["wiring"]} for a in ARMS}
    rates = {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"]["base"]["rates_hz"]} for a in ARMS}
    unmatched = {f"{a} against {ref}": {g: v / rates[ref][g] - 1 for g, v in rates[a].items() if abs(v / rates[ref][g] - 1) > RATE_LIMIT}
                 for a in KEPT for ref in ("base", "both_kept") if a != ref}
    said = reading(verdict["r_gm40"], contrast)
    part = {c: {op: contrast[c][op]["r_gm40"]["mean"] / contrast["both"][op]["r_gm40"]["mean"] for op in p20.OPERATORS} for c in ("layer", "distance")}
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P24-LayerVsDistance", "spec": "docs/programme/SPEC_LANSA_P24_LAYER_VS_DISTANCE.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "margin": p23.MARGIN, "reading_r_gm40": said, "fraction_of_both_r_gm40": part, "verdict": verdict, "rates_hz": rates, "rates_unmatched": unmatched, "wiring": wired, "table": table,
                                    "contrast": contrast}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"reading": said, "fraction_of_both": part, "verdict": verdict, "wiring": wired, "rates_unmatched": unmatched}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
