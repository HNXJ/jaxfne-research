"""LANSA P26: the two gradients of the 1.75 mm network with and without its own 25 Hz rhythm.

Spec: docs/programme/SPEC_LANSA_P26_RHYTHM_REMOVED.md.
Usage: python scripts/run_lansa_p26_rhythm_removed.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402
import run_lansa_p25_rhythm as rhythm  # noqa: E402
import run_lansa_p25_time_step as p25  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p26"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p26_rhythm_removed_v1.json"
SEEDS = tuple(range(1501, 1509))
DT = 0.2
CUTS = {"base": (), "loop_open": (("M_E", "M_PV"),), "no_middle_e": (("M_E", "M_PV"), ("M_E", "M_E"))}
EDGE_KEYS = ("edge_pre", "edge_post", "edge_weight_nS", "edge_receptor", "edge_delay_steps")
GRADIENTS = ("r_ab", "r_gm40")
SOURCES = ("network", "self")
PRESENT = 5.0  # power of the spike count over that of independent cells
SCORES = (*GRADIENTS, "ssim_100", *p25.V1_ALONE, "r_ab_no_band")


def cut(sp, pairs):
    """The circuit without the connections between the named groups (from, to)."""
    group = np.empty(sp["n_total"], dtype=object)
    for pop, sl in sp["pop_slices"].items():
        group[sl] = pop
    pre, post = group[np.asarray(sp["edge_pre"])], group[np.asarray(sp["edge_post"])]
    keep = np.ones(pre.size, dtype=bool)
    for a, b in pairs:
        keep &= ~((pre == a) & (post == b))
    return {**sp, **{k: np.asarray(sp[k])[keep] for k in EDGE_KEYS}}


def scores(m):
    """The scores of P21 and the alpha/beta score without 20 to 28 Hz."""
    k = p20.AB & ~((p20.FREQS >= 20) & (p20.FREQS <= 28))
    z = (m - m.mean(axis=0)) / m.std(axis=0)
    return {**p21.score(m), "r_ab_no_band": float(np.corrcoef(z[:, k].mean(axis=1), p20.PROTO[:, k].mean(axis=1))[0, 1])}


def observe(sp, q, seed):
    """Maps per source and operator as in P25, and the absolute field power, both as means over probes."""
    maps = p21.cell_sums(p22.geometry(sp, seed), q, depth=p22.DEPTH, cap=True, length_scale=1.0)
    maps = {(s, o): maps[(s, o, "pia")] for s in SOURCES for o in p20.OPERATORS}
    return {k: (v / v.max(axis=1, keepdims=True)).mean(axis=0) for k, v in maps.items()}, {k: v.mean(axis=0) for k, v in maps.items()}


def band_over_flanks(p):
    """Field power at 20 to 28 Hz over its flanks, per layer."""
    f = p20.FREQS
    band, flanks = (f >= 20) & (f <= 28), ((f >= 10) & (f <= 15)) | ((f >= 35) & (f <= 45))
    layers = {"superficial": p20.SUP, "middle": ~(p20.SUP | p20.DEEP), "deep": p20.DEEP}
    return {k: float(p[m][:, band].mean() / p[m][:, flanks].mean()) for k, m in layers.items()}


def run_seed(seed, smoke):
    import jax
    import jaxfne

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE

    if smoke == (seed in SEEDS):
        raise SystemExit("a scored seed runs in full; a smoke run uses another seed")
    if not smoke and (OUT_DIR / f"seed{seed}.json").exists():
        raise SystemExit(f"seed {seed} is finished and is not repeated")
    if (jaxfne.__version__, jax.default_backend()) != p25.ENGINE:
        raise SystemExit(f"needs jaxfne {p25.ENGINE}")
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    base = p25.p24.build_base(seed)[0]
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "arms": {}}
    kept = {}
    for arm, pairs in CUTS.items():
        sp = cut(base, pairs)
        hz = p25.calibrate(sp, DT, 1 if smoke else 8)
        cur, rates, spikes = p21.simulate(sp, hz, seed, DT, duration_ms=2000 if smoke else 5000)
        maps, power = observe(sp, p21.taper_spectra(cur), seed)
        kept.update({f"{arm}/{s}/{o}": m.astype(np.float32) for (s, o), m in maps.items()})
        res["arms"][arm] = {"n_edges": int(sp["edge_pre"].size), "drive_hz": hz, "rates_hz": rates,
                            "spikes": {p: rhythm.count_spectrum(spikes[:, sl], DT).round(4).tolist() for p, sl in sp["pop_slices"].items()},
                            "scores": {o: scores(maps[("network", o)]) for o in p20.OPERATORS}, "scores_self": {o: scores(maps[("self", o)]) for o in p20.OPERATORS},
                            "field_band_over_flanks": {f"{s}/{o}": band_over_flanks(p) for (s, o), p in power.items()}}
        print(f"seed {seed} {arm} done", flush=True)
        del cur, spikes
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    res["code_sha256"] = p25.code_sha256()
    if smoke:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **kept)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def analyse(runs):
    """Tables and verdicts R1 to R4 from the stored seeds."""
    def vals(arm, op, k, src="scores"):
        return np.array([r["arms"][arm][src][op][k] for r in runs])

    ops, cuts = tuple(p20.OPERATORS), tuple(a for a in CUTS if a != "base")
    power = {a: np.array([np.mean(np.asarray(r["arms"][a]["spikes"]["M_E"])[rhythm.BAND]) for r in runs]) for a in CUTS}
    table = {a: {o: {k: p25.summary(vals(a, o, k)) for k in SCORES} for o in ops} for a in CUTS}
    change = {a: {o: {k: p25.summary(vals(a, o, k) - vals("base", o, k)) for k in SCORES} for o in ops} for a in cuts}
    tests = [(a, k) for a in cuts for k in GRADIENTS]
    p_holm = dict(zip(tests, map(float, p22.holm([change[a][ops[0]][k]["p"] for a, k in tests]))))
    rates = {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["rates_hz"]} for a in CUTS}

    def reading(a, k):
        x, said = [change[a][o][k] for o in ops], []
        if p_holm[(a, k)] < 0.05 and (min(q["lo"] for q in x) > 0 or max(q["hi"] for q in x) < 0):
            said.append("changed")
        if all(-p25.LIMIT < q["lo90"] and q["hi90"] < p25.LIMIT for q in x):
            said.append("within the limit")
        return " and ".join(said) or "not settled"

    present = bool((power["base"] > PRESENT).all())
    shown = {a: {k: all(table[a][o][k]["lo"] > 0 for o in ops) for k in GRADIENTS} for a in CUTS}
    removed = {a: present and bool((power[a] <= np.minimum(0.2 * power["base"], PRESENT)).all()) for a in cuts}
    verdict = {"R1": {"base": "present" if present else "not present", **{a: "removed" if removed[a] else "not removed" for a in cuts}},
               "R2": {a: {k: ("present" if shown[a][k] else "not shown") if removed[a] and shown["base"][k] else "not answered" for k in GRADIENTS} for a in cuts},
               "R3": {a: {k: reading(a, k) for k in GRADIENTS} for a in cuts},
               "R4": {a: {g: round(rates[a][g] / v - 1, 4) if v else None for g, v in rates["base"].items() if abs(rates[a][g] - v) > 0.10 * v} for a in cuts}}
    return {"verdict": verdict, "power_20_28_hz": {a: p25.summary(v) for a, v in power.items()}, "table": table, "change_from_base": change,
            "table_self": {a: {o: {k: p25.summary(vals(a, o, k, "scores_self")) for k in SCORES} for o in ops} for a in CUTS},
            "highest_10_30_hz": {a: {g: p25.summary([max(r["arms"][a]["spikes"][g][9:30]) for r in runs]) for g in rates["base"] if g.endswith("_E")} for a in CUTS},
            "field_band_over_flanks": {a: {s: {lay: p25.summary([r["arms"][a]["field_band_over_flanks"][s][lay] for r in runs]) for lay in x} for s, x in runs[0]["arms"][a]["field_band_over_flanks"].items()} for a in CUTS},
            "drive_hz": {a: {g: float(np.mean([r["arms"][a]["drive_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["drive_hz"]} for a in CUTS},
            "p_holm": {f"{a}/{k}": v for (a, k), v in p_holm.items()}, "rates_hz": rates,
            "mean_spike_spectra": {a: {g: np.mean([r["arms"][a]["spikes"][g] for r in runs], axis=0).round(3).tolist() for g in rates["base"]} for a in CUTS}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P26-RhythmRemoved", "spec": "docs/programme/SPEC_LANSA_P26_RHYTHM_REMOVED.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "step_ms": DT, "limit": p25.LIMIT, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
