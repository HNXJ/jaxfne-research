"""LANSA P32: shared spikes, the filter of the dendrites, synaptic time courses and delays as origins of the difference between the bands.

Spec: docs/programme/SPEC_LANSA_P32_SHARED_INPUT_AND_FILTER.md.
Usage: python scripts/run_lansa_p32_shared_input_and_filter.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import contextlib
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import explore_lansa_p31_shared_input as shared  # noqa: E402

p31 = shared.p31
p20, p21, p22, p24, p25, p28, p30 = p31.p20, p31.p21, p31.p22, p31.p24, p31.p25, p31.p28, p31.p30

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p32"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p32_shared_input_and_filter_v1.json"
SEEDS = tuple(range(2201, 2209))
DT = p30.DT
CABLES = {"own": None, "frozen": 35.0, "static": 0.0, "same": None}  # Hz at which the cable currents are taken; None: at every frequency its own
SPLITS = (2, 4, 8)
TAU = 6.0  # ms, the single time course
KEYS = p31.KEYS


@contextlib.contextmanager
def cables(kind):
    """`frozen` and `static`: transmembrane currents of one frequency used at every frequency. `same`: one soma size (the dendrites come from the geometry)."""
    real = p20.cable_currents

    def fixed(*args):
        keep, p20.FREQS = p20.FREQS, np.array([CABLES[kind]])
        try:
            im = real(*args)
        finally:
            p20.FREQS = keep
        return np.repeat(im, keep.size, axis=-1)
    try:
        if CABLES[kind] is not None:
            p20.cable_currents = fixed
        with p22.same_soma(kind == "same"):
            yield
    finally:
        p20.cable_currents = real


def gain(tau):
    """Root mean square gain of a synaptic filter over 10 to 100 Hz."""
    f = p20.FREQS[(p20.FREQS >= 10) & (p20.FREQS <= 100)]
    one, i = np.unique(tau, return_inverse=True)
    return np.sqrt((1 / np.abs(1 - np.exp(-1 / one[:, None] - 2j * np.pi * f / 1000)) ** 2).mean(axis=1))[i]


def wirings(sp, seed, kind):
    """Name and connections of every shared-input arm with these cables. Names say what is left: F filter, T time courses, D delays."""
    e = shared.edges(sp)
    if kind in ("static", "same"):
        yield kind, e
        return
    even = np.full_like(e["tau"], TAU)
    alike = {"tau": even, "amp": e["amp"] * gain(e["tau"]) / gain(even)}
    for t in (True, False):
        for d in (True, False):
            name = "".join(c for c, on in (("F", kind == "own"), ("T", t), ("D", d)) if on) or "none"
            yield name, {**e, **({} if t else alike), **({} if d else {"delay": np.zeros_like(e["delay"])})}
    if kind == "own":
        rng = np.random.default_rng(91_000_000 + seed)
        for k in SPLITS:
            yield f"split{k}", {**e, "source": e["pre"] * k + rng.integers(k, size=e["pre"].size)}
        yield "own_cell", {**e, "source": np.arange(e["pre"].size)}


def observe(sp, q, seed, rates):
    """Scores and maps {medium/source/arm/operator/reference}; the source is network or shared."""
    found, maps = {}, {}
    group = np.zeros(sp["n_total"], dtype=int)
    hz = np.zeros(sp["n_total"])
    for pop, sl in sp["pop_slices"].items():
        hz[sl] = rates[pop] * 1e-3

    def keep(tag, v):
        found[tag] = p31.scores(v)
        maps[tag] = v.mean(axis=0).astype(np.float32)
    for kind in CABLES:
        geo = p22.geometry(sp, seed, kind == "same")
        for name in p31.MEDIA:
            with cables(kind), p28.medium(name):
                for (src, o, m), v in p31.field_power(geo, q, None).items():
                    if src == "network":
                        keep(f"{name}/network/{kind}/{o}/{m}", v)
                for o in p20.OPERATORS:
                    h = shared.transfer(geo, o)
                    for w, e in wirings(sp, seed, kind):
                        for m, v in shared.power(h, e, hz, group, 1).items():
                            keep(f"{name}/shared/{w}/{o}/{m}", v[0])
                    del h
            print(f"seed {seed} {kind} {name} done", flush=True)
    return found, maps


def run_seed(seed, smoke):
    import jax
    import jaxfne

    if smoke == (seed in SEEDS):
        raise SystemExit("a scored seed runs in full; a smoke run uses another seed")
    if not smoke and (OUT_DIR / f"seed{seed}.json").exists():
        raise SystemExit(f"seed {seed} is finished and is not repeated")
    if (jaxfne.__version__, jax.default_backend()) != p25.ENGINE:
        raise SystemExit(f"needs jaxfne {p25.ENGINE}")
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    sp = p24.build_base(seed)[0]
    hz = p25.calibrate(sp, DT, 1 if smoke else 8)
    cur, rates, _ = p21.simulate(sp, hz, seed, DT, duration_ms=2000 if smoke else 5000)
    q = p21.taper_spectra(cur)
    del cur
    jax.clear_caches()
    found, maps = observe(sp, q, seed, rates)
    worst = max(abs(v["slope"]) for k, v in found.items() if k.split("/")[1:3] == ["shared", "none"])
    print("largest slope without any filter:", worst)
    assert worst < 1e-4
    lengths = {lay: float(np.minimum(g["L"], (g["z"] - p20.PIA) * p22.DEPTH).mean()) for lay, g in p22.geometry(sp, seed, True).items()}
    res = {"seed": seed, "same_length_mm": lengths, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "rates_hz": rates, "drive_hz": hz, "n_edges_to_e": int(shared.edges(sp)["pre"].size),
           "scores": found, "code_sha256": p25.code_sha256()}
    if smoke:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **maps)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


TESTS = {"Y1/shared": ("shared", "own_cell", "FTD"), "Y2/shared": ("shared", "TD", "FTD"), "Y2/network": ("network", "frozen", "own"),
         "Y3/shared": ("shared", "same", "FTD"), "Y3/network": ("network", "same", "own")}


def analyse(runs):
    """Tables and verdicts Y1 to Y4 from the stored seeds."""
    ops, third = tuple(p20.OPERATORS), p30.slope(p30.TEMPLATE_DIFF) / 3
    arms = list(dict.fromkeys("/".join(t.split("/")[1:3]) for t in runs[0]["scores"]))

    def vals(arm, v, o, k):
        m, ref = v.split("/")
        return np.array([r["scores"][f"{m}/{arm}/{o}/{ref}"][k] for r in runs])

    def over(f):
        return {v: {o: {k: p25.summary(f(v, o, k)) for k in KEYS} for o in ops} for v in p31.VIEWS}
    table = {a: over(lambda v, o, k, a=a: vals(a, v, o, k)) for a in arms}
    change = {t: over(lambda v, o, k, s=s, a=a, b=b: vals(f"{s}/{a}", v, o, k) - vals(f"{s}/{b}", v, o, k)) for t, (s, a, b) in TESTS.items()}
    cells = [(t, v) for t in TESTS for v in p31.VIEWS]
    p_holm = dict(zip(cells, map(float, p22.holm([change[t][v][ops[0]]["slope"]["p"] for t, v in cells])), strict=True))

    def present(a, v):
        return "present" if all(table[a][v][o][k]["lo"] > 0 for o in ops for k in ("contrast", "slope")) else "not shown"

    def small(a, v):
        return "small" if all(-third < table[a][v][o]["slope"]["lo"] and table[a][v][o]["slope"]["hi"] < third for o in ops) else "not small"

    def lowered(t, v):
        s, _, b = TESTS[t]
        if present(f"{s}/{b}", v) != "present":
            return "not answered"
        return "lowered" if p_holm[t, v] < 0.05 and all(change[t][v][o]["slope"]["hi"] < 0 for o in ops) else "not shown"
    verdict = {"unchanged": {a: {v: present(a, v) for v in p31.VIEWS} for a in ("shared/FTD", "network/own")},
               **{t: {v: ["not answered"] if lowered(t, v) == "not answered" else [lowered(t, v), small(f"{s}/{a}", v)] for v in p31.VIEWS} for t, (s, a, _) in TESTS.items()},
               "Y4": {v: [present("shared/F", v), small("shared/F", v)] if present("shared/FTD", v) == "present" else ["not answered"] for v in p31.VIEWS}}
    verdict["joint"] = {s: {v: all(verdict[t][v] == ["lowered", "small"] for t in ("Y1/shared", f"Y2/{s}", f"Y3/{s}")) and verdict["Y4"][v] == ["present", "not small"] for v in p31.VIEWS} for s in ("shared", "network")}
    return {"verdict": verdict, "template_slope": 3 * third, "p_holm": {f"{t}/{v}": p for (t, v), p in p_holm.items()}, "table": table, "change": change,
            "network_minus_shared": over(lambda v, o, k: vals("network/own", v, o, k) - vals("shared/FTD", v, o, k)),
            **{k: {g: float(np.mean([r[k][g] for r in runs])) for g in runs[0][k]} for k in ("rates_hz", "drive_hz")}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P32-SharedInputAndFilter", "spec": "docs/programme/SPEC_LANSA_P32_SHARED_INPUT_AND_FILTER.md", "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"],
                                    "seeds": SEEDS, "step_ms": DT, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
