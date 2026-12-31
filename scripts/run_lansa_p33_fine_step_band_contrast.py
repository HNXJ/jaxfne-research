"""LANSA P33: the difference between the bands at 0.05 ms, with the external input in the field and without the 25 Hz rhythm.

Spec: docs/programme/SPEC_LANSA_P33_FINE_STEP_BAND_CONTRAST.md.
Usage: python scripts/run_lansa_p33_fine_step_band_contrast.py {seed N [--smoke] | collect}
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

import run_lansa_p31_correlated_currents as p31  # noqa: E402

p20, p21, p22, p24, p25, p26, p27, p28, p30, rhythm = p31.p20, p31.p21, p31.p22, p31.p24, p31.p25, p31.p26, p31.p27, p31.p28, p31.p30, p31.rhythm

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p33"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p33_fine_step_band_contrast_v1.json"
SEEDS = tuple(range(2401, 2409))
SMOKE_SEED = 2499
FINE, COARSE = 0.05, 0.2
CUTS = p31.CUTS
ARMS = {"base": FINE, **dict.fromkeys(CUTS, FINE), "base_coarse": COARSE}
FIELDS = ("network", "full", "same", "full_same", "external")
MEDIA, MONTAGES, VIEWS, KEYS = p31.MEDIA, p31.MONTAGES, p31.VIEWS, p31.KEYS
EXTERNAL = 2  # column of the external input among the five recorded currents


@contextlib.contextmanager
def recorded():
    """Keeps all five currents of the simulation that `p21.simulate` starts; it returns the four without the external input."""
    import run_lansa_p1_unified_circuit_and_ephaptic as p1

    real, box = p1._simulate_cached_p1, {}

    def keep(*args, **kw):
        out = real(*args, **kw)
        box["i5"] = out["I_5comp_1ms"]
        return out
    p1._simulate_cached_p1 = keep
    try:
        yield box
    finally:
        p1._simulate_cached_p1 = real


def simulate(sp, hz, seed, dt, duration_ms):
    """Recurrent currents [ms, cell, 4], external current alone in the basal class, rates and spikes."""
    with recorded() as box:
        cur, rates, spikes = p21.simulate(sp, hz, seed, dt, duration_ms=duration_ms)
    ext = np.zeros_like(cur)
    ext[:, :, 0] = np.asarray(box["i5"])[-cur.shape[0]:, :, EXTERNAL]
    return cur, ext, rates, spikes


def observe(sp, q, q_ext, seed, base):
    """Scores and maps {medium/field/operator/reference}."""
    found, maps = {}, {}
    for uniform in (False, True) if base else (False,):
        geo, tail = p22.geometry(sp, seed, uniform), "same" if uniform else "network"
        fields = {tail: q, "full_same" if uniform else "full": q + q_ext, **({"external": q_ext} if base and not uniform else {})}
        for name in MEDIA:
            with p22.same_soma(uniform), p28.medium(name):
                for field, x in fields.items():
                    for (_, o, m), v in p27.field_power(geo, x, MONTAGES, p28.REFS, own_of=()).items():
                        found[f"{name}/{field}/{o}/{m}"] = p31.scores(v)
                        maps[f"{name}/{field}/{o}/{m}"] = v.mean(axis=0).astype(np.float32)
    return found, maps


def run_seed(seed, smoke):
    import jax
    import jaxfne

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE

    if smoke != (seed == SMOKE_SEED) or not smoke and seed not in SEEDS:
        raise SystemExit("a scored seed runs in full; the smoke run uses its own seed")
    if not smoke and (OUT_DIR / f"seed{seed}.json").exists():
        raise SystemExit(f"seed {seed} is finished and is not repeated")
    if (jaxfne.__version__, jax.default_backend()) != p25.ENGINE:
        raise SystemExit(f"needs jaxfne {p25.ENGINE}")
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "arms": {}}
    base, kept = p24.build_base(seed)[0], {}
    for arm, dt in ARMS.items():
        sp = p26.cut(base, p26.CUTS[arm]) if arm in CUTS else base
        hz = p25.calibrate(sp, dt, 1 if smoke else 8)
        cur, ext, rates, spikes = simulate(sp, hz, seed, dt, 2000 if smoke else 5000)
        found, maps = observe(sp, p21.taper_spectra(cur), p21.taper_spectra(ext), seed, arm == "base")
        res["arms"][arm] = {"step_ms": dt, "rates_hz": rates, "drive_hz": hz, "scores": found,
                            "spikes": {p: rhythm.count_spectrum(spikes[:, sl], dt).round(4).tolist() for p, sl in sp["pop_slices"].items() if p.endswith("_E")}}
        kept.update({f"{arm}/{k}": m for k, m in maps.items()})
        print(f"seed {seed} {arm} done", flush=True)
        del cur, ext, spikes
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
    """Tables and verdicts Z1 to Z5 from the stored seeds."""
    ops, third = tuple(p20.OPERATORS), p30.slope(p30.TEMPLATE_DIFF) / 3

    def vals(arm, field, v, o, k):
        m, ref = v.split("/")
        return np.array([r["arms"][arm]["scores"][f"{m}/{field}/{o}/{ref}"][k] for r in runs])

    def over(f):
        return {v: {o: {k: p25.summary(f(v, o, k)) for k in KEYS} for o in ops} for v in VIEWS}

    def minus(a, b):
        return over(lambda v, o, k: vals(*a, v, o, k) - vals(*b, v, o, k))

    table = {f"{a}/{f}": over(lambda v, o, k, a=a, f=f: vals(a, f, v, o, k)) for a in ARMS for f in (FIELDS if a == "base" else FIELDS[:2])}
    change = {"step": minus(("base", "network"), ("base_coarse", "network")), "step_full": minus(("base", "full"), ("base_coarse", "full")), "external": minus(("base", "full"), ("base", "network")),
              "same": minus(("base", "same"), ("base", "network")), "full_same": minus(("base", "full_same"), ("base", "full")),
              **{f"{c}/{f}": minus((c, f), ("base", f)) for c in CUTS for f in FIELDS[:2]}}

    def side(c, v):
        x = [change[c][v][o]["slope"] for o in ops]
        return 1 if min(q["lo"] for q in x) > 0 else -1 if max(q["hi"] for q in x) < 0 else 0

    def present(t, v):
        return "present" if all(table[t][v][o][k]["lo"] > 0 for o in ops for k in ("contrast", "slope")) else "not shown"

    def small(t, v):
        return "small" if all(-third < table[t][v][o]["slope"]["lo"] and table[t][v][o]["slope"]["hi"] < third for o in ops) else "not small"

    def reading(c, v):
        out = {}
        for k, limit in (("contrast", p25.LIMIT), ("slope", p30.SLOPE_LIMIT)):
            x, said = [change[c][v][o][k] for o in ops], []
            if min(q["lo"] for q in x) > 0 or max(q["hi"] for q in x) < 0:
                said.append("changed")
            if all(-limit < q["lo90"] and q["hi90"] < limit for q in x):
                said.append("within the limit")
            out[k] = " and ".join(said) or "not settled"
        return out

    tests = [(c, v) for c in ("same", "full_same") for v in VIEWS]
    p = dict(zip(tests, map(float, p22.holm([max(change[c][v][o]["slope"]["p"] for o in ops) if side(c, v) else 1.0 for c, v in tests])), strict=True))

    def lowered(c, v):
        if present("base/" + {"same": "network", "full_same": "full"}[c], v) != "present":
            return ["not answered"]
        return ["lowered" if side(c, v) < 0 and p[c, v] < 0.05 else "not shown", small(f"base/{c}", v)]

    power = {a: np.array([np.mean(np.asarray(r["arms"][a]["spikes"]["M_E"])[rhythm.BAND]) for r in runs]) for a in ARMS}
    there = bool((power["base"] > p26.PRESENT).all())
    removed = {c: there and bool((power[c] <= 0.2 * power["base"]).all()) and p25.summary(power[c])["hi"] < p26.PRESENT for c in CUTS}

    def without(c, f, v):
        if not removed[c] or present(f"base/{f}", v) != "present":
            return "not answered"
        return {"difference": present(f"{c}/{f}", v), **reading(f"{c}/{f}", v)}

    z1 = {f: {v: present(f"base/{f}", v) for v in VIEWS} for f in FIELDS[:2]}
    verdict = {"Z1": z1, "Z2": {v: reading("step", v) for v in VIEWS}, "Z3": {v: reading("external", v) for v in VIEWS},
               "Z4": {c: {v: lowered(c, v) for v in VIEWS} for c in ("same", "full_same")},
               "rhythm": {"base": "present" if there else "not present", **{c: "removed" if removed[c] else "not removed" for c in CUTS}},
               "Z5": {c: {f: {v: without(c, f, v) for v in VIEWS} for f in FIELDS[:2]} for c in CUTS},
               "title stays": all(x == "present" for x in z1["network"].values()) and all(z1["full"][v] == "present" for v in ("csf/none", "uniform/pia"))}
    return {"verdict": verdict, "template_slope": 3 * third, "p_holm": {"/".join(t): x for t, x in p.items()}, "table": table, "change": change,
            "power_20_28_hz": {a: p25.summary(x) for a, x in power.items()},
            "highest_10_30_hz": {a: {g: p25.summary([max(r["arms"][a]["spikes"][g][9:30]) for r in runs]) for g in runs[0]["arms"][a]["spikes"]} for a in ARMS},
            **{k: {a: {g: float(np.mean([r["arms"][a][k][g] for r in runs])) for g in runs[0]["arms"][a][k]} for a in ARMS} for k in ("rates_hz", "drive_hz")}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P33-FineStepBandContrast", "spec": "docs/programme/SPEC_LANSA_P33_FINE_STEP_BAND_CONTRAST.md", "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"],
                                    "seeds": SEEDS, "steps_ms": ARMS, "limit": p25.LIMIT, "slope_limit": p30.SLOPE_LIMIT, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
