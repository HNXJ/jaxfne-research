"""LANSA P29: thickness of the fluid above the pia, and equal cell numbers under a brain surface.

Spec: docs/programme/SPEC_LANSA_P29_FLUID_THICKNESS_AND_COUNTS.md.
Usage: python scripts/run_lansa_p29_fluid_thickness_and_counts.py {seed N [--smoke] | collect}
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

import run_lansa_p28_surface_and_effects as p28  # noqa: E402

p20, p21, p22, p25, p27 = p28.p20, p28.p21, p28.p22, p28.p25, p28.p27

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p29"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p29_fluid_thickness_and_counts_v1.json"
SEEDS = tuple(range(1801, 1809))
DT = p28.DT
ARMS = ("base", "equal_counts")
FULL = ("uniform", "csf", "layer")
THICKNESS_MM = (0.1, 0.2, 0.5, 2.0)
MONTAGES = {k: p28.MONTAGES[k] for k in ("none", "pia", "shank", "bipolar", "csd")}
REFERENCES = ("none", "pia", "shank")
GRADIENTS = p27.GRADIENTS


@contextlib.contextmanager
def fluid(mm):
    real = p28.LAYER_MM
    try:
        p28.LAYER_MM = mm
        with p28.medium("layer"):
            yield
    finally:
        p28.LAYER_MM = real


def thin(mm):
    """Reference depths and montages for a fluid of `mm`: the shank ends at the top of the fluid."""
    height = mm / p22.DEPTH
    above = p20.PIA - np.linspace(0, height, int(np.ceil(height / np.diff(p20.CHANNELS).mean() - 1e-9)) + 1)[1:]
    z = np.concatenate([above[::-1], p20.CHANNELS])
    gap = np.diff(z)
    weight = (np.append(gap, 0) + np.insert(gap, 0, 0)) / 2
    along = np.concatenate([weight[above.size:], weight[:above.size][::-1]])
    eye = np.eye(p28.N, along.size)
    return tuple(above), {"none": eye, "shank": eye - along / along.sum(), "bipolar": eye[1:] - eye[:-1], "csd": 2 * eye[1:-1] - eye[:-2] - eye[2:]}


def view(mm):
    return "layer" if mm == 1.0 else f"fluid{mm:g}"


def observe(sp, q, seed):
    geo, scores = p22.geometry(sp, seed), {}
    for name in FULL:
        with p28.medium(name):
            scores.update({"/".join((name, *k)): p27.scores(v) for k, v in p27.field_power(geo, q, MONTAGES, p28.REFS, own_of=()).items()})
    for mm in THICKNESS_MM:
        refs, montages = thin(mm)
        with fluid(mm):
            scores.update({"/".join((view(mm), *k)): p27.scores(v) for k, v in p27.field_power(geo, q, montages, refs, own_of=()).items()})
    return scores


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
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "arms": {}}
    for arm in ARMS:
        sp = p27.build(arm, seed)
        hz = p25.calibrate(sp, DT, 1 if smoke else 8)
        cur, rates, _ = p21.simulate(sp, hz, seed, DT, duration_ms=2000 if smoke else 5000)
        res["arms"][arm] = {"rates_hz": rates, "drive_hz": hz, "scores": observe(sp, p21.taper_spectra(cur), seed)}
        print(f"seed {seed} {arm} done", flush=True)
        del cur
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    res["code_sha256"] = p25.code_sha256()
    if smoke:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def analyse(runs):
    """Tables and verdicts U1 to U3 from the stored seeds."""
    ops = tuple(p20.OPERATORS)
    first = runs[0]["arms"]["base"]["scores"]
    names, keys = tuple(first), tuple(next(iter(first.values())))

    def vals(arm, name, k):
        return np.array([r["arms"][arm]["scores"][name][k] for r in runs])

    table = {a: {n: {k: p25.summary(vals(a, n, k)) for k in keys} for n in names} for a in ARMS}
    change = {n: {k: p25.summary(vals("equal_counts", n, k) - vals("base", n, k)) for k in keys} for n in names}

    def word(arm, med, ref, k):
        x = [table[arm][f"{med}/network/{o}/{ref}"][k] for o in ops]
        up = sum(q["lo"] > 0 for q in x)
        return "present" if up == 2 else "with one electrode model" if up else "reversed" if all(q["hi"] < 0 for q in x) else "not shown"

    def thickness(ref, k):
        by_mm = {mm: word("base", view(mm), ref, k) for mm in sorted((*THICKNESS_MM, 1.0))}
        enough = "none"
        for mm in sorted(by_mm, reverse=True):
            if by_mm[mm] != "present":
                break
            enough = mm
        return {"enough_mm": enough, "by_mm": {f"{mm:g}": w for mm, w in by_mm.items()}}

    tests = [(m, r) for m in FULL for r in REFERENCES]
    p = dict(zip(tests, map(float, p22.holm([change[f"{m}/network/{ops[0]}/{r}"]["r_gm40"]["p"] for m, r in tests])), strict=True))

    def lowered(m, r):
        if word("base", m, r, "r_gm40") != "present":
            return "no gradient to lower"
        return "lowered" if p[m, r] < 0.05 and all(change[f"{m}/network/{o}/{r}"]["r_gm40"]["hi"] < 0 for o in ops) else "not shown"

    rates = {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["rates_hz"]} for a in ARMS}
    verdict = {"U1": {ref: {k: thickness(ref, k) for k in GRADIENTS} for ref in ("none", "shank")},
               "U2": {f"{m}/{r}": lowered(m, r) for m, r in tests},
               "U3": {f"{m}/{r}": {k: word("equal_counts", m, r, k) for k in GRADIENTS} for m in FULL for r in REFERENCES}}
    return {"verdict": verdict, "p_holm": {f"{m}/{r}": v for (m, r), v in p.items()}, "table": table, "equal_counts_minus_base": change,
            "rates_hz": rates, "rates_over_10_percent": {g: round(rates["equal_counts"][g] / v - 1, 4) for g, v in rates["base"].items() if v and abs(rates["equal_counts"][g] - v) > 0.10 * v},
            "drive_hz": {a: {g: float(np.mean([r["arms"][a]["drive_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["drive_hz"]} for a in ARMS}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P29-FluidThicknessAndCounts", "spec": "docs/programme/SPEC_LANSA_P29_FLUID_THICKNESS_AND_COUNTS.md", "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"],
                                    "seeds": SEEDS, "step_ms": DT, "sigma_csf": p28.SIGMA_CSF, "thickness_mm": sorted((*THICKNESS_MM, 1.0)), **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
