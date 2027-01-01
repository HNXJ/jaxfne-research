"""LANSA P30: the difference between the depth profiles of alpha/beta and gamma power.

Spec: docs/programme/SPEC_LANSA_P30_BAND_CONTRAST.md.
Usage: python scripts/run_lansa_p30_band_contrast.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p28_surface_and_effects as p28  # noqa: E402

p20, p21, p22, p25, p27 = p28.p20, p28.p21, p28.p22, p28.p25, p28.p27

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p30"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p30_band_contrast_v1.json"
SEEDS = tuple(range(1901, 1909))
DT = p28.DT
SIMULATED = ("base", "one_type", "mouse", "equal_counts")
ARMS = ("base", "same_dendrites", "one_type", "mouse", "equal_counts")
LOWERING = ("same_dendrites", "one_type", "mouse")
MEDIA = ("uniform", "csf")
MONTAGES = {k: p28.MONTAGES[k] for k in ("none", "pia", "shank")}
VIEWS = tuple(f"{m}/{r}" for m in MEDIA for r in MONTAGES)
SLOPE_LIMIT = 0.10  # log10 units per cortical thickness, a third of the slope of the template
KEYS = ("contrast", "slope", "slope_ab", "slope_gm", "tilt", "contrast_rel", "r_ab", "r_gm40")


def bands(log_power):
    return log_power[:, p20.AB].mean(axis=1), log_power[:, p20.GM].mean(axis=1)


def slope(profile):
    return float(np.polyfit(p20.CHANNELS, profile, 1)[0])


TEMPLATE_DIFF = np.subtract(*bands(np.log10(p20.PROTO)))


def contrast(power):
    """Scores of one power array [probe, contact, F]; a depth factor shared by all frequencies cancels in `contrast` and `slope`."""
    ab, gm = bands(np.log10(power).mean(axis=0))
    rel = bands((power / power.max(axis=1, keepdims=True)).mean(axis=0))
    return {"contrast": float(np.corrcoef(ab - gm, TEMPLATE_DIFF)[0, 1]), "slope": slope(ab - gm), "slope_ab": slope(ab), "slope_gm": slope(gm), "tilt": slope((ab + gm) / 2),
            "contrast_rel": float(np.corrcoef(np.subtract(*rel), np.subtract(*bands(p20.PROTO)))[0, 1])}


def observe(sp, q, seed, one_type=False, uniform=False):
    scores, maps, geo = {}, {}, p22.geometry(sp, seed, uniform, one_type)
    for name in MEDIA:
        with p22.same_soma(uniform), p28.medium(name):
            for k, v in p27.field_power(geo, q, MONTAGES, p28.REFS).items():
                s = p27.scores(v)
                scores["/".join((name, *k))] = {**contrast(v), "r_ab": s["r_ab"], "r_gm40": s["r_gm40"]}
                if k[0] == "network":
                    maps["/".join((name, *k))] = v.mean(axis=0).astype(np.float32)
    return scores, maps


def circuits(seed):
    for arm, sp in p25.circuits(seed):
        if arm in SIMULATED:
            yield arm, sp
        if arm == "mouse":
            break
    yield "equal_counts", p27.build("equal_counts", seed)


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
    kept = {}
    for arm, sp in circuits(seed):
        hz = p25.calibrate(sp, DT, 1 if smoke else 8)
        cur, rates, _ = p21.simulate(sp, hz, seed, DT, duration_ms=2000 if smoke else 5000)
        q = p21.taper_spectra(cur)
        for view in (arm, "same_dendrites") if arm == "base" else (arm,):
            row, maps = observe(sp, q, seed, arm == "one_type", view == "same_dendrites")
            res["arms"][view] = {"rates_hz": rates, "drive_hz": hz, "scores": row}
            kept.update({f"{view}/{k}": m for k, m in maps.items()})
        print(f"seed {seed} {arm} done", flush=True)
        del cur, q
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    assert set(res["arms"]) == set(ARMS)
    res["code_sha256"] = p25.code_sha256()
    if smoke:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **kept)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def analyse(runs):
    """Tables and verdicts V1 to V4 from the stored seeds."""
    ops = tuple(p20.OPERATORS)
    names = tuple(runs[0]["arms"]["base"]["scores"])

    def vals(arm, name, k):
        return np.array([r["arms"][arm]["scores"][name][k] for r in runs])

    def at(view, op, src="network"):
        m, ref = view.split("/")
        return f"{m}/{src}/{op}/{ref}"

    table = {a: {n: {k: p25.summary(vals(a, n, k)) for k in KEYS} for n in names} for a in ARMS}
    change = {a: {n: {k: p25.summary(vals(a, n, k) - vals("base", n, k)) for k in KEYS} for n in names} for a in ARMS[1:]}

    def present(arm, view, src="network"):
        return "present" if all(table[arm][at(view, o, src)][k]["lo"] > 0 for o in ops for k in ("contrast", "slope")) else "not shown"

    def reading(view, k, limit):
        x, said = [change["equal_counts"][at(view, o)][k] for o in ops], []
        if min(q["lo"] for q in x) > 0 or max(q["hi"] for q in x) < 0:
            said.append("changed")
        if all(-limit < q["lo90"] and q["hi90"] < limit for q in x):
            said.append("within the limit")
        return " and ".join(said) or "not settled"

    tests = [(a, v) for a in LOWERING for v in VIEWS if not v.endswith("pia")]
    p = dict(zip(tests, map(float, p22.holm([change[a][at(v, ops[0])]["contrast"]["p"] for a, v in tests])), strict=True))
    p_tilt = dict(zip(VIEWS, map(float, p22.holm([change["equal_counts"][at(v, ops[0])]["tilt"]["p"] for v in VIEWS])), strict=True))

    def lowered(a, v):
        if present("base", v) != "present":
            return "no difference to lower"
        return "lowered" if p[a, v] < 0.05 and all(change[a][at(v, o)]["contrast"]["hi"] < 0 for o in ops) else "not shown"

    def tilt(v):
        x = [change["equal_counts"][at(v, o)]["tilt"] for o in ops]
        return "steeper" if p_tilt[v] < 0.05 and min(q["lo"] for q in x) > 0 else "flatter" if p_tilt[v] < 0.05 and max(q["hi"] for q in x) < 0 else "not shown"

    verdict = {"V1": {v: present("base", v) for v in VIEWS}, "V2": {v: {"contrast": reading(v, "contrast", p25.LIMIT), "slope": reading(v, "slope", SLOPE_LIMIT)} for v in VIEWS},
               "V3": {a: {v: lowered(a, v) for b, v in tests if b == a} for a in LOWERING}, "V4": {v: tilt(v) for v in VIEWS}, "self": {v: present("base", v, "self") for v in VIEWS}}
    minus_self = {f"{v}/{o}": {k: p25.summary(vals("base", at(v, o), k) - vals("base", at(v, o, "self"), k)) for k in KEYS} for v in VIEWS for o in ops}
    return {"verdict": verdict, "p_holm": {f"{a}/{v}": x for (a, v), x in p.items()}, "p_holm_tilt": p_tilt, "template_slope": slope(TEMPLATE_DIFF), "table": table, "change_from_base": change,
            "network_minus_self": minus_self,
            "rates_hz": {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["rates_hz"]} for a in ARMS},
            "drive_hz": {a: {g: float(np.mean([r["arms"][a]["drive_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["drive_hz"]} for a in ARMS}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P30-BandContrast", "spec": "docs/programme/SPEC_LANSA_P30_BAND_CONTRAST.md", "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"],
                                    "seeds": SEEDS, "step_ms": DT, "limit": p25.LIMIT, "slope_limit": SLOPE_LIMIT, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
