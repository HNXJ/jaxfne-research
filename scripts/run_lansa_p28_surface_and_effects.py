"""LANSA P28: a conductive brain surface, and the effects on gamma without a pial reference.

Spec: docs/programme/SPEC_LANSA_P28_SURFACE_AND_EFFECTS.md.
Usage: python scripts/run_lansa_p28_surface_and_effects.py {seed N [--smoke] | collect}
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

import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402
import run_lansa_p25_time_step as p25  # noqa: E402
import run_lansa_p27_reference_and_counts as p27  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p28"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p28_surface_and_effects_v1.json"
SEEDS = tuple(range(1701, 1709))
DT = 0.2
SIGMA_CSF = 1.79
IMAGE = {"uniform": 0.0, "csf": (p20.SIGMA - SIGMA_CSF) / (p20.SIGMA + SIGMA_CSF)}
EFFECTS = {"same_dendrites": "base", "one_type": "base", "mouse": "base", "layer_lost": "both_kept"}
ARMS = ("base", "same_dendrites", "one_type", "mouse", "both_kept", "layer_lost")
GRADIENTS = p27.GRADIENTS


@contextlib.contextmanager
def medium(name):
    """`p20.transfer` with the image of every source in a plane at the pia."""
    real, k, pia = p20.transfer, IMAGE[name], p20.PIA * p22.DEPTH

    def transfer(z_all, z_seg, ds, rho, operator):
        v = real(z_all, z_seg, ds, rho, operator)
        image = real(z_all, 2 * pia - z_seg, ds, rho, operator)
        in_tissue = (np.asarray(z_all) >= pia - 1e-9)[None, :, None]
        return np.where(in_tissue, v + k * image, (1 + k) * v)

    try:
        if k:
            p20.transfer = transfer
        yield
    finally:
        p20.transfer = real


def observe(sp, q, seed, one_type=False, uniform=False):
    """Scores {medium/source/operator/reference} and the network's absolute maps without a reference and with the pial one."""
    scores, maps = {}, {}
    geo = p22.geometry(sp, seed, uniform, one_type)
    for name in IMAGE:
        with p22.same_soma(uniform), medium(name):
            for k, v in p27.field_power(geo, q).items():
                scores["/".join((name, *k))] = p27.scores(v)
                if k[0] == "network" and k[2] in ("pia", "none"):
                    maps["/".join((name, *k))] = v.mean(axis=0).astype(np.float32)
    return scores, maps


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
    for arm, sp in p25.circuits(seed):
        if arm not in ARMS:
            continue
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
    res["code_sha256"] = p25.code_sha256()
    if smoke:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **kept)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def analyse(runs):
    """Tables and verdicts S1 to S3 from the stored seeds."""
    ops = tuple(p20.OPERATORS)
    keys, names = tuple(runs[0]["arms"]["base"]["scores"]["uniform/network/lsa/pia"]), tuple(runs[0]["arms"]["base"]["scores"])

    def vals(arm, name, k):
        return np.array([r["arms"][arm]["scores"][name][k] for r in runs])

    table = {a: {n: {k: p25.summary(vals(a, n, k)) for k in keys} for n in names} for a in ARMS}
    effect = {e: {n: {k: p25.summary(vals(e, n, k) - vals(b, n, k)) for k in keys} for n in names if "/network/" in n} for e, b in EFFECTS.items()}
    surface = {f"{o}/{m}": {k: p25.summary(vals("base", f"csf/network/{o}/{m}", k) - vals("base", f"uniform/network/{o}/{m}", k)) for k in keys} for o in ops for m in p27.MONTAGES}
    p_holm = {f"{med}/{m}": dict(zip(EFFECTS, map(float, p22.holm([effect[e][f"{med}/network/{ops[0]}/{m}"]["r_gm40"]["p"] for e in EFFECTS])), strict=True)) for med in IMAGE for m in p27.MONTAGES}

    def holds(e, med, m):
        return "holds" if p_holm[f"{med}/{m}"][e] < 0.05 and all(effect[e][f"{med}/network/{o}/{m}"]["r_gm40"]["hi"] < 0 for o in ops) else "not shown"

    verdict = {"S1": {m: {k: "present" if all(table["base"][f"csf/network/{o}/{m}"][k]["lo"] > 0 for o in ops) else "not shown" for k in GRADIENTS} for m in ("none", "pia")},
               "S2": "raised" if all(surface[f"{o}/none"]["r_ab"]["lo"] > 0 for o in ops) else "not shown",
               "S3": {med: {e: holds(e, med, "none") for e in EFFECTS} for med in IMAGE}}
    return {"verdict": verdict, "table": table, "effect": effect, "p_holm": p_holm, "csf_minus_uniform_base": surface,
            "rates_hz": {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["rates_hz"]} for a in ARMS},
            "drive_hz": {a: {g: float(np.mean([r["arms"][a]["drive_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["drive_hz"]} for a in ARMS}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P28-SurfaceAndEffects", "spec": "docs/programme/SPEC_LANSA_P28_SURFACE_AND_EFFECTS.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "step_ms": DT, "sigma_csf": SIGMA_CSF, "image": IMAGE, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
