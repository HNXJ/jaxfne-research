"""LANSA P28: the gradients and the effects on gamma for several references and brain surfaces.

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
K_CSF = (p20.SIGMA - SIGMA_CSF) / (p20.SIGMA + SIGMA_CSF)
LAYER_MM = 1.0
REFLECTIONS = 13
MEDIA = ("uniform", "csf", "layer", "insulator")
EFFECTS = {"same_dendrites": "base", "one_type": "base", "kinetics_charge": "base", "mouse": "base", "layer_lost": "both_kept"}
ARMS = ("base", "same_dendrites", "one_type", "kinetics_charge", "mouse", "both_kept", "layer_lost")
GRADIENTS = p27.GRADIENTS
N, REF_DEPTHS = p27.N, p27.REF_DEPTHS
# The shank is sampled at the contacts and, in the fluid, at steps no larger than the contact spacing.
ABOVE = p20.PIA - np.linspace(0, LAYER_MM / p22.DEPTH, int(np.ceil(LAYER_MM / p22.DEPTH / np.diff(p20.CHANNELS).mean())) + 1)[1:]
REFS = (*REF_DEPTHS.values(), *ABOVE)


def montages():
    out = {k: np.pad(w, ((0, 0), (0, ABOVE.size))) for k, w in p27.MONTAGES.items()}
    eye = np.eye(N, N + len(REFS))
    z = np.concatenate([ABOVE[::-1], p20.CHANNELS])  # the first contact is at the pia
    gap = np.diff(z)
    weight = (np.append(gap, 0) + np.insert(gap, 0, 0)) / 2  # trapezoidal rule
    along = np.zeros(eye.shape[1])
    along[:N], along[-ABOVE.size:] = weight[ABOVE.size:], weight[:ABOVE.size][::-1]
    return {**out, "shank": eye - along / along.sum(), "bipolar": eye[1:] - eye[:-1]}


MONTAGES = montages()
IN_TISSUE = {k: w for k, w in MONTAGES.items() if k in ("deep", "none", "mean", "csd", "bipolar")}


@contextlib.contextmanager
def medium(name):
    """`p20.transfer` with the images of every source for a plane at the pia and the medium above it."""
    real, pia = p20.transfer, p20.PIA * p22.DEPTH
    k = {"csf": K_CSF, "layer": K_CSF, "insulator": 1.0}.get(name)

    def transfer(z_all, z_seg, ds, rho, operator):
        z_all = np.asarray(z_all)
        below = z_all >= pia - 1e-9
        out = np.zeros((z_seg.shape[0], z_all.size, z_seg.shape[1]))
        if name != "csf" and z_all.min() < pia - (LAYER_MM if name == "layer" else 0) - 1e-9:
            raise ValueError("no potential inside the insulator")

        def of(mask, z):
            return real(z_all[mask], z, ds, rho, operator)

        out[:, below] = of(below, z_seg) + k * of(below, 2 * pia - z_seg)
        if name == "layer":
            for n in range(REFLECTIONS):
                far = 2 * pia - z_seg - 2 * LAYER_MM * (n + 1)
                out[:, below] += (1 - k**2) * (-k) ** n * of(below, far)
                if not below.all():
                    out[:, ~below] += (1 + k) * (-k) ** n * (of(~below, z_seg + 2 * LAYER_MM * n) + of(~below, far))
        elif not below.all():
            out[:, ~below] = (1 + k) * of(~below, z_seg)
        return out

    try:
        if k is not None:
            p20.transfer = transfer
        yield
    finally:
        p20.transfer = real


def observe(sp, q, seed, one_type=False, uniform=False):
    """Scores {medium/source/operator/reference} and the network's absolute maps for three references."""
    scores, maps = {}, {}
    geo = p22.geometry(sp, seed, uniform, one_type)
    for name in MEDIA:
        closed = name == "insulator"
        refs = tuple(z if z >= p20.PIA else 0.0 for z in REFS) if closed else REFS  # the zeros are unused
        with p22.same_soma(uniform), medium(name):
            for k, v in p27.field_power(geo, q, IN_TISSUE if closed else MONTAGES, refs, own_of=("pia", "none", "shank")[closed:3 - closed]).items():
                scores["/".join((name, *k))] = p27.scores(v)
                if k[0] == "network" and k[2] in ("pia", "none", "shank"):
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
    """Tables and verdicts S1 to S4 from the stored seeds."""
    ops = tuple(p20.OPERATORS)
    first = runs[0]["arms"]["base"]["scores"]
    keys, names = tuple(first["uniform/network/lsa/pia"]), tuple(first)
    views = [n.split("/")[0] + "/" + n.split("/")[3] for n in names if n.split("/")[1:3] == ["network", ops[0]]]

    def vals(arm, name, k):
        return np.array([r["arms"][arm]["scores"][name][k] for r in runs])

    def at(view, op):
        med, ref = view.split("/")
        return f"{med}/network/{op}/{ref}"

    table = {a: {n: {k: p25.summary(vals(a, n, k)) for k in keys} for n in names} for a in ARMS}
    effect = {e: {v: {o: {k: p25.summary(vals(e, at(v, o), k) - vals(b, at(v, o), k)) for k in keys} for o in ops} for v in views} for e, b in EFFECTS.items()}
    surface = {med: {o: p25.summary(vals("base", f"{med}/network/{o}/none", "r_ab") - vals("base", f"uniform/network/{o}/none", "r_ab")) for o in ops} for med in MEDIA[1:]}
    p_holm = {v: dict(zip(EFFECTS, map(float, p22.holm([effect[e][v][ops[0]]["r_gm40"]["p"] for e in EFFECTS])), strict=True)) for v in views}

    def shown(arm, view, k):
        x = [table[arm][at(view, o)][k] for o in ops]
        up = sum(q["lo"] > 0 for q in x)
        return "present" if up == 2 else "with one electrode model" if up else "reversed" if all(q["hi"] < 0 for q in x) else "not shown"

    def holds(e, v):
        if shown("base", v, "r_gm40") != "present":
            return "no gradient to lower"
        return "holds" if p_holm[v][e] < 0.05 and all(effect[e][v][o]["r_gm40"]["hi"] < 0 for o in ops) else "not shown"

    def split(med):
        if shown("base", f"{med}/shank", "r_ab") != "present":
            return "no gradient to lose"
        ok = all(base[f"{med}/{m}"]["r_gm40"] == "present" and base[f"{med}/{m}"]["r_ab"] in ("not shown", "reversed")
                 and loss[med][m][o]["hi"] < 0 for m in ("bipolar", "csd") for o in ops)
        return "shown" if ok else "not shown"

    base = {v: {k: shown("base", v, k) for k in GRADIENTS} for v in views}
    loss = {med: {m: {o: p25.summary(vals("base", f"{med}/network/{o}/{m}", "r_ab") - vals("base", f"{med}/network/{o}/shank", "r_ab")) for o in ops}
                  for m in ("bipolar", "csd")} for med in MEDIA[:3]}
    verdict = {"S1": {v: base[v] for v in views if v.split("/")[1] in ("none", "pia", "shank")},
               "S2": {med: "raised" if all(q["lo"] > 0 for q in surface[med].values()) else "not shown" for med in ("csf", "layer")},
               "S3": {v: {e: holds(e, v) for e in EFFECTS} for v in views if v.split("/")[0] != "insulator" and v.split("/")[1] in ("none", "shank")},
               "S4": {med: split(med) for med in MEDIA[:3]}}
    return {"verdict": verdict, "base_all_views": base, "table": table, "effect": effect, "p_holm": p_holm, "surface_minus_uniform_r_ab_none": surface, "local_minus_shank_r_ab": loss,
            "rates_hz": {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["rates_hz"]} for a in ARMS},
            "drive_hz": {a: {g: float(np.mean([r["arms"][a]["drive_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["drive_hz"]} for a in ARMS}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P28-SurfaceAndEffects", "spec": "docs/programme/SPEC_LANSA_P28_SURFACE_AND_EFFECTS.md", "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"],
                                    "seeds": SEEDS, "step_ms": DT, "sigma_csf": SIGMA_CSF, "layer_mm": LAYER_MM, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
