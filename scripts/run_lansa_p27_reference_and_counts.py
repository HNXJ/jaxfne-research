"""LANSA P27: the gradients of the 1.75 mm network with other references, in absolute power and with equal cell counts per layer.

Spec: docs/programme/SPEC_LANSA_P27_REFERENCE_AND_COUNTS.md.
Usage: python scripts/run_lansa_p27_reference_and_counts.py {seed N [--smoke] | collect}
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

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p27"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p27_reference_and_counts_v1.json"
SEEDS = tuple(range(1601, 1609))
DT = 0.2
SIMULATED = ("base", "equal_counts", "equal_counts_one_type")
ARMS = (*SIMULATED, "equal_all")
GRADIENTS = ("r_ab", "r_gm40")
SOURCES = ("network", "self")
N = p20.CHANNELS.size


def montages():
    """Weights [output, 23] on the 21 contacts and the two references above the pia."""
    eye = np.eye(N, N + 2)
    pia, guide = eye.copy(), eye.copy()
    pia[:, N], guide[:, N + 1] = -1.0, -1.0
    mean = eye.copy()
    mean[:, :N] -= 1.0 / N
    return {"pia": pia, "guide": guide, "none": eye, "mean": mean, "csd": 2 * eye[1:-1] - eye[:-2] - eye[2:]}


MONTAGES = montages()


@contextlib.contextmanager
def equal_counts(on):
    """The same number of cells of each type in every layer; column totals per type kept to rounding."""
    real = p22.p6._compute_macaque_counts

    def equal(n_total, **kw):
        c = real(n_total, **kw)
        return {(lay, ct): int(round(sum(c[(x, ct)] for x in p20.em.LAYERS) / len(p20.em.LAYERS))) for lay, ct in c}

    try:
        if on:
            p22.p6._compute_macaque_counts = equal
        yield
    finally:
        p22.p6._compute_macaque_counts = real


def build(arm, seed):
    one = arm.endswith("one_type")
    with p22.deep_layers(), equal_counts(arm != "base"):
        sp = p22.p6.build_p6_spec(sigma_xy_mm=0.20, seed=seed, uniform_kinetics=one)[0]
    return p22.one_interneuron(sp) if one else sp


def field_power(geo, q):
    """Power {(source, operator, montage): [probe, contact, F]} of the recorded currents; as `p21.cell_sums` for any montage."""
    z_all = np.concatenate([p20.CHANNELS, [p20.Z_REF["pia"], p20.Z_REF["guide"]]]) * p22.DEPTH
    n_f, n_w = p20.FREQS.size, q.shape[0]
    phi = {o: np.zeros((len(p21.PROBES), N + 2, n_w, n_f), dtype=np.complex128) for o in p20.OPERATORS}
    own = {(o, m): np.zeros((len(p21.PROBES), w.shape[0], n_f)) for o in p20.OPERATORS for m, w in MONTAGES.items()}
    start = 0
    for lay in p20.em.LAYERS:
        g = geo[lay]
        for idx in np.array_split(np.arange(g["z"].size), max(1, g["z"].size // 250)):
            z0 = g["z"][idx] * p22.DEPTH
            length = np.minimum(g["L"][idx], z0 - p20.PIA * p22.DEPTH)
            im = p20.cable_currents(length, g["d"][idx], p20.SOMA_UM[lay], g["x"][idx]).transpose(0, 2, 1, 3)
            ds = length / p20.N_SEG
            z_seg = z0[:, None] - (np.arange(p20.N_SEG) + 0.5) * ds[:, None]
            seg = np.einsum("nsrf,wnrf->nswf", im, q[:, start + idx], optimize=True).reshape(idx.size, p20.N_SEG, -1)
            for pi, (px, py) in enumerate(p21.PROBES):
                rho = np.hypot(g["x_mm"][idx] - px, g["y_mm"][idx] - py)
                for o in p20.OPERATORS:
                    v = np.matmul(p20.transfer(z_all, z_seg, ds, rho, o), seg)  # [cell, 23, window x F]
                    phi[o][pi] += v.sum(axis=0).reshape(N + 2, n_w, n_f)
                    for m, w in MONTAGES.items():
                        d = np.matmul(w, v)
                        own[(o, m)][pi] += (d.real**2 + d.imag**2).sum(axis=0).reshape(-1, n_w, n_f).mean(axis=1)
        start += g["z"].size
    out = {("self", *k): v for k, v in own.items()}
    for o in p20.OPERATORS:
        for m, w in MONTAGES.items():
            out[("network", o, m)] = (np.abs(np.einsum("ck,pkwf->pcwf", w, phi[o])) ** 2).mean(axis=2)
    return out


def scores(power):
    """Scores of one power array [probe, contact, F]; 19 contacts are compared with the inner 19 depths of the template."""
    inner = slice(1, -1) if power.shape[1] == N - 2 else slice(None)
    rel = (power / power.max(axis=1, keepdims=True)).mean(axis=0)
    raw = power.mean(axis=0)
    tpl = p20.PROTO[inner]
    z = (rel - rel.mean(axis=0)) / rel.std(axis=0)
    out = {}
    for k, band in zip(GRADIENTS, (p20.AB, p20.GM), strict=True):
        t = tpl[:, band].mean(axis=1)
        out[k] = float(np.corrcoef(z[:, band].mean(axis=1), t)[0, 1])
        out[f"{k}_raw"] = float(np.corrcoef(raw[:, band].mean(axis=1), t)[0, 1])
        out[f"peak{k[1:]}"] = float(p20.CHANNELS[inner][rel[:, band].mean(axis=1).argmax()])
    return out


def observe(sp, q, seed, one_type, uniform=False):
    with p22.same_soma(uniform):
        power = field_power(p22.geometry(sp, seed, uniform, one_type), q)
    maps = {"/".join(k): (v / v.max(axis=1, keepdims=True)).mean(axis=0).astype(np.float32) for k, v in power.items() if k[0] == "network"}
    return {"/".join(k): scores(v) for k, v in power.items()}, maps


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
    for arm in SIMULATED:
        sp, one = build(arm, seed), arm.endswith("one_type")
        hz = p25.calibrate(sp, DT, 1 if smoke else 8)
        cur, rates, _ = p21.simulate(sp, hz, seed, DT, duration_ms=2000 if smoke else 5000)
        q = p21.taper_spectra(cur)
        row, maps = observe(sp, q, seed, one)
        res["arms"][arm] = {"counts": {f"{a}_{b}": int(n) for (a, b), n in sp["counts"].items()}, "n_edges": int(sp["edge_pre"].size), "drive_hz": hz, "rates_hz": rates, "scores": row}
        kept.update({f"{arm}/{k}": m for k, m in maps.items()})
        if one:
            row, maps = observe(sp, q, seed, one, uniform=True)
            res["arms"]["equal_all"] = {"rates_hz": rates, "drive_hz": hz, "scores": row}
            kept.update({f"equal_all/{k}": m for k, m in maps.items()})
        if smoke and arm == "base":  # the montages against the code of the earlier series; no score is printed
            old = p21.cell_sums(p22.geometry(sp, seed), q, depth=p22.DEPTH, cap=True, length_scale=1.0)
            new = field_power(p22.geometry(sp, seed), q)
            print("largest relative difference from P21:", max(float(np.abs(new[k] / old[k] - 1).max()) for k in old), flush=True)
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
    """Tables and verdicts Q1 to Q4 from the stored seeds."""
    ops = tuple(p20.OPERATORS)
    keys = tuple(runs[0]["arms"]["base"]["scores"]["network/lsa/pia"])

    def vals(arm, op, ref, k, src="network"):
        return np.array([r["arms"][arm]["scores"][f"{src}/{op}/{ref}"][k] for r in runs])

    table = {a: {f"{s}/{o}/{m}": {k: p25.summary(vals(a, o, m, k, s)) for k in keys} for s in SOURCES for o in ops for m in MONTAGES} for a in ARMS}
    change = {a: {f"{o}/{m}": {k: p25.summary(vals(a, o, m, k) - vals("base", o, m, k)) for k in keys} for o in ops for m in MONTAGES} for a in ARMS[1:]}

    def present(arm, ref, k):
        return "present" if all(table[arm][f"network/{o}/{ref}"][k]["lo"] > 0 for o in ops) else "not shown"

    p_holm = dict(zip(GRADIENTS, map(float, p22.holm([change["equal_counts"][f"{ops[0]}/pia"][k]["p"] for k in GRADIENTS])), strict=True))

    def reading(k):
        x, said = [change["equal_counts"][f"{o}/pia"][k] for o in ops], []
        if p_holm[k] < 0.05 and (min(q["lo"] for q in x) > 0 or max(q["hi"] for q in x) < 0):
            said.append("changed")
        if all(-p25.LIMIT < q["lo90"] and q["hi90"] < p25.LIMIT for q in x):
            said.append("within the limit")
        return " and ".join(said) or "not settled"

    rates = {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["rates_hz"]} for a in ARMS}
    verdict = {"Q1": {m: {k: present("base", m, k) for k in GRADIENTS} for m in ("none", "mean")},
               "Q2": {k: present("base", "pia", f"{k}_raw") for k in GRADIENTS},
               "Q3": {a: {k: present(a, "pia", k) for k in GRADIENTS} for a in ARMS[1:]},
               "Q4": {k: reading(k) for k in GRADIENTS}}
    return {"verdict": verdict, "p_holm": p_holm, "table": table, "change_from_base": change, "rates_hz": rates,
            "rates_over_10_percent": {a: {g: round(rates[a][g] / v - 1, 4) for g, v in rates["base"].items() if abs(rates[a][g] - v) > 0.10 * v} for a in ARMS[1:]},
            "drive_hz": {a: {g: float(np.mean([r["arms"][a]["drive_hz"][g] for r in runs])) for g in runs[0]["arms"][a]["drive_hz"]} for a in ARMS},
            "counts": {a: runs[0]["arms"][a]["counts"] for a in SIMULATED}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P27-ReferenceAndCounts", "spec": "docs/programme/SPEC_LANSA_P27_REFERENCE_AND_COUNTS.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "step_ms": DT, "limit": p25.LIMIT, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
