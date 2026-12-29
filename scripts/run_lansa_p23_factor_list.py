"""LANSA P23: which further factors change the motif, by how much, and which do not.

Spec: docs/programme/SPEC_LANSA_P23_FACTOR_LIST.md.
Usage: python scripts/run_lansa_p23_factor_list.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p23"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p23_factor_list_v1.json"
RASTER = ROOT / "results" / "viz" / "LANSA-P23" / "raster_base.png"
SEEDS = tuple(range(1201, 1209))
SIMULATED = ("base", "half_connections", "half_strength", "half_inhibitory", "double_inhibitory", "pv_inputs_shuffled", "e_inputs_shuffled")
OBSERVED = ("lateral_shuffled", "depth_shuffled", "half_radius", "wide_sheet")  # the currents of base, observed differently
ARMS = SIMULATED[1:] + OBSERVED
SCORES = ("r_ab", "r_gm40")
MARGIN = 0.10
RADIUS = 0.80
PATCH = RADIUS * np.sqrt(2 * np.pi / np.sqrt(3))  # spacing of a hexagonal lattice with one disk of tissue per site


@contextlib.contextmanager
def inhibitory_factor(k):
    """Inhibitory cells of every layer and type times k; excitatory cells fill each layer up to its old total."""
    real = p22.p6._compute_macaque_counts

    def changed(n_total, **kw):
        c = real(n_total, **kw)
        out = {key: (v if key[1] == "E" else int(round(k * v))) for key, v in c.items()}
        for lay in em.LAYERS:
            out[(lay, "E")] = sum(v for (x, _), v in c.items() if x == lay) - sum(v for (x, ct), v in out.items() if x == lay and ct != "E")
        return out

    try:
        p22.p6._compute_macaque_counts = changed
        yield
    finally:
        p22.p6._compute_macaque_counts = real


def shuffled_inputs(sp, onto, seed):
    """Presynaptic cells permuted among all synapses of one receptor onto `onto` cells.

    Each cell keeps its number of inputs per receptor, weights and delays, and each source its number of outputs.
    """
    rng = np.random.default_rng(23_000_000 + seed)
    pre, rec = np.array(sp["edge_pre"]), np.asarray(sp["edge_receptor"])
    target = np.asarray(sp["neuron_ctype"])[sp["edge_post"]] == onto
    for r in np.unique(rec[target]):
        m = np.flatnonzero(target & (rec == r))
        pre[m] = pre[rng.permutation(m)]
    return {**sp, "edge_pre": pre}


def build(arm, seed, base):
    if arm == "base":
        return p22.build("base", seed)
    if arm == "half_connections":  # half of the synapses, each twice as strong
        keep = np.random.default_rng(23_500_000 + seed).random(base["edge_pre"].size) < 0.5
        edges = {k: np.asarray(base[k])[keep] for k in ("edge_pre", "edge_post", "edge_weight_nS", "edge_receptor", "edge_delay_steps")}
        return {**base, **edges, "edge_weight_nS": edges["edge_weight_nS"] * 2}
    if arm == "half_strength":  # all synapses, each half as strong
        return {**base, "edge_weight_nS": np.asarray(base["edge_weight_nS"]) / 2}
    if arm in ("half_inhibitory", "double_inhibitory"):
        with inhibitory_factor(0.5 if arm == "half_inhibitory" else 2.0):
            return p22.build("base", seed)
    return shuffled_inputs(base, {"pv_inputs_shuffled": "PV", "e_inputs_shuffled": "E"}[arm], seed)


@contextlib.contextmanager
def probes(points):
    keep = p21.PROBES
    try:
        p21.PROBES = points
        yield
    finally:
        p21.PROBES = keep


def network_scores(maps):
    return {"/".join(k): p21.score((v / v.max(axis=1, keepdims=True)).mean(axis=0)) for k, v in maps.items() if k[0] == "network"}


def cell_maps(geo, q):
    return p21.cell_sums(geo, q, depth=p22.DEPTH, cap=True, length_scale=1.0)


def neighbour_sites():
    """Centres of the 18 disks nearest to a disk at the origin (reach 3.8 mm)."""
    a = PATCH * np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    return [tuple(i * a[0] + j * a[1]) for i in range(-2, 3) for j in range(-2, 3) if (i, j) != (0, 0) and abs(i + j) <= 2]


def observe(sp, q, seed, arm="base"):
    geo = p22.geometry(sp, seed)
    if arm in ("lateral_shuffled", "depth_shuffled"):
        rng = np.random.default_rng(24_000_000 + seed)
        for lay in em.LAYERS:
            o = rng.permutation(geo[lay]["z"].size)
            for k in ("x_mm", "y_mm", "rho") if arm == "lateral_shuffled" else ("z",):
                geo[lay][k] = geo[lay][k][o]
    if arm == "half_radius":  # only the tissue within 0.40 mm
        start, keep = 0, []
        for lay in em.LAYERS:
            n = geo[lay]["z"].size
            m = np.flatnonzero(geo[lay]["rho"] < RADIUS / 2)
            geo[lay] = {k: v[m] for k, v in geo[lay].items()}
            keep.append(start + m)
            start += n
        q = q[:, np.concatenate(keep)]
    maps = cell_maps(geo, q)
    if arm == "wide_sheet":  # surrounding tissue: copies of the column, uncorrelated with it, so powers add
        n = len(p21.PROBES)
        far = [(px - sx, py - sy) for px, py in p21.PROBES for sx, sy in neighbour_sites()]
        with probes(far):
            extra = cell_maps(geo, q)
        maps = {k: v + extra[k].reshape(n, -1, *v.shape[1:]).sum(axis=1) for k, v in maps.items()}
    return network_scores(maps)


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
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "arms": {}}
    base = None

    def report(arm):
        s = res["arms"][arm]["scores"]["network/lsa/pia"]
        print(f"{time.time() - t0:6.0f} s seed {seed} {arm} " + " ".join(f"{k}={s[k]:+.3f}" for k in SCORES), flush=True)

    for arm in ("base", "e_inputs_shuffled", "double_inhibitory") if smoke else SIMULATED:
        sp = build(arm, seed, base)
        base = sp if arm == "base" else base
        hz = calibrate_rate_matched_drive(sp, n_iters=1 if smoke else 8)
        cur, rates, spikes = p21.simulate(sp, hz, seed, 0.2, duration_ms=2000 if smoke else 5000)
        q = p21.taper_spectra(cur)
        res["arms"][arm] = {"rates_hz": rates, "drive_hz": hz, "n_edges": int(sp["edge_pre"].size), "scores": observe(sp, q, seed)}
        report(arm)
        if arm == "base":
            if seed == SEEDS[0]:
                p21.plot_raster(spikes, sp, RASTER)
            for other in OBSERVED:
                res["arms"][other] = {"scores": observe(sp, q, seed, other)}
                report(other)
        del cur, q, spikes
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    res["seconds"] = time.time() - t0
    if smoke:
        print(json.dumps({a: r.get("rates_hz") for a, r in res["arms"].items()}))
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


def effect(arm, base):
    """Paired change, 95% and 90% t intervals, and the arm's share of variance (arm and base; seeds and residual the rest)."""
    a, b = np.asarray(arm, float), np.asarray(base, float)
    d = a - b
    se = d.std(ddof=1) / np.sqrt(d.size)
    h95, h90 = (stats.t.ppf(p, d.size - 1) * se for p in (0.975, 0.95))
    y = np.stack([a, b])
    total = ((y - y.mean()) ** 2).sum()
    return {"mean": float(d.mean()), "lo": float(d.mean() - h95), "hi": float(d.mean() + h95), "lo90": float(d.mean() - h90), "hi90": float(d.mean() + h90),
            "variance_share": float(d.size * d.mean() ** 2 / 2 / total) if total else 0.0, "p": float(stats.ttest_1samp(d, 0).pvalue) if se else float(d.mean() == 0)}


def factor_verdict(line, point, p_holm):
    same_side = min(line["lo"], point["lo"]) > 0 or max(line["hi"], point["hi"]) < 0
    if p_holm < 0.05 and same_side:
        return "matters"
    if all(-MARGIN < x["lo90"] and x["hi90"] < MARGIN for x in (line, point)):
        return "does not matter (within the limit)"
    return "no reliable effect; not settled"


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if len({(r["jaxfne"], r["backend"], r["script_sha256"]) for r in runs}) != 1:
        raise SystemExit("the seeds were not run with one engine, processor and script")

    def vals(arm, op, q):
        return [r["arms"][arm]["scores"][f"network/{op}/pia"][q] for r in runs]

    table = {a: {op: {q: p22.interval(vals(a, op, q)) for q in SCORES} for op in p20.OPERATORS} for a in ("base", *ARMS)}
    change = {a: {op: {q: effect(vals(a, op, q), vals("base", op, q)) for q in SCORES} for op in p20.OPERATORS} for a in ARMS}
    verdict = {}
    for q in SCORES:
        adj = p22.holm([change[a]["lsa"][q]["p"] for a in ARMS])
        verdict[q] = {a: {"p_holm": float(x), "smallest_limit_met": max(abs(change[a][op][q][e]) for op in p20.OPERATORS for e in ("lo90", "hi90")), "verdict": factor_verdict(change[a]["lsa"][q], change[a]["point"][q], x)} for a, x in zip(ARMS, adj)}
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P23-FactorList", "spec": "docs/programme/SPEC_LANSA_P23_FACTOR_LIST.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "margin": MARGIN, "verdict": verdict, "table": table, "change_from_base": change},
                                   indent=1) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
