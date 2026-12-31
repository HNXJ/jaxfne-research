"""SCZ M4: density and efficacy of superficial PV cells in the corrected column.

Spec: docs/programme/SPEC_SCZ_M4_DENSITY_EFFICACY_CORRECTED.md.
Usage: python scripts/run_scz_m4_density_efficacy.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import itertools
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p30_band_contrast as p30  # noqa: E402

p20, p21, p22, p25, p27, p28 = p30.p20, p30.p21, p30.p22, p30.p25, p30.p27, p30.p28
em, ec = p25.em, p25.ec

OUT_DIR = ROOT / "results" / "lansa_scz" / "m4"
OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_m4_density_efficacy_v1.json"
SEEDS = tuple(range(2301, 2311))
SMOKE_SEED = 2399
DT, PER_MS = 0.2, 5
FACTORIAL = {(1, 0.5): "N1_g05", (1, 1): "N1_g1", (1, 2): "N1_g2", (0.5, 0.5): "N05_g05", (0.5, 1): "N05_g1", (0.5, 2): "N05_g2"}
BASE = "N1_g1"
ARMS = (BASE, *(a for a in FACTORIAL.values() if a != BASE), "drive_half", "sst_half", "pan_N05_g2")
DEFICITS = ("N1_g05", "N05_g2", "drive_half", "sst_half")
STIM_PA = {"M_E": 65.0, "S_E": 35.75, "M_PV": 22.75}
MATCHED = tuple(f"{lay}_{c}" for lay in em.LAYERS for c in ("E", "PV"))
RATE_LIMIT = 0.05
DISCARD, WINDOWS = 1000, 8
CAL_MS, CAL_ITER, CAL_POWER = 3000, 10, 0.35
DRAWS = 32
FREQ = np.fft.rfftfreq(1000, d=0.001)
BAND = (FREQ >= 30) & (FREQ <= 90)
TAPERS = dpss(1000, 2.0, Kmax=3)
PV_CLASS = 2  # column of the PV current in the taper spectra, as in P22
VIEWS, OPS = p30.VIEWS, tuple(p20.OPERATORS)
MAIN_VIEW = "csf/none"
TITLE_VIEWS = ("csf/none", "uniform/pia")


# ---------------------------------------------------------------- circuits

def removed_cells(base, seed, layers):
    """Half of the PV cells of each layer, drawn once per seed; the superficial draw does not depend on `layers`."""
    out = []
    for lay in layers:
        s = base["pop_slices"][f"{lay}_PV"]
        n = s.stop - s.start
        rng = np.random.default_rng((23_000_000 + seed, em.LAYERS.index(lay)))
        out.append(s.start + rng.permutation(n)[: n - n // 2])
    return np.sort(np.concatenate(out)) if out else np.zeros(0, dtype=int)


def build(base, arm, seed):
    """Circuit of one arm, the mask of living cells and the number of changed connections."""
    pre, post = np.asarray(base["edge_pre"]), np.asarray(base["edge_post"])
    w = np.array(base["edge_weight_nS"])
    alive = np.ones(base["n_total"], dtype=bool)
    ctype, layer = np.asarray(base["neuron_ctype"]), np.asarray(base["neuron_layer"])
    s_pv = (ctype == "PV") & (layer == "S")
    factor = np.ones(base["n_total"], dtype=w.dtype)  # on the output of each cell
    if arm in FACTORIAL.values():
        n, g = next(k for k, v in FACTORIAL.items() if v == arm)
        factor[s_pv] = g
        if n < 1:
            alive[removed_cells(base, seed, ("S",))] = False
    elif arm == "pan_N05_g2":
        factor[ctype == "PV"] = 2
        alive[removed_cells(base, seed, em.LAYERS)] = False
    elif arm == "sst_half":
        factor[(ctype == "SST") & (layer == "S")] = 0.5
    elif arm == "drive_half":
        w[(ctype[pre] == "E") & s_pv[post]] *= 0.5
    else:
        raise ValueError(arm)
    w = w * factor[pre]
    w[~(alive[pre] & alive[post])] = 0
    return {**base, "edge_weight_nS": w}, alive, int((w != base["edge_weight_nS"]).sum())


def stimulus(sp, alive, n_ms, on):
    out = np.zeros((n_ms, sp["n_total"]), dtype=np.float32)
    if on:
        for pop, pa in STIM_PA.items():
            out[:, sp["pop_slices"][pop]] = pa
        out[:, ~alive] = 0
    return out


def simulate(sp, alive, hz, key, n_ms, on, currents=False):
    """Spikes in 1 ms bins [ms, cell] and, on request, the currents of the E cells as in `p21.simulate`."""
    import jax

    from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1

    lam = np.zeros(sp["n_total"])
    masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for pop, sl in sp["pop_slices"].items():
        lam[sl] = hz[pop] * DT * 1e-3
    lam[~alive] = 0
    for li, lay in enumerate(em.LAYERS):
        masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0
    ids = np.arange(sp["n_total"], dtype=np.int32)
    cells = np.concatenate([ids[sp["pop_slices"][f"{lay}_E"]][: None if currents else 50] for lay in em.LAYERS])
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    sim = _simulate_cached_p1(
        sp["params"], n_steps=n_ms * PER_MS, dt_ms=DT, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"], edge_weight_nS=sp["edge_weight_nS"],
        edge_receptor=sp["edge_receptor"], edge_delay_steps=np.asarray(sp["edge_delay_steps"], dtype=np.int32), receptor_reversal_mV=sp["receptor_reversal_mV"],
        receptor_tau_ms=tuple(sp["receptor_tau_ms"]), I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"], ext_lambda=lam,
        ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=int(round(2.0 / DT)), key=jax.random.PRNGKey(key), sample_e_idx=cells, R_eph=eph["R_eph"],
        C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0, q_replay=None, record_q=False, e_layer_masks=masks, I_stim_1ms_pA=stimulus(sp, alive, n_ms, on),
    )
    spikes = np.asarray(sim["spikes"]).reshape(n_ms, PER_MS, -1).sum(axis=1).astype(np.uint8)
    cur = np.asarray(sim["I_5comp_1ms"][DISCARD:], dtype=np.float64)[:, :, [0, 1, 3, 4]] if currents else None
    return spikes, cur


def rates(spikes, sp, alive):
    """Rate per living cell of each population, Hz; `spikes` in 1 ms bins."""
    count = spikes.sum(axis=0, dtype=np.int64)
    return {p: float(count[sl][alive[sl]].mean() * 1000 / spikes.shape[0]) for p, sl in sp["pop_slices"].items()}


def worst(found, goal):
    return max(abs(found[p] / goal[p] - 1) for p in MATCHED)


def calibrate(sp, alive, start, goal, n_iter):
    """External input that brings the rates with stimulus to `goal`; the best of the iterations is kept."""
    hz, best = dict(start), None
    for it in range(n_iter):
        found = rates(simulate(sp, alive, hz, 9100 + it, CAL_MS + 500, True)[0][500:], sp, alive)
        if best is None or worst(found, goal) < best[0]:
            best = (worst(found, goal), dict(hz))
        hz = {p: 60.0 if v == 0 and found[p] < goal[p] else float(np.clip(v * ((goal[p] + 1) / (found[p] + 1)) ** CAL_POWER, 0, 6000)) for p, v in hz.items()}
    return best[1], best[0]


# ---------------------------------------------------------------- spikes

def spectra(spikes):
    """Tapered transforms [K, F in band, cell] of spikes [ms, cell]."""
    x = spikes[: spikes.shape[0] // 1000 * 1000].reshape(-1, 1000, spikes.shape[1]).astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    return np.concatenate([np.fft.rfft(t[None, :, None] * x, axis=1)[:, BAND] for t in TAPERS]).astype(np.complex128)


def coherence(e, p):
    """Magnitude-squared coherence per frequency of two signals [K, F]."""
    return np.abs((e * p.conj()).sum(axis=0)) ** 2 / ((np.abs(e) ** 2).sum(axis=0) * (np.abs(p) ** 2).sum(axis=0))


def cross_squared(e, p):
    """Squared cross-spectrum per frequency of two signals [K, F] from products of different windows only, so without a floor."""
    c = (e * p.conj()).reshape(TAPERS.shape[0], -1, e.shape[1]).mean(axis=0)  # tapers of one window are not independent
    n = c.shape[0]
    return (np.abs(c.sum(axis=0)) ** 2 - (np.abs(c) ** 2).sum(axis=0)) / (n * (n - 1))


def pair(e, p):
    """Squared coherency of the mean cells, relative to the power of single cells; `e`, `p` [K, F, cell]."""
    top = cross_squared(e.mean(axis=2), p.mean(axis=2))
    return float(top.mean() / ((np.abs(e) ** 2).mean(axis=(0, 2)) * (np.abs(p) ** 2).mean(axis=(0, 2))).mean())


def within(x):
    """Mean coherency of two different cells of one population."""
    n, own = x.shape[2], (np.abs(x) ** 2).sum(axis=2)
    return float(((np.abs(x.sum(axis=2)) ** 2 - own) / (n * (n - 1))).mean() / (own / n).mean())


def draws(n, size, seed):
    if n == size:
        return [np.arange(n)]
    rng = np.random.default_rng(24_000_000 + seed)
    return [np.sort(rng.permutation(n)[:size]) for _ in range(DRAWS)]


def measures(e, p, size, seed):
    """`coh`, `coh_raw`, `coh_all` and `pair` of the spectra of the E and the PV cells."""
    total, some = e.sum(axis=2), [p[:, :, d].sum(axis=2) for d in draws(p.shape[2], size, seed)]
    power = (np.abs(total) ** 2).mean(axis=0)
    coh = np.mean([cross_squared(total, x) / (power * (np.abs(x) ** 2).mean(axis=0)) for x in some])
    return {"coh": float(coh), "coh_raw": float(np.mean([coherence(total, x) for x in some])), "coh_all": float(coherence(total, p.sum(axis=2)).mean()), "pair": pair(e, p)}


def thin(spikes, keep, rng):
    return rng.binomial(spikes, min(1.0, keep)).astype(np.uint8)


def spike_scores(spikes, low, size, seed):
    """All spike measures of one arm; `spikes` and `low` hold the E and the PV cells and the lowest rates among the arms."""
    e, p = (spectra(s) for s in spikes)
    out = measures(e, p, size, seed)
    step = np.arange(e.shape[0]).reshape(TAPERS.shape[0], -1)  # taper x window
    null = measures(e, p[np.roll(step, -1, axis=1).ravel()], size, seed)
    rng = np.random.default_rng(25_000_000 + seed)
    thinned = [spectra(thin(s, r / max(s.mean() * 1000, 1e-9), rng)) for s, r in zip(spikes, low, strict=True)]
    slim = measures(*thinned, size, seed)
    return {**out, "coh_null": null["coh"], "pair_null": null["pair"], "coh_thin": slim["coh"], "pair_thin": slim["pair"], "pair_EE": within(e),
            "pair_PP": float(np.mean([within(p[:, :, d]) for d in draws(p.shape[2], size, seed)]))}


# ---------------------------------------------------------------- field

def field_scores(sp, cur, seed):
    q = p21.taper_spectra(cur)
    scores, maps = p30.observe(sp, q, seed)
    out = {n: {k: s[k] for k in ("slope", "slope_ab", "slope_gm")} for n, s in scores.items()}
    medium, ref = MAIN_VIEW.split("/")
    pv = np.zeros_like(q)
    pv[:, :, PV_CLASS] = q[:, :, PV_CLASS]
    with p28.medium(medium):
        power = p27.field_power(p22.geometry(sp, seed), pv, {ref: p30.MONTAGES[ref]}, p28.REFS, own_of=())
    gamma = (p20.FREQS >= 30) & (p20.FREQS <= 90)
    return out, maps, float(np.log10(power[("network", OPS[0], ref)][:, p22.SUP][:, :, gamma].mean()))


# ---------------------------------------------------------------- one seed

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
    t0 = time.time()
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "arms": {}}
    base = p25.p24.build_base(seed)[0]
    n_ms, kept, cells = DISCARD + 1000 * WINDOWS, {}, {}

    def record(name, sp, alive, hz, on, **row):
        spikes, cur = simulate(sp, alive, hz, 71000 + seed, n_ms, on, currents=True)
        assert not spikes[:, ~alive].any()
        spikes = spikes[DISCARD:]
        field, maps, gamma_pv = field_scores(sp, cur, seed)
        cells[name] = [spikes[:, sl][:, alive[sl]] for sl in (sp["pop_slices"]["S_E"], sp["pop_slices"]["S_PV"])]
        res["arms"][name] = {**row, "rates_hz": rates(spikes, sp, alive), "drive_hz": hz, "field": field, "gamma_pv": gamma_pv}
        kept.update({f"{name}/{k}": m for k, m in maps.items()})
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()

    start, goal = p25.calibrate(base, DT, 8), None
    for arm in ARMS:
        sp, alive, changed = build(base, arm, seed)
        if arm == BASE:
            assert changed == 0
            record("rest", sp, alive, start, False)
            record(arm, sp, alive, start, True, changed=0)
            goal = res["arms"][arm]["rates_hz"]
        else:
            hz, error = calibrate(sp, alive, start, goal, CAL_ITER)
            record(arm, sp, alive, hz, True, changed=changed, removed=int((~alive).sum()), calibration_error=error)
        r = res["arms"][arm]["rates_hz"]
        print(f"{time.time() - t0:6.0f} s seed {seed} {arm} " + " ".join(f"{p}={r[p]:.2f}({100 * (r[p] / goal[p] - 1):+.0f}%)" for p in MATCHED), flush=True)
    size = cells["N05_g2"][1].shape[1]
    low = [min(cells[a][i].mean() * 1000 for a in ARMS) for i in (0, 1)]
    for name, spikes in cells.items():
        res["arms"][name]["spikes"] = spike_scores(spikes, low, size, seed)
    res["cells"], res["seconds"], res["code_sha256"] = size, time.time() - t0, p25.code_sha256()
    if smoke:
        print(json.dumps({"seconds": res["seconds"], "calibration_error": {a: r.get("calibration_error") for a, r in res["arms"].items()}}))
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **kept)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


# ---------------------------------------------------------------- rules

def contrasts(y):
    """Contrasts of the plan from {arm: values}; all are arrays over seeds."""
    f = {k: np.asarray(y[a], dtype=float) for k, a in FACTORIAL.items()}
    h = 0.5
    return {"R": f[h, 2] - f[1, 1], "W": f[1, h] - f[1, 1], "U": f[h, 1] - f[1, 1], "D": (f[h, 2] - f[1, 1] + f[h, 1] - f[1, h]) / 2,
            "D_fixed_g": np.mean([f[h, g] - f[1, g] for g in (h, 1, 2)], axis=0), "G_fixed_N": np.mean([(f[n, 2] - f[n, h]) / 2 for n in (1, h)], axis=0),
            "I_g": ((f[1, 2] - f[1, h]) - (f[h, 2] - f[h, h])) / 2, "I_c": (f[1, 1] - f[1, h]) - (f[h, 2] - f[h, 1]),
            "R_pan": np.asarray(y["pan_N05_g2"], dtype=float) - f[1, 1]}


USES = {"M4-1": ("N1_g05", BASE, "N05_g1", "N05_g2"), "M4-2": tuple(FACTORIAL.values()), "M4-3": ("N1_g05", BASE, "N05_g2"), "M4-4": ("N1_g05", BASE), "M4-5": (BASE, "N05_g2")}


def side(*xs):
    """+1 or -1 if all 95% intervals lie on that side of zero, else 0."""
    return 1 if min(x["lo"] for x in xs) > 0 else -1 if max(x["hi"] for x in xs) < 0 else 0


def analyse(runs):
    """Tables and verdicts M4-1 to M4-6 from the stored seeds."""
    names = (*ARMS, "rest")

    def vals(arm, *path):
        out = []
        for r in runs:
            x = r["arms"][arm]
            for k in path:
                x = x[k]
            out.append(x)
        return np.array(out, dtype=float)

    paths = {("spikes", k): k for k in runs[0]["arms"][BASE]["spikes"]} | {("gamma_pv",): "gamma_pv"}
    paths |= {("field", n, k): f"{k}:{n}" for n, s in runs[0]["arms"][BASE]["field"].items() for k in s}
    data = {name: {a: vals(a, *path) for a in names} for path, name in paths.items()}
    table = {k: {a: p25.summary(v) for a, v in d.items()} for k, d in data.items()}
    con = {k: {c: v for c, v in contrasts(d).items()} for k, d in data.items()}
    est = {k: {c: p25.summary(v) for c, v in d.items()} for k, d in con.items()}
    rate = {a: {p: float(vals(a, "rates_hz", p).mean()) for p in runs[0]["arms"][a]["rates_hz"]} for a in names}

    def matched(*arms):
        return all(max(rate[a][p] for a in arms) <= (1 + RATE_LIMIT) * min(rate[a][p] for a in arms) for p in MATCHED)

    def at(view, op, k):
        m, ref = view.split("/")
        return f"{k}:{m}/network/{op}/{ref}"

    # M4-1, M4-2, M4-5: every part has to hold, so the largest p counts
    parts = {"M4-1": ("D",), "M4-2": ("I_g", "I_c"), "M4-5": ("R",)}
    signs = {m: [side(est["coh"][c], est["pair"][c]) for c in cs] for m, cs in parts.items()}
    failed = {m: not matched(*USES[m]) or 0 in s or m == "M4-5" and s[0] > 0 for m, s in signs.items()}  # counts with p = 1
    p_joint = {m: 1.0 if failed[m] else max(est[o][c]["p"] for o in ("coh", "pair") for c in cs) for m, cs in parts.items()}
    p_joint = dict(zip(parts, map(float, p22.holm(list(p_joint.values()))), strict=True))

    def joint(m):
        s = signs[m]
        if not matched(*USES[m]):
            return "not at matched rates"
        if failed[m] or p_joint[m] >= 0.05:
            return "not shown"
        if [side(est["coh_thin"][c], est["pair_thin"][c]) for c in parts[m]] != s:
            return "depends on rates"
        return {"M4-1": "higher" if s[0] > 0 else "lower", "M4-2": "interaction", "M4-5": "lower"}[m]

    verdict = {m: joint(m) for m in parts}
    p_w = {v: max(est[at(v, o, "slope_gm")]["W"]["p"] for o in OPS) if side(*(est[at(v, o, "slope_gm")]["W"] for o in OPS)) else 1.0 for v in VIEWS}
    p_w = dict(zip(VIEWS, map(float, p22.holm(list(p_w.values()))), strict=True))

    def effect(v):
        s = side(*(est[at(v, o, "slope_gm")]["W"] for o in OPS))
        return "not at matched rates" if not matched(*USES["M4-4"]) else "not shown" if not s or p_w[v] >= 0.05 else "flatter" if s > 0 else "steeper"

    def kept(v):
        if not matched(*USES["M4-3"]):
            return "not at matched rates"
        if effect(v) not in ("flatter", "steeper"):
            return "not answered"
        c = [con[at(v, o, "slope_gm")] for o in OPS]
        ends = [sorted((p25.summary(x["R"] - x["W"] / 3), p25.summary(x["R"] + x["W"] / 3)), key=lambda s: s["mean"]) for x in c]
        said = ["kept"] if all(a["hi90"] < 0 < b["lo90"] for a, b in ends) else []
        said += ["changed"] if side(*(est[at(v, o, "slope_gm")]["R"] for o in OPS)) else []
        return " and ".join(said) or "not settled"

    verdict["M4-4"], verdict["M4-3"] = {v: effect(v) for v in VIEWS}, {v: kept(v) for v in VIEWS}
    verdict["dissociated"] = {v: verdict["M4-3"][v].startswith("kept") and verdict["M4-5"] == "lower" for v in VIEWS}
    verdict["title stays"] = all(verdict["dissociated"][v] for v in TITLE_VIEWS)

    pairs, tests = tuple(itertools.combinations(DEFICITS, 2)), {}
    for a, b in pairs:
        for k, keys in {"coh": ["coh"], "slope_gm": [at(MAIN_VIEW, o, "slope_gm") for o in OPS], "gamma_pv": ["gamma_pv"]}.items():
            d = [p25.summary(data[x][a] - data[x][b]) for x in keys]
            tests[a, b, k] = (max(x["p"] for x in d) if side(*d) and matched(a, b) else 1.0, d)
    p_pair = dict(zip(tests, map(float, p22.holm([p for p, _ in tests.values()])), strict=True))
    verdict["M4-6"] = {f"{a} / {b}": [k for x, y, k in tests if (x, y) == (a, b) and p_pair[x, y, k] < 0.05] or "not told apart" if matched(a, b) else "not at matched rates" for a, b in pairs}
    return {"verdict": verdict, "p_holm": {**p_joint, "M4-4": p_w, "M4-6": {" / ".join(k): v for k, v in p_pair.items()}}, "table": table, "contrast": est,
            "pair_difference": {" / ".join(k): d for k, (_, d) in tests.items()}, "rates_hz": rate,
            "drive_hz": {a: {p: float(vals(a, "drive_hz", p).mean()) for p in runs[0]["arms"][a]["drive_hz"]} for a in names},
            "per_seed": {k: {a: [r["arms"][a].get(k) for r in runs] for a in ARMS} for k in ("changed", "removed", "calibration_error")}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "SCZ-M4-DensityEfficacy", "spec": "docs/programme/SPEC_SCZ_M4_DENSITY_EFFICACY_CORRECTED.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "step_ms": DT, "rate_limit": RATE_LIMIT, "cells": runs[0]["cells"], **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
