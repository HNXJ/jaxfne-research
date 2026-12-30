"""LANSA P25: the main contrasts of the 1.75 mm network at time steps of 0.2 and 0.05 ms, with maps.

Spec: docs/programme/SPEC_LANSA_P25_TIME_STEP_CORRECTED_DEPTH.md.
Usage: python scripts/run_lansa_p25_time_step.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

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
import run_lansa_p24_layer_vs_distance as p24  # noqa: E402
from jomission.laminar import emergence_adex as em, endogenous_covariance as ec  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p25"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p25_time_step_v1.json"
OUT_MAPS = ROOT / "results" / "lansa_divergence" / "lansa_p25_maps_v1.npz"
SEEDS = tuple(range(1401, 1409))
STEPS = (0.2, 0.05)
CIRCUITS = ("base", "one_type", "kinetics_charge", "mouse", "both_kept", "layer_lost")
EFFECTS = {"same_dendrites": ("same_dendrites", "base"), "one_type": ("one_type", "base"), "kinetics_charge": ("kinetics_charge", "base"),
           "mouse": ("mouse", "base"), "layer": ("layer_lost", "both_kept")}
SCORES = ("r_ab", "r_gm40", "ssim_100")
V1_ALONE = ("r_ab_V1", "r_gm40_V1", "ssim_V1")  # reported without a rule
ENGINE = ("0.5.17", "cpu")
LIMIT = 0.10


def calibrate(sp, dt_ms, n_iters=8):
    """`calibrate_rate_matched_drive` of P5 with a free time step; equal to it at 0.2 ms."""
    import jax

    from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1

    per_ms = int(round(1.0 / dt_ms))
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0
    cells = np.concatenate([np.arange(50, dtype=np.int32) + sp["pop_slices"][f"{lay}_E"].start for lay in em.LAYERS])
    delays = np.rint(np.asarray(sp["edge_delay_steps"]) * 0.2 / dt_ms).astype(np.int32)
    hz = {p: {"VIP": 450.0, "SST": 0.0}.get(p.split("_")[1], 2000.0) for p in sp["pop_names"]}
    for it in range(n_iters):
        lam = np.zeros(sp["n_total"], dtype=np.float64)
        for p, sl in sp["pop_slices"].items():
            lam[sl] = hz[p] * (dt_ms / 1000.0)
        sim = _simulate_cached_p1(
            sp["params"], n_steps=1500 * per_ms, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"], ext_lambda=lam,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=int(round(2.0 / dt_ms)), key=jax.random.PRNGKey(9000 + it),
            sample_e_idx=cells, R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0, q_replay=None, record_q=False,
            e_layer_masks=masks, I_stim_1ms_pA=np.zeros((1500, sp["n_total"]), dtype=np.float32),
        )
        spikes = np.asarray(sim["spikes"][500 * per_ms:])
        for p, sl in sp["pop_slices"].items():
            lay, ct = p.split("_")
            rate, goal = float(np.count_nonzero(spikes[:, sl]) / ((sl.stop - sl.start) * spikes.shape[0] * dt_ms * 1e-3)), float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
            if ct != "SST":
                hz[p] = float(np.clip(hz[p] * ((goal + 1.0) / (rate + 1.0)) ** 0.35, 0.0, 6000.0))
            elif rate < 5.0 and hz[p] < 1200.0:
                hz[p] = min(1200.0, hz[p] + 120.0)
            elif rate > goal * 1.4 and hz[p] > 0.0:
                hz[p] = max(0.0, hz[p] * 0.6)
    return hz


def circuits(seed):
    """The six circuits of one seed; the P24 pair is rewired from the base circuit of the same seed."""
    base, x, y = p24.build_base(seed)
    yield "base", base
    for arm in ("one_type", "kinetics_charge", "mouse"):
        yield arm, p22.build(arm, seed, base)
    for arm in ("both_kept", "layer_lost"):
        yield arm, p24.rewire(base, x, y, seed, layer=p24.KEPT[arm][0], distance=p24.KEPT[arm][1])


def observe(sp, q, seed, uniform=False, one_type=False):
    """Network map per operator, pial reference: mean over probes of the maps divided by their maximum over depth."""
    geo = p22.geometry(sp, seed, uniform, one_type)
    with p22.same_soma(uniform):
        maps = p21.cell_sums(geo, q, depth=p22.DEPTH, cap=True, length_scale=1.0)
    return {o: (v / v.max(axis=1, keepdims=True)).mean(axis=0) for o in p20.OPERATORS for v in [maps[("network", o, "pia")]]}


def code_sha256():
    """One digest over this file and every loaded module of the repository."""
    files = {pathlib.Path(f).resolve() for m in list(sys.modules.values()) if (f := getattr(m, "__file__", None))}
    own = sorted(f.relative_to(ROOT).as_posix() for f in files | {pathlib.Path(__file__).resolve()} if f.suffix == ".py" and f.is_relative_to(ROOT))
    return hashlib.sha256("".join(f"{f} {hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}\n" for f in own).encode()).hexdigest()


def uncoupled(sp, rates, seed):
    """Map of uncoupled noise at the rates of the network, per operator, pial reference; for display only."""
    spec, geo = p22.input_spectra(sp, rates, "base"), p22.geometry(sp, seed)
    views = [p20.passive_maps({lay: {**g, "rho": np.hypot(g["x_mm"] - x, g["y_mm"] - y)} for lay, g in geo.items()}, spec, thickness=p22.DEPTH, cap=True)
             for x, y in p21.PROBES]
    return {o: np.mean([(v := m[(o, "pia")]) / v.max(axis=0, keepdims=True) for m in views], axis=0) for o in p20.OPERATORS}


def run_seed(seed, smoke):
    import jax
    import jaxfne

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE

    if smoke == (seed in SEEDS):
        raise SystemExit("a scored seed runs in full; a smoke run uses another seed")
    if not smoke and (OUT_DIR / f"seed{seed}.json").exists():
        raise SystemExit(f"seed {seed} is finished and is not repeated")
    if (jaxfne.__version__, jax.default_backend()) != ENGINE:
        raise SystemExit(f"needs jaxfne {ENGINE[0]} on {ENGINE[1]}, found {jaxfne.__version__} on {jax.default_backend()}")
    t0 = time.time()
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    res = {"seed": seed, "commit": sha, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(),
           "arms": {}}
    kept = {}

    def record(name, maps, **row):
        res["arms"][name] = {**row, "scores": {o: p21.score(m) for o, m in maps.items()}}
        kept.update({f"{name}/{o}": m.astype(np.float32) for o, m in maps.items()})
        s = res["arms"][name]["scores"]["lsa"]
        print(f"{time.time() - t0:6.0f} s seed {seed} {name} " + " ".join(f"{k}={s[k]:+.3f}" for k in SCORES), flush=True)

    for arm, sp in circuits(seed):
        for dt in STEPS:
            hz = calibrate(sp, dt, 1 if smoke else 8)
            cur, rates, spikes = p21.simulate(sp, hz, seed, dt, duration_ms=2000 if smoke else 5000)
            q = p21.taper_spectra(cur)
            del cur, spikes
            extra = {"pv_sst_share": p22.pv_sst_share(sp, q, seed)} if arm == "base" else {}
            record(f"{arm}@{dt}", observe(sp, q, seed, one_type=arm == "one_type"), rates_hz=rates, drive_hz=hz, n_edges=int(sp["edge_pre"].size), **extra)
            if arm == "base":
                record(f"same_dendrites@{dt}", observe(sp, q, seed, uniform=True))
                record(f"uncoupled@{dt}", uncoupled(sp, rates, seed))
            del q
            _JIT_SCAN_P1_CACHE.clear()
            jax.clear_caches()
    res["seconds"], res["code_sha256"] = time.time() - t0, code_sha256()
    if smoke:
        print(json.dumps({a: r.get("rates_hz") for a, r in res["arms"].items()}))
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **kept)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def summary(v):
    """Mean with 95% and 90% t intervals and the two-sided p value against zero."""
    v = np.asarray(v, dtype=float)
    se = v.std(ddof=1) / np.sqrt(v.size)
    h95, h90 = (stats.t.ppf(p, v.size - 1) * se for p in (0.975, 0.95))
    m = float(v.mean())
    return {"mean": m, "lo": m - h95, "hi": m + h95, "lo90": m - h90, "hi90": m + h90, "p": float(stats.ttest_1samp(v, 0).pvalue) if se else float(m == 0),
            "values": [round(float(x), 4) for x in v]}


def step_reading(line, point):
    """How a difference between time steps is read (T3 and T5)."""
    said = []
    if all(-LIMIT < x["lo90"] and x["hi90"] < LIMIT for x in (line, point)):
        said.append("within the limit")
    if min(line["lo"], point["lo"]) > 0 or max(line["hi"], point["hi"]) < 0:
        said.append("differs")
    return " and ".join(said) or "not settled"


def analyse(runs):
    """Tables and verdicts T1 to T6 from the stored seeds."""
    def vals(arm, op, k):
        return np.array([r["arms"][arm]["scores"][op][k] for r in runs])

    ops, (coarse, fine) = tuple(p20.OPERATORS), STEPS
    table = {a: {o: {k: summary(vals(a, o, k)) for k in runs[0]["arms"][a]["scores"][o]} for o in ops} for a in runs[0]["arms"]}
    rates = {a: {g: float(np.mean([r["arms"][a]["rates_hz"][g] for r in runs])) for g in x["rates_hz"]} for a, x in runs[0]["arms"].items() if "rates_hz" in x}
    off = {c: {g: round(rates[f"{c}@{fine}"][g] / v - 1, 4) if v else None for g, v in rates[f"{c}@{coarse}"].items() if abs(rates[f"{c}@{fine}"][g] - v) > 0.10 * v} for c in CIRCUITS}
    step = {o: {k: summary(vals(f"base@{fine}", o, k) - vals(f"base@{coarse}", o, k)) for k in SCORES} for o in ops}
    effect, change = {}, {}
    for name, (a, b) in EFFECTS.items():
        d = {dt: {o: {k: vals(f"{a}@{dt}", o, k) - vals(f"{b}@{dt}", o, k) for k in (*SCORES, *V1_ALONE)} for o in ops} for dt in STEPS}
        effect[name] = {str(dt): {o: {k: summary(d[dt][o][k]) for k in (*SCORES, *V1_ALONE)} for o in ops} for dt in STEPS}
        change[name] = {o: {k: summary(d[fine][o][k] - d[coarse][o][k]) for k in SCORES} for o in ops}
    p_holm = dict(zip(EFFECTS, map(float, p22.holm([effect[e][str(fine)][ops[0]]["r_gm40"]["p"] for e in EFFECTS]))))
    share = {dt: {b: summary([r["arms"][f"base@{dt}"]["pv_sst_share"]["lsa/pia"][b] for r in runs]) for b in ("theta", "ab")} for dt in STEPS}
    b = table[f"base@{fine}"]
    verdict = {
        "T1": "matched" if not off["base"] else "not matched",
        "T2": "present" if all(b[o][k]["lo"] > 0 for o in ops for k in ("r_ab", "r_gm40")) else "not shown",
        "T3": {k: step_reading(*(step[o][k] for o in ops)) for k in SCORES},
        "T4": {e: "holds" if p_holm[e] < 0.05 and all(effect[e][str(fine)][o]["r_gm40"]["hi"] < 0 for o in ops) else "not shown" for e in EFFECTS},
        "T5": {e: step_reading(*(change[e][o]["r_gm40"] for o in ops)) for e in EFFECTS},
        "T6": "same signs" if share[fine]["theta"]["lo"] > 0 and share[fine]["ab"]["hi"] < 0 else "not shown",
    }
    return {"verdict": verdict, "rates_hz": rates, "rates_off_by_more_than_10_percent": off, "step_change_base": step, "effect": effect, "p_holm": p_holm,
            "step_change_effect": change, "pv_sst_share": {str(k): v for k, v in share.items()}, "table": table}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and processor and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P25-TimeStep", "spec": "docs/programme/SPEC_LANSA_P25_TIME_STEP_CORRECTED_DEPTH.md", "jaxfne": runs[0]["jaxfne"],
                                    "backend": runs[0]["backend"], "seeds": SEEDS, "steps_ms": STEPS, "limit": LIMIT, **out}, indent=1) + "\n", encoding="utf-8")
    maps = [np.load(OUT_DIR / f"seed{s}_maps.npz") for s in SEEDS]
    np.savez_compressed(OUT_MAPS, **{k: np.mean([m[k] for m in maps], axis=0) for k in maps[0].files})
    print(json.dumps({"verdict": out["verdict"], "rates_off": out["rates_off_by_more_than_10_percent"]}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
