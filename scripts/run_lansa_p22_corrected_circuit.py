"""LANSA P22: circuit features, mouse counts and PV-SST interaction in the corrected geometry.

Spec: docs/programme/SPEC_LANSA_P22_CORRECTED_CIRCUIT.md.
Usage: python scripts/run_lansa_p22_corrected_circuit.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import contextlib
import json
import pathlib
import sys
import time

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
from jomission.laminar import emergence_adex as em, source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p22"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p22_corrected_circuit_v1.json"
RASTER = ROOT / "results" / "viz" / "LANSA-P22" / "raster_base.png"
SEEDS = tuple(range(1101, 1109))
DEPTH = p21.THICKNESS
CABLE_SEED = 50_000_000  # far from the position stream (20261215 + seed)
VIEWS = {"pia": 1.0, "pia_scaled": DEPTH}
FEATURES = ("same_dendrites", "pv_across", "kinetics_charge", "kinetics_peak", "delays_shuffled")
SIMULATED = ("base", "pv_across", "kinetics_charge", "kinetics_peak", "delays_shuffled", "no_pv_sst", "mouse")
SUP = (p20.CHANNELS >= -0.55) & (p20.CHANNELS <= -0.15)


@contextlib.contextmanager
def deep_layers():
    """Layer depths in a 1.75 mm cortex while a circuit is built."""
    keep = dict(sgf.LAYER_DEPTH_BOUNDS_MM)
    try:
        sgf.LAYER_DEPTH_BOUNDS_MM.update({k: (a * DEPTH, b * DEPTH) for k, (a, b) in keep.items()})
        yield
    finally:
        sgf.LAYER_DEPTH_BOUNDS_MM.update(keep)


@contextlib.contextmanager
def same_soma(on):
    """Soma diameter of the uniform dendrite (17 um) in every layer."""
    keep = dict(p20.SOMA_UM)
    try:
        if on:
            p20.SOMA_UM.update(dict.fromkeys(keep, 17.0))
        yield
    finally:
        p20.SOMA_UM.update(keep)


def build(arm, seed, base=None):
    from run_lansa_p7_mechanistic_dissection import build_delay_variant_spec
    from run_lansa_p17c_causal_ablation import build_p17c_arm_spec
    from run_lansa_p19_mouse_allen_comparison import build_mouse_allen_spec

    if arm == "delays_shuffled":
        return build_delay_variant_spec(base, mode="shuffled_strat", seed=seed)
    if arm == "no_pv_sst":
        return build_p17c_arm_spec(base, "I2_No_SST_PV_Mutual")[0]
    kw = {"base": {}, "pv_across": {"intralaminar_pv": False}, "kinetics_charge": {"uniform_kinetics": True, "charge_matched": True},
          "kinetics_peak": {"uniform_kinetics": True, "charge_matched": False}, "mouse": {}}[arm]
    with deep_layers():
        return (build_mouse_allen_spec if arm == "mouse" else build_p6_spec)(sigma_xy_mm=0.20, seed=seed, **kw)[0]


def geometry(sp, seed, uniform=False):
    """Positions of the simulated cells with this seed's own dendrites; `uniform` gives every layer P8's M_flat dendrite."""
    geo = p20.draw_geometry(sp["counts"], seed, CABLE_SEED + seed)
    if uniform:
        rng = np.random.default_rng(CABLE_SEED + seed)
        for lay in em.LAYERS:
            n = geo[lay]["z"].size
            length = sgf._trunc_normal(rng, 0.50, 0.10, 0.30, 0.70, p20.N_TPL)
            diam = sgf._trunc_normal(rng, 2.4, 0.48, 1.0, 6.0, p20.N_TPL)
            geo[lay].update(L=length[np.arange(n) % p20.N_TPL], d=diam[np.arange(n) % p20.N_TPL])
    return geo


def input_spectra(sp, rates, arm):
    """Passive input spectra; the uniform-kinetics arms use their own time courses and weights."""
    k_in = p20.in_degrees(sp)
    if not arm.startswith("kinetics"):
        return p20.input_spectra(k_in, rates)
    out = np.zeros((3, 4, p20.FREQS.size))
    for li, lay in enumerate(em.LAYERS):
        for pre, hz in rates.items():
            l_pre, ct = pre.split("_")
            r = (1 if (l_pre == "S" and lay == "D") else 0) if ct == "E" else 2 if ct == "PV" else 3
            tau = 2.0 if ct == "E" else 8.0 if ct == "VIP" else 6.0
            if ct == "E":
                w = 2.0
            elif ct == "VIP":
                w = 5.0
            elif arm == "kinetics_charge":
                w = 5.0 * 8.0 / 6.0
            else:
                w = 5.0 * 8.0 / 15.0 if ct == "SST" else 5.0 if lay == "D" else 10.0
            dv = 58.0 if r < 2 else 22.0
            pole = np.exp(-1.0 / tau - 2j * np.pi * p20.FREQS / 1000.0)
            out[li, r] += k_in[(pre, lay)] * hz * 1e-3 * (w * dv) ** 2 / np.abs(1.0 - pole) ** 2
    return out


def observe(sp, q, rates, arm, seed, uniform=False):
    geo, spec, out = geometry(sp, seed, uniform), input_spectra(sp, rates, arm), {}
    with same_soma(uniform):
        for view, scale in VIEWS.items():
            maps = p21.cell_sums(geo, q, depth=DEPTH, cap=True, length_scale=scale)
            views = []
            for px, py in p21.PROBES:
                moved = {lay: {**g, "rho": np.hypot(g["x_mm"] - px, g["y_mm"] - py)} for lay, g in geo.items()}
                views.append(p20.passive_maps(moved, spec, thickness=DEPTH, cap=True, length_scale=scale))
            maps.update({("passive", *k): np.stack([v[k] for v in views]) for k in views[0] if k[1] in p21.REFS})
            out[view] = {"/".join(k): p21.score((v / v.max(axis=1, keepdims=True)).mean(axis=0)) for k, v in maps.items()}
    return out


def pv_sst_share(sp, q, seed):
    """Share of superficial power from the product of PV and SST/VIP currents, mean over probes, main view."""
    geo = geometry(sp, seed)

    def power(classes):
        part = np.zeros_like(q)
        part[:, :, classes] = q[:, :, classes]
        return {k[1:]: v for k, v in p21.cell_sums(geo, part, depth=DEPTH, cap=True, length_scale=1.0).items() if k[0] == "network"}

    total, both, pv, sst = power([0, 1, 2, 3]), power([2, 3]), power([2]), power([3])
    out = {}
    for k in total:
        cross = both[k] - pv[k] - sst[k]
        out["/".join(k)] = {b: float(np.mean(cross[:, SUP][:, :, m].mean(axis=(1, 2)) / total[k][:, SUP][:, :, m].mean(axis=(1, 2))))
                            for b, m in (("theta", p20.TH), ("ab", p20.AB))}
    return out


def spike_phase(spikes, sp):
    from run_lansa_p17b_phase_dipole_n5 import compute_sst_vip_and_spike_phase_budget

    f = np.fft.rfftfreq(1000, d=0.001)
    idx = np.array([int(np.argmin(np.abs(f - x))) for x in p20.FREQS])
    b = compute_sst_vip_and_spike_phase_budget(np.asarray(spikes, dtype=np.float64), sp, idx, p20.FREQS, dt_ms=0.2)
    return {band: {k: float(b[band][k]) for k in ("spk_cos_PV_SST", "rec_cos_PV_SST")} for band in ("theta", "ab")}


def run_seed(seed, smoke):
    import jax
    import jaxfne

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive

    assert smoke or seed in SEEDS
    t0 = time.time()
    res = {"seed": seed, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "arms": {}}
    base, drive = None, None
    for arm in ("base", "no_pv_sst") if smoke else SIMULATED:
        sp = build(arm, seed, base)
        hz = drive if arm == "delays_shuffled" else calibrate_rate_matched_drive(sp, n_iters=8)
        if arm == "base":
            base, drive = sp, hz
        cur, rates, spikes = p21.simulate(sp, hz, seed, 0.2)
        q = p21.taper_spectra(cur)
        row = {"rates_hz": rates, "drive_hz": hz, "n_edges": int(sp["edge_pre"].size), "scores": observe(sp, q, rates, arm, seed)}
        if arm in ("base", "no_pv_sst", "mouse"):
            row["pv_sst_share"] = pv_sst_share(sp, q, seed)
            row["phase"] = spike_phase(spikes, sp)
        res["arms"][arm] = row
        if arm == "base":
            res["arms"]["same_dendrites"] = {"scores": observe(sp, q, rates, arm, seed, uniform=True)}
            if seed == SEEDS[0]:
                p21.plot_raster(spikes, sp, RASTER)
        del cur, q, spikes
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        s = row["scores"]["pia"]["network/lsa/pia"]
        print(f"{time.time() - t0:6.0f} s seed {seed} {arm} " + " ".join(f"{k}={s[k]:+.3f}" for k in ("r_ab", "r_gm40", "ssim_100")), flush=True)
    if smoke:
        print(json.dumps({a: {k: v for k, v in r.items() if k in ("pv_sst_share", "phase")} for a, r in res["arms"].items()}))
        return
    res["seconds"] = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


def interval(v):
    v = np.asarray(v, dtype=float)
    half = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return {"mean": float(v.mean()), "lo": float(v.mean() - half), "hi": float(v.mean() + half), "values": [round(float(x), 4) for x in v]}


def holm(p):
    """Holm-adjusted p values, in the order given."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(p[order] * (p.size - np.arange(p.size))))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    arms = list(runs[0]["arms"])

    def vals(arm, view, src, key):
        return np.array([r["arms"][arm]["scores"][view][src][key] for r in runs])

    keys = list(runs[0]["arms"]["base"]["scores"]["pia"]["network/lsa/pia"])
    srcs = list(runs[0]["arms"]["base"]["scores"]["pia"])
    table = {a: {v: {s: {k: interval(vals(a, v, s, k)) for k in keys} for s in srcs} for v in VIEWS} for a in arms}
    change = {a: {v: {s: {k: interval(vals(a, v, s, k) - vals("base", v, s, k)) for k in keys} for s in srcs} for v in VIEWS}
              for a in arms if a != "base"}
    gain = {v: {f"{c}/{o}": {k: interval(vals("base", v, f"network/{o}/pia", k) - vals("base", v, f"{c}/{o}/pia", k)) for k in keys}
                for c in ("self", "passive") for o in p20.OPERATORS} for v in VIEWS}

    def share(arm, src, band):
        return np.array([r["arms"][arm]["pv_sst_share"][src][band] for r in runs])

    def phase(arm, band, key="spk_cos_PV_SST"):
        return np.array([r["arms"][arm]["phase"][band][key] for r in runs])

    trio = ("base", "no_pv_sst", "mouse")
    inter = {a: {"share": {s: {b: interval(share(a, s, b)) for b in ("theta", "ab")} for s in runs[0]["arms"]["base"]["pv_sst_share"]},
                 "phase": {k: {b: interval(phase(a, b, k)) for b in ("theta", "ab")} for k in ("spk_cos_PV_SST", "rec_cos_PV_SST")}} for a in trio}
    cut = {"share_theta": interval(share("no_pv_sst", "lsa/pia", "theta") - share("base", "lsa/pia", "theta")),
           "share_theta_point": interval(share("no_pv_sst", "point/pia", "theta") - share("base", "point/pia", "theta")),
           "spiking_theta": interval(phase("no_pv_sst", "theta") - phase("base", "theta"))}
    p = [float(stats.ttest_1samp(vals(a, "pia", "network/lsa/pia", "ssim_100") - vals("base", "pia", "network/lsa/pia", "ssim_100"), 0).pvalue) for a in FEATURES]
    b = [table["base"]["pia"][f"network/{o}/pia"] for o in p20.OPERATORS]
    v1 = [gain["pia"][f"passive/{o}"]["ssim_V1"] for o in p20.OPERATORS]
    m = [table["mouse"]["pia"][f"network/{o}/pia"]["r_gm40"] for o in p20.OPERATORS]
    s = inter["base"]["share"]["lsa/pia"]
    both = (cut["share_theta"]["hi"] < 0, cut["spiking_theta"]["lo"] > 0)
    verdict = {
        "C1": "improves" if all(x["lo"] > 0 for x in v1) else "not shown",
        "C2": "repeat" if all(x[k]["lo"] > 0 for x in b for k in ("r_ab", "r_gm40")) else "do not repeat",
        "C3": {a: {"p": x, "p_holm": float(y), "verdict": "changes the map" if y < 0.05 else "not shown"} for a, x, y in zip(FEATURES, p, holm(p))},
        "C4": "reversed" if all(x["hi"] < 0 for x in m) else "not shown",
        "C5": "repeats" if s["theta"]["lo"] > 0 and s["ab"]["hi"] < 0 else "does not repeat",
        "C6": "repeats" if all(both) else "partly" if any(both) else "not shown",
        "C7": "present" if all(x["d_theta"]["lo"] > 0 for x in b) else "not shown",
    }
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P22-CorrectedCircuit", "spec": "docs/programme/SPEC_LANSA_P22_CORRECTED_CIRCUIT.md",
                                    "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"], "seeds": SEEDS, "verdict": verdict, "table": table,
                                    "change_from_base": change, "network_minus": gain, "pv_sst": inter, "no_pv_sst_minus_base": cut},
                                   indent=1) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
