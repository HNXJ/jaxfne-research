"""LANSA P21: spiking column with cables ended at the pia and depth in millimetres.

Spec: docs/programme/SPEC_LANSA_P21_CORRECTED_DEPTH_NETWORK.md.
Usage: python scripts/run_lansa_p21_corrected_depth.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys
import time

import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402
from jomission.laminar import emergence_adex as em, endogenous_covariance as ec, source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p21"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p21_corrected_depth_v1.json"
RASTER = ROOT / "results" / "viz" / "LANSA-P21" / "raster_armB.png"
SEEDS = (1001, 1002, 1003, 1004, 1005)
THICKNESS = 1.75
REFS = ("pia", "guide")
# One probe at the centre and six on a ring of 0.30 mm; recorded maps are averages over many probes.
PROBES = [(0.0, 0.0)] + [(0.30 * np.cos(a), 0.30 * np.sin(a)) for a in np.arange(6) * np.pi / 3]
V1_MAP = np.asarray(json.loads(em.PROTO_PATH.read_text(encoding="utf-8"))["Y"], dtype=float)[:, :, 0]
ARMS = {  # name: (depth factor, lateral wiring scale mm, time step ms)
    "A": (1.0, 0.20, 0.2), "Au": (1.0, float("inf"), 0.2), "B": (THICKNESS, 0.20, 0.2), "Bu": (THICKNESS, float("inf"), 0.2),
    "A1": (1.0, 0.20, 0.1), "A05": (1.0, 0.20, 0.05),
}


def build(seed, depth, sigma):
    """Published column builder with layer depths multiplied by `depth` before wiring and delays."""
    keep = dict(sgf.LAYER_DEPTH_BOUNDS_MM)
    try:
        sgf.LAYER_DEPTH_BOUNDS_MM.update({k: (a * depth, b * depth) for k, (a, b) in keep.items()})
        return build_p6_spec(sigma_xy_mm=sigma, seed=seed)[0]
    finally:
        sgf.LAYER_DEPTH_BOUNDS_MM.update(keep)


def simulate(sp, ext_hz, seed, dt_ms, duration_ms=5000, discard_ms=1000):
    """P7 `_simulate_4490` with a free time step. Returns E currents [ms, cell, 4], rates and spikes."""
    import jax

    from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1

    per_ms = int(round(1.0 / dt_ms))
    lam = np.zeros(sp["n_total"])
    for pop, sl in sp["pop_slices"].items():
        lam[sl] = ext_hz[pop] * dt_ms * 1e-3
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0
    cells = np.concatenate([np.arange(sp["n_total"], dtype=np.int32)[sp["pop_slices"][f"{lay}_E"]] for lay in em.LAYERS])
    delays = np.rint(np.asarray(sp["edge_delay_steps"]) * 0.2 / dt_ms).astype(np.int32)
    sim = _simulate_cached_p1(
        sp["params"], n_steps=duration_ms * per_ms, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
        edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
        I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"], ext_lambda=lam,
        ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=int(round(2.0 / dt_ms)),
        key=jax.random.PRNGKey(71000 + seed), sample_e_idx=cells, R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
        alpha_eph=1.0, q_replay=None, record_q=False, e_layer_masks=masks,
        I_stim_1ms_pA=np.zeros((duration_ms, sp["n_total"]), dtype=np.float32),
    )
    spikes = np.asarray(sim["spikes"])[discard_ms * per_ms:]
    seconds = spikes.shape[0] * dt_ms * 1e-3
    rates = {p: float(spikes[:, sl].sum() / ((sl.stop - sl.start) * seconds)) for p, sl in sp["pop_slices"].items()}
    return np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64)[:, :, [0, 1, 3, 4]], rates, spikes


def taper_spectra(cur):
    """Tapered current spectra [12, cell, 4, F] (four 1-s windows x three tapers, as P7)."""
    f = np.fft.rfftfreq(1000, d=0.001)
    idx = np.array([int(np.argmin(np.abs(f - q))) for q in p20.FREQS])
    out = []
    for w in range(cur.shape[0] // 1000):
        seg = cur[w * 1000:(w + 1) * 1000]
        seg = seg - seg.mean(axis=0, keepdims=True)
        for tp in dpss(1000, 2.0, Kmax=3):
            out.append(np.fft.rfft(tp[:, None, None] * seg, axis=0)[idx].transpose(1, 2, 0).astype(np.complex64))
    return np.stack(out)


def cell_sums(geo, q, *, depth, cap, length_scale):
    """Network and self power maps from the recorded currents, {(source, operator, reference): [probe, 21, F]}."""
    z_all = np.concatenate([p20.CHANNELS, [p20.Z_REF["pia"], p20.Z_REF["guide"]]]) * depth
    n_f = p20.FREQS.size
    phi = {(o, r): np.zeros((len(PROBES), q.shape[0], 21, n_f), dtype=np.complex128) for o in p20.OPERATORS for r in REFS}
    self_p = {k: np.zeros((len(PROBES), 21, n_f)) for k in phi}
    start = 0
    for lay in em.LAYERS:
        g = geo[lay]
        for idx in np.array_split(np.arange(g["z"].size), max(1, g["z"].size // 250)):
            z0 = g["z"][idx] * depth
            length = g["L"][idx] * length_scale
            if cap:
                length = np.minimum(length, z0 - p20.PIA * depth)
            im = p20.cable_currents(length, g["d"][idx], p20.SOMA_UM[lay], g["x"][idx]).transpose(0, 2, 1, 3)
            flat = im.reshape(idx.size, p20.N_SEG, -1)
            ds = length / p20.N_SEG
            z_seg = z0[:, None] - (np.arange(p20.N_SEG) + 0.5) * ds[:, None]
            cur = q[:, start + idx]
            # Segment currents of each cell, summed over input classes: [window, cell, segment, F].
            seg = np.einsum("nsrf,wnrf->wnsf", flat.reshape(idx.size, p20.N_SEG, 4, n_f).astype(np.complex64), cur, optimize=True)
            seg = seg.transpose(1, 2, 0, 3).reshape(idx.size, p20.N_SEG, -1)
            for (pi, (px, py)), o in itertools.product(enumerate(PROBES), p20.OPERATORS):
                rho = np.hypot(g["x_mm"][idx] - px, g["y_mm"][idx] - py)
                g_vc = p20.transfer(z_all, z_seg, ds, rho, o).astype(np.float32)
                for r, ci in (("pia", 21), ("guide", 22)):
                    d = np.matmul((g_vc[:, :21] - g_vc[:, ci:ci + 1]).astype(np.complex64), seg)  # [cell, 21, window x F]
                    phi[(o, r)][pi] += d.sum(axis=0, dtype=np.complex128).reshape(21, -1, n_f).transpose(1, 0, 2)
                    self_p[(o, r)][pi] += (d.real**2 + d.imag**2).sum(axis=0, dtype=np.float64).reshape(21, -1, n_f).mean(axis=1)
        start += g["z"].size
    out = {("self", *k): v for k, v in self_p.items()}
    out.update({("network", *k): (np.abs(v) ** 2).mean(axis=1) for k, v in phi.items()})
    return out


def score(p):
    rel = p / p.max(axis=0, keepdims=True)
    v1 = V1_MAP / V1_MAP.max(axis=0, keepdims=True)
    return {**p20.score(p), "ssim_V1": p20._ssim_2d(rel[:, p20.F100], v1[:, p20.F100]),
            "r_ab_V1": p20._pearson(rel[:, p20.AB].mean(1), v1[:, p20.AB].mean(1)),
            "r_gm40_V1": p20._pearson(rel[:, p20.GM].mean(1), v1[:, p20.GM].mean(1))}


def plot_raster(spikes, sp, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"E": "#4c4c4c", "PV": "#d1495b", "SST": "#2e86ab", "VIP": "#edae49"}
    fig, ax = plt.subplots(figsize=(7.0, 4.6), layout="constrained")
    for pop, sl in sp["pop_slices"].items():
        t, n = np.nonzero(spikes[:5000, sl])
        ax.plot(t * 0.2e-3, n + sl.start, ".", ms=0.8, color=colors[pop.split("_")[1]], rasterized=True)
        if pop.endswith("_E"):
            ax.axhline(sl.start, color="0.8", lw=0.6)
    ax.set(xlabel="time (s)", ylabel="cell", xlim=(0, 1), ylim=(sp["n_total"], 0))
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in colors.items()],
              frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def run_seed(seed, smoke):
    import jax
    import jaxfne

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive

    t0 = time.time()
    res = {"seed": seed, "jaxfne": jaxfne.__version__, "backend": jax.default_backend(), "arms": {}}
    drive = {}
    for name, (depth, sigma, dt) in ARMS.items():
        if smoke and name != "A":
            continue
        sp = build(seed, depth, sigma)
        if name not in ("A1", "A05"):
            drive[name] = calibrate_rate_matched_drive(sp, n_iters=8)
        cur, rates, spikes = simulate(sp, drive.get(name, drive.get("A")), seed, dt)
        q = taper_spectra(cur)
        geo = p20.draw_geometry(sp["counts"], seed, 20261215)
        views = ({"published": (False, 1.0), "pia": (True, 1.0)} if depth == 1.0 else
                 {"pia": (True, 1.0), "pia_scaled": (True, THICKNESS)})
        spec = p20.input_spectra(p20.in_degrees(sp), rates)
        arm = {"rates_hz": rates, "drive_hz": drive.get(name, drive["A"]), "n_edges": int(sp["edge_pre"].size), "scores": {}}
        for view, (cap, scale) in views.items():
            maps = cell_sums(geo, q, depth=depth, cap=cap, length_scale=scale)
            views_of = []
            for px, py in PROBES:
                moved = {lay: {**g, "rho": np.hypot(g["x_mm"] - px, g["y_mm"] - py)} for lay, g in geo.items()}
                views_of.append(p20.passive_maps(moved, spec, thickness=depth, cap=cap, length_scale=scale))
            maps.update({("passive", *k): np.stack([v[k] for v in views_of]) for k in views_of[0] if k[1] in REFS})
            arm["scores"][view] = {"/".join(k): score((v / v.max(axis=1, keepdims=True)).mean(axis=0)) for k, v in maps.items()}
            arm.setdefault("centre_probe", {})[view] = {"/".join(k): score(v[0]) for k, v in maps.items()}
        res["arms"][name] = arm
        if name == "B" and seed == SEEDS[0]:
            plot_raster(spikes, sp, RASTER)
        del cur, q, spikes
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        s = arm["centre_probe"][next(iter(views))]["network/lsa/pia"]
        print(f"{time.time() - t0:6.0f} s seed {seed} {name} " + " ".join(f"{k}={s[k]:+.3f}" for k in ("r_ab", "r_gm40", "ssim_100")), flush=True)
    if smoke:
        return
    res["seconds"] = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


def interval(v):
    v = np.asarray(v, dtype=float)
    half = 2.7764451 * v.std(ddof=1) / np.sqrt(v.size)
    return {"mean": float(v.mean()), "lo": float(v.mean() - half), "hi": float(v.mean() + half), "values": [round(float(x), 4) for x in v]}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]

    def vals(arm, view, src, key):
        return np.array([r["arms"][arm]["scores"][view][src][key] for r in runs])

    keys = list(runs[0]["arms"]["A"]["scores"]["published"]["network/lsa/pia"])
    table = {a: {v: {s: {k: interval(vals(a, v, s, k)) for k in keys} for s in runs[0]["arms"][a]["scores"][v]}
                 for v in runs[0]["arms"][a]["scores"]} for a in ARMS}
    p18 = json.loads(p20.P18_JSON.read_text(encoding="utf-8"))["summary"]["S1_PerSeedWiring_n8"]
    r0 = {k: [r["arms"]["A"]["centre_probe"]["published"]["network/lsa/pia"][k] - x for r, x in zip(runs, p18[k]["values"])] for k in ("r_ab", "r_gm40", "ssim_100")}
    gain = {a: {v: {f"{src}/{o}": {k: interval(vals(a, v, f"network/{o}/pia", k) - vals(a, v, f"{src}/{o}/pia", k)) for k in keys}
                    for o in p20.OPERATORS for src in ("self", "passive")} for v in table[a]} for a in ("A", "Au", "B", "Bu")}
    step = {}
    for a in ("A1", "A05"):
        ratio = {p: float(np.mean([r["arms"][a]["rates_hz"][p] / r["arms"]["A"]["rates_hz"][p] for r in runs])) for p in runs[0]["arms"]["A"]["rates_hz"]}
        step[a] = {"rate_ratio": ratio, "score_change": {v: {o: {k: interval(vals(a, v, f"network/{o}/pia", k) - vals("A", v, f"network/{o}/pia", k))
                                                                 for k in keys} for o in p20.OPERATORS} for v in ("published", "pia")}}
    centre = {a: {v: {s: {k: interval([r["arms"][a]["centre_probe"][v][s][k] for r in runs]) for k in keys} for s in table[a][v]} for v in table[a]} for a in ARMS}
    ssim_gain = [gain["B"]["pia"][f"self/{o}"]["ssim_100"] for o in p20.OPERATORS]
    r1 = "improves" if all(g["lo"] > 0 for g in ssim_gain) else "worsens" if all(g["hi"] < 0 for g in ssim_gain) else "not determined"
    b = [table["B"]["pia"][f"network/{o}/pia"] for o in p20.OPERATORS]
    verdict = {
        "R0": "reproduced" if max(abs(x) for v in r0.values() for x in v) <= 0.05 else "differs from P18",
        "R1": r1,
        "R2": "survives" if all(x[k]["lo"] > 0 for x in b for k in ("r_ab", "r_gm40")) else "does not survive",
        "R3": {a: "small enough" if all(abs(r - 1) <= 0.10 for r in s["rate_ratio"].values()) and all(
            abs(s["score_change"][v][o][k]["mean"]) < 0.05 for v in s["score_change"] for o in p20.OPERATORS
            for k in ("r_ab", "r_gm40", "ssim_100")) else "changes the result" for a, s in step.items()},
        "R4": "present" if all(x["d_theta"]["lo"] > 0 for x in b) else "not shown",
    }
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P21-CorrectedDepth", "spec": "docs/programme/SPEC_LANSA_P21_CORRECTED_DEPTH_NETWORK.md",
                                    "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"], "verdict": verdict, "R0_difference_from_P18": r0,
                                    "table": table, "centre_probe": centre, "network_minus": gain, "time_step": step}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
