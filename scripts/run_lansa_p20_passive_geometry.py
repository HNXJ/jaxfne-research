"""LANSA P20: passive control across geometries, depth units, score ceiling, mouse counts, theta.

Analytic (uncoupled shot noise through passive cables). Spec: docs/programme/SPEC_LANSA_P20_PASSIVE_GEOMETRY.md.
Usage: python scripts/run_lansa_p20_passive_geometry.py {control|run}
"""
from __future__ import annotations

import itertools
import json
import math
import multiprocessing
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from jomission.laminar import emergence_adex as em, source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _ssim_2d  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p7_mechanistic_dissection import compute_spectral_map_metrics  # noqa: E402
from run_lansa_p19_mouse_allen_comparison import build_mouse_allen_spec  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

P8_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p8_scientific_closure_v1.json"
P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
P18_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p18_shift_attribution_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p20_passive_geometry_v1.json"

L_MEAN = {"S": 0.35, "M": 0.12, "D": 0.85}
D_MEAN = {"S": 2.0, "M": 1.5, "D": 3.2}
SOMA_UM = {"S": 16.0, "M": 14.0, "D": 22.0}
X_RANGES = {
    ("S", 0): (0.05, 0.20), ("S", 1): (0.70, 0.90), ("S", 2): (0.00, 0.05), ("S", 3): (0.65, 0.95),
    ("M", 0): (0.05, 0.20), ("M", 1): (0.05, 0.25), ("M", 2): (0.00, 0.05), ("M", 3): (0.65, 0.95),
    ("D", 0): (0.05, 0.20), ("D", 1): (0.70, 0.90), ("D", 2): (0.00, 0.05), ("D", 3): (0.65, 0.95),
}
N_SEG = 32
N_TPL = 100
PIA = -0.60
Z_REF = {"pia": -0.70, "guide": -0.80}
SIGMA = 0.30
OPERATORS = ("lsa", "point")
REFERENCES = ("pia", "guide", "none")
TH = (FREQS >= 4.0) & (FREQS <= 8.0)
AB = (FREQS >= 10.0) & (FREQS <= 30.0)
GM = (FREQS >= 40.0) & (FREQS <= 100.0)
F100 = (FREQS >= 4.0) & (FREQS <= 100.0)
SUP, DEEP = CHANNELS < -0.175, CHANNELS > 0.175


def cable_currents(length_mm, diam_um, soma_um, x_frac):
    """Transmembrane currents [n, 4, N_SEG, F] of passive cables with unit current at four sites (tridiagonal solve)."""
    n = length_mm.size
    dx = length_mm * 1e-3 / N_SEG
    d = diam_um * 1e-6
    rm, ra, cm = 2.0, 1.5, 0.01  # ohm m2, ohm m, F/m2
    g_ax = np.pi * d**2 / (4.0 * ra * dx)
    y = (1.0 + 2j * np.pi * FREQS * rm * cm)[None, :]
    g_mem = (np.pi * d * dx / rm)[:, None] * y
    g_soma = (np.pi * (soma_um * 1e-6) ** 2 / rm) * y
    ga = g_ax[:, None]
    diag = np.repeat((g_mem + 2.0 * ga)[None], N_SEG, axis=0)
    diag[0] = g_mem + ga + g_soma
    diag[-1] = g_mem + ga
    site = np.clip(np.round(x_frac * (N_SEG - 1)).astype(int), 0, N_SEG - 1)  # [n, 4]
    rhs = np.zeros((N_SEG, n, 4, FREQS.size), dtype=np.complex128)
    for r in range(4):
        rhs[site[:, r], np.arange(n), r] = 1.0
    c = np.zeros_like(diag)
    c[0] = -ga / diag[0]
    rhs[0] /= diag[0][:, None]
    for k in range(1, N_SEG):
        den = diag[k] + ga * c[k - 1]
        c[k] = -ga / den
        rhs[k] = (rhs[k] + ga[:, None] * rhs[k - 1]) / den[:, None]
    for k in range(N_SEG - 2, -1, -1):
        rhs[k] -= c[k][:, None] * rhs[k + 1]
    flux = g_ax[None, :, None, None] * np.diff(rhs, axis=0)
    im = np.empty_like(rhs)
    im[0], im[-1] = flux[0], -flux[-1]
    im[1:-1] = flux[1:] - flux[:-1]
    return im.transpose(1, 2, 0, 3)


def transfer(z_all, z_seg, ds, rho, operator):
    """Potential per unit segment current [n, C, N_SEG]; line source (0.03 mm cutoff) or softened point (0.10 mm)."""
    dz = z_seg[:, None, :] - z_all[None, :, None]
    if operator == "point":
        return 1.0 / (4.0 * math.pi * SIGMA * np.sqrt(dz**2 + (rho**2 + 0.10**2)[:, None, None]))
    half = 0.5 * ds[:, None, None]
    r2 = np.maximum(rho, 0.030)[:, None, None]
    return (np.arcsinh((dz + half) / r2) - np.arcsinh((dz - half) / r2)) / (4.0 * math.pi * SIGMA * ds[:, None, None])


def in_degrees(sp):
    """Mean number of inputs from each population onto each layer's E cells, from the edge list."""
    names = sp["pop_names"]
    pop = np.zeros(sp["n_total"], dtype=int)
    for i, p in enumerate(names):
        pop[sp["pop_slices"][p]] = i
    m = np.bincount(pop[sp["edge_pre"]] * 12 + pop[sp["edge_post"]], minlength=144).reshape(12, 12)
    return {(p, lay): m[i, names.index(f"{lay}_E")] / sp["counts"][f"{lay}_E"]
            for i, p in enumerate(names) for lay in em.LAYERS}


def input_spectra(k_in, rates_hz):
    """Input-current spectrum of one E cell per layer and input class, [3, 4, F] (P8 stage L0)."""
    out = np.zeros((3, 4, FREQS.size))
    for li, lay in enumerate(em.LAYERS):
        for pre in rates_hz:
            l_pre, ct = pre.split("_")
            if ct == "E":
                r, tau, w = (1 if (l_pre == "S" and lay == "D") else 0), 2.0, 2.0
            elif ct == "PV":
                r, tau = 2, (8.0 if lay == "D" else 4.0)
                w = 5.0 * 8.0 / tau
            else:
                r, tau, w = 3, *((15.0, 5.0 * 8.0 / 15.0) if ct == "SST" else (8.0, 5.0))
            dv = 58.0 if r < 2 else 22.0
            pole = np.exp(-1.0 / tau - 2j * np.pi * FREQS / 1000.0)
            out[li, r] += k_in[(pre, lay)] * rates_hz[pre] * 1e-3 * (w * dv) ** 2 / np.abs(1.0 - pole) ** 2
    return out


def draw_geometry(counts, seed, cable_seed):
    """Per layer: soma x, y and relative depth, cable length, diameter and input sites, in P8's random order."""
    rp = np.random.default_rng(20261215 + int(seed))
    layers = [lay for lay in em.LAYERS for ct in ("E", "PV", "SST", "VIP") for _ in range(counts[f"{lay}_{ct}"])]
    is_e = np.array([ct == "E" for lay in em.LAYERS for ct in ("E", "PV", "SST", "VIP") for _ in range(counts[f"{lay}_{ct}"])])
    layers = np.array(layers)
    r = 0.80 * np.sqrt(rp.uniform(0.0, 1.0, layers.size))
    phi = rp.uniform(0.0, 2.0 * math.pi, layers.size)
    z = np.zeros(layers.size)
    for lay in em.LAYERS:
        m = layers == lay
        z[m] = rp.uniform(*sgf.LAYER_DEPTH_BOUNDS_MM[lay], size=int(m.sum()))
    rc = np.random.default_rng(int(cable_seed))
    geo = {}
    for lay in em.LAYERS:
        m = (layers == lay) & is_e
        length = sgf._trunc_normal(rc, L_MEAN[lay], 0.2 * L_MEAN[lay], 0.6 * L_MEAN[lay], 1.4 * L_MEAN[lay], N_TPL)
        diam = sgf._trunc_normal(rc, D_MEAN[lay], 0.2 * D_MEAN[lay], 1.0, 6.0, N_TPL)
        x = np.stack([rc.uniform(*X_RANGES[(lay, ri)], size=N_TPL) for ri in range(4)], axis=1)
        if lay == "S":
            length = np.minimum(length, 0.45)
        t = np.arange(int(m.sum())) % N_TPL
        geo[lay] = {"rho": r[m], "x_mm": (r * np.cos(phi))[m], "y_mm": (r * np.sin(phi))[m], "z": z[m], "L": length[t], "d": diam[t], "x": x[t]}
    return geo


def passive_maps(geo, spectra, *, thickness=1.0, cap=False, length_scale=1.0, drop_nearest=0, operators=OPERATORS):
    """Power maps {(operator, reference): [21, F]} of uncoupled shot noise.

    Relative depths are multiplied by `thickness` (mm). `cap` shortens cables at the pia.
    """
    z_all = np.concatenate([CHANNELS, [Z_REF["pia"], Z_REF["guide"]]]) * thickness
    maps = {(o, r): np.zeros((CHANNELS.size, FREQS.size)) for o in operators for r in REFERENCES}
    cut = -1.0
    if drop_nearest:
        cut = np.sort(np.concatenate([g["rho"] for g in geo.values()]))[drop_nearest - 1]
    for li, lay in enumerate(em.LAYERS):
        g = geo[lay]
        keep = np.flatnonzero(g["rho"] > cut)
        for idx in np.array_split(keep, max(1, keep.size // 250)):
            z0 = g["z"][idx] * thickness
            length = g["L"][idx] * length_scale
            if cap:
                length = np.minimum(length, z0 - PIA * thickness)
            im = cable_currents(length, g["d"][idx], SOMA_UM[lay], g["x"][idx])
            ds = length / N_SEG
            z_seg = z0[:, None] - (np.arange(N_SEG) + 0.5) * ds[:, None]
            flat = im.transpose(0, 2, 1, 3).reshape(idx.size, N_SEG, -1)
            for o in operators:
                v = np.matmul(transfer(z_all, z_seg, ds, g["rho"][idx], o), flat)
                v = v.reshape(idx.size, z_all.size, 4, FREQS.size)
                for r, ref in (("pia", v[:, 21:22]), ("guide", v[:, 22:23]), ("none", 0.0)):
                    k = v[:, :21] - ref
                    maps[(o, r)] += np.einsum("ncrf,rf->cf", k.real**2 + k.imag**2, spectra[li])
    return maps


def theta_contrast(p):
    """log10 superficial/deep ratio of theta minus that of alpha/beta, on column-normalised power."""
    rel = p / p.max(axis=0, keepdims=True)

    def ratio(band):
        prof = rel[:, band].mean(axis=1)
        return math.log10(prof[SUP].mean() / prof[DEEP].mean())

    return ratio(TH) - ratio(AB)


def score(p):
    m = compute_spectral_map_metrics(p)
    return {**{k: float(m[k]) for k in ("r_ab", "r_gm40", "ssim_100")}, "d_theta": theta_contrast(p)}


def summarise(rows):
    out = {"n": len(rows)}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        out[k] = {"median": float(np.median(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                  "q05": float(np.quantile(v, 0.05)), "q95": float(np.quantile(v, 0.95)),
                  "share_positive": float((v > 0).mean()), "values": [round(float(x), 4) for x in v]}
    return out


def _one_draw(job):
    counts, spectra, seed, kw = job
    geo = draw_geometry(counts, seed, 20261215 if seed == 1 else 20261215 + seed)
    return {"/".join(k): score(p) for k, p in passive_maps(geo, spectra, **kw).items()}


def arm(pool, counts, spectra, seeds, **kw):
    rows = pool.map(_one_draw, [(counts, spectra, s, kw) for s in seeds])
    return {k: summarise([r[k] for r in rows]) for k in rows[0]}


def sign_flip_p(v):
    """Exact two-sided sign-flip test of a zero mean."""
    v = np.asarray(v)
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=v.size)))
    return float((np.abs(signs @ v) >= abs(v.sum()) - 1e-12).mean())


def empirical_scores():
    y = np.asarray(json.loads(em.PROTO_PATH.read_text(encoding="utf-8"))["Y"], dtype=float)
    areas = json.loads(em.PROTO_PATH.read_text(encoding="utf-8"))["axes"]["areas"]

    def norm(m):
        return m / m.max(axis=0, keepdims=True)

    def pair(a, b):
        return {"r_ab": _pearson(a[:, AB].mean(1), b[:, AB].mean(1)), "r_gm40": _pearson(a[:, GM].mean(1), b[:, GM].mean(1)),
                "ssim_100": _ssim_2d(norm(a)[:, F100], norm(b)[:, F100])}

    loo = {a: pair(y[:, :, i], np.delete(y, i, axis=2).mean(axis=2)) for i, a in enumerate(areas)}
    no_freq = np.repeat(PROTO[:, F100].mean(axis=1)[:, None], FREQS.size, axis=1)
    mean_all = pair(no_freq, PROTO)
    rng = np.random.default_rng(20)
    t_ab, t_gm = PROTO[:, AB].mean(1), PROTO[:, GM].mean(1)
    chance = {}
    for ell in (0.1, 0.2, 0.3):
        cov = np.exp(-((CHANNELS[:, None] - CHANNELS[None, :]) ** 2) / (2 * ell**2)) + 1e-8 * np.eye(CHANNELS.size)
        z = np.linalg.cholesky(cov) @ rng.standard_normal((CHANNELS.size, 2, 20000)).transpose(1, 0, 2)
        ra = np.array([_pearson(z[0][:, i], t_ab) for i in range(20000)])
        rg = np.array([_pearson(z[1][:, i], t_gm) for i in range(20000)])
        chance[str(ell)] = {"independent_bands_both_positive": float(((ra > 0) & (rg > 0)).mean()),
                            "both_above_0.3": float(((ra > 0.3) & (rg > 0.3)).mean())}
    d = {a: theta_contrast(y[:, :, i]) for i, a in enumerate(areas)}
    v = list(d.values())
    return {"leave_one_area_out": loo,
            "leave_one_area_out_mean": {k: float(np.mean([x[k] for x in loo.values()])) for k in ("r_ab", "r_gm40", "ssim_100")},
            "leave_one_area_out_min": {k: float(np.min([x[k] for x in loo.values()])) for k in ("r_ab", "r_gm40", "ssim_100")},
            "map_without_frequency_dependence": mean_all, "band_profile_correlation_in_PROTO": _pearson(t_ab, t_gm),
            "chance": chance,
            "theta": {"per_area": d, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "n": len(v),
                      "sign_flip_p": sign_flip_p(v), "PROTO": theta_contrast(PROTO)}}


def control(sp, k_in):
    """Q0: the new engine against P8's own functions at equal rates, and against the seed-1 maps P8 stored.

    P8 did not store its baseline rates. The stored maps are linear in the 12 rates, so the rates are recovered by
    non-negative least squares and must reproduce both maps.
    """
    from scipy.optimize import nnls

    from run_lansa_p6_exact_spatial_and_ablation import build_exact_4490_cable_kernels
    from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels, passive_shot_noise_exact_lfp_with_map

    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))["module_a_rate_matched_baseline"]["rates_hz"]
    rates = {k: float(v["mean"]) for k, v in p5.items()}
    geo = draw_geometry(sp["counts"], 1, 20261215)
    maps = passive_maps(geo, input_spectra(k_in, rates))
    _, x, y, z = build_p6_spec(sigma_xy_mm=0.20, seed=1)
    n_e = tuple(sp["counts"][f"{lay}_E"] for lay in em.LAYERS)
    own = {"lsa": build_exact_lsa_4490_kernels(x, y, z, sp)[1], "point": build_exact_4490_cable_kernels(x, y, z, sp)[1]}
    stored = json.loads(P8_JSON.read_text(encoding="utf-8"))["retained_spectral_maps_21xF"]
    stored = {"lsa": np.asarray(stored["L0_passive_shot__O1_LSA_excl0.030"], dtype=float),
              "point": np.asarray(stored["L0_passive_shot__O3_Point_r0_0.10"], dtype=float)}
    unit = [passive_maps(geo, input_spectra(k_in, {p: float(p == q) for p in rates})) for q in rates]
    a = np.concatenate([np.stack([(u[(o, "pia")] / stored[o]).ravel() for u in unit], axis=1) for o in OPERATORS])
    fit = nnls(a, np.ones(a.shape[0]))[0]
    half = a.shape[0] // 2
    out = {"recovered_rates_hz": dict(zip(rates, fit.tolist())), "rates_used_hz": rates}
    for i, o in enumerate(OPERATORS):
        p8 = passive_shot_noise_exact_lfp_with_map(sp, rates, own[o], n_e)[1]
        out[o] = {"rel_err_same_rates": float(np.max(np.abs(maps[(o, "pia")] / p8 - 1.0))),
                  "rel_err_stored_map": float(np.max(np.abs(a[i * half:(i + 1) * half] @ fit - 1.0))),
                  **score(maps[(o, "pia")]), "stored_scores": score(stored[o])}
    return out, rates


def main():
    t0 = time.time()
    sp = build_p6_spec(sigma_xy_mm=0.20, seed=1)[0]
    k_mac = in_degrees(sp)
    ctl, rates = control(sp, k_mac)
    print(json.dumps(ctl, indent=1), flush=True)
    if max(ctl[o][e] for o in OPERATORS for e in ("rel_err_same_rates", "rel_err_stored_map")) >= 1e-4:
        raise SystemExit("Q0 failed: P8 not reproduced")
    if sys.argv[1:] != ["run"]:
        return
    res = {"study": "LANSA-P20-PassiveGeometry", "spec": "docs/programme/SPEC_LANSA_P20_PASSIVE_GEOMETRY.md", "Q0_control": ctl}

    def save(key, val):
        res[key] = val
        OUT_JSON.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"{time.time() - t0:6.0f} s {key}", flush=True)

    save("Q5_Q7_empirical", empirical_scores())
    s_mac, c_mac = input_spectra(k_mac, rates), sp["counts"]
    geo1 = draw_geometry(c_mac, 1, 20261215)
    q2 = {"/".join(k): score(p) for k, p in passive_maps(geo1, s_mac).items()}
    q2.update({"capped/" + "/".join(k): score(p) for k, p in passive_maps(geo1, s_mac, cap=True).items()})
    for n in (1, 2, 5, 10, 20, 50):
        q2[f"without_nearest_{n}"] = score(passive_maps(geo1, s_mac, drop_nearest=n, operators=("lsa",))[("lsa", "pia")])
    over = {lay: {"above_pia": float(np.mean(g["z"] - g["L"] < PIA)), "past_reference": float(np.mean(g["z"] - g["L"] < -0.70))}
            for lay, g in geo1.items()}
    save("Q2_seed1", {"scores": q2, "share_of_cables": over, "nearest_rho_mm": [round(float(x), 4) for x in np.sort(
        np.concatenate([g["rho"] for g in geo1.values()]))[:20]]})
    pool = multiprocessing.get_context("spawn").Pool(3)
    s60, s20 = range(1, 61), range(1, 21)
    save("Q1_p8_convention", arm(pool, c_mac, s_mac, s60))
    save("Q3_capped_T1.0", arm(pool, c_mac, s_mac, s60, cap=True))
    save("Q3_capped_T1.75", arm(pool, c_mac, s_mac, s60, cap=True, thickness=1.75))
    save("Q3_capped_T1.75_cables_scaled", arm(pool, c_mac, s_mac, s60, cap=True, thickness=1.75, length_scale=1.75))
    for t in (1.25, 1.5, 2.0):
        save(f"Q3_capped_T{t}", arm(pool, c_mac, s_mac, s20, cap=True, thickness=t))
    p18 = json.loads(P18_JSON.read_text(encoding="utf-8"))["summary"]["S1_PerSeedWiring_n8"]
    pairs = []
    for i, s in enumerate((1001, 1002, 1003)):
        k = in_degrees(build_p6_spec(sigma_xy_mm=0.20, seed=s)[0])
        p = passive_maps(draw_geometry(c_mac, s, 20261215), input_spectra(k, rates), operators=("lsa",))[("lsa", "pia")]
        pairs.append({"seed": s, "passive": score(p), "network_P18": {m: p18[m]["values"][i] for m in ("r_ab", "r_gm40", "ssim_100")}})
    save("Q4_pairs", pairs)
    sp_m = build_mouse_allen_spec(seed=1)[0]
    k_mou = in_degrees(sp_m)
    q6 = {}
    for cn, c in (("macaque", c_mac), ("mouse", sp_m["counts"])):
        for kn, k in (("macaque", k_mac), ("mouse", k_mou)):
            for t in (1.0, 1.75):
                q6[f"counts_{cn}/indegree_{kn}/T{t}"] = arm(pool, c, input_spectra(k, rates), s20, cap=True, thickness=t)
    save("Q6_mouse_factorial", q6)
    save("seconds", time.time() - t0)


if __name__ == "__main__":
    main()
