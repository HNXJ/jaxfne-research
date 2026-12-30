"""LANSA P31: the difference between the bands without the 25 Hz rhythm, in uncoupled input with and without shared connections, without cross-power, and after the loss of the input layer.

Spec: docs/programme/SPEC_LANSA_P31_CORRELATED_CURRENTS.md.
Usage: python scripts/run_lansa_p31_correlated_currents.py {seed N [--smoke] | collect}
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
from scipy import sparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p26_rhythm_removed as p26  # noqa: E402
import run_lansa_p30_band_contrast as p30  # noqa: E402

p20, p21, p22, p25, p27, p28 = p30.p20, p30.p21, p30.p22, p30.p25, p30.p27, p30.p28
rhythm, p24 = p26.rhythm, p25.p24

OUT_DIR = ROOT / "results" / "lansa_divergence" / "p31"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p31_correlated_currents_v1.json"
SEEDS = tuple(range(2101, 2109))
DT = p30.DT
CUTS = ("loop_open", "no_middle_e")
ARMS = ("base", *CUTS, "both_kept", "layer_lost")
SOURCES = ("network", "layers", "self")
UNCOUPLED = ("noise", "shared")
CLASS_OF_RECEPTOR = np.array([0, 2, 3, 3, -1, 1, 2, -1])  # basal E, PV, SST, VIP, unused, apical E, deep PV, unused
MEDIA, MONTAGES, VIEWS = p30.MEDIA, p30.MONTAGES, p30.VIEWS
NO_BAND = p20.AB & ~((p20.FREQS >= 20) & (p20.FREQS <= 28))
KEYS = ("contrast", "slope", "tilt", "contrast_no_band", "slope_no_band", "r_ab", "r_gm40")


def difference(log_power, ab):
    return log_power[:, ab].mean(axis=1) - log_power[:, p20.GM].mean(axis=1)


def scores(power):
    """Scores of P30 of one power array [probe, contact, F], and those of the difference without 20 to 28 Hz."""
    c, s = p30.contrast(power), p27.scores(power)
    d = difference(np.log10(power).mean(axis=0), NO_BAND)
    return {**{k: c[k] for k in ("contrast", "slope", "tilt")}, "contrast_no_band": float(np.corrcoef(d, difference(np.log10(p20.PROTO), NO_BAND))[0, 1]), "slope_no_band": p30.slope(d),
            "r_ab": s["r_ab"], "r_gm40": s["r_gm40"]}


def cells(geo, refs):
    """Per layer and group of cells: layer, indices, cable currents [cell, segment, class, F] and the potential of each segment at every probe and depth."""
    z_all = np.concatenate([p20.CHANNELS, refs]) * p22.DEPTH
    for li, lay in enumerate(p20.em.LAYERS):
        g = geo[lay]
        for idx in np.array_split(np.arange(g["z"].size), max(1, g["z"].size // 250)):
            z0 = g["z"][idx] * p22.DEPTH
            length = np.minimum(g["L"][idx], z0 - p20.PIA * p22.DEPTH)
            im = p20.cable_currents(length, g["d"][idx], p20.SOMA_UM[lay], g["x"][idx]).transpose(0, 2, 1, 3)
            ds = length / p20.N_SEG
            z_seg = z0[:, None] - (np.arange(p20.N_SEG) + 0.5) * ds[:, None]

            def lead(probe, o, z_seg=z_seg, ds=ds, g=g, idx=idx):
                return p20.transfer(z_all, z_seg, ds, np.hypot(g["x_mm"][idx] - probe[0], g["y_mm"][idx] - probe[1]), o)
            yield li, idx, im, lead


def field_power(geo, q, spectra, montages=MONTAGES, refs=p28.REFS):
    """Power {(source, operator, montage): [probe, contact, F]}; `q` holds the recorded currents, `spectra` the input spectra of uncoupled noise [layer, class, F] (or None)."""
    n_p, n_f, n_w, n_z, n_l = len(p21.PROBES), p20.FREQS.size, q.shape[0], p20.CHANNELS.size + len(refs), len(p20.em.LAYERS)
    phi = {o: np.zeros((n_l, n_p, n_z, n_w, n_f), dtype=np.complex128) for o in p20.OPERATORS}
    out = {(s, o, m): np.zeros((n_p, w.shape[0], n_f)) for s in (*SOURCES, *(["noise"] if spectra is not None else [])) for o in p20.OPERATORS for m, w in montages.items()}
    first = np.cumsum([0, *(geo[lay]["z"].size for lay in p20.em.LAYERS)])
    assert first[-1] == q.shape[1]
    for li, idx, im, lead in cells(geo, refs):
        seg = np.einsum("nsrf,wnrf->nswf", im, q[:, first[li] + idx], optimize=True).reshape(idx.size, p20.N_SEG, -1)
        unit = im.reshape(idx.size, p20.N_SEG, -1)
        for pi, probe in enumerate(p21.PROBES):
            for o in p20.OPERATORS:
                t = lead(probe, o)
                v = np.matmul(t, seg)
                phi[o][li, pi] += v.sum(axis=0).reshape(n_z, n_w, n_f)
                h = np.matmul(t, unit) if spectra is not None else None
                for m, w in montages.items():
                    d = np.matmul(w, v)
                    out["self", o, m][pi] += (d.real**2 + d.imag**2).sum(axis=0).reshape(-1, n_w, n_f).mean(axis=1)
                    if h is not None:
                        k = np.matmul(w, h).reshape(idx.size, -1, spectra.shape[1], n_f)
                        out["noise", o, m][pi] += np.einsum("ncrf,rf->cf", k.real**2 + k.imag**2, spectra[li])
    for o in p20.OPERATORS:
        for m, w in montages.items():
            part = np.einsum("ck,lpkwf->lpcwf", w, phi[o])
            out["network", o, m] = (np.abs(part.sum(axis=0)) ** 2).mean(axis=2)
            out["layers", o, m] = (np.abs(part) ** 2).sum(axis=0).mean(axis=2)
    return out


def inputs_to_e(sp):
    """The connections onto E cells: source, target among the E cells, input class, amplitude (weight times fixed driving force), time constant and delay (ms)."""
    rows = np.full(sp["n_total"], -1)
    e = np.concatenate([np.arange(sp["n_total"])[sp["pop_slices"][f"{lay}_E"]] for lay in p20.em.LAYERS])
    rows[e] = np.arange(e.size)
    keep = rows[np.asarray(sp["edge_post"])] >= 0
    pre, post, rec, w, delay = (np.asarray(sp[k])[keep] for k in ("edge_pre", "edge_post", "edge_receptor", "edge_weight_nS", "edge_delay_steps"))
    cls = CLASS_OF_RECEPTOR[rec]
    assert cls.min() >= 0
    return pre, rows[post], cls, w * np.where(cls < 2, -58.0, 22.0), np.asarray(sp["receptor_tau_ms"])[rec], delay * 0.2


def shared_power(geo, sp, rates, montages=MONTAGES, refs=p28.REFS):
    """Power {("shared", operator, montage): [probe, contact, F]} of independent Poisson cells at `rates` that act through the connections of `sp`: one spike reaches all targets of its cell."""
    pre, post, cls, amp, tau, delay = inputs_to_e(sp)
    n_e, n_p, n_z, n_f = sum(geo[lay]["z"].size for lay in p20.em.LAYERS), len(p21.PROBES), p20.CHANNELS.size + len(refs), p20.FREQS.size
    hz = np.zeros(sp["n_total"])
    for pop, sl in sp["pop_slices"].items():
        hz[sl] = rates[pop] * 1e-3
    first, out = np.cumsum([0, *(geo[lay]["z"].size for lay in p20.em.LAYERS)]), {}
    for o in p20.OPERATORS:
        h = np.zeros((n_f, n_e, 4, n_p, n_z), dtype=np.complex64)
        for li, idx, im, lead in cells(geo, refs):
            unit = im.reshape(idx.size, p20.N_SEG, -1)
            for pi, probe in enumerate(p21.PROBES):
                h[:, first[li] + idx[0]:first[li] + idx[-1] + 1, :, pi] = np.matmul(lead(probe, o), unit).reshape(idx.size, n_z, 4, n_f).transpose(3, 0, 2, 1)
        for m, w in montages.items():
            out["shared", o, m] = np.zeros((n_p, w.shape[0], n_f))
        for fi, f in enumerate(p20.FREQS):
            gain = amp * np.exp(-2j * np.pi * f * delay / 1000.0) / (1.0 - np.exp(-1.0 / tau - 2j * np.pi * f / 1000.0))
            a = sparse.csr_matrix((gain, (pre, post * 4 + cls)), shape=(sp["n_total"], 4 * n_e))
            phi = (a @ h[fi].reshape(4 * n_e, -1)).reshape(-1, n_p, n_z)
            for m, w in montages.items():
                d = phi @ w.T
                out["shared", o, m][:, :, fi] = np.einsum("j,jpc->pc", hz, d.real**2 + d.imag**2)
    return out


def observe(sp, q, seed, rates=None):
    """Scores and maps of every source of power; `rates` adds the two kinds of uncoupled input (base only)."""
    found, maps, geo = {}, {}, p22.geometry(sp, seed)
    for name in MEDIA:
        with p28.medium(name):
            power = field_power(geo, q, p22.input_spectra(sp, rates, "base") if rates else None)
            if rates:
                power.update(shared_power(geo, sp, rates))
            for k, v in power.items():
                found["/".join((name, *k))] = scores(v)
                maps["/".join((name, *k))] = v.mean(axis=0).astype(np.float32)
    return found, maps


def circuits(seed):
    base, x, y = p24.build_base(seed)
    for arm in ("base", *CUTS):
        yield arm, p26.cut(base, p26.CUTS[arm])
    for arm in ("both_kept", "layer_lost"):
        yield arm, p24.rewire(base, x, y, seed, layer=p24.KEPT[arm][0], distance=p24.KEPT[arm][1])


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
        cur, rates, spikes = p21.simulate(sp, hz, seed, DT, duration_ms=2000 if smoke else 5000)
        found, maps = observe(sp, p21.taper_spectra(cur), seed, rates if arm == "base" else None)
        res["arms"][arm] = {"n_edges": int(sp["edge_pre"].size), "rates_hz": rates, "drive_hz": hz, "scores": found,
                            "spikes": {p: rhythm.count_spectrum(spikes[:, sl], DT).round(4).tolist() for p, sl in sp["pop_slices"].items()}}
        kept.update({f"{arm}/{k}": m for k, m in maps.items()})
        print(f"seed {seed} {arm} done", flush=True)
        del cur, spikes
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    assert tuple(res["arms"]) == ARMS
    res["code_sha256"] = p25.code_sha256()
    if smoke:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"seed{seed}_maps.npz", **kept)
    tmp = OUT_DIR / f"seed{seed}.tmp"
    tmp.write_text(json.dumps(res) + "\n", encoding="utf-8")
    tmp.rename(OUT_DIR / f"seed{seed}.json")


def analyse(runs):
    """Tables and verdicts W1 to W5 from the stored seeds."""
    ops, third, SINGLE = tuple(p20.OPERATORS), p30.slope(p30.TEMPLATE_DIFF) / 3, (*UNCOUPLED, "self")

    def vals(arm, view, o, k, src="network"):
        m, ref = view.split("/")
        return np.array([r["arms"][arm]["scores"][f"{m}/{src}/{o}/{ref}"][k] for r in runs])

    def tab(arm, src):
        return {v: {o: {k: p25.summary(vals(arm, v, o, k, src)) for k in KEYS} for o in ops} for v in VIEWS}

    def minus(a, b, sa="network", sb="network"):
        return {v: {o: {k: p25.summary(vals(a, v, o, k, sa) - vals(b, v, o, k, sb)) for k in KEYS} for o in ops} for v in VIEWS}

    def present(t, v):
        return "present" if all(t[v][o][k]["lo"] > 0 for o in ops for k in ("contrast", "slope")) else "not shown"

    def reading(c, v, k, limit):
        x, said = [c[v][o][k] for o in ops], []
        if min(q["lo"] for q in x) > 0 or max(q["hi"] for q in x) < 0:
            said.append("changed")
        if all(-limit < q["lo90"] and q["hi90"] < limit for q in x):
            said.append("within the limit")
        return " and ".join(said) or "not settled"

    def both(c, v):
        return {"contrast": reading(c, v, "contrast", p25.LIMIT), "slope": reading(c, v, "slope", p30.SLOPE_LIMIT)}

    def holm(tests):
        return dict(zip(tests, map(float, p22.holm(list(tests.values()))), strict=True))

    table = {f"{a}/{s}": tab(a, s) for a in ARMS for s in (*SOURCES, *(UNCOUPLED if a == "base" else ()))}
    change = {**{a: minus(a, "base") for a in CUTS}, "layer_lost": minus("layer_lost", "both_kept"), "both_kept": minus("both_kept", "base")}
    added = {s: minus("base", "base", "network", s) for s in (*UNCOUPLED, "self", "layers")}
    power = {a: np.array([np.mean(np.asarray(r["arms"][a]["spikes"]["M_E"])[rhythm.BAND]) for r in runs]) for a in ARMS}
    there = bool((power["base"] > p26.PRESENT).all())
    removed = {a: there and bool((power[a] <= np.minimum(0.2 * power["base"], p26.PRESENT)).all()) for a in CUTS}
    p_added = holm({f"{s}/{v}": added[s][v][ops[0]]["slope"]["p"] for s in SINGLE for v in VIEWS})
    p_tilt = holm({v: change["layer_lost"][v][ops[0]]["tilt"]["p"] for v in VIEWS})

    def tilt(v):
        x = [change["layer_lost"][v][o]["tilt"] for o in ops]
        return "steeper" if p_tilt[v] < 0.05 and min(q["lo"] for q in x) > 0 else "flatter" if p_tilt[v] < 0.05 and max(q["hi"] for q in x) < 0 else "not shown"

    verdict = {
        "rhythm": {"base": "present" if there else "not present", **{a: "removed" if removed[a] else "not removed" for a in CUTS}},
        "W1": {a: {v: {"difference": present(table[f"{a}/network"], v) if removed[a] and present(table["base/network"], v) == "present" else "not answered", **both(change[a], v)} for v in VIEWS} for a in CUTS},
        "W2": {s: {v: [present(table[f"base/{s}"], v), "small" if all(-third < table[f"base/{s}"][v][o]["slope"]["lo"] and table[f"base/{s}"][v][o]["slope"]["hi"] < third for o in ops) else "not small"] for v in VIEWS} for s in SINGLE},
        "W3": {s: {v: "added" if p_added[f"{s}/{v}"] < 0.05 and all(added[s][v][o]["slope"]["lo"] > 0 for o in ops) else "not shown" for v in VIEWS} for s in SINGLE},
        "W4": {v: {"difference": present(table["layer_lost/network"], v), **both(change["layer_lost"], v), "tilt": tilt(v)} for v in VIEWS},
        "W5": {v: present(table["base/layers"], v) for v in VIEWS},
        "base": {v: present(table["base/network"], v) for v in VIEWS}}
    return {"verdict": verdict, "template_slope": 3 * third, "p_holm_added": p_added, "p_holm_tilt": p_tilt, "power_20_28_hz": {a: p25.summary(x) for a, x in power.items()},
            "highest_10_30_hz": {a: {g: p25.summary([max(r["arms"][a]["spikes"][g][9:30]) for r in runs]) for g in runs[0]["arms"][a]["spikes"] if g.endswith("_E")} for a in ARMS}, "table": table,
            "change": change, "network_minus": added,
            **{k: {a: {g: float(np.mean([r["arms"][a][k][g] for r in runs])) for g in runs[0]["arms"][a][k]} for a in ARMS} for k in ("rates_hz", "drive_hz")}}


def collect():
    runs = [json.loads((OUT_DIR / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if {(r["jaxfne"], r["backend"]) for r in runs} != {p25.ENGINE} or len({r["code_sha256"] for r in runs}) != 1:
        raise SystemExit("the seeds were not run with the declared engine and one version of the code")
    out = analyse(runs)
    OUT_JSON.write_text(json.dumps({"study": "LANSA-P31-CorrelatedCurrents", "spec": "docs/programme/SPEC_LANSA_P31_CORRELATED_CURRENTS.md", "jaxfne": runs[0]["jaxfne"], "backend": runs[0]["backend"],
                                    "seeds": SEEDS, "step_ms": DT, "limit": p25.LIMIT, "slope_limit": p30.SLOPE_LIMIT, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]), "--smoke" in sys.argv)
    else:
        collect()
