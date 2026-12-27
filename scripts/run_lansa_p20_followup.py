"""LANSA P20 follow-up after the outside review: where the pia lies, which cables matter, and how much one probe varies.

Exploratory: chosen after P20 was known, on the reviewer's findings, and without a closing rule. Same engine and rates as P20.
Usage: python scripts/run_lansa_p20_followup.py
"""
from __future__ import annotations

import json
import multiprocessing
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402

OUT = ROOT / "results" / "lansa_divergence" / "lansa_p20_followup_v1.json"
ARMS = {  # name: (pia, thickness mm, layers whose cables end at the pia, cable seed fixed as in P8)
    "published_fixed_cables": (-0.60, 1.0, "", True),
    "pia0.70_T1.0": (-0.70, 1.0, "SMD", False), "pia0.70_T1.75": (-0.70, 1.75, "SMD", False),
    "superficial_only_T1.0": (-0.60, 1.0, "S", False), "deep_only_T1.0": (-0.60, 1.0, "D", False),
}
RING = [(0.0, 0.0)] + [(0.30 * np.cos(a), 0.30 * np.sin(a)) for a in np.arange(6) * np.pi / 3]


def ended(geo, pia, thickness, layers):
    return {lay: {**g, "L": np.minimum(g["L"], (g["z"] - pia) * thickness)} if lay in layers else g for lay, g in geo.items()}


def one(job):
    counts, spectra, seed, (pia, thickness, layers, fixed) = job
    geo = ended(p20.draw_geometry(counts, seed, 20261215 if fixed or seed == 1 else 20261215 + seed), pia, thickness, layers)
    return {"/".join(k): p20.score(p) for k, p in p20.passive_maps(geo, spectra, thickness=thickness).items()}


def probes(job):
    counts, spectra, seed, thickness = job
    geo = ended(p20.draw_geometry(counts, seed, 20261215 + seed), -0.60, thickness, "SMD")
    maps = [p20.passive_maps({lay: {**g, "rho": np.hypot(g["x_mm"] - x, g["y_mm"] - y)} for lay, g in geo.items()}, spectra, thickness=thickness)
            for x, y in RING]
    out = {}
    for k in [("lsa", "pia"), ("point", "pia")]:
        out["/".join(k)] = {"single": [p20.score(m[k]) for m in maps],
                            "mean_of_seven": p20.score(np.mean([m[k] / m[k].max(axis=0, keepdims=True) for m in maps], axis=0))}
    return out


def main():
    sp = p20.build_p6_spec(sigma_xy_mm=0.20, seed=1)[0]
    rates = json.loads(p20.OUT_JSON.read_text(encoding="utf-8"))["Q0_control"]["rates_used_hz"]
    spectra, counts = p20.input_spectra(p20.in_degrees(sp), rates), sp["counts"]
    res = {"study": "LANSA-P20-Followup", "status": "exploratory, after the outside review of P20"}
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        for name, arm in ARMS.items():
            rows = pool.map(one, [(counts, spectra, s, arm) for s in range(1, 61)])
            res[name] = {k: p20.summarise([r[k] for r in rows]) for k in rows[0]}
            print(name, flush=True)
        for t in (1.0, 1.75):
            rows = pool.map(probes, [(counts, spectra, s, t) for s in range(1, 21)])
            res[f"probes_T{t}"] = {}
            for k in rows[0]:
                part = {"mean_of_seven": p20.summarise([r[k]["mean_of_seven"] for r in rows])}
                for m in ("r_ab", "r_gm40", "ssim_100"):
                    v = np.array([[x[m] for x in r[k]["single"]] for r in rows])  # [geometry, probe]
                    part[m] = {"sd_between_probes_of_one_geometry": float(np.sqrt(v.var(axis=1, ddof=1).mean())), "sd_all": float(v.std(ddof=1))}
                res[f"probes_T{t}"][k] = part
            print("probes", t, flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
