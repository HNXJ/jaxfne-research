"""Exploratory, after the P30 scores were seen: does the difference between the bands need the network's own 25 Hz rhythm, and does uncoupled noise have it?

From the stored maps of P26 (three circuits, pial reference) and P25 (uncoupled noise at the rates of the network, mean of eight seeds). These maps hold relative power averaged over probes, so the scores
differ slightly from those of P30, which take the logarithm for each probe. `no_band` leaves out 20 to 28 Hz.
Usage: python scripts/explore_lansa_p26_band_contrast.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p26_rhythm_removed as p26  # noqa: E402

p20, p25 = p26.p20, p26.p25
RES = ROOT / "results" / "lansa_divergence"
OUT = RES / "lansa_p26_band_contrast_exploratory_v1.json"
BANDS = {"all": p20.AB, "no_band": p20.AB & ~((p20.FREQS >= 20) & (p20.FREQS <= 28)), "only_band": p20.AB & (p20.FREQS >= 20) & (p20.FREQS <= 28)}


def difference(m, ab):
    x = np.log10(np.asarray(m, float))
    return x[:, ab].mean(axis=1) - x[:, p20.GM].mean(axis=1)


def measures(m):
    out = {}
    for name, ab in BANDS.items():
        d = difference(m, ab)
        out[f"contrast_{name}"] = float(np.corrcoef(d, difference(p20.PROTO, ab))[0, 1])
        out[f"slope_{name}"] = float(np.polyfit(p20.CHANNELS, d, 1)[0])
    return out


def main():
    maps = [np.load(p26.OUT_DIR / f"seed{s}_maps.npz") for s in p26.SEEDS]
    rows = {k: [measures(m[k]) for m in maps] for k in maps[0].files}
    out = {k: {n: p25.summary(np.array([r[n] for r in v])) for n in v[0]} for k, v in rows.items()}
    for k in rows:
        arm, rest = k.split("/", 1)
        if arm != "base":
            out[k]["change"] = {n: p25.summary(np.array([a[n] - b[n] for a, b in zip(rows[k], rows[f"base/{rest}"], strict=True)])) for n in rows[k][0]}
    noise = np.load(RES / "lansa_p25_maps_v1.npz")
    out["mean_maps_p25"] = {k: measures(noise[k]) for k in noise.files}
    template = {n: float(np.polyfit(p20.CHANNELS, difference(p20.PROTO, ab), 1)[0]) for n, ab in BANDS.items()}
    OUT.write_text(json.dumps({"study": "LANSA band contrast without the 25 Hz rhythm, exploratory, stored maps of P26 and P25", "seeds": p26.SEEDS, "template_slope": template, **out}, indent=1) + "\n", encoding="utf-8")
    f = lambda q: f"{q['mean']:.2f} [{q['lo']:.2f},{q['hi']:.2f}]"
    print("template", template)
    for k in rows:
        print(k, *(f"{n} {f(out[k][n])}" for n in rows[k][0]))
        if "change" in out[k]:
            print("   change", *(f"{n} {f(q)}" for n, q in out[k]["change"].items()))
    for k, v in out["mean_maps_p25"].items():
        print(k, {n: round(x, 2) for n, x in v.items()})


if __name__ == "__main__":
    main()
