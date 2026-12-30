"""Exploratory, after the P28 scores were seen: do the two bands of the network differ in depth, or does power of every frequency follow one depth profile?

From the stored maps of P27 and P28 (absolute power, mean over probes), for each circuit, medium and reference with a map:
  contrast  correlation over depth of (alpha/beta minus gamma relative profile) with the same difference of the template
  log_contrast, log_slope   the same with log10 of power, and the slope of the network's difference over depth
  cross     correlation of the gamma profile with the alpha/beta template (what a profile without band dependence would share)
  log_ratio log of the power of the six shallowest over the six deepest contacts, per band
Usage: python scripts/explore_lansa_p28_band_contrast.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p28_surface_and_effects as p28  # noqa: E402

p20, p25 = p28.p20, p28.p25
OUT = ROOT / "results" / "lansa_divergence" / "lansa_p28_band_contrast_exploratory_v1.json"


def profiles(power):
    """Relative power (each frequency divided by its maximum over depth), averaged over the band."""
    rel = power / power.max(axis=0)
    return rel[:, p20.AB].mean(axis=1), rel[:, p20.GM].mean(axis=1)


def log_difference(power):
    x = np.log10(power / power.max(axis=0))
    return x[:, p20.AB].mean(axis=1) - x[:, p20.GM].mean(axis=1)


def measures(power):
    t_ab, t_gm = (p20.PROTO[:, b].mean(axis=1) for b in (p20.AB, p20.GM))
    ab, gm = profiles(power)
    raw = [power[:, b].mean(axis=1) for b in (p20.AB, p20.GM)]
    log_ratio = [float(np.log(x[:6].mean() / x[-6:].mean())) for x in raw]
    diff = log_difference(power)
    return {"contrast": float(np.corrcoef(ab - gm, t_ab - t_gm)[0, 1]), "log_contrast": float(np.corrcoef(diff, log_difference(p20.PROTO))[0, 1]), "log_slope": float(np.polyfit(p20.CHANNELS, diff, 1)[0]), "cross": float(np.corrcoef(gm, t_ab)[0, 1]),
            "log_ratio_ab": log_ratio[0], "log_ratio_gm": log_ratio[1], "log_ratio_gm_minus_ab": log_ratio[1] - log_ratio[0]}


def main():
    t_ab, t_gm = (p20.PROTO[:, b].mean(axis=1) for b in (p20.AB, p20.GM))
    template = {"depth_with_alpha_beta": float(np.corrcoef(p20.CHANNELS, t_ab)[0, 1]), "depth_with_gamma": float(np.corrcoef(p20.CHANNELS, t_gm)[0, 1]),
                "alpha_beta_with_gamma": float(np.corrcoef(t_ab, t_gm)[0, 1]),
                "log_slope": float(np.polyfit(p20.CHANNELS, log_difference(p20.PROTO), 1)[0])}
    out = {}
    for name, module in {"P28": p28, "P27": p28.p27}.items():
        maps = [np.load(module.OUT_DIR / f"seed{s}_maps.npz") for s in module.SEEDS]
        views = [n for n in maps[0].files if "network/" in n]
        rows = {n: [measures(m[n].astype(np.float64)) for m in maps] for n in views}
        out[name] = {n: {k: p25.summary(np.array([r[k] for r in v])) for k in v[0]} for n, v in rows.items()}
        for n in views:  # paired change of the contrast; the control of the rewired circuit is both_kept
            arm, rest = n.split("/", 1)
            ref = f"{'both_kept' if arm == 'layer_lost' else 'base'}/{rest}"
            if arm not in ("base", "both_kept"):
                out[name][n]["contrast_change"] = p25.summary(np.array([x["contrast"] - y["contrast"] for x, y in zip(rows[n], rows[ref], strict=True)]))
    OUT.write_text(json.dumps({"study": "LANSA band contrast, exploratory, stored maps of P27 and P28", "seeds": {"P28": p28.SEEDS, "P27": p28.p27.SEEDS}, "template": template, **out}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(template))
    for series, table in out.items():
        for n, q in table.items():
            print(f"{series} {n:42s}", "  ".join(f"{k} {q[k]['mean']:.2f} [{q[k]['lo']:.2f},{q[k]['hi']:.2f}]" for k in ("contrast", "contrast_change", "log_contrast", "log_slope") if k in q))


if __name__ == "__main__":
    main()
