#!/usr/bin/env python3
"""Draw the validation figures 13 to 15 of LANSA v6.2 from stored results. No simulation.

    python scripts/build_lansa_v6_2_figures.py [OUT_DIR]     # default works/lansa/paper/figures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "lansa_divergence"
BLUE, RED, GREY, GREEN = "#2b6ca3", "#c8432b", "#7a7a7a", "#2f8f5b"
RAB, RGM = r"$r_{\alpha\beta}$", r"$r_{\gamma 40}$"
OPERATOR = {"lsa": "Line source", "point": "Softened point"}


def load(name: str) -> Any:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def label(ax: Any, letter: str, title: str) -> None:
    ax.set_title(title, fontsize=9, loc="left", pad=6)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")


def save(fig: Any, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=250)
    plt.close(fig)


SETTINGS = [("Q1_p8_convention", "1.0\nuncut"), ("Q3_capped_T1.0", "1.0"), ("Q3_capped_T1.25", "1.25"),
            ("Q3_capped_T1.5", "1.5"), ("Q3_capped_T1.75", "1.75"), ("Q3_capped_T1.75_cables_scaled", "1.75\nscaled"),
            ("Q3_capped_T2.0", "2.0")]


def fig13(out: Path) -> None:
    p = load("lansa_p20_passive_geometry_v1.json")
    cols = [("lsa/pia", "Line source, pial reference"), ("point/pia", "Softened point, pial reference"),
            ("point/none", "Softened point, no reference")]
    fig, axs = plt.subplots(2, 3, figsize=(7.6, 4.5), sharex=True, sharey=True, layout="constrained")
    rng = np.random.default_rng(0)
    for i, (score, name, colour) in enumerate([("r_ab", RAB, BLUE), ("r_gm40", RGM, RED)]):
        for j, (view, title) in enumerate(cols):
            ax = axs[i, j]
            ax.axhline(0, color="k", lw=0.7)
            ax.axvline(0.5, color=GREY, lw=0.7, ls=":")
            for k, (key, _) in enumerate(SETTINGS):
                s = p[key][view][score]
                v = np.asarray(s["values"])
                ax.plot(k + rng.uniform(-0.2, 0.2, v.size), v, "o", ms=2, color=colour, alpha=0.35, mew=0)
                ax.plot([k - 0.3, k + 0.3], [s["median"]] * 2, color="k", lw=1.6)
                ax.text(k, 1.06, f"{100 * s['share_positive']:.0f}%", ha="center", fontsize=6.5)
            ax.set_ylim(-1, 1.2)
            label(ax, "ABCDEF"[3 * i + j], title if i == 0 else "")
            if j == 0:
                ax.set_ylabel(f"{name} with the template")
            if i:
                ax.set_xticks(range(len(SETTINGS)), [t for _, t in SETTINGS], fontsize=7)
    fig.supxlabel("Cortical thickness (mm). Right of the dotted line, dendrites end at the pia", fontsize=8.5)
    save(fig, out, "fig13_v6_2_uncoupled_noise_geometry.png")


SOURCES = [("network", "Network", RED), ("self", "Same currents,\nno pair term", GREEN), ("passive", "Uncoupled\nnoise", BLUE)]


def dots(ax: Any, x: float, s: Any, colour: str) -> None:
    v = np.asarray(s["values"])
    ax.plot(x + np.linspace(-0.12, 0.12, v.size), v, "o", ms=2.6, color=colour, alpha=0.5, mew=0)
    ax.errorbar(x + 0.22, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt="s", ms=3.5, color=colour, capsize=2, lw=1.1)


def fig14(out: Path) -> None:
    t = load("lansa_p21_corrected_depth_v1.json")["table"]["B"]["pia"]
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.9), layout="constrained")
    panels = [("r_ab", RAB, "Alpha/beta profile"), ("r_gm40", RGM, "Gamma profile"),
              ("ssim_100", "SSIM", "Map, 11-area template"), ("ssim_V1", "SSIM", "Map, V1 alone")]
    for ax, letter, (score, name, title) in zip(axs, "ABCD", panels):
        ax.axhline(0, color="k", lw=0.7)
        for i, op in enumerate(OPERATOR):
            for j, (src, text, colour) in enumerate(SOURCES):
                dots(ax, 4 * i + j, t[f"{src}/{op}/pia"][score], colour)
        ax.set_xticks([1, 5], ["Line\nsource", "Softened\npoint"], fontsize=8)
        ax.set_ylabel(name)
        label(ax, letter, title)
    hand = [plt.Line2D([], [], marker="s", ls="", color=c, label=s.replace("\n", " ")) for _, s, c in SOURCES]
    fig.legend(handles=hand, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, out, "fig14_v6_2_network_corrected_depth.png")


CHANGED = [("same_dendrites", "Uniform morphology"), ("one_type", "Inhibitory types alike"), ("density_flat", "Uniform cell density"),
           ("mouse", "Mouse cell counts"), ("kinetics_charge", "Equal kinetics (charge)"), ("kinetics_peak", "Equal kinetics (peak)"),
           ("pv_across", "PV cells across layers"), ("delays_shuffled", "Delays shuffled"), ("no_pv_sst", "No PV\u2013SST inhibition")]


def fig15(out: Path) -> None:
    d = load("lansa_p22_corrected_circuit_v1.json")
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.0), sharey=True, layout="constrained")
    for ax, score, name, letter in zip(axs, ("r_ab", "r_gm40"), (RAB, RGM), "AB"):
        ax.axvline(0, color="k", lw=0.7)
        for y, (arm, _) in enumerate(CHANGED):
            for dy, op, colour in ((-0.18, "lsa", RED), (0.18, "point", BLUE)):
                c = d["change_from_base"][arm]["pia"][f"network/{op}/pia"][score]
                ax.plot(c["values"], np.full(len(c["values"]), y + dy), "o", ms=2.4, color=colour, alpha=0.4, mew=0)
                ax.errorbar(c["mean"], y + dy, xerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], fmt="s", ms=3.5, color=colour, capsize=2, lw=1.1)
        base = [d["table"]["base"]["pia"][f"network/{op}/pia"][score]["mean"] for op in OPERATOR]
        ax.set_xlabel(f"Change in {name}")
        label(ax, letter, f"{name}, unchanged network: {base[0]:.2f}, {base[1]:.2f}")
    axs[0].set_yticks(range(len(CHANGED)), [n for _, n in CHANGED], fontsize=8)
    axs[0].invert_yaxis()
    hand = [plt.Line2D([], [], marker="s", ls="", color=c, label=s) for c, s in zip((RED, BLUE), OPERATOR.values())]
    fig.legend(handles=hand, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, out, "fig15_v6_2_components.png")


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "works" / "lansa" / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "lansa"})
    for draw in (fig13, fig14, fig15):
        draw(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
