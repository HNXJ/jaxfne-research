#!/usr/bin/env python3
"""Draw the five main figures of LANSA v6.2 from stored results. No simulation.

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
RAB, RGM = r"$r_{\alpha\beta}$", r"$r_{\gamma}$"
OPERATOR = {"lsa": "Line source", "point": "Softened point"}


def load(name: str) -> Any:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def label(ax: Any, letter: str, title: str) -> None:
    ax.set_title(title, fontsize=9, loc="left", pad=6)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")


def save(fig: Any, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=250)
    plt.close(fig)


def fig1(out: Path) -> None:
    raw = json.loads((ROOT / "docs/laminar_motif/data/lansa_lfp_Y.json").read_text(encoding="utf-8"))
    y = np.asarray(raw["Y"], float).reshape(21, 150, 11)
    z = np.asarray(raw["axes"]["bin_center_rel_L4"])
    q = load("lansa_p20_passive_geometry_v1.json")["Q5_Q7_empirical"]
    p21 = load("lansa_p21_corrected_depth_v1.json")["table"]["B"]["pia"]
    p8 = load("lansa_p8_scientific_closure_v1.json")["block1_nearfield_operators"]["arms"]["sigma_inf_raw"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), layout="constrained", width_ratios=[1, 1, 1.5])
    maps = [("A", "Mean of 11 areas", y.mean(axis=2)), ("B", "V1 alone", y[:, :, raw["axes"]["areas"].index("V1")])]
    for ax, (letter, title, m) in zip(axs, maps):
        im = ax.imshow(m[:, :100] / m[:, :100].max(axis=0), aspect="auto", extent=(0.5, 100.5, z[-1] + 0.025, z[0] - 0.025),
                       cmap="viridis", vmin=0.3, vmax=1)
        ax.set_xlim(4, 100)
        ax.axhline(0, color="w", lw=0.8, ls="--")
        ax.set_xlabel("Frequency (Hz)")
        label(ax, letter, title)
    axs[0].set_ylabel("Depth from layer 4\n(proportion of thickness)")
    fig.colorbar(im, ax=axs[1], label="Relative power")
    ax = axs[2]
    one = q["leave_one_area_out"]
    rows = [("One area vs. the other ten", [v["ssim_100"] for v in one.values()], GREY),
            ("V1 vs. the other ten", [one["V1"]["ssim_100"]], GREY),
            ("Template's depth profile\nat every frequency", [q["map_without_frequency_dependence"]["ssim_100"]], GREY),
            ("Best network, uncut,\nunrestricted wiring", [best_ssim(p8)], RED),
            ("Network, corrected", p21["network/lsa/pia"]["ssim_100"]["values"], RED),
            ("Uncoupled noise, corrected", p21["passive/lsa/pia"]["ssim_100"]["values"], BLUE)]
    for i, (_, v, c) in enumerate(rows):
        ax.barh(i, np.mean(v), color=c, alpha=0.45, height=0.65)
        if len(v) > 1:
            ax.plot(v, np.full(len(v), i), "o", ms=2.6, color=c)
        ax.text(max(v) + 0.02, i, f"{np.mean(v):.2f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("SSIM")
    label(ax, "C", "What a score means")
    save(fig, out, "fig1_motif_and_yardsticks.png")


def best_ssim(arm: Any) -> float:
    """Highest three-seed mean SSIM over the operators of one arm of the published geometry."""
    found: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            v = x.get("ssim_100")
            if isinstance(v, dict) and "mean" in v:
                found.append(float(v["mean"]))
            for w in x.values():
                walk(w)

    walk(arm)
    return max(found)


SETTINGS = [("Q1_p8_convention", "1.0\nuncut"), ("Q3_capped_T1.0", "1.0"), ("Q3_capped_T1.25", "1.25"),
            ("Q3_capped_T1.5", "1.5"), ("Q3_capped_T1.75", "1.75"), ("Q3_capped_T1.75_cables_scaled", "1.75\nscaled"),
            ("Q3_capped_T2.0", "2.0")]


def fig2(out: Path) -> None:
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
    save(fig, out, "fig2_uncoupled_noise_geometry.png")


SOURCES = [("network", "Network", RED), ("self", "Same currents,\nno pair term", GREEN), ("passive", "Uncoupled\nnoise", BLUE)]


def dots(ax: Any, x: float, s: Any, colour: str) -> None:
    v = np.asarray(s["values"])
    ax.plot(x + np.linspace(-0.12, 0.12, v.size), v, "o", ms=2.6, color=colour, alpha=0.5, mew=0)
    ax.errorbar(x + 0.22, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt="s", ms=3.5, color=colour, capsize=2, lw=1.1)


def fig3(out: Path) -> None:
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
    save(fig, out, "fig3_network_corrected_depth.png")


def fig4(out: Path) -> None:
    p8 = load("lansa_p8_scientific_closure_v1.json")["block4_paired_contrasts"]["ablations_minus_Baseline_O1_LSA"]
    names = [("M_flat", "Same dendrites in all layers"), ("PV_cross", "PV across layers"), ("K_flat_charge", "Same kinetics, fixed charge"),
             ("K_flat_peak", "Same kinetics, fixed peak"), ("Del_shuffled_strat", "Delays shuffled")]
    p19 = load("lansa_p19_mouse_allen_v1.json")
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.8), layout="constrained", width_ratios=[1.35, 1])
    ax = axs[0]
    ax.axvline(0, color="k", lw=0.7)
    for i, (key, _) in enumerate(names):
        c = p8[f"{key}_minus_Baseline"]["ssim_100"]
        ax.plot(c["ci95"], [i, i], color=BLUE, lw=1.4)
        ax.plot(c["per_seed_deltas"], [i] * 3, "o", ms=3, color=BLUE, alpha=0.5, mew=0)
        ax.plot(c["mean_delta"], i, "s", ms=5, color=BLUE)
    ax.set_yticks(range(len(names)), [n for _, n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Change in SSIM (3 seeds, 95% interval)")
    label(ax, "A", "One feature changed")
    ax = axs[1]
    ax.axhline(0, color="k", lw=0.7)
    for i, score in enumerate(("r_ab", "r_gm40", "ssim_100")):
        for d, src, colour in ((-0.17, p19["macaque_ref"], BLUE), (0.17, p19["summary"]["M1_Mouse_Baseline"], RED)):
            s = src[score]
            ax.bar(i + d, s["mean"], width=0.32, color=colour, alpha=0.45)
            ax.plot(i + d + np.linspace(-0.08, 0.08, 5), s["values"], "o", ms=2.6, color=colour, mew=0)
            ax.plot([i + d] * 2, s["ci95"], color=colour, lw=1.4)
    ax.set_xticks(range(3), [RAB, RGM, "SSIM"])
    ax.set_ylim(-0.85, 1.05)
    ax.set_ylabel("Score")
    ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=c, label=t) for c, t in ((BLUE, "Macaque counts"), (RED, "Mouse counts"))],
              frameon=False, fontsize=8, loc="upper right")
    label(ax, "B", "Cell counts changed")
    save(fig, out, "fig4_circuit_features.png")


def fig5(out: Path) -> None:
    th = load("lansa_p20_passive_geometry_v1.json")["Q5_Q7_empirical"]["theta"]
    net = load("lansa_p21_corrected_depth_v1.json")["table"]["B"]["pia"]
    fr = load("lansa_p19_mouse_allen_v1.json")["macaque_p17b_ref"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), layout="constrained", width_ratios=[1.5, 0.9, 1.2])
    ax = axs[0]
    areas = th["per_area"]
    ax.bar(range(len(areas)), list(areas.values()), color=GREY, alpha=0.6)
    ax.axhline(th["mean"], color="k", ls="--", lw=1)
    ax.set_xticks(range(len(areas)), list(areas), rotation=60, fontsize=7.5)
    ax.set_ylabel("Superficial theta contrast\n(log$_{10}$ units)")
    label(ax, "A", "Recordings, 11 areas")
    ax = axs[1]
    ax.axhline(0, color="k", lw=0.7)
    ax.axhline(th["mean"], color="k", ls="--", lw=1)
    for i, op in enumerate(OPERATOR):
        dots(ax, i, net[f"network/{op}/pia"]["d_theta"], RED)
    ax.set_xticks([0.1, 1.1], ["Line\nsource", "Softened\npoint"], fontsize=8)
    ax.set_xlim(-0.4, 1.6)
    label(ax, "B", "Corrected network")
    ax = axs[2]
    ax.axhline(0, color="k", lw=0.7)
    for i, op in enumerate(("LSA_Pia", "LSA_Unipolar", "Point_Pia")):
        for d, key, colour in ((-0.17, "theta_pv_sst_frac", BLUE), (0.17, "ab_pv_sst_frac", RED)):
            s = fr[op][key]
            ax.bar(i + d, s["mean"], width=0.32, color=colour, alpha=0.45)
            ax.plot(i + d + np.linspace(-0.08, 0.08, 5), s["values"], "o", ms=2.6, color=colour, mew=0)
            ax.plot([i + d] * 2, s["ci95"], color=colour, lw=1.4)
    ax.set_xticks(range(3), ["Line,\npial", "Line,\nno ref.", "Point,\npial"], fontsize=8)
    ax.set_ylabel("PV–SST cross-power fraction")
    ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=c, label=t) for c, t in ((BLUE, "theta"), (RED, "alpha/beta"))],
              frameon=False, fontsize=8, loc="lower center")
    label(ax, "C", "Uncut geometry")
    save(fig, out, "fig5_superficial_theta.png")


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "works" / "lansa" / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "lansa"})
    for draw in (fig1, fig2, fig3, fig4, fig5):
        draw(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
