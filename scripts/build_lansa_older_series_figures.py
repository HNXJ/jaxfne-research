#!/usr/bin/env python3
"""Redraw LANSA main figures 1 to 12 and Figure S1 from stored results. No simulation.

    python scripts/build_lansa_older_series_figures.py [OUT_DIR]
    # default works/lansa/paper/supplement_figures

``figAnn`` is main-text figure nn. Main-text Figure 1 was frozen before the P5 result file
was rewritten, so its values are read from the committed version of that file
(``FIG1_COMMIT``); every other panel reads the files in the working tree.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "lansa_divergence"
TEMPLATE = ROOT / "docs" / "laminar_motif" / "data" / "lansa_lfp_Y.json"
P5 = "lansa_p5_seven_figure_programme_v1.json"
P8 = "lansa_p8_scientific_closure_v1.json"
P9 = "lansa_campbell_anatomy_robustness_v1.json"
P17B = "lansa_p17b_phase_dipole_n5_v1.json"
P17C = "lansa_p17c_causal_ablation_v1.json"
P19 = "lansa_p19_mouse_allen_v1.json"
FIG1_COMMIT = "d8521b345b0ad91a7fc6712742a1c494408812a0"

WIDTH, DPI = 7.6, 250
SMALL = 7.2  # smallest type on the 7.6 in canvas; 6.6 pt when printed 7 in wide

BLUE, RED, GREY, GREEN = "#2b6ca3", "#c8432b", "#7a7a7a", "#2f8f5b"  # alpha/beta, gamma, reference, SSIM
THETA, HIGH_BETA = "#7b4b94", "#b8860b"
CELL = {"E": "#222222", "PV": "#e08214", "SST": "#1b9e9e", "VIP": "#cc6699"}
MACAQUE, MOUSE, MOUSE_UNRESTRICTED = "#222222", "#8c510a", "#d8b365"
CORNERS = ("#4477aa", "#66ccee", "#228833", "#ccbb44", "#ee6677", "#aa3377", "#aaaaaa", "#222222")
LAYERS = ("S", "M", "D")
AB, G40, G50 = "r(\u03b1\u03b2)", "r(\u03b340)", "r(\u03b350)"
DEPTH_MM = "Depth from L4 (mm)"
DEPTH_PROP = "Depth from L4 (proportion of thickness)"

STYLE = {
    "font.size": 8.0, "axes.titlesize": 8.0, "axes.labelsize": 8.0, "figure.labelsize": 8.0,
    "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.linewidth": 0.6, "svg.hashsalt": "lansa",
}


def load(name: str) -> Any:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_figure1() -> Any:
    """The committed P5 result that main-text Figure 1 was drawn from."""
    spec = f"{FIG1_COMMIT}:{(RES / P5).relative_to(ROOT).as_posix()}"
    out = subprocess.run(["git", "-C", str(ROOT), "show", spec], check=True, capture_output=True)
    return json.loads(out.stdout)


def template() -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Empirical maps [depth, frequency, area], area names, frequencies, depths."""
    d = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    ax = d["axes"]
    return (np.asarray(d["Y"], dtype=float), list(ax["areas"]), np.asarray(ax["freq_hz"], dtype=float),
            np.asarray(ax["bin_center_rel_L4"], dtype=float))


def colnorm(power: Any, mask: Any = slice(None)) -> np.ndarray:
    """Divide each frequency column by its maximum over depth."""
    sub = np.maximum(np.asarray(power, dtype=float)[:, mask], 0.0)
    return sub / np.maximum(sub.max(axis=0, keepdims=True), 1e-30)


def mean_sem(values: Any) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def signed(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}".replace("-", "\u2212")


def num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace("-", "\u2212")


def label(ax: Any, letter: str, title: str, size: float | None = None) -> None:
    ax.set_title(title, loc="left", pad=4, fontsize=size)
    if letter:
        put = ax.text2D if hasattr(ax, "text2D") else ax.text
        lift = 4 + 1.2 * (size or 8.0) * title.count("\n")
        put(0, 1, letter, transform=ax.transAxes + matplotlib.transforms.ScaledTranslation(
            -5 / 72, lift / 72, ax.figure.dpi_scale_trans), fontsize=10.5, fontweight="bold",
            ha="right", va="bottom")


def depth_map(ax: Any, values: Any, freqs: np.ndarray, depths: np.ndarray) -> Any:
    return ax.imshow(np.asarray(values, dtype=float), aspect="auto", origin="upper", cmap="viridis",
                     vmin=0.0, vmax=1.0, interpolation="nearest",
                     extent=[freqs[0] - 0.5, freqs[-1] + 0.5, depths[-1] + 0.025, depths[0] - 0.025])


def power_bar(fig: Any, image: Any, axes: Any, **kw: Any) -> None:
    fig.colorbar(image, ax=axes, **kw).set_label("relative power")


def seed_dots(ax: Any, x: float, values: Any, width: float = 0.08, colour: str = "white", ms: float = 2.6,
              horizontal: bool = False) -> None:
    """One dot per seed."""
    v = np.asarray(values, dtype=float)
    at = x + np.linspace(-width, width, v.size)
    xy = (v, at) if horizontal else (at, v)
    ax.plot(*xy, "o", ms=ms, mfc=colour, mec="black", mew=0.55, zorder=5, ls="")


def seed_bar(ax: Any, x: float, values: Any, width: float, colour: str, **kw: Any) -> None:
    """Mean bar, SEM whisker and one dot per seed."""
    m, se = mean_sem(values)
    ax.bar(x, m, width, yerr=se, capsize=2, color=colour, error_kw={"lw": 0.9}, **kw)
    seed_dots(ax, x, values, width=0.3 * width)


def plain_log(axis: Any) -> None:
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def swatch(colour: str, text: str, **kw: Any) -> Any:
    return matplotlib.patches.Patch(facecolor=colour, label=text, **kw)


# ----------------------------------------------------------------------------- figure 1
def fig01() -> Any:
    d = load_figure1()
    me, base = d["module_e_spatial_toy_model"], d["module_a_rate_matched_baseline"]["lfp_summary"]["pia_m0.70"]
    freqs, depths = np.asarray(d["freqs_hz"]), np.asarray(d["channels_mm"])
    Y = template()[0].mean(axis=2)
    fig = plt.figure(figsize=(WIDTH, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 3)

    ax = fig.add_subplot(gs[0, 0], projection="3d")
    for cell in ("E", "PV", "SST"):
        xyz = [np.concatenate([me["coords_sample"][f"{lay}_{cell}"][k] for lay in LAYERS]) for k in "xyz"]
        ax.scatter(*xyz, s=4, c=CELL[cell], alpha=0.7, label=cell, depthshade=False, linewidths=0)
    ax.set_box_aspect(None, zoom=0.8)
    ax.set_xticks([-0.4, 0, 0.4])
    ax.set_yticks([-0.25, 0.25])
    ax.set_zticks([-0.4, 0, 0.4])
    ax.tick_params(pad=-3)
    ax.set_xlabel("x (mm)", labelpad=-4)
    ax.set_ylabel("y (mm)", labelpad=-3)
    ax.set_zlabel("z (mm)", labelpad=-7)
    ax.invert_zaxis()
    label(ax, "A", "Source positions (z: depth)")
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.02), handletextpad=0.1, columnspacing=0.6)

    def scores(s: Any) -> str:
        return f"{AB} {num(s['r_ab'])}, {G40} {num(s['r_gm40'])}\nSSIM {num(s['ssim_100'])}"

    c0 = me["analytical_campbell"]["rho_0"]
    mc = me["mc_convergence"]["T_60s"]
    panels = [(gs[0, 1], "B", f"Analytical, no correlation\n{scores(c0['scores'])}", c0["sl_map"]),
              (gs[0, 2], "C", f"Monte Carlo, 60 s\n{scores(mc['scores'])}", mc["sl_map"]),
              (gs[1, 0], "D", "Template: mean of 11 areas", colnorm(Y))]
    maps = []
    for spot, letter, title, values in panels:
        a = fig.add_subplot(spot)
        image = depth_map(a, values, freqs, depths)
        label(a, letter, title)
        a.set_xlabel("Frequency (Hz)")
        a.set_ylabel(DEPTH_PROP.replace(" (", "\n(") if letter == "D" else DEPTH_MM)
        maps.append(a)
    power_bar(fig, image, maps[1], fraction=0.07, pad=0.03)

    ax = fig.add_subplot(gs[1, 1])
    keys = ("T_2s", "T_5s", "T_20s", "T_60s")
    t = [me["mc_convergence"][k]["T_s"] for k in keys]
    for score, name, colour, mark in (("ssim_100", "SSIM", GREEN, "o"), ("r_gm40", G40, RED, "s")):
        ax.plot(t, [me["mc_convergence"][k]["scores"][score] for k in keys], f"{mark}-", color=colour, ms=4,
                label=name)
        ax.axhline(c0["scores"][score], color=colour, ls="--", lw=0.9)
    ax.plot([], [], color=GREY, ls="--", lw=0.9, label="analytical")
    ax.set_xscale("log")
    ax.set_xticks(t, [str(v) for v in t])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.1, 0.62)
    ax.set_xlabel("Simulated time (s)")
    ax.set_ylabel("Score against template (unitless)")
    label(ax, "E", "Monte Carlo over time")
    ax.legend(loc="lower right", labelspacing=0.2, borderaxespad=0.1)

    ax = fig.add_subplot(gs[1, 2])
    rho = ("rho_0", "rho_0.005", "rho_0.02", "rho_0.05")
    for dx, score, name, colour in ((-0.27, "r_ab", AB, BLUE), (0.0, "r_gm40", G40, RED),
                                    (0.27, "ssim_100", "SSIM", GREEN)):
        ax.bar(np.arange(4) + dx, [me["analytical_campbell"][k]["scores"][score] for k in rho], 0.27,
               color=colour, label=name)
        ax.bar(4.45 + dx, base[score]["mean"], 0.27, color=colour)
        seed_dots(ax, 4.45 + dx, base[score]["values"], ms=2.2)
    ax.axhline(0, color="k", lw=0.7)
    ax.axvline(3.6, color=GREY, lw=0.7, ls=":")
    ax.set_xticks([0, 1, 2, 3, 4.45], ["0", "0.005", "0.02", "0.05", "coupled"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_xlabel("Correlation (unitless); coupled network")
    ax.set_ylabel("Score against template (unitless)")
    ax.set_ylim(-0.75, 1.15)
    label(ax, "F", "Correlation and coupling")
    ax.legend(loc="upper center", ncols=3, handlelength=1.0, columnspacing=0.8)
    return fig


# ----------------------------------------------------------------------------- figure 2
def fig02() -> Any:
    ma_all = load(P5)["module_a_rate_matched_baseline"]
    delays = load(P5)["delay_stats_ms"]
    counts, names = ma_all["counts"], ma_all["pop_names"]
    fig = plt.figure(figsize=(WIDTH, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1.0], width_ratios=[0.85, 1.35])

    ax = fig.add_subplot(gs[0, 0])
    bottom = np.zeros(3)
    for cell, colour in CELL.items():
        v = np.array([counts[f"{lay}_{cell}"] for lay in LAYERS], dtype=float)
        ax.bar(range(3), v, 0.6, bottom=bottom, color=colour, label=cell)
        bottom += v
    ax.set_xticks(range(3), ["S (L2/3)", "M (L4)", "D (L5/6)"])
    ax.set_ylim(0, bottom.max() * 1.18)
    ax.set_ylabel(f"Neurons (of {int(bottom.sum()):,})")
    label(ax, "A", "Cell counts by layer")
    ax.legend(ncols=4, loc="upper center", handlelength=1.0, columnspacing=0.8, handletextpad=0.4)

    ax = fig.add_subplot(gs[0, 1])
    image = ax.imshow(np.asarray(ma_all["allen_prob_matrix"]), cmap="Greys", aspect="auto", vmin=0.0)
    ticks = [n.replace("_", " ") for n in names]
    ax.set_xticks(range(12), ticks, rotation=90)
    ax.set_yticks(range(12), ticks)
    ax.set_xlabel("Target population")
    ax.set_ylabel("Source population")
    for edge in (3.5, 7.5):
        ax.axhline(edge, color=GREY, lw=1.0)
        ax.axvline(edge, color=GREY, lw=1.0)
    label(ax, "B", "Connection probability before distance decay")
    fig.colorbar(image, ax=ax, fraction=0.05, pad=0.02).set_label("connection probability")

    t = ma_all["rate_targets_hz"]

    def rates(cell: str) -> str:
        return "/".join(f"{t[f'{lay}_{cell}']:g}" for lay in LAYERS)

    steps = [("Column", f"{int(bottom.sum()):,} neurons\nmacaque cell counts\nmouse V1 connectivity\n"
                        f"PV targets in own layer\ndelays {delays['min_ms']:.0f}\u2013{delays['max_ms']:.0f} ms\n"
                        "ephaptic coupling"),
             ("Rate matching", "target rates, S/M/D (Hz)\n" + "\n".join(f"{c} {rates(c)}" for c in CELL)),
             ("Cable LFP", "population currents\n32-segment cables\npial reference\nprobe angle 0\u201390\u00b0"),
             ("Analyses", "cell-type gain sweep\nlayer drive sweep\nperturbation growth\nuncoupled sources")]
    ax = fig.add_subplot(gs[1, :])
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")
    label(ax, "C", "From spikes to LFP and analysis")
    for i, (head, body) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i + 0.04, 0.03), 0.84, 0.92, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#f2f2f2", ec=GREY, lw=0.8))
        ax.text(i + 0.46, 0.87, head, ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text(i + 0.46, 0.73, body, ha="center", va="top", fontsize=SMALL, linespacing=1.25)
        if i < 3:
            ax.annotate("", xy=(i + 1.03, 0.5), xytext=(i + 0.89, 0.5),
                        arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "black"})
    return fig


# ----------------------------------------------------------------------------- figure 3
def fig03() -> Any:
    d = load(P5)
    ma = d["module_a_rate_matched_baseline"]
    freqs, depths = np.asarray(d["freqs_hz"]), np.asarray(d["channels_mm"])
    Y = template()[0].mean(axis=2)
    fig = plt.figure(figsize=(WIDTH, 8.4), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.05])

    ax = fig.add_subplot(gs[0, :2])
    y_off, yticks = 0, []
    for lay in ("D", "M", "S"):
        start = y_off
        for cell in ("VIP", "SST", "PV", "E"):
            r = ma["raster_seed0"][f"{lay}_{cell}"]
            ax.plot(np.asarray(r["t_ms"]) / 1000.0, np.asarray(r["cell"]) + y_off, ".", ms=1.4, mew=0,
                    color=CELL[cell])
            y_off += int(r["n_sampled"])
        yticks.append(0.5 * (start + y_off))
        if lay != "S":
            ax.axhline(y_off, color=GREY, ls="--", lw=0.7)
    ax.set_yticks(yticks, ["D", "M", "S"])
    ax.set_xlim(0, 2)
    ax.set_ylim(0, y_off * 1.12)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sampled cells, by layer")
    label(ax, "A", f"Spikes, one seed (CV of ISI, all seeds: {ma['irregularity']['cv_isi']['mean']:.2f})")
    ax.legend(handles=[swatch(c, n) for n, c in CELL.items()], ncols=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.02), handlelength=1.0)

    ax = fig.add_subplot(gs[0, 2:])
    names = ma["pop_names"]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [ma["rate_targets_hz"][n] for n in names], 0.4, color="#c4c4c4", label="target")
    ax.bar(x + 0.2, [ma["rates_hz"][n]["mean"] for n in names], 0.4, color="#555555", label="model mean")
    for i, n in enumerate(names):
        seed_dots(ax, i + 0.2, ma["rates_hz"][n]["values"], width=0.12, ms=2.2)
    ax.plot([], [], "o", ms=2.6, mfc="white", mec="black", mew=0.55, label="seed (n = 5)")
    ax.set_xticks(x, [n.replace("_", " ") for n in names], rotation=90)
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_ylim(0, 23)
    label(ax, "B", "Achieved and target rates")
    ax.legend(ncols=3, loc="upper center")

    ax = fig.add_subplot(gs[1, :2])
    f_sp = np.asarray(ma["freqs_sp"])
    styles = {"S": "-", "M": "--", "D": ":"}
    for cell in ("E", "PV", "SST"):
        for lay in LAYERS:
            ax.semilogy(f_sp, np.maximum(ma["psds_all_mean"][f"{lay}_{cell}"], 1e-6), color=CELL[cell],
                        ls=styles[lay], lw=0.9)
    ax.set_xlim(4, 150)
    ax.set_ylim(8e-4, 2e3)
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100])
    plain_log(ax.yaxis)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Rate spectrum (Hz\u00b2/Hz)")
    label(ax, "C", "Population spectra, mean of 5 seeds")
    hand = [swatch(CELL[c], c) for c in ("E", "PV", "SST")]
    hand += [plt.Line2D([], [], color="k", ls=styles[lay], label=f"layer {lay}") for lay in LAYERS]
    ax.legend(handles=hand, ncols=3, loc="upper right")

    ax = fig.add_subplot(gs[1, 2:])
    rws = np.asarray(ma["rws_ts_seed0"])
    t = np.arange(rws.shape[0]) / 1000.0
    for li, off in enumerate((8.0, 0.0, -8.0)):
        z = (rws[:, li] - rws[:, li].mean()) / max(float(rws[:, li].std()), 1e-12)
        ax.plot(t, np.clip(z, -3.5, 3.5) + off, color="black", lw=0.45)
    ax.set_yticks([8, 0, -8], list(LAYERS))
    ax.set_xlim(0, 2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Weighted sum (z score, offset)")
    label(ax, "D", "Reference weighted sum, one seed")

    sr = ma["rws_summary"]

    def cable(key: str) -> str:
        s = ma["lfp_summary"][key]
        return f"{AB} {num(s['r_ab']['mean'])}, {G40} {num(s['r_gm40']['mean'])}\nSSIM {num(s['ssim_100']['mean'])}"

    panels = [("E", f"Weighted sum\n{G40} {num(sr['r_gm40']['mean'])}, {G50} {num(sr['r_gm50']['mean'])}\n"
                    f"M {signed(sr['M_slope']['mean'])} (1/mm)", ma["rws_sl_map_mean"]),
              ("F", f"Cable LFP, pial ref.\n{cable('pia_m0.70')}", ma["lfp_pia_sl_map_mean"]),
              ("G", f"Cable LFP, guide tube\n{cable('guide_tube_m0.80')}", ma["lfp_gt_sl_map_mean"]),
              ("H", "Template: mean of\n11 areas (depth as\nproportion of thickness)", colnorm(Y))]
    axes = []
    for i, (letter, title, values) in enumerate(panels):
        a = fig.add_subplot(gs[2, i])
        image = depth_map(a, values, freqs, depths)
        label(a, letter, title)
        a.set_xlabel("Frequency (Hz)")
        if i == 0:
            a.set_ylabel(DEPTH_MM)
        else:
            a.tick_params(labelleft=False)
        axes.append(a)
    power_bar(fig, image, axes, fraction=0.025, pad=0.01)
    return fig


# ----------------------------------------------------------------------------- figure 4
GAINS = [f"E{e}_PV{p}_SST{s}" for e in (0.7, 1.3) for p in (0.7, 1.3) for s in (0.7, 1.3)]
DRIVES = [f"S{s}_M{m}_D{d}" for s in (0.6, 1.4) for m in (0.6, 1.4) for d in (0.6, 1.4)]


def gain_name(key: str) -> str:
    return ", ".join(f"{n} {v}" for n, v in zip(("E", "PV", "SST"), corner_values(key).split("/")))


def drive_name(key: str) -> str:
    return ", ".join(f"{n} {v}" for n, v in zip(LAYERS, corner_values(key).split("/")))


def corner_values(key: str) -> str:
    """'E0.7_PV1.3_SST0.7' -> '0.7/1.3/0.7'."""
    return "/".join(part.lstrip("EPVSTMD") for part in key.split("_"))


def fig04() -> Any:
    d = load(P5)
    angles, gains = d["module_b_angular_probe"]["angles"], d["module_c_celltype_2x2x2"]
    freqs, depths = np.asarray(d["freqs_hz"]), np.asarray(d["channels_mm"])
    fig = plt.figure(figsize=(WIDTH, 7.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.95])
    gs = top.add_gridspec(1, 4)
    gs2 = bottom.add_gridspec(2, 4)

    ax = top.add_subplot(gs[0, 0])
    rows = [angles[f"deg_{a}"] for a in (0, 15, 30, 45, 60, 75, 90)]
    ax.plot([r["angle_deg"] for r in rows], [r["scores"]["M_slope"] for r in rows], "o-", color="black", ms=3.5)
    ax.axhline(0, color=GREY, ls="--", lw=0.7)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlabel("Probe angle (degrees)")
    ax.set_ylabel("Depth slope M (1/mm)")
    label(ax, "A", "M by probe angle\n(one drawn geometry)", SMALL)

    axes = []
    for i, (letter, angle, word) in enumerate((("B", 0, "perpendicular"), ("C", 45, "oblique"),
                                               ("D", 90, "parallel"))):
        r = angles[f"deg_{angle}"]
        a = top.add_subplot(gs[0, i + 1])
        image = depth_map(a, r["lfp_sl_map"], freqs, depths)
        label(a, letter, f"Cable LFP, {angle}\u00b0\n({word})\nM {signed(r['scores']['M_slope'], 3)}\n"
                         f"{AB} {num(r['scores']['r_ab'])}", SMALL)
        a.set_xlabel("Frequency (Hz)")
        if i == 0:
            a.set_ylabel(DEPTH_MM)
        else:
            a.tick_params(labelleft=False)
        axes.append(a)

    power_bar(top, image, axes, fraction=0.04, pad=0.01)
    axes = []
    for i, key in enumerate(GAINS):
        c = gains[key]
        pia, proxy = c["lfp_summary"]["pia_m0.70"], c["rws_summary"]
        a = bottom.add_subplot(gs2[i // 4, i % 4])
        image = depth_map(a, c["rws_sl_map_mean"], freqs, depths)
        label(a, "", f"{gain_name(key)}\nproxy: M {signed(proxy['M_slope']['mean'])}, "
                     f"\u03b350 {num(proxy['r_gm50']['mean'])}\ncable: \u03b1\u03b2 {num(pia['r_ab']['mean'])}, "
                     f"\u03b340 {num(pia['r_gm40']['mean'])}", SMALL)
        if i // 4:
            a.set_xlabel("Frequency (Hz)")
        else:
            a.tick_params(labelbottom=False)
        if i % 4 == 0:
            a.set_ylabel(DEPTH_MM)
        else:
            a.tick_params(labelleft=False)
        axes.append(a)
    power_bar(bottom, image, axes, fraction=0.04, pad=0.01, shrink=0.7)
    return fig


# ----------------------------------------------------------------------------- figures 5 and 7
def perturbation(sweep: Any, keys: list[str], names: str, other: tuple[Any, list[str]] | None) -> Any:
    """Twin-run divergence, growth rate against slope, spike irregularity, trajectories or rate ranges."""
    fig = plt.figure(figsize=(WIDTH, 7.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.05])
    colour = dict(zip(keys, CORNERS))
    lam = {k: sweep[k]["lyapunov"]["lambda_ftle_per_s"] for k in keys}

    ax = fig.add_subplot(gs[0, :])
    for k in keys:
        ly = sweep[k]["lyapunov"]
        ax.plot(ly["t_rel_s"], ly["log_d_curve"], color=colour[k], lw=1.0,
                label=f"{corner_values(k)}  (\u03bb {signed(lam[k])})")
    ax.set_xlabel("Time after the pulse (s)")
    ax.set_ylabel("ln distance between twin runs\n(weighted sum, arbitrary units)")
    label(ax, "A", "Divergence after a current pulse, one twin pair per setting")
    ax.legend(title=f"{names}; \u03bb in 1/s", title_fontsize=SMALL, loc="center left", bbox_to_anchor=(1.0, 0.5))

    ax = fig.add_subplot(gs[1, 0])
    for k in keys:
        m = sweep[k]["rws_summary"]["M_slope"]
        mean, sem = mean_sem(m["values"])
        ax.errorbar(lam[k], mean, yerr=sem, fmt="o", ms=5, color=colour[k], capsize=2, lw=0.9)
    ax.axhline(0, color=GREY, lw=0.7, ls="--")
    ax.set_xlabel("Growth rate \u03bb (1/s), one twin pair")
    ax.set_ylabel("Depth slope M (1/mm)")
    label(ax, "B", "Growth rate and slope\n(M: mean \u00b1 SEM, 3 seeds)")

    ax = fig.add_subplot(gs[1, 1])
    if other is None:
        for k in (keys[0], keys[-1]):
            ly = sweep[k]["lyapunov"]
            ax.plot(ly["phase_rws_S_z"], ly["phase_rws_D_z"], lw=0.6, alpha=0.85, color=colour[k],
                    label=corner_values(k))
        ax.set_xlabel("Superficial weighted sum (z score)")
        ax.set_ylabel("Deep weighted sum (z score)")
        ax.set_ylim(-4.2, 5.0)
        label(ax, "D", "Superficial against deep\n(two settings, one run each)")
        ax.legend(ncols=2, loc="upper center")
    else:
        for x, (table, order) in enumerate((other, (sweep, keys))):
            values = [table[k]["lyapunov"]["lambda_ftle_per_s"] for k in order]
            ax.vlines(x, min(values), max(values), color=GREY, lw=1.0)
            for j, (v, c) in enumerate(zip(values, CORNERS)):
                ax.plot(x + np.linspace(-0.2, 0.2, 8)[j], v, "o", ms=4.5, color=c)
        ax.set_xticks([0, 1], ["gain sweep\n(intrinsic)", "drive sweep\n(extrinsic)"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel("Growth rate \u03bb (1/s)")
        label(ax, "D", "Range of growth rates\n(one dot per setting)")

    for i, (field, title, ylab) in enumerate((("cv_isi", "Spike interval variation", "CV of ISI (unitless)"),
                                              ("fano", "Spike count variation", "Fano factor, 50 ms (unitless)"))):
        ax = fig.add_subplot(gs[2, i])
        for x, k in enumerate(keys):
            values = sweep[k]["irregularity"][field]["values"]
            ax.hlines(sweep[k]["irregularity"][field]["mean"], x - 0.32, x + 0.32, color=colour[k], lw=1.4)
            seed_dots(ax, x, values, width=0.2, colour=colour[k], ms=3.2)
        ax.set_xticks(range(len(keys)), [corner_values(k) for k in keys], rotation=90)
        ax.set_xlabel(names)
        ax.set_ylabel(ylab)
        label(ax, "C" if i == 0 else "", f"{title}\n(3 seeds; line: mean)")
    return fig


def fig05() -> Any:
    return perturbation(load(P5)["module_c_celltype_2x2x2"], GAINS, "Gains E/PV/SST", None)


def fig07() -> Any:
    d = load(P5)
    return perturbation(d["module_d_drive_2x2x2"], DRIVES, "Drive S/M/D", (d["module_c_celltype_2x2x2"], GAINS))


# ----------------------------------------------------------------------------- figure 6
def drive_effects(table: Any, field: Any) -> list[np.ndarray]:
    """Per-seed main effect (drive 1.4 minus 0.6) of each layer's drive; seeds are shared across settings."""
    out = []
    for attr in ("drive_S", "drive_M", "drive_D"):
        hi = np.mean([field(v)["values"] for v in table.values() if v[attr] > 1.0], axis=0)
        lo = np.mean([field(v)["values"] for v in table.values() if v[attr] < 1.0], axis=0)
        out.append(hi - lo)
    return out


def fig06() -> Any:
    d = load(P5)
    table = d["module_d_drive_2x2x2"]
    freqs, depths = np.asarray(d["freqs_hz"]), np.asarray(d["channels_mm"])
    fig = plt.figure(figsize=(WIDTH, 9.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1.0])
    gs = top.add_gridspec(2, 4)
    gs2 = bottom.add_gridspec(2, 2)

    axes = []
    for i, key in enumerate(DRIVES):
        c = table[key]
        pia = c["lfp_summary"]["pia_m0.70"]
        a = top.add_subplot(gs[i // 4, i % 4])
        image = depth_map(a, c["rws_sl_map_mean"], freqs, depths)
        label(a, "", f"{drive_name(key)}\nproxy: M {signed(c['rws_summary']['M_slope']['mean'])}\n"
                     f"cable: \u03b1\u03b2 {num(pia['r_ab']['mean'])}, \u03b340 {num(pia['r_gm40']['mean'])}",
              SMALL)
        if i // 4:
            a.set_xlabel("Frequency (Hz)")
        else:
            a.tick_params(labelbottom=False)
        if i % 4 == 0:
            a.set_ylabel(DEPTH_MM)
        else:
            a.tick_params(labelleft=False)
        axes.append(a)
    power_bar(top, image, axes, fraction=0.04, pad=0.01, shrink=0.8)

    ax = bottom.add_subplot(gs2[0, :])
    for lay, colour, mark in (("S", "#111111", "o"), ("M", "#777777", "s"), ("D", "#bbbbbb", "^")):
        x = np.arange(len(DRIVES))
        rates = [table[k]["rates_hz"][f"{lay}_E"] for k in DRIVES]
        ax.plot(x, [r["mean"] for r in rates], "-", color=colour, lw=1.0)
        for xi, r in zip(x, rates):
            ax.plot(xi + np.linspace(-0.08, 0.08, len(r["values"])), r["values"], mark, ms=4, color=colour,
                    mec="black", mew=0.4)
        ax.plot([], [], mark + "-", color=colour, mec="black", mew=0.4, ms=4, label=f"layer {lay} E")
    ax.set_xticks(range(len(DRIVES)), [corner_values(k) for k in DRIVES])
    ax.set_xlabel("Drive S/M/D")
    ax.set_ylabel("E firing rate (Hz)")
    ax.set_ylim(0, 11.5)
    label(ax, "I", "Excitatory rates by layer (dots: 3 seeds; lines join means)")
    ax.legend(ncols=3, loc="upper center")

    effects = [("Slope M, weighted sum", "Change in M (1/mm)", "#222222",
                lambda v: v["rws_summary"]["M_slope"]),
               ("SSIM, cable LFP, pial ref.", "Change in SSIM", GREEN,
                lambda v: v["lfp_summary"]["pia_m0.70"]["ssim_100"])]
    for i, (title, ylab, colour, field) in enumerate(effects):
        ax = bottom.add_subplot(gs2[1, i])
        for x, values in enumerate(drive_effects(table, field)):
            seed_bar(ax, x, values, 0.55, colour)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(range(3), ["S drive", "M drive", "D drive"])
        ax.set_ylabel(ylab)
        label(ax, "J" if i == 0 else "", f"{title}: drive 1.4 minus 0.6\n(mean \u00b1 SEM, 3 seeds)")
    return fig


# ----------------------------------------------------------------------------- figure 8
def fig08() -> Any:
    d = load(P8)
    meta = d["meta"]
    all_f, depths = np.asarray(meta["freqs_hz"]), np.asarray(meta["channels_mm"])
    band = (all_f >= 4.0) & (all_f <= 100.0)
    freqs = all_f[band]
    fig = plt.figure(figsize=(WIDTH, 9.2), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.0, 1.85, 1.15])
    gs = top.add_gridspec(1, 4)
    gs2 = middle.add_gridspec(2, 2, height_ratios=[0.9, 0.95])

    arms, maps = d["block1_nearfield_operators"]["arms"], d["retained_spectral_maps_21xF"]

    def scored(arm: str, op: str) -> str:
        s = arms[arm][op]["scores_exact"]
        return (f"{AB} {num(s['r_ab']['mean'])}, {G40} {num(s['r_gm40']['mean'])}\n"
                f"SSIM {num(s['ssim_100']['mean'])}, crossing\nat {signed(s['z_cross_mm']['mean'])} mm")

    lsa, point = "O1_LSA_excl0.030", "O3_Point_r0_0.10"
    panels = [(f"Localized, line source\n{scored('Baseline', lsa)}", maps[f"Baseline__{lsa}"]),
              (f"Localized, point source\n{scored('Baseline', point)}", maps[f"Baseline__{point}"]),
              (f"Unrestricted, line source\n{scored('sigma_inf_raw', lsa)}", maps[f"sigma_inf_raw__{lsa}"]),
              ("Template: mean of\n11 areas (depth as\nproportion of thickness)", template()[0].mean(axis=2))]
    axes = []
    for i, (title, power) in enumerate(panels):
        a = top.add_subplot(gs[0, i])
        image = depth_map(a, colnorm(power, band), freqs, depths)
        a.axhline(0, color="white", ls="--", lw=0.7)
        label(a, "A" if i == 0 else "", title, SMALL)
        a.set_xlabel("Frequency (Hz)")
        if i == 0:
            a.set_ylabel(DEPTH_MM)
        else:
            a.tick_params(labelleft=False)
        axes.append(a)
    power_bar(top, image, axes, fraction=0.04, pad=0.01)

    sweep = d["block3_indegree_weight_sweep"]
    laws = [("w_const", "constant weight", "#111111", "o", "-"), ("w_invK", "weight \u221d 1/K", "#777777", "s", "--"),
            ("w_invSqrtK", "weight \u221d 1/\u221aK", "#aaaaaa", "^", "-.")]
    specs = [("pr", 1.0, "Participation ratio (modes)", "Gamma modes of the currents"),
             ("lfp_frac_m1", 100.0, "First-mode share of power (%)", "Gamma LFP, line source")]
    for i, (field, scale, ylab, title) in enumerate(specs):
        ax = middle.add_subplot(gs2[0, i])
        for j, (key, name, colour, mark, ls) in enumerate(laws):
            cells = [sweep[f"mK{m}_{key}"]["modes_O1_LSA"]["gm"][field] for m in (1, 3, 9)]
            x = np.array([1, 3, 9]) + (j - 1) * 0.15
            ax.plot(x, [scale * c["mean"] for c in cells], marker=mark, ls=ls, color=colour, lw=1.2, ms=4.5,
                    label=name)
            for xi, c in zip(x, cells):
                ax.plot(np.full(len(c["values"]), xi), scale * np.asarray(c["values"]), "o", ms=2.4, mfc="white",
                        mec="black", mew=0.5, zorder=5)
        ax.set_xticks([1, 3, 9], ["1\u00d7", "3\u00d7", "9\u00d7"])
        ax.set_ylim(0, 12.5 if field == "pr" else 100)
        ax.set_xlabel("In-degree, multiple (K)")
        ax.set_ylabel(ylab)
        label(ax, "B" if i == 0 else "", f"{title}\n(dots: 3 seeds; lines: mean)")
        if i == 0:
            ax.legend(loc="upper right")

    b2 = d["block2_broadband_susceptibility"]
    ax = middle.add_subplot(gs2[1, :])
    for key, name, colour, ls in (("sigma_0.20_raw", "Localized", "#111111", "-"),
                                  ("sigma_inf_raw", "Unrestricted", GREY, "--")):
        r = b2[key]
        chi = np.asarray(r["chi_rate_mag_mean_3x3xF"], dtype=float)
        ax.plot(freqs, np.mean(chi[[0, 1, 2], [0, 1, 2]][:, band], axis=0), color=colour, ls=ls, lw=1.2,
                label=f"{name} (pooled SNR {r['pooled_min_snr']:.2f}, LFP cosine "
                      f"{num(r['linearity_check_half_vs_full_S_seed0']['cos_sim_lfp'])})")
    ax.axvspan(10, 30, color=BLUE, alpha=0.10, label="alpha/beta, 10\u201330 Hz")
    ax.axvspan(40, 100, color=RED, alpha=0.07, label="gamma, 40\u2013100 Hz")
    ax.set_xlim(4, 100)
    ax.set_ylim(0, 0.17)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Rate susceptibility (Hz/pA)\nmean of the 3 layers")
    label(ax, "C", "Rate response to 80 pA noise in the same layer, 2\u2013150 Hz (mean of 3 seeds)")
    ax.legend(ncols=2, loc="upper right")

    b4 = d["block4_paired_contrasts"]
    ab = b4["ablations_minus_Baseline_O1_LSA"]
    rows = [("Line \u2212 point source", b4["operators_Baseline"]["O1_LSA_minus_O3_Point_0.10"]),
            ("Disk average \u2212 line source", b4["operators_Baseline"]["O2_DiskLSA_minus_O1_LSA"]),
            ("Ephaptic 20\u00d7 \u2212 none", b4["ephaptic_alpha20_minus_alpha0"]["O1_LSA_excl0.030"]),
            ("Delays shuffled", ab["Del_shuffled_strat_minus_Baseline"]),
            ("Uniform kinetics, equal peak", ab["K_flat_peak_minus_Baseline"]),
            ("Uncoupled noise", ab["L0_passive_shot_minus_Baseline"]),
            ("Uniform kinetics, equal charge", ab["K_flat_charge_minus_Baseline"]),
            ("PV projections across layers", ab["PV_cross_minus_Baseline"]),
            ("Uniform morphology", ab["M_flat_minus_Baseline"])]
    ax = bottom.add_subplot()
    for y, (_, block) in enumerate(rows):
        s = block["ssim_100"]
        md, lo, hi = s["mean_delta"], s["ci95"][0], s["ci95"][1]
        ax.errorbar(md, y, xerr=[[md - lo], [hi - md]], fmt="s", ms=4.5, color=GREEN, capsize=2.5, lw=1.2)
        seed_dots(ax, y, s["per_seed_deltas"], width=0.2, horizontal=True, ms=2.6)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axhline(1.5, color=GREY, lw=0.8, ls="--")
    ax.set_xlim(-0.22, 0.17)
    ax.text(0.165, 0.5, "observation operator", ha="right", va="center", fontsize=SMALL, style="italic")
    ax.text(0.165, 5.5, "circuit, each minus the\nlocalized network\n(line source)", ha="right", va="center",
            fontsize=SMALL, style="italic")
    ax.set_xlabel("Paired difference in SSIM (unitless)")
    label(ax, "D", "Paired differences, 95% t intervals over 3 seeds (dots: seeds)")
    return fig


# ----------------------------------------------------------------------------- figure 9
CHANGES = [("A1a_Homog_LayerDensity", "Uniform laminar density"), ("A1b_Homog_AllCounts", "Uniform counts, all"),
           ("A2_Homog_Morphology", "Uniform morphology"), ("A3_Homog_Kinetics", "Uniform synaptic kinetics"),
           ("A4a_Homog_LayerRates", "Uniform rates across layers"), ("A4b_Uniform_AllRates", "Uniform rates, all"),
           ("A5_Swap_SD_Morphology", "S and D morphology swapped"), ("A6_Swap_SD_Density", "S and D density swapped")]


def crossover_region() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form bounds (Theorems T6, T7): time-constant ratio, lower and upper power ratio for 30 to 40 Hz."""
    ratio = np.linspace(0.15, 0.98, 300)
    tau_d, w_lo, w_hi = 15.0, 2 * np.pi * 0.030, 2 * np.pi * 0.040
    bound = [(1 + (w * ratio * tau_d) ** 2) / (1 + (w * tau_d) ** 2) for w in (w_hi, w_lo)]
    return ratio, bound[0], np.minimum(1.0, bound[1])


def fig09() -> Any:
    d = load(P9)
    part1, part2, part3 = (d["part1_interventions"], d["part2_uncertainty_sweep"], d["part3_cross_area_zero_fit"])
    fig = plt.figure(figsize=(WIDTH, 6.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1)
    axs = [top.subplots(1, 2), bottom.subplots(1, 2)]

    ax = axs[0][0]
    ratio, lo, hi = crossover_region()
    ax.fill_between(ratio, ratio ** 2, 1.0, color="#e3e3e3", label="crossover at some frequency")
    ax.fill_between(ratio, lo, hi, color="#8a8a8a", label="crossover at 30\u201340 Hz (deep 15 ms)")
    ax.plot(ratio, ratio ** 2, "k--", lw=1.0, label="power ratio = (time ratio)\u00b2")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlim(0.15, 0.98)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Time-constant ratio, S/D (unitless)")
    ax.set_ylabel("Low-frequency power ratio,\nS/D (unitless)")
    label(ax, "A", "Where two populations cross over")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), labelspacing=0.2)

    ax = axs[0][1]
    ax.barh(range(len(CHANGES)), [part1[k]["delta_ssim_100"] for k, _ in CHANGES], 0.62, color=GREEN)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(CHANGES)), [n for _, n in CHANGES])
    ax.invert_yaxis()
    ax.set_xlabel("Change in SSIM (unitless)")
    label(ax, "B", "One change at a time")

    ax = axs[1][0]
    pts = np.asarray(part2["draw_points"], dtype=float)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], cmap="cividis", s=10, linewidths=0)
    base = part1["Baseline_Campbell"]
    ax.plot(base["r_ab"], base["r_gm40"], "*", ms=12, mfc="white", mec="black", mew=0.9, ls="", label="unchanged")
    ax.axvline(0, color="k", ls="--", lw=0.7)
    ax.axhline(0, color="k", ls="--", lw=0.7)
    fig.colorbar(sc, ax=ax).set_label("SSIM")
    ax.set_xlabel(f"{AB}, 10\u201330 Hz (unitless)")
    ax.set_ylabel(f"{G40}, 40\u2013100 Hz (unitless)")
    share = 100 * part2["pass_fractions"]["r_ab_gt_0_and_r_gm40_gt_0"]
    label(ax, "C", f"{part2['n_draws']} parameter draws ({share:.1f}% with both > 0)")
    ax.legend(loc="lower left")

    ax = axs[1][1]
    areas = list(part3["areas"])
    x = np.arange(len(areas))
    for dx, key, name, colour in ((-0.27, "r_ab", AB, BLUE), (0.0, "r_gm40", G40, RED),
                                  (0.27, "ssim_100", "SSIM", GREEN)):
        ax.bar(x + dx, [part3["areas"][a][key] for a in areas], 0.27, color=colour, label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, areas, rotation=45)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("Score against that area (unitless)")
    label(ax, "D", "Nine areas from their cell counts")
    ax.legend(loc="upper center", ncols=3)
    return fig


# ----------------------------------------------------------------------------- figure 10
COMBOS = [("LSA_Pia", "line source,\npial ref."), ("LSA_Unipolar", "line source,\nno ref."),
          ("Point_Pia", "point source,\npial ref.")]
BANDS = [("theta", "theta\n4\u20138 Hz"), ("ab", "alpha/beta\n10\u201330 Hz"), ("high_beta", "high beta\n22\u201330 Hz")]


def fig10() -> Any:
    r0 = load(P17B)["summary"]["R0_Baseline"]
    fig = plt.figure(figsize=(WIDTH, 5.8), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    x3 = np.arange(3)

    ax = fig.add_subplot(gs[0, 0])
    for dx, band, name, colour in ((-0.19, "theta", "theta, 4\u20138 Hz", THETA),
                                   (0.19, "ab", "alpha/beta, 10\u201330 Hz", BLUE)):
        for x, (geom, _) in enumerate(COMBOS):
            s = r0["geometries"][geom][band]["pv_sst_pair_frac"]
            ax.bar(x + dx, s["mean"], 0.38, color=colour, label=name if x == 0 else None)
            ax.errorbar(x + dx, s["mean"], yerr=[[s["mean"] - s["ci95_lo"]], [s["ci95_hi"] - s["mean"]]],
                        fmt="none", ecolor="black", capsize=2.5, lw=0.9)
            seed_dots(ax, x + dx + 0.1, s["values"], width=0.05, ms=2.4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x3, [n for _, n in COMBOS])
    ax.set_ylim(-1.45, 0.62)
    ax.set_ylabel("PV\u2013SST share of superficial\npower (unitless)")
    label(ax, "A", "PV\u2013SST share: three operator and\nreference combinations (95% t, n = 5)")
    ax.legend(loc="lower center")

    ax = fig.add_subplot(gs[0, 1])
    for dx, key, name, colour in ((-0.19, "rec_sst_power_share", "SST (15 ms)", CELL["SST"]),
                                  (0.19, "rec_vip_power_share", "VIP (8 ms)", CELL["VIP"])):
        for x, (band, _) in enumerate(BANDS):
            values = r0["sst_vip_budget"][band][key]["values"]
            seed_bar(ax, x + dx, values, 0.38, colour, label=name if x == 0 else None)
    ax.set_xticks(x3, [n for _, n in BANDS])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Share of apical inhibitory power\nonto superficial E (unitless)")
    label(ax, "B", "SST and VIP shares\n(mean \u00b1 SEM, n = 5)")
    ax.legend(loc="upper center", ncols=2)

    ax = fig.add_subplot(gs[1, :])
    for dx, key, name, colour in ((-0.18, "spk_cos_PV_SST", "spiking", "#444444"),
                                  (0.18, "rec_cos_PV_SST", "reconstructed currents", "#bdbdbd")):
        for x, (band, _) in enumerate(BANDS):
            values = r0["sst_vip_budget"][band][key]["values"]
            seed_bar(ax, x + dx, values, 0.36, colour, label=name if x == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x3, [n for _, n in BANDS])
    ax.set_ylabel("PV\u2013SST phase cosine (unitless)")
    label(ax, "C", "Phase between PV and SST (mean \u00b1 SEM, dots: 5 seeds)")
    ax.legend(loc="upper left")
    return fig


# ----------------------------------------------------------------------------- figure 11
ARMS = [("I0_Baseline", "baseline"), ("I1_Uniform_PV_SST_Kinetics", "uniform kinetics,\nequal charge"),
        ("I2_No_SST_PV_Mutual", "no PV\u2013SST\ninhibition"), ("I3_No_VIP_Disinhib", "no VIP\ndisinhibition")]
CONTRASTS = [("C1_Kin_vs_Base", "uniform kinetics \u2212 baseline"),
             ("C2_NoMutInh_vs_Base", "no PV\u2013SST inhib. \u2212 baseline"),
             ("C3_NoVIP_vs_Base", "no VIP disinhib. \u2212 baseline"),
             ("C4_NoMutInh_vs_Kin", "no PV\u2013SST inhib.\n\u2212 uniform kinetics")]


def fig11() -> Any:
    d = load(P17C)
    arms, contrasts = d["arm_summary"], d["contrasts"]
    fig = plt.figure(figsize=(WIDTH, 5.9), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.25, 1.0])

    def pairs(ax: Any, series: list[tuple[str, str, str]]) -> None:
        for dx, (key, name, colour) in zip((-0.19, 0.19), series):
            for x, (arm, _) in enumerate(ARMS):
                seed_bar(ax, x + dx, arms[arm][key]["values"], 0.38, colour, label=name if x == 0 else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(ARMS)), [n for _, n in ARMS])

    ax = fig.add_subplot(gs[0, :])
    pairs(ax, [("pv_sst_pair_frac_theta", "theta, 4\u20138 Hz", THETA),
               ("pv_sst_pair_frac_ab", "alpha/beta, 10\u201330 Hz", BLUE)])
    ax.set_ylim(-1.6, 0.6)
    ax.set_ylabel("PV\u2013SST share of superficial\npower (unitless)")
    label(ax, "A", "PV\u2013SST share of power (mean \u00b1 SEM, dots: 5 seeds)")
    ax.legend(loc="lower left", ncols=2)

    ax = fig.add_subplot(gs[1, 0])
    pairs(ax, [("spk_cos_PV_SST_theta", "theta, 4\u20138 Hz", THETA),
               ("spk_cos_PV_SST_high_beta", "high beta, 22\u201330 Hz", HIGH_BETA)])
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(-0.45, 0.95)
    ax.set_ylabel("PV\u2013SST spiking phase\ncosine (unitless)")
    label(ax, "B", "Spiking phase (mean \u00b1 SEM, n = 5)")
    ax.legend(loc="upper center", ncols=2, columnspacing=0.8)

    ax = fig.add_subplot(gs[1, 1])
    for y, (key, _) in enumerate(CONTRASTS):
        s = contrasts[key]["pv_sst_pair_frac_theta"]
        ax.errorbar(s["mean"], y, xerr=[[s["mean"] - s["ci95_lo"]], [s["ci95_hi"] - s["mean"]]], fmt="s", ms=4.5,
                    color=THETA, capsize=2.5, lw=1.2)
    ax.axvline(0, color="k", ls=":", lw=0.9)
    ax.set_yticks(range(len(CONTRASTS)), [n for _, n in CONTRASTS])
    ax.set_ylim(len(CONTRASTS) - 0.5, -0.5)
    ax.set_xlabel("Difference in theta share (unitless)")
    label(ax, "C", "Paired differences\n(95% t intervals, n = 5)")
    return fig


# ----------------------------------------------------------------------------- figure 12
def layer_shares(counts: Any) -> tuple[np.ndarray, float]:
    totals = np.array([sum(counts[f"{lay}_{c}"] for c in CELL) for lay in LAYERS], dtype=float)
    return 100.0 * totals / totals.sum(), float(totals[0] / totals[2])


def fig12() -> Any:
    d = load(P19)
    macaque_counts = load(P5)["module_a_rate_matched_baseline"]["counts"]
    summary, ref = d["summary"], d["macaque_p17b_ref"]
    mouse = summary["M1_Mouse_Baseline"]
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 6.6), layout="constrained")
    x3 = np.arange(3)

    ax = axs[0, 0]
    for dx, name, counts, colour in ((-0.19, "macaque", macaque_counts, MACAQUE),
                                     (0.19, "mouse", d["mouse_counts"], MOUSE)):
        share, sd = layer_shares(counts)
        ax.bar(x3 + dx, share, 0.38, color=colour, label=f"{name} V1 (S/D {sd:.2f})")
    ax.set_xticks(x3, ["superficial\n(L2/3)", "middle\n(L4)", "deep\n(L5/6)"])
    ax.set_ylim(0, 55)
    ax.set_ylabel("Share of neurons (%)")
    label(ax, "A", "Neurons in each layer")
    ax.legend(loc="upper left")

    ax = axs[0, 1]
    series = [("macaque network", d["macaque_ref"], MACAQUE), ("mouse network", mouse, MOUSE),
              ("mouse, unrestricted", summary["M2_Mouse_Unrestricted"], MOUSE_UNRESTRICTED),
              ("mouse, no pair terms", summary["M0_Mouse_Passive"], "#b0b0b0")]
    for j, (name, table, colour) in enumerate(series):
        for x, metric in enumerate(("r_ab", "r_gm40", "ssim_100")):
            seed_bar(ax, x + (j - 1.5) * 0.21, table[metric]["values"], 0.21, colour,
                     label=name if x == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x3, [AB, G40, "SSIM"])
    ax.set_ylim(-0.75, 1.55)
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.set_ylabel("Score against template (unitless)")
    label(ax, "B", "Line source (mean \u00b1 SEM, n = 5)")
    ax.legend(loc="upper center", ncols=2, columnspacing=0.8)

    bands = [("theta_pv_sst_frac", "theta", THETA), ("ab_pv_sst_frac", "alpha/beta", BLUE)]
    ax = axs[1, 0]
    for j, (band, _, colour) in enumerate(bands):
        for x, (geom, _) in enumerate(COMBOS):
            at = x - 0.31 + 0.41 * j
            seed_bar(ax, at, ref[geom][band]["values"], 0.2, colour)
            seed_bar(ax, at + 0.2, mouse["geometries"][geom][band]["values"], 0.2, "white", edgecolor=colour,
                     hatch="////", linewidth=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x3, [n for _, n in COMBOS])
    ax.set_ylim(-1.45, 0.62)
    ax.set_ylabel("PV\u2013SST share of superficial\npower (unitless)")
    label(ax, "C", "PV\u2013SST share: three operator and\nreference combinations (n = 5)")
    hand = [swatch(c, f"{n}, macaque") for _, n, c in bands]
    hand += [swatch("white", f"{n}, mouse", edgecolor=c, hatch="////") for _, n, c in bands]
    ax.legend(handles=hand, loc="lower center", ncols=2, columnspacing=0.8)

    ax = axs[1, 1]
    bars = [(d["macaque_p17b_ref"]["LSA_Pia"]["theta_pv_sst_frac"], False),
            (d["macaque_p17c_ref"]["cut_pv_sst_theta_frac"], False),
            (mouse["geometries"]["LSA_Pia"]["theta_pv_sst_frac"], True),
            (summary["M3_Mouse_Cut_PV_SST"]["theta_pv_sst_frac"], True)]
    for x, (s, is_mouse) in enumerate(bars):
        style = {"edgecolor": THETA, "hatch": "////", "linewidth": 0.8} if is_mouse else {}
        seed_bar(ax, x, s["values"], 0.6, "white" if is_mouse else THETA, **style)
    ax.set_xticks(range(4), ["macaque\nbaseline", "macaque, no\nPV\u2013SST inh.", "mouse\nbaseline",
                             "mouse, no\nPV\u2013SST inh."], rotation=30)
    ax.set_ylabel("PV\u2013SST share of theta\npower (unitless)")
    label(ax, "D", "Theta share, line source, pial ref.\n(mean \u00b1 SEM, n = 5)")
    return fig


# ----------------------------------------------------------------------------- figure S1
def figS01() -> Any:
    Y, areas, freqs, depths = template()
    band = (freqs >= 4.0) & (freqs <= 100.0)
    fig, axs = plt.subplots(3, 4, figsize=(WIDTH, 5.8), sharex=True, sharey=True, layout="constrained")
    maps = [(a, Y[:, :, i]) for i, a in enumerate(areas)] + [("Mean of 11 areas", Y.mean(axis=2))]
    for ax, (name, power) in zip(axs.ravel(), maps):
        image = depth_map(ax, colnorm(power, band), freqs[band], depths)
        ax.axhline(0, color="white", ls="--", lw=0.7)
        ax.set_title(name, loc="left", pad=3)
    fig.supxlabel("Frequency (Hz)")
    fig.supylabel("Depth from L4 (proportion of cortical thickness)")
    power_bar(fig, image, axs, fraction=0.025, pad=0.01, shrink=0.85)
    return fig


FIGURES = (
    ("figA01_uncoupled_sources.png", fig01),
    ("figA02_column_architecture.png", fig02),
    ("figA03_spiking_to_lfp.png", fig03),
    ("figA04_probe_angle_gains.png", fig04),
    ("figA05_gain_perturbation.png", fig05),
    ("figA06_drive_maps.png", fig06),
    ("figA07_drive_perturbation.png", fig07),
    ("figA08_operators_connectivity_components.png", fig08),
    ("figA09_anatomy_robustness.png", fig09),
    ("figA10_pv_sst_interaction.png", fig10),
    ("figA11_inhibitory_perturbations.png", fig11),
    ("figA12_mouse_macaque_counts.png", fig12),
    ("figS01_empirical_11area_sl_maps.png", figS01),
)


def save(fig: Any, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else ROOT / "works" / "lansa" / "paper" / "supplement_figures"
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in FIGURES:
            save(draw(), out, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
