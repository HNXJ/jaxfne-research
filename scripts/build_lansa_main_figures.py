#!/usr/bin/env python3
"""Draw the main LANSA figures on the 1.75 mm column from stored results. No simulation.

    python scripts/build_lansa_main_figures.py [OUT_DIR] [name ...]     # default works/lansa/paper/figures, all

The uncoupled-noise and component figures come from build_lansa_v6_2_figures.py.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from build_lansa_v6_2_figures import BLUE, GREEN, GREY, OPERATOR, RAB, RED, RES, RGM, SOURCES, dots, label, load, plt, save  # noqa: E402

LAYERS = {"S": "Superficial", "M": "Middle", "D": "Deep"}
TYPES = {"E": GREY, "PV": RED, "SST": BLUE, "VIP": GREEN}
OPS = {"lsa": RED, "point": BLUE}
THICK = 1.75
BORDERS = (-0.175, 0.175)


def operators_key(fig: Any) -> None:
    hand = [plt.Line2D([], [], marker="s", ls="", color=OPS[o], label=n) for o, n in OPERATOR.items()]
    fig.legend(handles=hand, loc="outside lower center", ncols=2, frameon=False, fontsize=8)


def fig1(out: Path) -> None:
    import run_lansa_p22_corrected_circuit as p22
    from jomission.laminar import emergence_adex as em

    sp = p22.build("base", 1101)
    geo = p22.geometry(sp, 1101)
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.6), layout="constrained")
    ax, rng = axs[0, 0], np.random.default_rng(1)
    for lay, colour in zip(LAYERS, ("#8c6bb1", "#d08c2f", "#3b7a78")):
        g = geo[lay]
        for i in rng.choice(g["z"].size, 45, replace=False):
            z0 = g["z"][i] * THICK
            ax.plot([g["x_mm"][i]] * 2, [z0, z0 - min(g["L"][i], z0 + 0.60 * THICK)], color=colour, lw=0.6, alpha=0.6)
            ax.plot(g["x_mm"][i], z0, "o", ms=2.6, color=colour, mew=0)
        ax.text(0.86, THICK * float(np.mean(g["z"])), LAYERS[lay], color=colour, fontsize=8, va="center")
    ax.axhline(-0.60 * THICK, color="k", lw=1)
    ax.text(-0.8, -0.60 * THICK - 0.03, "pia", fontsize=8, va="bottom")
    ax.plot([0, 0], [-0.60 * THICK, 0.40 * THICK], color="k", lw=1, ls="--")
    ax.set(xlim=(-0.85, 1.35), ylim=(0.40 * THICK, -0.66 * THICK), xlabel="Horizontal position (mm)", ylabel="Depth from the middle of L4 (mm)", xticks=[-0.8, -0.4, 0, 0.4, 0.8])
    label(ax, "A", "Excitatory cells and cables")

    ax = axs[0, 1]
    for k, (ct, colour) in enumerate(TYPES.items()):
        n = [cells(sp)[(lay, ct)] for lay in LAYERS]
        bars = ax.barh(np.arange(3) + 0.2 * (k - 1.5), n, 0.18, color=colour, label=ct)
        ax.bar_label(bars, fontsize=7, padding=2)
    ax.set_yticks(range(3), LAYERS.values())
    ax.invert_yaxis()
    ax.set(xscale="log", xlim=(3, 5000), xlabel="Number of cells")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncols=4, columnspacing=1.0, handlelength=1.0)
    label(ax, "B", "Cells per layer and type")

    pops = [f"{lay}_{ct}" for lay in LAYERS for ct in TYPES]
    prob = connection_probabilities()
    ax = axs[1, 0]
    im = ax.imshow(prob, cmap="viridis", vmin=0, vmax=0.55)
    for i, pre in enumerate(pops):
        for j, post in enumerate(pops):
            if pre[2:] == "PV" and pre[0] != post[0]:
                ax.plot(j, i, "x", ms=4, color="w", mew=0.9)
    names = [p.replace("_", " ") for p in pops]
    ax.set_xticks(range(12), names, rotation=90, fontsize=7)
    ax.set_yticks(range(12), names, fontsize=7)
    ax.set(xlabel="To", ylabel="From")
    ax.spines[["top", "right"]].set_visible(True)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Connection probability")
    label(ax, "C", "Wiring before the decay with distance")

    ax = axs[1, 1]
    runs = [load(f"p22/seed{s}.json")["arms"]["base"]["rates_hz"] for s in p22.SEEDS]
    for i, pop in enumerate(pops):
        lay, ct = pop.split("_")
        ax.plot([i - 0.35, i + 0.35], [em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)]] * 2, color="k", lw=1.4)
        ax.plot(i + np.linspace(-0.2, 0.2, len(runs)), [r[pop] for r in runs], "o", ms=2.8, color=TYPES[ct], mew=0)
    ax.set_xticks(range(12), names, rotation=90, fontsize=7)
    ax.set(ylabel="Mean firing rate (Hz)", ylim=(0, None))
    label(ax, "D", "Achieved (dots) and target (bars) rates")
    save(fig, out, "fig1_model.png")


def cells(sp: Any) -> dict[tuple[str, str], int]:
    return {tuple(p.split("_")): sl.stop - sl.start for p, sl in sp["pop_slices"].items()}


def connection_probabilities() -> np.ndarray:
    """Collapsed 12 x 12 probabilities, scaled to a mean within-layer E-to-E value of 0.10 and capped at 0.55."""
    from jomission.laminar import emergence_adex as em

    raw = em._allen_collapse_probs(include_vip=True)
    scale = 0.10 / np.mean([raw[(lay, "E", lay, "E")] for lay in LAYERS])
    keys = [(lay, ct) for lay in LAYERS for ct in TYPES]
    return np.array([[min(0.55, raw.get((*a, *b), 0.0) * scale) for b in keys] for a in keys])


def fig2(out: Path) -> None:
    tau_d, tau_s, a_s = 15e-3, 5e-3, 0.19
    f = np.geomspace(1, 200, 400)
    w = 2 * np.pi * f
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.7), layout="constrained")
    ax = axs[0]
    ax.loglog(f, 1 / (1 + (w * tau_d) ** 2), color=BLUE, lw=2, label="Deep")
    ax.loglog(f, a_s / (1 + (w * tau_s) ** 2), color=RED, lw=2, label="Superficial")
    f0 = np.sqrt((1 - a_s) / (a_s * tau_d**2 - tau_s**2)) / (2 * np.pi)
    ax.axvline(f0, color=GREY, lw=0.8, ls=":")
    ax.text(f0 * 1.12, 0.75, rf"$\omega_*/2\pi$" + f"\n= {f0:.0f} Hz", fontsize=7.5, va="top")
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (relative)", xticks=[1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    label(ax, "A", "One crossover")

    x, y = np.meshgrid(np.linspace(0, 1, 801), np.linspace(0, 1, 801))  # tau_S/tau_D, A_S/A_D
    ok = (x**2 < y) & (y < 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fx = np.sqrt((1 - y) / (y - x**2)) / tau_d / (2 * np.pi)
    ax = axs[1]
    ax.contourf(x, y, np.where(ok, np.where((fx > 30) & (fx < 40), 2, 1), 0), levels=[-0.5, 0.5, 1.5, 2.5], colors=["white", "#cfe0ee", BLUE])
    ax.plot(tau_s / tau_d, a_s, "o", color="k", ms=5)
    ax.set(xlabel=r"$\tau_S/\tau_D$", ylabel=r"$A_S/A_D$", xlim=(0, 1), ylim=(0, 1))
    label(ax, "B", "Where a crossover exists")

    ax = axs[2]
    ph = np.linspace(0, 180, 200)
    c = -np.cos(np.deg2rad(ph))
    ax.axhline(0, color="k", lw=0.7)
    ax.plot(ph, c, color="k", lw=1.5)
    ax.fill_between(ph, 0, c, where=c > 0, color=RED, alpha=0.3, lw=0)
    ax.fill_between(ph, 0, c, where=c < 0, color=BLUE, alpha=0.3, lw=0)
    ax.text(150, 0.25, "adds", fontsize=8, ha="center")
    ax.text(30, -0.35, "removes", fontsize=8, ha="center")
    ax.set(xlabel="Phase difference (degrees)", ylabel="Cross-power (relative)", xticks=[0, 90, 180], ylim=(-1.1, 1.1))
    label(ax, "C", "Two opposite dipoles")
    save(fig, out, "fig2_theory.png")


def depth_map(ax: Any, m: np.ndarray) -> Any:
    """Relative power against frequency and proportional depth."""
    import run_lansa_p20_passive_geometry as p20

    f = p20.FREQS[p20.F100]
    im = ax.pcolormesh(f, p20.CHANNELS, m[:, p20.F100], cmap="viridis", vmin=0.4, vmax=1, rasterized=True, shading="nearest")
    for b in BORDERS:
        ax.axhline(b, color="w", lw=0.8, ls="--")
    ax.set(xlabel="Frequency (Hz)", ylim=(0.425, -0.625), xticks=[4, 30, 60, 100], yticks=[-0.6, -0.3, 0, 0.3])
    return im


def relative(p: np.ndarray) -> np.ndarray:
    return p / p.max(axis=0, keepdims=True)


def fig4(out: Path) -> None:
    import run_lansa_p20_passive_geometry as p20
    import run_lansa_p21_corrected_depth as p21

    maps = np.load(RES / "lansa_p25_maps_v1.npz")
    fig, axs = plt.subplots(2, 4, figsize=(7.6, 5.0), layout="constrained")
    top = [(relative(p20.PROTO), "Mean of 11 areas"), (relative(p21.V1_MAP), "V1 alone"), (maps["base@0.05/lsa"], "Network"), (maps["uncoupled@0.05/lsa"], "Uncoupled noise")]
    for ax, letter, (m, title) in zip(axs[0], "ABCD", top):
        im = depth_map(ax, m)
        label(ax, letter, title)
    axs[0, 0].set_ylabel("Depth (share of thickness, L4 = 0)")
    fig.colorbar(im, ax=axs[0], shrink=0.9, label="Relative power", extend="min")
    d = load("lansa_p22_corrected_circuit_v1.json")["table"]["base"]["pia"]
    panels = [("r_ab", RAB, "Alpha/beta profile"), ("r_gm40", RGM, "Gamma profile"), ("ssim_100", "SSIM", "Map, 11 areas"), ("ssim_V1", "SSIM", "Map, V1 alone")]
    for ax, letter, (score, name, title) in zip(axs[1], "EFGH", panels):
        ax.axhline(0, color="k", lw=0.7)
        for i, op in enumerate(OPERATOR):
            for j, (src, _, colour) in enumerate(SOURCES):
                dots(ax, 4 * i + j, d[f"{src}/{op}/pia"][score], colour)
        ax.set_xticks([1, 5], ["Line\nsource", "Softened\npoint"], fontsize=7.5)
        ax.set_ylabel(name)
        label(ax, letter, title)
    hand = [plt.Line2D([], [], marker="s", ls="", color=c, label=s.replace("\n", " ")) for _, s, c in SOURCES]
    fig.legend(handles=hand, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, out, "fig4_network.png")


CUT_NAMES = [("base", "Unchanged", GREY), ("loop_open", "No middle E to PV", RED), ("no_middle_e", "No middle E to PV or E", BLUE)]


def fig5(out: Path) -> None:
    import json

    folder = RES / "p26"
    runs = [json.loads(p.read_text(encoding="utf-8"))["arms"] for p in sorted(folder.glob("seed*.json"))]
    table = load("lansa_p26_rhythm_removed_v1.json")["table"]
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.7), layout="constrained", width_ratios=(1.25, 1.25, 1, 1))
    hz = np.arange(1, 101)
    for ax, letter, pop, title in ((axs[0], "A", "M_E", "Middle E cells"), (axs[1], "B", "M_PV", "Middle PV cells")):
        ax.axvspan(20, 28, color="0.92", lw=0)
        ax.axhline(1, color="k", lw=0.7, ls="--")
        for arm, _, colour in CUT_NAMES:
            s = np.array([r[arm]["spikes"][pop] for r in runs])
            ax.semilogy(hz, s.T, color=colour, lw=0.4, alpha=0.3)
            ax.semilogy(hz, s.mean(axis=0), color=colour, lw=1.6)
        ax.set(xlim=(4, 60), ylim=(0.1, 200), xlabel="Frequency (Hz)", xticks=[4, 20, 40, 60])
        label(ax, letter, title)
    axs[0].set_ylabel("Spike power / independent cells")
    for ax, letter, score, name, title in ((axs[2], "C", "r_ab", RAB, "Alpha/beta profile"), (axs[3], "D", "r_gm40", RGM, "Gamma profile")):
        ax.axhline(0, color="k", lw=0.7)
        for i, op in enumerate(OPERATOR):
            for j, (arm, _, colour) in enumerate(CUT_NAMES):
                dots(ax, 4 * i + j, table[arm][op][score], colour)
        ax.set_xticks([1, 5], ["Line\nsource", "Softened\npoint"], fontsize=7.5)
        ax.set(ylabel=name, ylim=(-0.05, 1.02))
        label(ax, letter, title)
    hand = [plt.Line2D([], [], color=c, lw=2, label=n) for _, n, c in CUT_NAMES]
    fig.legend(handles=hand, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, out, "fig5_rhythm.png")


FACTORS = [("e_inputs_shuffled", "Sources of inputs to E cells permuted"), ("pv_inputs_shuffled", "Sources of inputs to PV cells permuted"),
           ("half_connections", "Half of the connections, twice as strong"), ("half_strength", "Connections half as strong"),
           ("half_inhibitory", "Half as many inhibitory cells*"), ("double_inhibitory", "Twice as many inhibitory cells*"),
           ("lateral_shuffled", "Lateral positions permuted\u2020"), ("depth_shuffled", "Depths permuted within layers\u2020"),
           ("half_radius", "Only tissue within 0.40 mm\u2020"), ("wide_sheet", "Tissue out to 3.8 mm\u2020")]
REWIRED = [("base", "Un-\nchanged"), ("both_kept", "Both kept\n(control)"), ("distance_lost", "Distance\nlost"), ("layer_lost", "Layer\nlost"), ("both_lost", "Both\nlost")]


def change(ax: Any, y: float, s: Any, colour: str) -> None:
    ax.plot(s["values"], np.full(len(s["values"]), y), "o", ms=2.4, color=colour, alpha=0.4, mew=0)
    ax.errorbar(s["mean"], y, xerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt="s", ms=3.5, color=colour, capsize=2, lw=1.1)


def fig6(out: Path) -> None:
    a, b = load("lansa_p23_factor_list_v1.json"), load("lansa_p24_layer_vs_distance_v1.json")
    runs = [load(f"p23/seed{s}.json")["arms"] for s in a["seeds"]]
    fig = plt.figure(figsize=(7.6, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.25, 1), width_ratios=(1.35, 1))
    ax = fig.add_subplot(grid[0, :])
    ax.axvspan(-0.10, 0.10, color="0.92", lw=0)
    ax.axvline(0, color="k", lw=0.7)
    for y, (key, _) in enumerate(FACTORS):
        for dy, op in ((-0.18, "lsa"), (0.18, "point")):
            v = [r[key]["scores"][f"network/{op}/pia"]["r_gm40"] - r["base"]["scores"][f"network/{op}/pia"]["r_gm40"] for r in runs]
            change(ax, y + dy, {**a["change_from_base"][key][op]["r_gm40"], "values": v}, OPS[op])
    ax.set_yticks(range(len(FACTORS)), [n for _, n in FACTORS], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"Change in {RGM}")
    label(ax, "A", "Ten factors")

    ax = fig.add_subplot(grid[1, 0])
    ax.axhline(0, color="k", lw=0.7)
    for x, (arm, _) in enumerate(REWIRED):
        for dx, op in ((-0.24, "lsa"), (0.14, "point")):
            dots(ax, x + dx, b["table"][arm][op]["r_gm40"], OPS[op])
    ax.set_xticks(range(5), [n for _, n in REWIRED], fontsize=7.5)
    ax.set_ylabel(RGM)
    label(ax, "B", "Inputs to excitatory cells rewired")

    ax = fig.add_subplot(grid[1, 1])
    at = {"base": ("Unchanged; both kept", (-4, 9), "left"), "distance_lost": ("Distance lost", (4, -15), "right"),
          "layer_lost": ("Layer lost", (-4, 9), "left"), "both_lost": ("Both lost", (4, 9), "right")}
    for arm, _ in REWIRED:
        w = b["wiring"][arm]
        ax.plot(w["distance_mm"], 100 * w["same_layer"], "o", ms=6, color="k")
        if arm in at:  # the control lies on the unchanged network
            text, shift, ha = at[arm]
            ax.annotate(text, (w["distance_mm"], 100 * w["same_layer"]), shift, textcoords="offset points", fontsize=7.5, ha=ha)
    ax.set(xlabel="Mean distance of inputs (mm)", ylabel="Inputs from the own layer (%)", xlim=(0.15, 0.75), ylim=(30, 90))
    label(ax, "C", "What each version kept")
    operators_key(fig)
    save(fig, out, "fig6_inputs.png")


def fig7(out: Path) -> None:
    import run_lansa_p22_corrected_circuit as p22

    runs = [load(f"p22/seed{s}.json")["arms"] for s in p22.SEEDS]
    arms = [("base", "Unchanged"), ("no_pv_sst", "No PV\u2013SST\ninhibition"), ("mouse", "Mouse\ncounts")]
    bands = {"theta": ("Theta (4\u20138 Hz)", "#8c6bb1"), "ab": ("Alpha/beta (10\u201330 Hz)", "#d08c2f")}
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1), layout="constrained")
    get = (lambda r, b: r["pv_sst_share"]["lsa/pia"][b], lambda r, b: r["phase"][b]["spk_cos_PV_SST"])
    for ax, letter, title, name, g in zip(axs, "AB", ("Product of PV and SST/VIP currents", "PV and SST spiking"), ("Share of superficial power", "Real part of coherency"), get):
        ax.axhline(0, color="k", lw=0.7)
        for x, (arm, _) in enumerate(arms):
            for dx, b in ((-0.25, "theta"), (0.13, "ab")):
                dots(ax, x + dx, p22.interval([g(r[arm], b) for r in runs]), bands[b][1])
        ax.set_xticks(range(3), [n for _, n in arms], fontsize=8)
        ax.set_ylabel(name)
        label(ax, letter, title)
    hand = [plt.Line2D([], [], marker="s", ls="", color=c, label=n) for n, c in bands.values()]
    fig.legend(handles=hand, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, out, "fig7_pv_sst.png")


def fig8(out: Path) -> None:
    import run_lansa_p22_corrected_circuit as p22

    count = {k: cells(p22.build(a, 1101)) for k, a in (("Macaque", "base"), ("Mouse", "mouse"))}
    maps = np.load(RES / "lansa_p25_maps_v1.npz")
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 3.1), layout="constrained", width_ratios=(1, 1, 1, 1.25))
    ax = axs[0]
    for k, (name, hatch) in enumerate((("Macaque", ""), ("Mouse", "////"))):
        e = np.array([count[name][(lay, "E")] for lay in LAYERS])
        i = np.array([sum(count[name][(lay, ct)] for ct in ("PV", "SST", "VIP")) for lay in LAYERS])
        y = np.arange(3) + 0.38 * (k - 0.5)
        ax.barh(y, e, 0.34, color="0.72", hatch=hatch, edgecolor="w", lw=0)
        ax.barh(y, i, 0.34, left=e, color=RED, hatch=hatch, edgecolor="w", lw=0)
    ax.set_yticks(range(3), LAYERS.values(), fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Number of cells")
    hand = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="w", hatch=h, lw=0, label=n) for n, c, h in (("E", "0.72", ""), ("Inhibitory", RED, ""), ("Mouse", "0.72", "////"))]
    ax.legend(handles=hand, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.45, -0.2), ncols=3, columnspacing=0.7, handlelength=1.0, handletextpad=0.4)
    label(ax, "A", "Cell counts")
    for ax, letter, arm, title in ((axs[1], "B", "base", "Macaque counts"), (axs[2], "C", "mouse", "Mouse counts")):
        im = depth_map(ax, maps[f"{arm}@0.05/lsa"])
        label(ax, letter, title)
    axs[1].set_ylabel("Depth (share of thickness)")
    fig.colorbar(im, ax=axs[1:3], location="bottom", shrink=0.7, label="Relative power", extend="min")

    ax = axs[3]
    ax.axhline(0, color="k", lw=0.7)
    t = load("lansa_p22_corrected_circuit_v1.json")["table"]
    for x, arm in enumerate(("base", "mouse")):
        dots(ax, x, t[arm]["pia"]["network/lsa/pia"]["r_gm40"], RED)
    q = load("lansa_p20_passive_geometry_v1.json")["Q6_mouse_factorial"]
    for x, (c, i) in enumerate((("macaque", "macaque"), ("mouse", "macaque"), ("macaque", "mouse"), ("mouse", "mouse")), start=3):
        s = q[f"counts_{c}/indegree_{i}/T1.75"]["lsa/pia"]["r_gm40"]
        v = np.asarray(s["values"])
        ax.plot(x + np.linspace(-0.2, 0.2, v.size), v, "o", ms=2.4, color=BLUE, alpha=0.45, mew=0)
        ax.plot([x - 0.3, x + 0.3], [s["median"]] * 2, color="k", lw=1.5)
    ax.set_xticks([0, 1, 3, 4, 5, 6], ["macaque", "mouse", "neither", "sources", "inputs", "both"], rotation=60, fontsize=7.5, ha="right", rotation_mode="anchor")
    ax.set_ylabel(RGM)
    ax.set_ylim(-0.75, 1.05)
    ax.text(0.5, 0.95, "Network", color=RED, fontsize=7.5, ha="center")
    ax.text(4.5, 0.95, "Noise, mouse:", color=BLUE, fontsize=7.5, ha="center")
    label(ax, "D", "Gamma score")
    save(fig, out, "fig8_mouse_counts.png")


MEDIA = {"uniform": ("Same conductor above the pia", GREY), "csf": ("Fluid above the pia", BLUE), "layer": ("1 mm of fluid under an insulator", GREEN)}
MARK = {"lsa": "s", "point": "o"}


def mark(ax: Any, x: float, s: Any, colour: str, op: str, shape: str | None = None) -> None:
    """Mean and 95% interval; filled for the line source, open for the softened point."""
    ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt=shape or MARK[op], ms=3.8, color=colour, mfc=colour if op == "lsa" else "w", mew=0.9, capsize=1.6, lw=0.9)


def electrode_key() -> list[Any]:
    return [plt.Line2D([], [], marker=MARK[o], ls="", color="k", mfc="k" if o == "lsa" else "w", label=n) for o, n in OPERATOR.items()]


def fig9(out: Path) -> None:
    a, b = load("lansa_p28_surface_and_effects_v1.json")["table"]["base"], load("lansa_p29_fluid_thickness_and_counts_v1.json")
    refs = {"none": "None", "pia": "Above\nthe pia", "shank": "Along\nthe shank", "bipolar": "Bipolar", "csd": "CSD"}
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4), layout="constrained", width_ratios=(1.5, 1), sharey=True)
    for row, (score, name, band) in enumerate((("r_ab", RAB, "Alpha/beta"), ("r_gm40", RGM, "Gamma"))):
        ax = axs[row, 0]
        ax.axhline(0, color="k", lw=0.7)
        ax.axvline(2.5, color=GREY, lw=0.7, ls=":")
        for x, ref in enumerate(refs):
            for i, (m, (_, colour)) in enumerate(MEDIA.items()):
                for j, op in enumerate(OPERATOR):
                    mark(ax, x + 0.26 * (i - 1) + 0.10 * (j - 0.5), a[f"{m}/network/{op}/{ref}"][score], colour, op)
        ax.set_xticks(range(len(refs)), refs.values(), fontsize=8)
        ax.set_ylabel(name)
        label(ax, "AC"[row], f"{band}, by reference")
        ax = axs[row, 1]
        ax.axhline(0, color="k", lw=0.7)
        mm = b["thickness_mm"]
        for ref, colour in (("none", "k"), ("shank", RED)):
            for j, op in enumerate(OPERATOR):
                q = [b["table"]["base"][f"{'layer' if t == 1 else f'fluid{t:g}'}/network/{op}/{ref}"][score] for t in mm]
                x = np.arange(len(mm)) + 0.12 * (j - 0.5) + (0.05 if ref == "shank" else -0.05)
                ax.plot(x, [v["mean"] for v in q], color=colour, lw=0.9, ls="-" if op == "lsa" else ":")
                for u, v in zip(x, q):
                    mark(ax, u, v, colour, op)
        ax.set_xticks(range(len(mm)), [f"{t:g}" for t in mm])
        ax.set_xlabel("Thickness of the fluid (mm)")
        label(ax, "BD"[row], f"{band}, by fluid thickness")
    axs[0, 0].set_ylim(-0.5, 1.02)
    axs[1, 1].text(0.1, 0.92, "No reference", fontsize=8)
    axs[1, 1].text(2.2, 0.0, "Along the shank", fontsize=8, color=RED, va="bottom")
    hand = [plt.Line2D([], [], marker="s", ls="", color=c, label=n) for n, c in MEDIA.values()] + electrode_key()
    fig.legend(handles=hand, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, out, "fig9_reference_and_surface.png")


CIRCUITS = {"base": "Unchanged", "equal_counts": "Equal cell\nnumbers", "same_dendrites": "Uniform\ndendrites", "one_type": "Inhibitory\ntypes alike", "mouse": "Mouse\ncounts"}


def fig10(out: Path) -> None:
    import run_lansa_p20_passive_geometry as p20
    import run_lansa_p30_band_contrast as p30

    d = load("lansa_p30_band_contrast_v1.json")
    maps = [np.load(RES / "p30" / f"seed{s}_maps.npz") for s in d["seeds"]]
    centred = lambda v: v - v.mean()
    views = (("uniform/network/lsa/none", "No reference", "-"), ("uniform/network/lsa/pia", "Above the pia", "--"), ("csf/network/lsa/shank", "Shank, fluid", ":"))
    fig = plt.figure(figsize=(7.6, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    ax, bx, cx = (fig.add_subplot(grid[0, i]) for i in range(3))
    for view, name, ls in views:
        ab, gm = (np.array([centred(p30.bands(np.log10(m[f"base/{view}"]))[k]) for m in maps]).mean(axis=0) for k in (0, 1))
        ax.plot(ab, p20.CHANNELS, color="#d08c2f", ls=ls, lw=1.4)
        ax.plot(gm, p20.CHANNELS, color="#8c6bb1", ls=ls, lw=1.4)
        bx.plot(centred(ab - gm), p20.CHANNELS, color=RED, ls=ls, lw=1.4, label=name)
    for arm, colour in (("base", RED), ("equal_counts", BLUE), ("same_dendrites", GREEN), ("mouse", GREY)):
        v = np.array([centred(np.subtract(*p30.bands(np.log10(m[f"{arm}/uniform/network/lsa/none"])))) for m in maps]).mean(axis=0)
        cx.plot(v, p20.CHANNELS, color=colour, lw=1.4, label=CIRCUITS[arm].replace("\n", " "))
    for x in (bx, cx):
        x.plot(centred(p30.TEMPLATE_DIFF), p20.CHANNELS, color="k", lw=1.8, label="Recordings")
    for x, letter, title in ((ax, "A", "Each band"), (bx, "B", "Difference of the bands"), (cx, "C", "Difference, no reference")):
        x.axvline(0, color="k", lw=0.6)
        for b in BORDERS:
            x.axhline(b, color="0.7", lw=0.6, ls="--")
        x.set(ylim=(0.425, -0.625), yticks=[-0.6, -0.3, 0, 0.3], xlabel="Log10 power, mean removed")
        label(x, letter, title)
    ax.set_ylabel("Depth (share of thickness, L4 = 0)")
    ax.legend(handles=[plt.Line2D([], [], color=c, lw=1.6, label=n) for c, n in (("#d08c2f", "Alpha/beta"), ("#8c6bb1", "Gamma"))], frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.2), ncols=2, handlelength=1.2)
    for x in (bx, cx):
        x.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.1, -0.2), ncols=2, handlelength=1.6, columnspacing=0.8)
    shapes = {"none": "s", "pia": "^", "shank": "D"}
    low = grid[1, :].subgridspec(1, 2)
    for x, letter, key, name, title in ((fig.add_subplot(low[0]), "D", "contrast", "Match of the difference ($r$)", "Shape of the difference"),
                                        (fig.add_subplot(low[1]), "E", "slope", "Slope of the difference", "Size of the difference")):
        x.axhline(0, color="k", lw=0.7)
        if key == "slope":
            x.axhline(d["template_slope"], color="k", lw=1, ls="--")
            x.text(4.5, d["template_slope"] + 0.008, "recordings", fontsize=7.5, ha="right")
        for i, arm in enumerate(CIRCUITS):
            for j, view in enumerate(p30.VIEWS):
                m, ref = view.split("/")
                mark(x, i + 0.13 * (j - 2.5), d["table"][arm][f"{m}/network/lsa/{ref}"][key], MEDIA[m][1], "lsa", shapes[ref])
        x.set_xticks(range(len(CIRCUITS)), CIRCUITS.values(), fontsize=7.5)
        x.set_ylabel(name)
        label(x, letter, title)
    hand = [plt.Line2D([], [], marker=s, ls="", color="k", label=n) for s, n in (("s", "No reference"), ("^", "Above the pia"), ("D", "Along the shank"))]
    hand += [plt.Line2D([], [], lw=3, color=MEDIA[m][1], label=MEDIA[m][0]) for m in p30.MEDIA]
    fig.legend(handles=hand, loc="outside lower center", ncols=5, frameon=False, fontsize=7.5, columnspacing=1.2)
    save(fig, out, "fig10_band_difference.png")


SHAPES = {"none": "s", "pia": "^", "shank": "D"}


def six_views(ax: Any, x: float, table: Any) -> None:
    """Slope of the line source in the six views around position x."""
    for j, (view, s) in enumerate(table.items()):
        m, ref = view.split("/")
        mark(ax, x + 0.13 * (j - 2.5), s["lsa"]["slope"], MEDIA[m][1], "lsa", SHAPES[ref])


def fig11(out: Path) -> None:
    import run_lansa_p20_passive_geometry as p20
    import run_lansa_p30_band_contrast as p30

    a, b = load("lansa_p31_correlated_currents_v1.json"), load("lansa_p32_shared_input_and_filter_v1.json")
    maps = [np.load(RES / "p31" / f"seed{s}_maps.npz") for s in a["seeds"]]
    centred = lambda v: v - v.mean()
    fig = plt.figure(figsize=(7.6, 6.0), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.75))
    ax = fig.add_subplot(grid[0, 0])
    for src, colour, name in (("network", RED, "Network"), ("shared", BLUE, "Real connections"), ("noise", GREY, "Uncoupled noise")):
        v = np.array([centred(np.subtract(*p30.bands(np.log10(m[f"base/uniform/{src}/lsa/none"])))) for m in maps]).mean(axis=0)
        ax.plot(v, p20.CHANNELS, color=colour, lw=1.4, label=name)
    ax.plot(centred(p30.TEMPLATE_DIFF), p20.CHANNELS, color="k", lw=1.8, label="Recordings")
    ax.axvline(0, color="k", lw=0.6)
    for y in BORDERS:
        ax.axhline(y, color="0.7", lw=0.6, ls="--")
    ax.set(ylim=(0.425, -0.625), yticks=[-0.6, -0.3, 0, 0.3], xlabel="Alpha/beta minus gamma\n(log10 power, mean removed)", ylabel="Depth (share of thickness, L4 = 0)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.15, -0.3), ncols=2, handlelength=1.4, columnspacing=0.8)
    label(ax, "A", "Difference, no reference")

    def sizes(ax: Any, rows: Any, letter: str, title: str) -> None:
        ax.axhline(0, color="k", lw=0.7)
        ax.axhline(a["template_slope"], color="k", lw=1, ls="--")
        for x, (_, table) in enumerate(rows):
            six_views(ax, x, table)
        ax.set_xticks(range(len(rows)), [n for n, _ in rows], fontsize=7.5)
        ax.set_ylabel("Slope of the difference")
        label(ax, letter, title)
    x = fig.add_subplot(grid[0, 1])
    sizes(x, [("Network", a["table"]["base/network"]), ("Independent cells,\nreal connections", a["table"]["base/shared"]), ("Uncoupled\nnoise", a["table"]["base/noise"]), ("Single cells\nof the network", a["table"]["base/self"])],
          "B", "By source of power")
    x.text(3.45, a["template_slope"] + 0.008, "recordings", fontsize=7.5, ha="right")
    x = fig.add_subplot(grid[1, 0])
    x.axhline(0, color="k", lw=0.7)
    arms = ("FTD", "split2", "split4", "split8", "own_cell")
    for view, colour in (("uniform/none", GREY), ("csf/none", BLUE)):
        for j, op in enumerate(OPERATOR):
            q = [b["table"][f"shared/{k}"][view][op]["slope"] for k in arms]
            at = np.arange(len(arms)) + 0.12 * (j - 0.5)
            x.plot(at, [v["mean"] for v in q], color=colour, lw=0.9, ls="-" if op == "lsa" else ":")
            for u, v in zip(at, q):
                mark(x, u, v, colour, op, "s")
    x.set_xticks(range(len(arms)), ["1", "2", "4", "8", "one per\nconnection"], fontsize=7.5)
    x.set(xlabel="Independent sources per cell", ylabel="Slope of the difference")
    label(x, "C", "Shared spikes, no reference")
    x = fig.add_subplot(grid[1, 1])
    t = b["table"]
    sizes(x, [("All", t["shared/FTD"]), ("Filter\nonly", t["shared/F"]), ("Times\nonly", t["shared/T"]), ("Delays\nonly", t["shared/D"]), ("Same\ndendrites", t["shared/same"]), ("All ", t["network/own"]), ("No\nfilter ", t["network/frozen"]), ("Same\ndendrites ", t["network/same"])],
          "D", "Sources of frequency dependence")
    x.axvline(4.5, color=GREY, lw=0.7, ls=":")
    top = x.get_ylim()[1]
    x.set_ylim(top=top * 1.12)
    x.text(2.0, top * 1.05, "Independent cells, real connections", fontsize=7.5, ha="center")
    x.text(6.0, top * 1.05, "Network", fontsize=7.5, ha="center")
    hand = [plt.Line2D([], [], marker=s, ls="", color="k", label=n) for s, n in (("s", "No reference"), ("^", "Above the pia"), ("D", "Along the shank"))]
    hand += [plt.Line2D([], [], lw=3, color=MEDIA[m][1], label=MEDIA[m][0]) for m in p30.MEDIA]
    fig.legend(handles=hand, loc="outside lower center", ncols=5, frameon=False, fontsize=7.5, columnspacing=1.2)
    save(fig, out, "fig11_origin_of_difference.png")


FIGURES = {"fig1": fig1, "fig2": fig2, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8, "fig9": fig9, "fig10": fig10, "fig11": fig11}


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "works" / "lansa" / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.8})
    for name in sys.argv[2:] or FIGURES:
        FIGURES[name](out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
