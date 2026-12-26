"""OM-SPK-2 V3 atlas of the finished seeds: descriptive, reads only stored results, no test and no claim.

    python scripts/omission_spk2_atlas.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "omission_theory" / "om_spk2"
OUT = ROOT / "results" / "viz" / "OM-SPK-2" / "atlas.png"
MEASURES = ("s_A", "s_B", "c_A", "c_B")


def main() -> None:
    ended = json.loads((RES / "analysis.json").read_text(encoding="utf-8"))
    seeds = {s: json.loads((RES / f"seed{s}.json").read_text(encoding="utf-8")) for s in ended["seeds"]}
    names = list(ended["values"])
    first = next(iter(seeds))
    fig, axes = plt.subplots(len(names), 4, figsize=(16, 15), layout="constrained")
    for i, name in enumerate(names):
        r = seeds[first]
        row = r["conditions"].index(name)
        ends = r["phase"].index("test"), r["phase"].index("control")
        for ax, key, unit in zip(axes[i], ("rate_e_hz", "rate_pv_hz"), ("E rate (Hz)", "PV rate (Hz)")):
            ax.plot(r["per_trial"][key][row], color="0.3", lw=0.5)
            for x in ends:
                ax.axvline(x, color="k", ls="--", lw=0.7)
            ax.set(ylabel=f"{name}\n{unit}" if key == "rate_e_hz" else unit, ylim=(0, None), xlabel=f"Trial, seed {first}")
        for s, r in seeds.items():
            axes[i, 2].plot(range(1, 37), r["summary"][name]["intact_residual_by_block"], lw=1.0, label=str(s))
            axes[i, 3].plot(MEASURES, [r["summary"][name][k] for k in MEASURES], "o", ms=5, label=str(s))
        axes[i, 2].axvline(32.5, color="k", ls="--", lw=0.7)
        axes[i, 2].set(xlabel="Block (dashed: test starts)", ylabel="Error on intact trials", ylim=(0, None))
        axes[i, 3].axhline(0, color="0.6", lw=0.7, zorder=0)
        axes[i, 3].set(ylabel="Predicted force difference", ylim=(-0.3, 1.0))
    axes[0, 2].legend(title="Seed", fontsize=8)
    fig.suptitle("OM-SPK-2, four finished seeds of a run that ended early (S7, seed 8023). A description: no test, no claim.")
    fig.savefig(OUT, dpi=100)
    print(OUT)


if __name__ == "__main__":
    main()
