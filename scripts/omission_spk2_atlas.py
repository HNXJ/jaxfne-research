"""V3 atlas of OM-SPK-2 or OM-SPK-2B: descriptive, reads only stored results, computes no test.

    python scripts/omission_spk2_atlas.py         # OM-SPK-2, the run that ended early
    python scripts/omission_spk2_atlas.py 2b      # OM-SPK-2B
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"2": "four finished seeds of a run that ended early (S7, seed 8023). A description: no test, no claim.",
        "2b": "eight seeds. A description; the tests are in the result note."}
MEASURES = ("s_A", "s_B", "c_A", "c_B")


def main(run: str = "2") -> None:
    res = ROOT / "results" / "omission_theory" / f"om_spk{run}"
    out = ROOT / "results" / "viz" / f"OM-SPK-{run.upper()}" / "atlas.png"
    ended = json.loads((res / "analysis.json").read_text(encoding="utf-8"))
    seeds = {s: json.loads((res / f"seed{s}.json").read_text(encoding="utf-8")) for s in ended["seeds"]}
    names = list(ended.get("values") or ended["described"])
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
    fig.suptitle(f"OM-SPK-{run.upper()}, {RUNS[run]}")
    fig.savefig(out, dpi=100)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
