"""OM-SPK-1 V3 atlas of the pilot session: descriptive, reads only the pilot's stored result, chooses no rule.

    python scripts/omission_spk1_atlas.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results" / "omission_theory" / "om_spk1_pilot_seed8018.json"
OUT = ROOT / "results" / "viz" / "OM-SPK-1" / "atlas.png"
ARMS = ("cue_and_force", "force_only", "cue_only", "cue_and_force_no_memory")  # row order of per_trial
CONTEXTS = {"AAAA": "#c0392b", "AAAB": "#2255a4"}


def contrasts(r: dict, key: str) -> np.ndarray:
    """d_A and d_B per arm from the stored trials: test blocks, omitted trials, mean per context."""
    x = np.array(r["per_trial"][key])
    trials = [t.split("/") for t in r["trials"]]
    use = {c: np.array([ph == "test" and s == "AAAO" and k == c for (s, k), ph in zip(trials, r["phase"])]) for c in CONTEXTS}
    m = {c: x[:, u].mean(axis=1) for c, u in use.items()}
    return np.stack([m["AAAA"][:, 0] - m["AAAB"][:, 0], m["AAAB"][:, 1] - m["AAAA"][:, 1]], axis=1)


def main() -> None:
    r = json.loads(PILOT.read_text(encoding="utf-8"))
    trials = [t.split("/") for t in r["trials"]]
    train_end, test_end = r["phase"].index("test"), r["phase"].index("control")
    fig, axes = plt.subplots(len(ARMS), 4, figsize=(16, 13), constrained_layout=True)
    for i, arm in enumerate(ARMS):
        for ax, key, unit in zip(axes[i], ("rate_e_hz", "rate_pv_hz"), ("E rate (Hz)", "PV rate (Hz)")):
            ax.plot(r["per_trial"][key][i], color="0.3", lw=0.6)
            for x in (train_end, test_end):
                ax.axvline(x, color="k", ls="--", lw=0.7)
            ax.set(ylabel=f"{arm}\n{unit}" if key == "rate_e_hz" else unit, xlabel="Trial (dashed: test, control start)", ylim=(0, None))
        for ax, key, name in zip(axes[i, 2:], ("E", "P"), ("Motor impulse", "Predicted force, integral")):
            for c, col in CONTEXTS.items():
                pts = np.array([r["per_trial"][key][i][n] for n, (s, k) in enumerate(trials)
                                if s == "AAAO" and k == c and r["phase"][n] == "test"])
                ax.scatter(pts[:, 0], pts[:, 1], s=16, color=col, label=f"AAAO after {c}")
                ax.scatter(*pts.mean(axis=0), s=110, marker="+", color=col)
            ax.axhline(0, color="0.8", lw=0.7, zorder=0)
            ax.axvline(0, color="0.8", lw=0.7, zorder=0)
            d = contrasts(r, key)[i]
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.set(xlabel=f"{name}, slot 4, against A", ylabel="against B", title=f"$d_A$ {d[0]:+.3f}, $d_B$ {d[1]:+.3f}")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("OM-SPK-1 pilot, seed 8018: one session, a description and not a test. Points are single omitted trials.")
    fig.savefig(OUT, dpi=110)
    print(OUT)


if __name__ == "__main__":
    main()
