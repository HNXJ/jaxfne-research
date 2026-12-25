#!/usr/bin/env python3
"""Lineage OM-SPK-1: figures of the construction (V0, V1) and the sealed pilot session (OPEN-86).

    python scripts/run_omission_spk1.py viz [NAME]   # V0, and V1 as raster_NAME.png; build seed 0, one intact trial
    OM_SPK1_GO=SHA python scripts/run_omission_spk1.py pilot SHA    # seed 8018, all arms; SHA is the reviewed seal commit

The pilot refuses to start unless HEAD holds the sealed code and plan of SHA. Plan: docs/subprojects/omission/SEAL_OM_SPK_1.md.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jomission.omission import spiking_v1 as m  # noqa: E402
from jomission.paradigm import omission_protocol as op  # noqa: E402

VIZ = ROOT / "results" / "viz" / "OM-SPK-1"
OUT = ROOT / "results" / "omission_theory" / "om_spk1_pilot_seed8018.json"
PILOT_SEED, BUILD_SEED = 8018, 0
MAX_RUNTIME_S = 5400  # stop rule S7, from the start record; the board's limit is 600 s longer, for the preflight
START = OUT.with_name("om_spk1_pilot_seed8018_start.json")
START_HOST = Path.home() / ".local/share/jomission" / START.name  # outside every clone
SEALED = ("jomission", "scripts/run_omission_spk1.py", "docs/subprojects/omission/SEAL_OM_SPK_1.md")


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def schematic(path: Path) -> None:
    c = m.SpikingConfig()
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    ax.set(xlim=(0, 12), ylim=(0, 5))
    ax.axis("off")
    red, blue, grey = "#c0392b", "#2255a4", "#555555"

    def box(x: float, y: float, w: float, h: float, text: str, col: str) -> None:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=col, lw=1.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(a: tuple[float, float], b: tuple[float, float], col: str, text: str = "", dy: float = 0.14,
              rad: float = 0.0, head: str = "-|>") -> None:
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": head, "lw": 1.6, "color": col,
                                                    "connectionstyle": f"arc3,rad={rad}"})
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=8, color=col)

    box(0.1, 3.2, 1.7, 1.0, f"x: cue A, B\n2 × {c.n_aff} Poisson", red)
    box(0.1, 1.2, 1.7, 1.0, f"x: felt force A, B\n2 × {c.n_aff} Poisson", red)
    box(3.1, 1.2, 2.0, 1.2, f"Slow synaptic memory\n{c.taus_s[0]:.2f}, {c.taus_s[1]:.2f}, {c.taus_s[2]:.2f} s\n"
        f"context trace {c.tau_ctx_s:.0f} s", grey)
    box(6.0, 2.6, 1.7, 1.2, f"E\n{c.n_e} LIF", red)
    box(6.0, 0.4, 1.7, 1.0, f"PV\n{c.n_pv} LIF", blue)
    box(8.9, 2.6, 1.5, 1.2, "Plastic readout W\npredicted force", grey)
    box(10.9, 1.2, 1.0, 1.2, "y: boat\n|u| ≤ 6", grey)
    arrow((1.8, 1.7), (3.1, 1.7), red, "FF")
    arrow((1.8, 3.5), (3.6, 2.4), red, "FF", dy=0.08)
    arrow((1.8, 4.0), (6.0, 3.5), red, "FF, cue")
    arrow((5.1, 2.0), (6.0, 2.9), grey, "FF", dy=0.18)
    arrow((6.6, 2.6), (6.6, 1.4), red, "")
    ax.text(6.05, 1.95, f"g {c.g_epv}", fontsize=8, color=red)
    arrow((7.2, 1.4), (7.2, 2.6), blue, "", head="-[")
    ax.text(7.3, 1.95, f"X lateral, g {c.g_pve}", fontsize=8, color=blue)
    arrow((6.2, 3.8), (7.5, 3.8), red, f"X lateral E–E, g {c.g_ee}, p {c.p_conn}", dy=0.55, rad=-0.7)
    arrow((7.7, 3.2), (8.9, 3.2), red, "FF")
    arrow((10.4, 2.9), (11.3, 2.4), grey, "−")
    ax.plot([11.4, 11.4, 1.0], [1.2, 0.15, 0.15], color=grey, lw=1.6)
    arrow((1.0, 0.15), (1.0, 1.2), grey)
    ax.text(3.4, 0.22, f"FB: felt force and error, {c.latency_ms:.0f} ms late", ha="center", fontsize=8, color=grey)
    ax.text(10.8, 0.95, f"analytic feedback\nkp {c.kp}, kd {c.kd}", ha="right", va="top", fontsize=8)
    ax.set_title("OM-SPK-1 construction. Red excitatory, blue inhibitory, grey not a spiking population. "
                 "No SST or VIP; one area, no layers.", fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def raster(path: Path, spikes: np.ndarray, title: str) -> None:
    """First 1000 ms; rows E then PV, the same order and window for V1 and V2."""
    c = m.SpikingConfig()
    fig, axes = plt.subplots(len(m.ARMS), 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    for ax, arm, sp in zip(axes, m.ARMS, spikes):
        t, i = np.nonzero(sp[:1000])
        ax.scatter(t, i, s=0.6, c=np.where(i < c.n_e, "#c0392b", "#2255a4"), lw=0)
        ax.axhline(c.n_e - 0.5, color="k", lw=0.5)
        ax.axvline(500, color="k", ls="--", lw=0.7)
        r = sp[:1000].mean(axis=0) * 1000.0
        ax.set(ylim=(c.n_e + c.n_pv, 0), ylabel="E, then PV",
               title=f"{arm}: E {r[:c.n_e].mean():.1f} Hz, PV {r[c.n_e:].mean():.1f} Hz")
    axes[-1].set(xlabel="Time in trial (ms); slot 1 starts at the dashed line", xlim=(0, 1000))
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def viz(name: str) -> None:
    VIZ.mkdir(parents=True, exist_ok=True)
    schematic(VIZ / "jaxfne_network_hspice.png")
    _, out = m.run_trials(op.OmissionProtocol(), m.SpikingConfig(), [("AAAA", "AAAA")], [False],
                          wiring_seed=BUILD_SEED, arms=list(m.ARMS), record=True)
    raster(VIZ / f"raster_{name}.png", out["spikes"][:, 0], f"OM-SPK-1 raster ({name}), build seed 0, untrained")


def pilot(seal: str) -> dict[str, Any]:
    if not seal or os.environ.get("OM_SPK1_GO") != seal:
        raise SystemExit("set OM_SPK1_GO to the reviewed commit; only the approved pilot may do so")
    import jax
    import jaxfne

    jax.config.update("jax_default_matmul_precision", "highest")
    print("jomission", m.__file__, "jaxfne", jaxfne.__version__, "backend", jax.default_backend(), flush=True)
    if not Path(m.__file__).is_relative_to(ROOT) or jaxfne.__version__ != "0.5.19":
        raise SystemExit("wrong jomission checkout or jaxfne version")
    if git("status", "--porcelain", "--", *SEALED) or git("diff", "--name-only", seal, "HEAD", "--", *SEALED):
        raise SystemExit("sealed files differ from the seal commit; the pilot will not start")
    if found := [str(f) for f in (OUT, START, START_HOST) if f.exists()]:
        raise SystemExit(f"the pilot runs once; found {found}")
    if jax.default_backend() != "gpu":
        raise SystemExit("the pilot runs on the vlix GPU")
    op.validate_omission_seed(PILOT_SEED)
    p, c, arms = op.OmissionProtocol(), m.SpikingConfig(), list(m.ARMS)
    trials, plastic, phase = m.session(p, PILOT_SEED)
    # Two intact trials with the build seed show that the model compiles and fits before the one approved session is
    # spent. The session itself compiles again.
    m.run_trials(p, c, [("AAAA", "AAAA"), ("AAAB", "AAAB")], [True, False], wiring_seed=BUILD_SEED, arms=arms)
    t0 = time.time()
    record = json.dumps({"seal_commit": git("rev-parse", seal), "head": git("rev-parse", "HEAD"), "seed": PILOT_SEED,
                         "host": platform.node(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1)
    START_HOST.parent.mkdir(parents=True, exist_ok=True)
    for f in (START_HOST, START):
        with f.open("x", encoding="utf-8") as h:  # fails if it exists
            h.write(record + "\n")
    print("session started", flush=True)
    st, out = m.run_trials(p, c, trials, plastic, wiring_seed=PILOT_SEED, arms=arms)
    res = m.summarise(p, c, PILOT_SEED, trials, phase, arms, out)
    res |= {
        "schema": "om_spk1_pilot_v1", "seal_commit": git("rev-parse", seal), "head": git("rev-parse", "HEAD"),
        "scope": "one pilot seed; memory, run time and stability only; no claim",
        "empirical_omission_data_accessed": False, "omission_firewall_preserved": True,
        "runtime_s": round(time.time() - t0, 1), "host": platform.node(), "jax": jax.__version__,
        "jaxfne": jaxfne.__version__, "matmul_precision": "highest",
        "device": str(jax.devices()[0]), "peak_bytes": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
        "per_trial": {k: np.round(out[k], 5).tolist() for k in ("E", "P", "sat_slot4", "rate_e_hz", "rate_pv_hz", "peak_e_hz",
                                                                    "peak_pv_hz", "ctx_slot4")},
        "trials": ["/".join(t) for t in trials], "phase": phase,
    }
    res["S7_runtime_exceeded"] = res["runtime_s"] > MAX_RUNTIME_S
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _, rec = m.run_trials(p, c, [("AAAA", "AAAA")], [False], wiring_seed=PILOT_SEED, arms=arms, record=True, state=st)
    VIZ.mkdir(parents=True, exist_ok=True)
    raster(VIZ / "raster_final.png", rec["spikes"][:, 0], "OM-SPK-1 raster after the pilot session, seed 8018")
    return res


def main(argv: list[str]) -> int:
    if argv[:1] == ["viz"]:
        viz(argv[1] if len(argv) > 1 else "initial_1000ms")
    elif argv[:1] == ["pilot"] and len(argv) == 2:
        res = pilot(argv[1])
        for arm, r in res["arms"].items():
            print(f"{arm:26s} d_A {r['d_A']:+.3f} d_B {r['d_B']:+.3f} E {r['rate_e_hz']} sat {r['sat_slot4_mean']:.3f} stop {r['stop']}")
        print("runtime_s", res["runtime_s"], "S7", res["S7_runtime_exceeded"], "peak_bytes", res["peak_bytes"])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
