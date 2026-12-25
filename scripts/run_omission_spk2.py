#!/usr/bin/env python3
"""Lineage OM-SPK-2: eight seeds, two learning orders (OPEN-86). Plan: docs/subprojects/omission/PLAN_OM_SPK_2.md.

    OM_SPK2_GO=SHA python -u scripts/run_omission_spk2.py run SHA    # SHA is the reviewed plan commit HN approved
    python scripts/run_omission_spk2.py analyse                       # needs all eight results

Each seed runs once. A finished seed is skipped, so a call after a stop between two seeds goes on with the next one.
A seed that started and left no result blocks the run until HN decides.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from run_omission_spk1 import git  # noqa: E402

from jomission.omission import mixed_control as mc  # noqa: E402
from jomission.omission import spiking_v1 as m  # noqa: E402
from jomission.paradigm import omission_protocol as op  # noqa: E402

SEEDS = op.OM_SPK_2_SEEDS
OUT = ROOT / "results" / "omission_theory" / "om_spk2"
VIZ = ROOT / "results" / "viz" / "OM-SPK-2"
HOST = Path.home() / ".local/share/jomission/om_spk2"  # start records, outside every clone
SEALED = ("jomission", "scripts/run_omission_spk1.py", "scripts/run_omission_spk2.py", "docs/subprojects/omission/PLAN_OM_SPK_2.md")
MAX_SEED_S = 7200  # stop rule S7, per seed
KEPT = ("E", "P", "sat_slot4", "rate_e_hz", "rate_pv_hz", "peak_e_hz", "peak_pv_hz", "ctx_slot4", "err2", "force2",
        "err2_slot4", "force2_slot4", "W_norm")


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as h:  # fails if it exists
        h.write(json.dumps(value, indent=1, sort_keys=True) + "\n")


def raster(path: Path, spikes: np.ndarray, names: list[str], title: str) -> None:
    """Figure V2: first 1000 ms of one intact trial with the trained weights; rows E then PV."""
    n_e = m.SpikingConfig().n_e
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 13), sharex=True, constrained_layout=True)
    for ax, name, sp in zip(axes, names, spikes):
        t, i = np.nonzero(sp[:1000])
        ax.scatter(t, i, s=0.6, c=np.where(i < n_e, "#c0392b", "#2255a4"), lw=0)
        ax.axhline(n_e - 0.5, color="k", lw=0.5)
        ax.axvline(500, color="k", ls="--", lw=0.7)
        hz = sp[:1000].mean(axis=0) * 1000.0
        ax.set(ylim=(sp.shape[1], 0), ylabel="E, then PV", title=f"{name}: E {hz[:n_e].mean():.1f} Hz, PV {hz[n_e:].mean():.1f} Hz")
    axes[-1].set(xlabel="Time in trial (ms); slot 1 starts at the dashed line", xlim=(0, 1000))
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(seal: str) -> None:
    if not seal or os.environ.get("OM_SPK2_GO") != seal:
        raise SystemExit("set OM_SPK2_GO to the reviewed commit; only the run HN approved may do so")
    import jax
    import jaxfne

    jax.config.update("jax_default_matmul_precision", "highest")
    print("jomission", mc.__file__, "jaxfne", jaxfne.__version__, "backend", jax.default_backend(), flush=True)
    if not Path(mc.__file__).is_relative_to(ROOT) or jaxfne.__version__ != "0.5.19":
        raise SystemExit("wrong jomission checkout or jaxfne version")
    if git("status", "--porcelain", "--", *SEALED) or git("diff", "--name-only", seal, "HEAD", "--", *SEALED):
        raise SystemExit("sealed files differ from the plan commit; the run will not start")
    if jax.default_backend() != "gpu":
        raise SystemExit("the run is for the vlix GPU")
    todo = [s for s in SEEDS if not (OUT / f"seed{s}.json").exists()]
    if lost := [s for s in todo if (OUT / f"seed{s}_start.json").exists() or (HOST / f"seed{s}_start.json").exists()]:
        raise SystemExit(f"seeds {lost} started and left no result; HN decides")
    done = [json.loads((OUT / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS if s not in todo]
    if ended := [r["seed"] for r in done if r["S7_runtime_exceeded"] or any(r["summary"][k]["stop"] for k in mc.TESTED)]:
        raise SystemExit(f"a stop rule was met at seed {ended}; the run has ended")
    p, c, names = op.OmissionProtocol(), m.SpikingConfig(), list(mc.CONDITIONS)
    pair = [("AAAA", "AAAA"), ("AAAB", "AAAB")]  # build seed 0, intact: compile and memory faults show before a seed starts
    mc.run(p, c, {"blocks": pair, "mixed": pair}, [mc.ETA_FIRST, 0.0], wiring_seed=0, conditions=names)
    if not todo:
        print("every seed has run")
        return
    head = {"seal_commit": git("rev-parse", seal), "head": git("rev-parse", "HEAD"), "host": platform.node()}
    for seed in todo:
        op.validate_omission_seed(seed)
        orders, rate, phase = mc.schedules(p, seed)
        t0 = time.time()
        start = head | {"seed": seed, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        for d in (HOST, OUT):
            write_new(d / f"seed{seed}_start.json", start)
        print("seed", seed, "started", flush=True)
        st, out = mc.run(p, c, orders, rate, wiring_seed=seed, conditions=names)
        took = round(time.time() - t0, 1)
        res = head | {
            "schema": "om_spk2_seed_v1", "seed": seed, "conditions": names, "phase": phase, "learning_rate": rate, "runtime_s": took,
            "S7_runtime_exceeded": took > MAX_SEED_S, "jax": jax.__version__, "jaxfne": jaxfne.__version__,
            "matmul_precision": "highest", "device": str(jax.devices()[0]),
            "peak_bytes": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
            "empirical_omission_data_accessed": False, "omission_firewall_preserved": True,
            "trials": {k: ["/".join(t) for t in v] for k, v in orders.items()},
            "summary": mc.summarise(p, c, seed, orders, phase, names, out),
            "readout_weights": np.round(np.asarray(st["W"]), 6).tolist(),
            "per_trial_rows": names, "per_trial": {k: np.round(out[k], 5).tolist() for k in KEPT},
        }
        write_new(OUT / f"seed{seed}.json", res)
        # Progress only: no omission measure is printed before the last seed is done.
        print("seed", seed, "done in", took, "s; stop rules met:", {k: v["stop"] for k, v in res["summary"].items() if v["stop"]}, flush=True)
        if took > MAX_SEED_S or any(res["summary"][k]["stop"] for k in mc.TESTED):
            raise SystemExit(f"a stop rule was met at seed {seed}; no claim is possible and the run stops")
    _, rec = m.run_trials(p, c, [("AAAA", "AAAA")], [False], wiring_seed=seed, arms=[mc.CONDITIONS[k][1] for k in names],
                          record=True, state=st)
    raster(VIZ / "raster_final.png", rec["spikes"][:, 0], names, f"OM-SPK-2 raster after training, seed {seed}")


def analyse() -> dict[str, Any]:
    seeds = [json.loads((OUT / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    if len({r["head"] for r in seeds}) != 1:
        raise SystemExit("the seeds come from different commits")
    res = {"schema": "om_spk2_analysis_v1", "seeds": SEEDS, "head": seeds[0]["head"]} | mc.claims([r["summary"] for r in seeds])
    write_new(OUT / "analysis.json", res)
    return res


def main(argv: list[str]) -> int:
    if argv[:1] == ["run"] and len(argv) == 2:
        run(argv[1])
    elif argv == ["analyse"]:
        r = analyse()
        print(r["claims"], "leak found:", r["leak_found"], "stop rules:", r["stop"])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
