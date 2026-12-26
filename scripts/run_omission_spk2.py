#!/usr/bin/env python3
"""Lineage OM-SPK-2: eight seeds, two learning orders (OPEN-86). Plan: docs/subprojects/omission/PLAN_OM_SPK_2.md.

    OM_SPK2_GO=SHA python -u scripts/run_omission_spk2.py check SHA   # build seeds 0 and 1, intact trials only
    OM_SPK2_GO=SHA python -u scripts/run_omission_spk2.py run SHA     # the eight seeds, only after the check passed
    python scripts/run_omission_spk2.py analyse                       # all eight results, or a run that a stop rule ended
    python scripts/run_omission_spk2.py analyse --ended               # the job is gone and left a seed without a result (S7)

SHA is the reviewed plan commit HN approved.

Each seed runs once. A finished seed is skipped, so a call after a stop between two seeds goes on with the next one.
A seed that started and left no result ends the run.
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


def guard(seal: str) -> dict[str, Any]:
    """Refuse anything but the approved commit on the right machine; return the provenance for each record."""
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
    if jax.default_backend() != "cpu" or platform.system() != "Darwin":
        raise SystemExit("the run is for the processor of HN's Mac")
    return {"seal_commit": git("rev-parse", seal), "head": git("rev-parse", "HEAD"), "host": platform.node(), "jax": jax.__version__,
            "jaxfne": jaxfne.__version__, "matmul_precision": "highest", "device": str(jax.devices()[0]),
            "empirical_omission_data_accessed": False, "omission_firewall_preserved": True}


def preflight(p: op.OmissionProtocol, c: m.SpikingConfig, names: list[str]) -> None:
    """Two intact trials with build seed 0: compile and memory faults show before anything is recorded as started."""
    pair = [("AAAA", "AAAA"), ("AAAB", "AAAB")]
    mc.run(p, c, {"blocks": pair, "mixed": pair}, [mc.ETA_FIRST, 0.0], wiring_seed=0, conditions=names)


def check(seal: str) -> dict[str, Any]:
    """Full-length learning on intact trials with build seeds 0 and 1, once. It decides whether the seeds may start."""
    head = guard(seal)
    if (HOST / "check_start.json").exists() or (OUT / "check_start.json").exists():
        raise SystemExit("the check runs once")
    p, c, names, res = op.OmissionProtocol(), m.SpikingConfig(), list(mc.CONDITIONS), {}
    preflight(p, c, names)
    for d in (HOST, OUT):
        write_new(d / "check_start.json", head)
    for build, like in ((0, SEEDS[1]), (1, SEEDS[0])):  # block order of an even and of an odd seed; wiring and noise of the build seed
        orders, rate, _ = mc.schedules(p, like)
        orders = mc.intact_only(orders, p)
        t0 = time.time()
        _, out = mc.run(p, c, orders, rate[: len(orders["blocks"])], wiring_seed=build, conditions=names)
        print("build seed", build, "done in", round(time.time() - t0), "s", flush=True)
        res[f"build{build}"] = mc.check_limits(p, orders, names, out)
    res = head | {"schema": "om_spk2_check_v1", "builds": res, "passed": not any(b[k]["missed"] for b in res.values() for k in mc.TESTED)}
    write_new(OUT / "check.json", res)
    return res


def load(seed: int) -> dict[str, Any] | None:
    f = OUT / f"seed{seed}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def ended_by(r: dict[str, Any]) -> list[str]:
    """Stop rules of one seed that end the run."""
    return (["S7"] if r["S7_runtime_exceeded"] else []) + [f"{k}: {h}" for k in mc.TESTED for h in r["summary"][k]["stop"]]


def started_only() -> list[int]:
    return [s for s in SEEDS if load(s) is None and any((d / f"seed{s}_start.json").exists() for d in (OUT, HOST))]


def run(seal: str) -> None:
    head = guard(seal)
    ok = json.loads((OUT / "check.json").read_text(encoding="utf-8")) if (OUT / "check.json").exists() else {}
    if not ok.get("passed") or ok["seal_commit"] != head["seal_commit"]:
        raise SystemExit("no passed check of this plan commit; no seed starts")
    import jax
    done = {s: r for s in SEEDS if (r := load(s))}
    todo = [s for s in SEEDS if s not in done]
    if lost := started_only():
        raise SystemExit(f"seeds {lost} started and left no result (S7); the run has ended")
    if ended := [s for s, r in done.items() if ended_by(r)]:
        raise SystemExit(f"a stop rule was met at seed {ended}; the run has ended")
    p, c, names = op.OmissionProtocol(), m.SpikingConfig(), list(mc.CONDITIONS)
    preflight(p, c, names)
    if not todo:
        print("every seed has run")
        return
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
            "S7_runtime_exceeded": took > MAX_SEED_S,
            "peak_bytes": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
            "trials": {k: ["/".join(t) for t in v] for k, v in orders.items()},
            "summary": mc.summarise(p, c, seed, orders, phase, names, out),
            "readout_weights": np.round(np.asarray(st["W"]), 6).tolist(),
            "per_trial_rows": names, "per_trial": {k: np.round(out[k], 5).tolist() for k in KEPT},
        }
        write_new(OUT / f"seed{seed}.json", res)
        # Progress only: no omission measure is printed before the last seed is done.
        print("seed", seed, "done in", took, "s; stop rules met:", {k: v["stop"] for k, v in res["summary"].items() if v["stop"]}, flush=True)
        # Redrawn after every seed, so that a run which ends early still leaves the final raster.
        _, rec = m.run_trials(p, c, [("AAAA", "AAAA")], [False], wiring_seed=seed, arms=[mc.CONDITIONS[k][1] for k in names],
                              record=True, state=st)
        raster(VIZ / "raster_final.png", rec["spikes"][:, 0], names, f"OM-SPK-2 raster after training, seed {seed}")
        if ended_by(res):
            raise SystemExit(f"a stop rule was met at seed {seed}; no claim is possible and the run stops")


def analyse(job_gone: bool = False) -> dict[str, Any]:
    done = {s: r for s in SEEDS if (r := load(s))}
    if len({r["seal_commit"] for r in done.values()}) > 1:  # HEAD may move between seeds; the sealed files may not
        raise SystemExit("the seeds come from different plan commits")
    if (lost := started_only()) and not job_gone:  # it may still be running, and nothing is shown before the end
        raise SystemExit(f"seeds {lost} started and have no result; use --ended only if the job is gone")
    ended = [f"seed {s}: {h}" for s, r in done.items() for h in ended_by(r)] + [f"seed {s}: S7, no result" for s in lost]
    res: dict[str, Any] = {"schema": "om_spk2_analysis_v1", "seeds": list(done), "run_ended_by": ended}
    if ended:  # described seed by seed, without tests or claims
        keys = ("s_A", "s_B", "c_A", "c_B", "d_A", "d_B")
        res |= {"claims": None, "values": {n: {k: [r["summary"][n][k] for r in done.values()] for k in keys} for n in mc.CONDITIONS}}
    elif len(done) < len(SEEDS):
        raise SystemExit(f"{len(done)} of {len(SEEDS)} seeds are done and no stop rule was met; nothing is shown yet")
    else:
        res |= mc.claims([r["summary"] for r in done.values()], [r["trials"]["blocks"][0].split("/")[1] for r in done.values()])
    write_new(OUT / "analysis.json", res)
    return res


def main(argv: list[str]) -> int:
    if argv[:1] == ["check"] and len(argv) == 2:
        r = check(argv[1])
        print("passed:", r["passed"], {b: {k: x["missed"] for k, x in v.items()} for b, v in r["builds"].items()})
    elif argv[:1] == ["run"] and len(argv) == 2:
        run(argv[1])
    elif argv in (["analyse"], ["analyse", "--ended"]):
        r = analyse(job_gone=argv[-1] == "--ended")
        print("claims:", r["claims"], "leak found:", r.get("leak_found"), "ended by:", r["run_ended_by"])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
