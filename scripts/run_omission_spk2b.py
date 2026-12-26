#!/usr/bin/env python3
"""Lineage OM-SPK-2B: OM-SPK-2 with eight new seeds (OPEN-86). Plan: docs/subprojects/omission/PLAN_OM_SPK_2B.md.

    OM_SPK2_GO=SHA python -u scripts/run_omission_spk2b.py repeat SHA   # twice: is the same short session identical?
    OM_SPK2_GO=SHA python -u scripts/run_omission_spk2b.py check SHA    # build seeds 0 and 1, intact trials only
    OM_SPK2_GO=SHA python -u scripts/run_omission_spk2b.py run SHA      # the eight seeds; the same call resumes after a restart
    python scripts/run_omission_spk2b.py analyse [--ended]

Everything not named here is the code of run_omission_spk2.py, loaded as a private copy and unchanged. This file changes
the seeds, the folders, how records are written, and what happens to a seed that a restart of the machine cut off.
"""
from __future__ import annotations

import calendar
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("om_spk2_for_2b", ROOT / "scripts" / "run_omission_spk2.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SEEDS = base.op.OM_SPK_2B_SEEDS
MAX_STARTS = 3  # the first start and two more
BEAT_S = 10  # a running seed touches its alive file this often
SILENT_S = 900  # longest silence before the boot that still counts as cut off by the restart
VERSIONS = ("python", "jax", "jaxfne", "seal_commit")
_guard, _raster = base.guard, base.raster
_alive: list[Path] = []  # alive file of the seed that is running


def write_new(path: Path, value: Any) -> None:
    """Write a complete file or none, and never over an existing one. Later starts of a seed get their own number."""
    if re.fullmatch(r"seed\d+_start\.json", path.name):
        path = path.with_name(f"{path.stem}{len(starts(int(path.name[4:8]), path.parent)) + 1}.json")
        if path.parent == base.HOST:
            _alive[:] = [path.with_name(path.name.replace("_start", "_alive").replace(".json", ""))]
            beat()
    if path.name == "analysis.json" and path.parent == base.OUT and not (shown := base.HOST / "analysis_shown.json").exists():
        write_new(shown, {"seeds": value["seeds"]})  # from now on no seed may start
    path.parent.mkdir(parents=True, exist_ok=True)
    if "schema" in value:
        value = value | {"schema": value["schema"].replace("om_spk2_", "om_spk2b_")}
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8") as h:
        h.write(json.dumps(value, indent=1, sort_keys=True) + "\n")
        h.flush()
        os.fsync(h.fileno())
    try:
        os.link(part, path)  # fails if it exists
    finally:
        part.unlink()


def beat() -> None:
    for f in _alive:
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("w") as h:
            h.write(f"{int(time.time())}\n")
            h.flush()
            os.fsync(h.fileno())


@contextlib.contextmanager
def alone():
    """One process at a time; the lock goes with the process, however it ends."""
    base.HOST.mkdir(parents=True, exist_ok=True)
    with (base.HOST / "lock").open("w") as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another OM-SPK-2B job is running") from None
        yield


def boot_time() -> int:
    """Unix time of the machine's last start."""
    out = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"sec = (\d+)", out).group(1))


def guard(seal: str) -> dict[str, Any]:
    head = _guard(seal)
    del head["host"]  # it contains a personal name
    return head | {"python": platform.python_version(), "boot_unix": boot_time()}


def starts(seed: int, folder: Path) -> list[dict[str, Any]]:
    """Start records of one seed, in order."""
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob(f"seed{seed}_start[1-9].json"))]


def all_starts(seed: int) -> list[dict[str, Any]]:
    """The longer of the two sets of start records: a restart can fall between writing one and the other."""
    return max((starts(seed, d) for d in (base.HOST, base.OUT)), key=len)


def repeats_identical(like: dict[str, Any] | None = None) -> bool:
    """Both short sessions gave the same numbers, with the versions of `like`."""
    files = [base.OUT / f"repeat{i}.json" for i in (1, 2)]
    got = [json.loads(f.read_text(encoding="utf-8")) for f in files if f.exists()]
    return len(got) == 2 and all(got[0][k] == got[1][k] == (like or got[0]).get(k, got[0][k]) for k in ("sha256", *VERSIONS))


def why_lost(seed: int) -> str | None:
    """Why a seed without a result ends the run (S7), or None if a restart of the machine cut it off and it may start again."""
    records = all_starts(seed)
    if not records:
        return None
    first, last, boot = records[0], records[-1], boot_time()
    began = calendar.timegm(time.strptime(last["started_utc"], "%Y-%m-%dT%H:%M:%SZ"))
    if boot <= began:
        return "the machine did not restart after the seed started"
    if (base.HOST / f"seed{seed}_failed.json").exists():
        return "the program failed"
    alive = base.HOST / f"seed{seed}_alive{len(records)}"
    if not alive.exists() or boot - alive.stat().st_mtime > SILENT_S:
        return "the job had ended before the machine restarted"
    if alive.stat().st_mtime - began > base.MAX_SEED_S:
        return "the seed ran for more than 2 hours"
    if len(records) >= MAX_STARTS:
        return "a third restart"
    if not repeats_identical(first):
        return "the same session did not give identical numbers twice with these versions"
    if any(r[k] != first[k] for r in records for k in VERSIONS):
        return "the starts used different versions"
    return None


def started_only() -> list[int]:
    """Seeds that end the run: started, no result, and not allowed to start again."""
    return [s for s in SEEDS if base.load(s) is None and why_lost(s)]


def raster(path: Path, spikes: np.ndarray, names: list[str], title: str) -> None:
    _raster(path, spikes, names, title.replace("OM-SPK-2 ", "OM-SPK-2B "))


base.SEEDS = SEEDS
base.OUT = ROOT / "results" / "omission_theory" / "om_spk2b"
base.VIZ = ROOT / "results" / "viz" / "OM-SPK-2B"
base.HOST = Path.home() / ".local/share/jomission/om_spk2b"
base.SEALED = (*base.SEALED, "scripts/run_omission_spk2b.py", "scripts/run_omission_spk2b.sh", "docs/subprojects/omission/PLAN_OM_SPK_2B.md")
base.write_new, base.guard, base.started_only, base.raster = write_new, guard, started_only, raster


def repeat(seal: str) -> dict[str, Any]:
    """One pair of learning blocks on intact trials with build seed 0; the digest covers every output and the weights."""
    head = base.guard(seal)
    p, c, names = base.op.OmissionProtocol(), base.m.SpikingConfig(), list(base.mc.CONDITIONS)
    orders, rate, _ = base.mc.schedules(p, SEEDS[1])
    n = 2 * (p.block_trials - p.n_omitted)
    orders = {k: v[:n] for k, v in base.mc.intact_only(orders, p).items()}
    st, out = base.mc.run(p, c, orders, rate[:n], wiring_seed=0, conditions=names)
    h = hashlib.sha256()
    for k in sorted(out):
        h.update(np.ascontiguousarray(out[k]).tobytes())
    h.update(np.ascontiguousarray(np.asarray(st["W"])).tobytes())
    f = next((f for i in (1, 2) if not (f := base.OUT / f"repeat{i}.json").exists()), None)
    if f is None:
        raise SystemExit("the comparison has been made")
    base.write_new(f, head | {"schema": "om_spk2b_repeat_v1", "trials": n, "sha256": h.hexdigest()})
    return {"file": f.name, "identical": repeats_identical()}


def run(seal: str) -> None:
    if (base.HOST / "analysis_shown.json").exists() or (base.OUT / "analysis.json").exists():
        raise SystemExit("the values have been shown; no seed starts any more")
    if not all((base.OUT / f"repeat{i}.json").exists() for i in (1, 2)):
        raise SystemExit("run the repeat step twice first")
    now = base.guard(seal)
    for s in SEEDS:
        if base.load(s) is None:
            if why := why_lost(s):
                raise SystemExit(f"seed {s}: S7, {why}; the run has ended")
            if any(r[k] != now[k] for r in all_starts(s) for k in VERSIONS):
                raise SystemExit(f"seed {s} started with other versions; restore them before it starts again")
    stop = threading.Event()

    def beats() -> None:
        while not stop.wait(BEAT_S):
            beat()

    _alive.clear()
    threading.Thread(target=beats, daemon=True).start()
    try:
        base.run(seal)
    except Exception as e:
        for f in _alive:
            seed = int(f.name[4:8])
            if base.load(seed) is None:
                write_new(base.HOST / f"seed{seed}_failed.json", {"seed": seed, "error": type(e).__name__})
        raise
    finally:
        stop.set()


def main(argv: list[str]) -> int:
    if argv[:1] in (["repeat"], ["run"]) and len(argv) == 2:
        with alone():
            print((repeat if argv[0] == "repeat" else run)(argv[1]))
    elif argv[:1] in (["check"], ["analyse"]):
        with alone():
            return base.main(argv)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
