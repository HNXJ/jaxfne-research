"""Referee of the JDNA contest: tests what arrives in arena/inbox/<agent>/, in turn, and publishes everything in arena/public/.

usage: referee.py --workers 4 --minutes 60
One running test per agent, the agent served longest ago first. A genome that was tested before gets the old result. Closing: nothing that
arrives after the deadline counts; what arrived before is still tested.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

C = Path(__file__).resolve().parent
ARENA = C / "arena"
INBOX, PUBLIC, WORK = ARENA / "inbox", ARENA / "public", C / "work"
AGENTS = ("opus", "sonnet", "haiku", "neon", "helium", "hydrogen")
MAX_PER_AGENT, PUBLIC_SEEDS, TIME_LIMIT_S = 40, ["1", "2"], 900
ENV = {**os.environ, "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
       "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
PY = sys.executable


def put(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def clock(t):
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S")


def line(e):
    r = e["result"]
    if "error" in r:
        return f"error: {r['error'][:160]}"
    if r["shape"]:
        return "not allowed: " + "; ".join(r["shape"])
    seen = "; ".join(f"{x['size']} s{x['seed']}: B {x['B_before']:.1f}->{x['B_after']:.1f}, D {x['D_after']:.1f} Hz, E {x['rate_E'][0]:.1f}->{x['rate_E'][1]:.1f}, "
                     f"I {x['rate_I'][0]:.1f}->{x['rate_I'][1]:.1f}" for x in r["runs"])
    return ("PASS. " if r["passed"] else "failed " + ", ".join(r["failed"]) + ". ") + seen


def board(ledger, start, end):
    ok = sorted((e for e in ledger if e["result"].get("passed")), key=lambda e: (e["result"]["bytes"], e["result"]["numbers"], e["arrived"]))
    best, records = None, []
    for e in ledger:
        if e["result"].get("passed") and (best is None or e["result"]["bytes"] < best):
            records.append((e["id"], e["agent"], None if best is None else best - e["result"]["bytes"], e["result"]["bytes"]))
            best = e["result"]["bytes"]
    out = [f"# Board at {clock(time.time())}", "", f"Open from {clock(start)} to {clock(end)}. {len(ledger)} genomes tested, {len(ok)} passed on the public seeds.", "",
           "## Passed, smallest first", "", "| id | agent | bytes | numbers | cells | synapses | parent | genome (canonical) |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {e['id']} | {e['agent']} | {e['result']['bytes']} | {e['result']['numbers']} | {e['result']['cells']} | {e['result']['synapses']} | {e.get('parent') or '-'} | `{e['result']['canonical']}` |" for e in ok[:15]]
    out += ["", "## Records in order", ""] + [f"- {i}: {b} bytes" + ("" if cut is None else f" ({cut} fewer than the record before)") for i, _, cut, b in records]
    out += ["", "## Everything tested, newest first", ""]
    for e in reversed(ledger):
        out.append(f"- **{e['id']}** {clock(e['done'])}, {e['result'].get('bytes', '?')} bytes, parent {e.get('parent') or '-'}: {line(e)}\n  - note: {str(e.get('note') or '')[:600]}"
                   + (f"\n  - genome: `{e['result']['canonical']}`" if e["result"].get("canonical") else ""))
    put(PUBLIC / "BOARD.md", "\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=60)
    a = ap.parse_args()
    for d in [PUBLIC, WORK, *[INBOX / x for x in AGENTS]]:
        d.mkdir(parents=True, exist_ok=True)
    start = time.time()
    end = start + 60 * a.minutes
    put(PUBLIC / "CLOCK.json", json.dumps({"start": start, "end": end, "start_local": clock(start), "end_local": clock(end)}) + "\n")
    ledger, running, known, taken, last = [], {}, {}, {x: 0 for x in AGENTS}, {x: 0.0 for x in AGENTS}
    board(ledger, start, end)
    number = 0
    print(f"open {clock(start)} to {clock(end)}", flush=True)

    def publish(entry):
        entry["done"] = time.time()
        ledger.append(entry)
        put(PUBLIC / f"{entry['id']}.json", json.dumps(entry, indent=1) + "\n")
        with open(PUBLIC / "LEDGER.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        board(ledger, start, end)
        print(f"{clock(time.time())} {entry['id']} {entry['result'].get('bytes', '?')} bytes: {line(entry)[:200]}", flush=True)

    while True:
        for key, (p, entry, out, log) in list(running.items()):
            if p.poll() is None and time.time() - entry["begun"] < TIME_LIMIT_S:
                continue
            if p.poll() is None:
                p.kill()
                p.wait()
                entry["result"] = {"error": f"the test took more than {TIME_LIMIT_S} s"}
            else:
                try:
                    entry["result"] = json.loads(out.read_text())
                except Exception:
                    tail = [x for x in log.read_text().strip().splitlines() if x.strip()]
                    entry["result"] = {"error": tail[-1] if tail else "no output"}
            del running[key]
            can = entry["result"].get("canonical")
            if can:
                known.setdefault(can, entry["id"])
            publish(entry)
        waiting = {}
        for x in AGENTS:
            if x in running:
                continue
            files = sorted((f for f in (INBOX / x).glob("*.json")), key=lambda f: f.stat().st_mtime)
            if files:
                waiting[x] = files[0]
        for x in sorted(waiting, key=lambda k: last[k]):
            if len(running) >= a.workers:
                break
            f = waiting[x]
            arrived = f.stat().st_mtime
            number += 1
            entry = {"id": f"{number:03d}-{x}", "agent": x, "token": f.stem, "arrived": arrived, "begun": time.time()}
            try:
                sub = json.loads(f.read_text())
                entry.update(note=str(sub.get("note", "")), parent=sub.get("parent"), genome=sub["genome"])
                sub["genome"].setdefault("name", entry["id"])
                sub["genome"].setdefault("seed", 0)
                assert isinstance(sub["genome"], dict)
            except Exception as e:
                sub, entry["result"] = None, {"error": f"unreadable submission: {type(e).__name__}: {e}"}
            f.rename(WORK / f"{entry['id']}.submission.json")
            last[x] = time.time()
            if arrived > end:
                entry["result"], sub = {"error": "arrived after the deadline"}, None
            elif taken[x] >= MAX_PER_AGENT:
                entry["result"], sub = {"error": f"no tests left ({MAX_PER_AGENT} used)"}, None
            if sub is None:
                publish(entry)
                continue
            taken[x] += 1
            gfile, out, log = WORK / f"{entry['id']}.genome.json", WORK / f"{entry['id']}.result.json", WORK / f"{entry['id']}.log"
            gfile.write_text(json.dumps(sub["genome"]))
            size = subprocess.run([PY, str(C / "size.py"), str(gfile)], env=ENV, capture_output=True, text=True)
            can = size.stdout.strip().splitlines()[-1].split(" ", 1)[1] if size.returncode == 0 and size.stdout.strip() else None
            if can in known:
                old = next(e for e in ledger if e["id"] == known[can])
                taken[x] -= 1
                entry["result"], entry["same_as"] = old["result"], old["id"]
                entry["result"] = {**old["result"], "passed": False, "failed": [f"same genome as {old['id']}, which keeps the credit"]}
                publish(entry)
                continue
            p = subprocess.Popen([PY, str(C / "bench.py"), str(gfile), "--seeds", *PUBLIC_SEEDS, "--out", str(out)], env=ENV, stdout=open(log, "w"), stderr=subprocess.STDOUT)
            running[x] = (p, entry, out, log)
        if time.time() > end and not running and not waiting:
            break
        time.sleep(0.5)
    put(PUBLIC / "CLOSED", clock(time.time()) + "\n")
    print("closed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
