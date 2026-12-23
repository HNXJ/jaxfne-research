"""usage: submit.py AGENT GENOME.json --note "what changed and why" [--parent ID]
Hands a genome to the referee, waits for the test and prints the result. Everything handed in is public at once."""
import argparse
import json
import time
import uuid
from pathlib import Path

ARENA = Path(__file__).resolve().parent / "arena"
ap = argparse.ArgumentParser()
ap.add_argument("agent", choices=("opus", "sonnet", "haiku", "neon", "helium", "hydrogen"))
ap.add_argument("genome", type=Path)
ap.add_argument("--note", required=True)
ap.add_argument("--parent")
a = ap.parse_args()
raw = json.loads(a.genome.read_text())
clock = json.loads((ARENA / "public/CLOCK.json").read_text())
if time.time() > clock["end"]:
    raise SystemExit("the contest is over")
token = uuid.uuid4().hex[:12]
tmp = ARENA / "inbox" / a.agent / f"{token}.part"
tmp.write_text(json.dumps({"genome": raw.get("genome", raw), "note": a.note, "parent": a.parent}))
tmp.rename(tmp.with_suffix(".json"))
seen = 0
while True:
    lines = (ARENA / "public/LEDGER.jsonl").read_text().splitlines() if (ARENA / "public/LEDGER.jsonl").exists() else []
    for x in lines[seen:]:
        e = json.loads(x)
        if e["token"] == token:
            r = e["result"]
            print(json.dumps({k: v for k, v in r.items() if k != "canonical"}, indent=1))
            print(f"{e['id']}: {'PASS' if r.get('passed') else 'FAIL'}, {r.get('bytes', '?')} bytes; {max(0, clock['end'] - time.time()) / 60:.1f} minutes left")
            raise SystemExit(0)
    seen = len(lines)
    if (ARENA / "public/CLOSED").exists():
        raise SystemExit("the contest closed before this was tested")
    time.sleep(1)
