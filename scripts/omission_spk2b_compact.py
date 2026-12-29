"""OM-SPK-2B: the tracked extract of the eight seed files, which are too large for git (2.8 MB each).

    python scripts/omission_spk2b_compact.py

Keeps each seed's summary, the predicted force on every omitted test trial and the SHA-256 of the full file.
The claims can be recomputed from the extract; the full files hold every trial and the readout weights.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "omission_theory" / "om_spk2b"
SEEDS = range(8035, 8043)
LARGE = ("per_trial", "per_trial_rows", "trials", "phase", "learning_rate", "readout_weights")


def extract(path: Path) -> dict:
    raw = path.read_bytes()
    r = json.loads(raw)
    shown = [t.split("/") for t in r["trials"]["blocks"]]
    keep = [i for i, (seen, _) in enumerate(shown) if seen == "AAAO" and r["phase"][i] == "test"]
    return {k: v for k, v in r.items() if k not in LARGE} | {
        "first_context": shown[0][1],
        "omitted_test_trials": {"trial": keep, "context": [shown[i][1] for i in keep],
                                "P": {n: [r["per_trial"]["P"][row][i] for i in keep] for row, n in enumerate(r["per_trial_rows"])}},
        "full_file": {"name": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()},
    }


if __name__ == "__main__":
    out = RES / "seeds_compact.json"
    text = json.dumps({"schema": "om_spk2b_compact_v1", "seeds": [extract(RES / f"seed{s}.json") for s in SEEDS]}, separators=(",", ":"))
    out.write_text(text.replace('{"S7_runtime', '\n{"S7_runtime') + "\n", encoding="utf-8")
    print(out, out.stat().st_size)
