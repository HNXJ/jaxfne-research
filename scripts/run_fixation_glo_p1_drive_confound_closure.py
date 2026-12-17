#!/usr/bin/env python3
"""Run Fixation-GLO P1 drive-confound closure (6 targeted matched-drive cells)."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_dt_invariant_qualification import DEV_SEEDS_4  # noqa: E402
from jomission.fixation_boat.glo_hierarchy_audit import guard_seed  # noqa: E402
from jomission.fixation_boat.glo_p1_drive_confound_closure import eval_p1_drive_confound_closure  # noqa: E402

P1_REF = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_norm_and_decoding_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_drive_confound_closure_v1.json"


def main() -> None:
    for s in DEV_SEEDS_4:
        guard_seed(s)
    print(f"[GLO-P1-Closure] Running 6 matched-drive cells on seeds={DEV_SEEDS_4}...", flush=True)
    out = eval_p1_drive_confound_closure(P1_REF, DEV_SEEDS_4, dt_ms=1.0, n_hab=40, n_main=60)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-P1-Closure] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
