#!/usr/bin/env python3
"""Run Fixation-GLO P1: RF normalization (raw/global/local) x held-out trial population decoding."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_dt_invariant_qualification import DEV_SEEDS_4  # noqa: E402
from jomission.fixation_boat.glo_hierarchy_audit import guard_seed  # noqa: E402
from jomission.fixation_boat.glo_p1_norm_and_decoding import eval_p1_normalization_and_decoding  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_norm_and_decoding_v1.json"


def main() -> None:
    for s in DEV_SEEDS_4:
        guard_seed(s)
    print(f"[GLO-P1] Running raw/global/local normalization x sigma_h x jitter on seeds={DEV_SEEDS_4}...", flush=True)
    out = eval_p1_normalization_and_decoding(
        DEV_SEEDS_4,
        sigma_list=(0.015, 0.025, 0.040, 0.080),
        jitter_ms_list=(0.0, 80.0),
        dt_ms=1.0,
        n_hab=40,
        n_main=60,
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-P1] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
