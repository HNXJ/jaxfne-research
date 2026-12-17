#!/usr/bin/env python3
"""Execute frozen Fixation-GLO P2 multiscale temporal RF comparison on jaxfne==0.5.17."""
from __future__ import annotations

import json
import pathlib
import sys

import jaxfne

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed  # noqa: E402
from jomission.fixation_boat.glo_p2_multiscale_rf import eval_p2_multiscale_rf  # noqa: E402
from jomission.fixation_boat.glo_uncertainty_and_rf_tradeoff import DEV_SEEDS_8  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiscale_rf_v1.json"


def main() -> None:
    for s in DEV_SEEDS_8:
        guard_seed(s)
    print(f"[GLO-P2] Running 8-seed matched-budget P2 on jaxfne=={jaxfne.__version__} (seeds={DEV_SEEDS_8})...", flush=True)
    out = eval_p2_multiscale_rf(DEV_SEEDS_8, jitter_ms_list=(0.0, 40.0, 80.0), dt_ms=1.0, n_hab=40, n_main=60)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-P2] Verdict={out['decision_verdict']['verdict']} in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
