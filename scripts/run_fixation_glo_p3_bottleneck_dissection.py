"""Run Fixation-GLO P3 minimal 2x2 bottleneck dissection on jaxfne==0.5.17."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.fixation_boat.glo_p3_bottleneck_dissection import eval_p3_bottleneck_dissection

OUT_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p3_bottleneck_dissection_v1.json"


def main() -> None:
    res = eval_p3_bottleneck_dissection()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-P3] Verdict={res['decision_verdict']['verdict']} in {res['runtime_s']:.2f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
