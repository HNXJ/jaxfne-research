"""Runner for Tier 1 Lite Rung 3: Continuous Non-Reset Long-Term Habituation (AdexEph TFNE, dt=0.1 ms)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r3_lthab import run_lite_r3_qualification


def main() -> int:
    fig_dir = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"
    out_path = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r3_lthab_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = run_lite_r3_qualification(fig_dir=fig_dir)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    hm = receipt["hab_full_metrics"]["areas"]
    print(
        f"LITE_R3_DONE passed={receipt['passed']} all_finite={receipt['all_finite']} "
        f"succ={receipt['arms']['hab_full']['n_completed']}/10 "
        f"err={receipt['arms']['hab_full']['active_err']['mean']:.4f} "
        f"Hdrop=({hm['V1']['h_drop_hz']['mean']:.2f}, {hm['V4']['h_drop_hz']['mean']:.2f}, {hm['PFC']['h_drop_hz']['mean']:.2f}) "
        f"Rec=({hm['V1']['rec_hz']['mean']:.2f}, {hm['V4']['rec_hz']['mean']:.2f}, {hm['PFC']['rec_hz']['mean']:.2f}) "
        f"max_rel_diff={receipt['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={receipt['gates']} elapsed={receipt['elapsed_s']:.1f}s out={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
