"""Runner for Tier 1 Lite Rung 2: Fixation + Laminar Flash Propagation (AdexEph TFNE, dt=0.1 ms)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r2_flash import run_lite_r2_qualification


def main() -> int:
    fig_dir = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"
    out_path = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r2_flash_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = run_lite_r2_qualification(fig_dir=fig_dir)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    hm = receipt["high_flash_metrics"]["areas"]
    print(
        f"LITE_R2_DONE passed={receipt['passed']} all_finite={receipt['all_finite']} "
        f"succ={receipt['arms']['high_flash']['n_completed']}/10 "
        f"err={receipt['arms']['high_flash']['active_err']['mean']:.4f} "
        f"dR_V1={hm['V1']['evoked_e_hz']['mean']:.2f} "
        f"dR_V4={hm['V4']['evoked_e_hz']['mean']:.2f} "
        f"dR_PFC={hm['PFC']['evoked_e_hz']['mean']:.2f} "
        f"t20=({hm['V1']['t20_ms']['mean'] if hm['V1']['t20_ms'] else 'nan'}, "
        f"{hm['V4']['t20_ms']['mean'] if hm['V4']['t20_ms'] else 'nan'}, "
        f"{hm['PFC']['t20_ms']['mean'] if hm['PFC']['t20_ms'] else 'nan'}) "
        f"max_rel_diff={receipt['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={receipt['gates']} elapsed={receipt['elapsed_s']:.1f}s out={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
