"""Run jdna-learn Stage 1B Rung 1 v2 benchmark (additive receipt)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.jdna_learn.hdp_cascade import register_jdna_learn_hdp_rule  # noqa: E402
from jomission.jdna_learn.rung1_benchmark import DEV_SEEDS_8  # noqa: E402
from jomission.jdna_learn.rung1_v2_benchmark import run_rung1_v2_suite  # noqa: E402


def _git_sha() -> str:
    r = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "jdna_learn_stage1b_rung1_v2.json"),
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    import jaxfne

    t0 = time.perf_counter()
    rule_name = register_jdna_learn_hdp_rule()
    seeds = (DEV_SEEDS_8[0],) if args.smoke else DEV_SEEDS_8
    payload = run_rung1_v2_suite(seeds=seeds)
    elapsed_s = time.perf_counter() - t0

    receipt = {
        **payload,
        "git_sha": _git_sha(),
        "jaxfne_version": getattr(jaxfne, "__version__", "unknown"),
        "registered_hdp_rule": rule_name,
        "empirical_omission_data_accessed": False,
        "conf_seeds_accessed": False,
        "elapsed_s": round(elapsed_s, 3),
        "smoke_only": bool(args.smoke),
    }

    if args.smoke:
        print(f"RUNG1 V2 SMOKE OK in {elapsed_s:.2f}s (b2={receipt['b2_deltanet_tuned']})")
        for arm, v in receipt["summary"].items():
            print(
                f"  {arm:20s} ov={v['mse_overall']['mean']:.4f} "
                f"shk15={v['mse_p3_shock4x_first15']['mean']:.4f} "
                f"rev15={v['mse_p5_revisitA_first15']['mean']:.4f} "
                f"wr_pred={v['write_rate_p4_pred_only']['mean']:.3f} "
                f"wr_bst={v['write_rate_p4_burst_only']['mean']:.3f}"
            )
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {elapsed_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
