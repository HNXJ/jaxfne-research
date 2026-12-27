"""Run jdna-learn Stage 2C delayed scalar-population axonal CTC benchmark."""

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
from jomission.jdna_learn.rung2_delayed_ctc import run_rung2_delayed_ctc_suite  # noqa: E402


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
        default=str(REPO_ROOT / "results" / "jdna_learn_stage2c_delayed_ctc_v1.json"),
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    import jaxfne

    t0 = time.perf_counter()
    rule_name = register_jdna_learn_hdp_rule()
    seeds = (DEV_SEEDS_8[0],) if args.smoke else DEV_SEEDS_8
    payload = run_rung2_delayed_ctc_suite(seeds=seeds)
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
        print(f"STAGE 2C DELAYED CTC SMOKE OK in {elapsed_s:.2f}s")
        for arm, v in receipt["summary"].items():
            extra = ""
            if "mean_sp_in" in v:
                extra = f" sp_in={v['mean_sp_in']['mean']:.4f} coinc={v['mean_stdp_coinc']['mean']:.4f}"
            print(f"  {arm:26s} acc={v['acc_overall']['mean']:.3f} ce={v['ce_overall']['mean']:.3f}{extra}")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {elapsed_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
