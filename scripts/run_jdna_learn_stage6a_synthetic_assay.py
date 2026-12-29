"""Runner for Stage 6A minimal shared causal JDNA benchmark & assay sensitivity.

Pure-NumPy CPU execution over DEV_SEEDS_8 = [12018..12025]. Never accesses
SEAL_TEST, JDNA_LEARN_CONF_SEEDS_8, or empirical omission data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.jdna_learn.causal_shift_bench import REGIMES, SIX_ARMS, run_benchmark  # noqa: E402


def _git_info() -> tuple[str, bool]:
    r_sha = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    r_st = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True, text=True, check=False,
    )
    sha = r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"
    dirty = bool(r_st.stdout.strip()) if r_st.returncode == 0 else True
    return sha, dirty


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    result = run_benchmark()
    result["git_sha"] = git_sha
    result["code_dirty"] = code_dirty
    result["script_sha256"] = script_sha256
    result["elapsed_s"] = float(time.perf_counter() - t0)
    result["seal_test_accessed"] = False
    result["conf_seeds_accessed"] = False
    result["empirical_omission_data_accessed"] = False

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path} ({result['elapsed_s']:.2f}s)")
    print(f"assay_sensitivity: all_passed={result['assay_sensitivity']['all_passed']} checks={result['assay_sensitivity']['checks']}")
    print("analytical_bayes_bounds:", result["analytical_bayes_bounds"])
    print("tradeoff:", result["analytical_plasticity_stability_tradeoff"])
    for reg in REGIMES:
        print(f"  [{reg}]")
        for arm in SIX_ARMS:
            row = result["summary"][reg][arm]
            print(
                f"    {arm:26s} post_acc={row['post_shift_acc']:.4f} "
                f"post_reg={row['post_shift_regret']:7.2f} rec80={row['recovery_steps_80']:5.1f} "
                f"ret16={row['return_acc_16']:.4f} max|z-z0|={row['max_abs_vs_host']:.3f}"
            )
        pc = result["paired_contrasts"][reg]["jdna_minus_online_lora_post_regret"]
        print(f"    Δregret(JDNA - LoRA) = {pc['mean']:.2f} {pc['ci95']}")
        for da in ("JDNA_no_slow_anchor", "JDNA_no_fb"):
            dr = result["diagnostics"][reg][da]
            print(
                f"    [diag] {da:19s} post_acc={dr['post_shift_acc']:.4f} "
                f"post_reg={dr['post_shift_regret']:7.2f} rec80={dr['recovery_steps_80']:5.1f} "
                f"ret16={dr['return_acc_16']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
