"""Runner for Stage 6B fair-comparator synthetic causal mechanism development.

Pure-NumPy CPU execution: symmetric calibration on CAL_SEEDS_4 (S0+S1 only),
then frozen evaluation on DEV_SEEDS_8=[12018..12025]. Never accesses SEAL_TEST,
JDNA_LEARN_CONF_SEEDS_8, or empirical omission data.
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

from jomission.jdna_learn.causal_shift_bench import REGIMES  # noqa: E402
from jomission.jdna_learn.stage6b_mechanism_dev import ALL_EVAL_ARMS, run_stage6b  # noqa: E402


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

    result = run_stage6b()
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
    print("chosen_eta:", result["calibration"]["chosen_eta"], "primary_jdna:", result["calibration"]["jdna_primary_cal_s1"])
    print("static_lora_vs_probe_max_diff:", f"{result['static_lora_vs_probe_max_diff']:.4f}")
    print("criteria:", result["criteria"]["criteria"])
    for reg in REGIMES:
        print(f"  [{reg}]")
        for arm in ALL_EVAL_ARMS:
            row = result["summary"][reg][arm]
            print(
                f"    {arm:22s} acc={row['post_shift_acc']:.4f} reg={row['post_shift_regret']:7.2f} "
                f"rec80={row['recovery_steps_80']:5.1f} ret16={row['return_acc_16']:.4f} "
                f"mdz={row['mean_delta_z_norm']:.3f} mdw={row['mean_delta_w_norm']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
