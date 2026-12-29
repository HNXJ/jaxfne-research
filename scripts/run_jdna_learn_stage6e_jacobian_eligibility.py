"""Runner for Stage 6E Jacobian-propagating eligibility vs exact RTRL & buffers.

CPU-only pure NumPy. Hard numerical gradient verification (F1) runs BEFORE any
learning experiments and aborts non-zero on failure. Symmetric calibration runs
on CAL_SEEDS_4 (R0+R1 only), then frozen evaluation on DEV_SEEDS_8=[12018..12025].
Never accesses SEAL_TEST, JDNA_LEARN_CONF_SEEDS_8, or empirical omission data.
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

from jomission.jdna_learn.stage6e_jacobian_eligibility import ALL_ARMS_6E, REGIMES_6E, run_stage6e  # noqa: E402


def _git_info() -> tuple[str, bool]:
    r_sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    r_st = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return (r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"), (bool(r_st.stdout.strip()) if r_st.returncode == 0 else True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    result = run_stage6e()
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

    gv = result["gradient_verification"]
    print(f"wrote {out_path} ({result['elapsed_s']:.2f}s)")
    print(
        f"F1_grad_ok={gv['all_passed']} rtrl_fd_abs={gv['rtrl_vs_fd']['max_abs_err']:.3e} "
        f"diag_eq_rtrl={gv['diag_wrec_diagjac_vs_rtrl']['max_abs_err']:.3e} "
        f"bptt1_eq_tr1={gv['bptt1_vs_trunc1_rtrl']['max_abs_err']:.3e} "
        f"d0_err={gv['diag_zero_reduction_max_abs_err']:.3e}"
    )
    print("chosen_eta_r12:", result["calibration_r12"]["chosen_eta"])
    print("chosen_eta_r4:", result["calibration_r4"]["chosen_eta"])
    print("f2_checks:", result["criteria"]["f2_checks"])
    print("criteria:", result["criteria"]["criteria"])
    print("F6_branch_disposition:", result["criteria"]["F6_branch_disposition"])
    for reg in REGIMES_6E:
        print(f"  [{reg}]")
        for arm in ALL_ARMS_6E:
            row = result["summary"][reg][arm]
            print(
                f"    {arm:20s} acc={row['post_shift_acc']:.4f} tail={row['tail_acc_200']:.4f} "
                f"reg={row['post_shift_regret']:7.2f} conv60={row['conv_step_60']:6.1f} "
                f"mdz={row['mean_delta_z_norm']:.3f} mdw={row['mean_delta_w_norm']:.3f} "
                f"mdh={row['mean_delta_hid_norm']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
