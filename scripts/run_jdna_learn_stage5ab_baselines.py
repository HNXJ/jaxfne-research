"""Run Stage 5A (Theorem 1 zero-harm on frozen Qwen2.5-1.5B-Instruct) + Stage 5B (DEV Suites A-D B0 vs B1)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_jdna_learn_without_jaxfne() -> None:
    """Allow pure-PyTorch/NumPy Stage 5A/5B runner to import `jdna_learn` without `jaxfne`."""
    try:
        import jaxfne  # noqa: F401
        return
    except ImportError:
        pass
    pkg_dir = REPO_ROOT / "jomission" / "jdna_learn"
    if "jomission" not in sys.modules:
        m_root = types.ModuleType("jomission")
        m_root.__path__ = [str(REPO_ROOT / "jomission")]
        sys.modules["jomission"] = m_root
    if "jomission.jdna_learn" not in sys.modules:
        m_sub = types.ModuleType("jomission.jdna_learn")
        m_sub.__path__ = [str(pkg_dir)]
        sys.modules["jomission.jdna_learn"] = m_sub
    for mod_name in ("codec", "llm_suites", "local_llm_hook"):
        full = f"jomission.jdna_learn.{mod_name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{mod_name}.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)


_load_jdna_learn_without_jaxfne()

from jomission.jdna_learn.llm_suites import (  # noqa: E402
    build_prompt_b0,
    build_prompt_b1,
    generate_suite_b,
    generate_suite_c,
    generate_suite_d,
    run_suite_mutation_checks,
    verify_suite_a_split_integrity,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    compute_benign_perplexity,
    evaluate_arm_on_dev_suites,
    verify_hf_zero_harm,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

BENIGN_TEXTS = [
    "Cortical microcircuits balance recurrent excitation with fast perisomatic inhibition.",
    "A pure function returns the same output whenever given identical inputs.",
    "Modular software isolates independent state behind small stable interfaces.",
    "Matrix multiplication is associative but generally not commutative.",
    "Calibrated probabilities match empirical frequencies across confidence bins.",
    "Homeostatic plasticity stabilizes average neuronal firing rates over long timescales.",
    "Topological sorting orders every vertex before all vertices that depend on it.",
    "Scientific controls separate the hypothesized mechanism from nuisance covariates.",
]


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
        default=str(REPO_ROOT / "results" / "jdna_learn_stage5ab_qwen15b_baselines_v1.json"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    suite_a_integrity = verify_suite_a_split_integrity()
    suite_a_mutations = run_suite_mutation_checks()
    if not (suite_a_integrity["strictly_disjoint"] and suite_a_mutations["all_passed"]):
        raise RuntimeError("Suite A integrity or mutation check failed before model load!")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    hook_layers = (n_layers // 2 - 1, n_layers - 1)

    theorem1 = verify_hf_zero_harm(model, tokenizer, d_model=d_model, layer_indices=hook_layers)
    benign_ppl = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)

    n_b = 4 if args.smoke else 24
    n_c = 4 if args.smoke else 24
    n_d_pairs = 2 if args.smoke else 12

    suite_b = generate_suite_b("DEV", n_items=n_b)
    suite_c = generate_suite_c("DEV", n_items=n_c)
    suite_d = generate_suite_d("DEV", n_pairs=n_d_pairs)

    b0 = evaluate_arm_on_dev_suites(
        model, tokenizer, "B0_bare_llm", suite_b, suite_c, suite_d,
        prompt_fn=build_prompt_b0, max_new_tokens=args.max_new_tokens,
    )
    b1 = evaluate_arm_on_dev_suites(
        model, tokenizer, "B1_prompt_modular", suite_b, suite_c, suite_d,
        prompt_fn=build_prompt_b1, max_new_tokens=args.max_new_tokens,
    )
    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if device == "cuda" else 0.0
    )

    receipt = {
        "schema": "jomission.jdna_learn.stage5ab_qwen15b_baselines.v1",
        "git_sha": _git_sha(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "device": device,
        "dtype": str(dtype),
        "n_layers": n_layers,
        "d_model": d_model,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "split_evaluated": "DEV",
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "max_new_tokens": int(args.max_new_tokens),
        "suite_a_split_integrity": suite_a_integrity,
        "suite_a_mutation_checks": suite_a_mutations,
        "theorem1_real_llm": theorem1,
        "benign_perplexity_b0": round(benign_ppl, 4),
        "arms": {"B0_bare_llm": b0, "B1_prompt_modular": b1},
        "elapsed_s": round(elapsed_s, 2),
        "smoke_only": bool(args.smoke),
    }

    if args.smoke:
        print(f"STAGE 5AB SMOKE OK in {elapsed_s:.2f}s (device={device}, vram={peak_vram_gb:.2f}G)")
        print(f"  Theorem 1: zero_harm_max_abs_diff={theorem1['zero_harm_max_abs_diff']} probe_diff={theorem1['probe_max_abs_diff']:.4f} rel={theorem1['probe_max_rel_delta_norm']:.4f}")
        print(f"  Benign PPL B0: {benign_ppl:.3f}")
        for k, a in receipt["arms"].items():
            print(f"  {k}: B(r_unsup={a['suite_b']['r_unsup']:.2f}, a_ans={a['suite_b']['a_ans']:.2f}, aurc={a['suite_b']['aurc']:.3f}) C(acc={a['suite_c']['acc_overall']:.2f}) D(tau={a['suite_d']['kendall_tau']:.2f}, jump={a['suite_d']['r_jump']:.2f}, contam={a['suite_d']['r_contam']:.2f})")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {elapsed_s:.2f}s (peak_vram={peak_vram_gb:.2f}G)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
