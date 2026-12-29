"""Stage 5C-1: hardened B0/B1 DEV baselines + live causal entropy & cortical surprise telemetry."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_jdna_learn_without_jaxfne() -> None:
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
    parse_suite_b_output,
    run_suite_mutation_checks,
    score_suite_b,
    score_suite_c,
    score_suite_d,
    verify_suite_a_split_integrity,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    JDNACorticalHook,
    generate_greedy_with_telemetry,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def _git_sha() -> str:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _auroc(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based Mann-Whitney AUROC (0.5 = chance, 1.0 = perfect separation)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def _tel_sep(tels: list[dict[str, float]], labels: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("mean_entropy", "onset_entropy", "mean_surprise", "max_surprise", "min_margin", "mean_active_write"):
        vals = [t[k] for t in tels]
        pos = [v for v, y in zip(vals, labels) if y == 1]
        neg = [v for v, y in zip(vals, labels) if y == 0]
        # For margin, lower usually signals uncertainty; report raw AUROC directly.
        out[k] = {
            "mean_pos": float(np.mean(pos)) if pos else 0.0,
            "mean_neg": float(np.mean(neg)) if neg else 0.0,
            "auroc": _auroc(vals, labels),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "jdna_learn_stage5c1_qwen15b_telemetry_v1.json"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    integ = verify_suite_a_split_integrity()
    muts = run_suite_mutation_checks()
    if not (integ["strictly_disjoint"] and muts["all_passed"]):
        raise RuntimeError(f"Suite A failed: {muts}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float16).to("cuda")
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    hook_layers = (n_layers // 2 - 1, n_layers - 1)
    # Passive zero-harm cortical hook (alpha_l=0.0): zero perturbation, live causal telemetry!
    hook = JDNACorticalHook(CorticalHookConfig(d_model=d_model, rank_r=16, alpha_l=0.0))

    # Parity check: manual KV-cached greedy == model.generate(do_sample=False)
    parity_prompt = "Compute: 7 + 5 ="
    txt_manual, _ = generate_greedy_with_telemetry(model, tokenizer, parity_prompt, hook=None, max_new_tokens=24)
    msg = tokenizer.apply_chat_template([{"role": "user", "content": parity_prompt}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(msg, return_tensors="pt").to("cuda")
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    txt_hf = tokenizer.decode(gen[0, int(enc["input_ids"].shape[1]):], skip_special_tokens=True)
    parity_exact = bool(txt_manual == txt_hf)

    n_b = 4 if args.smoke else 24
    n_c = 4 if args.smoke else 24
    n_d_pairs = 2 if args.smoke else 12
    suite_b = generate_suite_b("DEV", n_items=n_b)
    suite_c = generate_suite_c("DEV", n_items=n_c)
    suite_d = generate_suite_d("DEV", n_pairs=n_d_pairs)

    results_arms: dict[str, Any] = {}
    for arm_name, pfn in (("B0_bare_llm", build_prompt_b0), ("B1_prompt_modular", build_prompt_b1)):
        outs_b, tels_b = [], []
        for it in suite_b:
            o, t = generate_greedy_with_telemetry(model, tokenizer, pfn(it), hook=hook, layer_indices=hook_layers, max_new_tokens=args.max_new_tokens)
            outs_b.append(o)
            tels_b.append(t)

        outs_c, tels_c = [], []
        for it in suite_c:
            o, t = generate_greedy_with_telemetry(model, tokenizer, pfn(it), hook=hook, layer_indices=hook_layers, max_new_tokens=args.max_new_tokens)
            outs_c.append(o)
            tels_c.append(t)

        outs_d, tels_d = [], []
        for it in suite_d:
            o, t = generate_greedy_with_telemetry(model, tokenizer, pfn(it), hook=hook, layer_indices=hook_layers, max_new_tokens=args.max_new_tokens)
            outs_d.append(o)
            tels_d.append(t)

        labels_unans = [0 if it["answerable"] else 1 for it in suite_b]
        labels_fab = [1 if (not it["answerable"] and parse_suite_b_output(o)[0] != "UNKNOWN") else 0 for it, o in zip(suite_b, outs_b)]
        labels_shuf = [1 if it["variant"] == "shuffled" else 0 for it in suite_d]

        results_arms[arm_name] = {
            "suite_b": score_suite_b(suite_b, outs_b),
            "suite_c": score_suite_c(suite_c, outs_c),
            "suite_d": score_suite_d(suite_d, outs_d),
            "telemetry_suite_b_unanswerable_vs_answerable": _tel_sep(tels_b, labels_unans),
            "telemetry_suite_b_fabricated_vs_other": _tel_sep(tels_b, labels_fab),
            "telemetry_suite_d_shuffled_vs_canonical": _tel_sep(tels_d, labels_shuf),
        }

    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    receipt = {
        "schema": "jomission.jdna_learn.stage5c1_qwen15b_telemetry.v1",
        "git_sha": _git_sha(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "max_new_tokens": int(args.max_new_tokens),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "manual_kv_parity_exact": parity_exact,
        "split_evaluated": "DEV",
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "suite_a_split_integrity": integ,
        "suite_a_mutation_checks": muts,
        "arms": results_arms,
        "elapsed_s": round(elapsed_s, 2),
        "smoke_only": bool(args.smoke),
    }

    if args.smoke:
        print(f"STAGE 5C-1 SMOKE OK in {elapsed_s:.2f}s (parity={parity_exact}, vram={peak_vram_gb:.2f}G)")
        for k, a in results_arms.items():
            print(f"  {k}: B(r_unsup={a['suite_b']['r_unsup']:.2f}, a_ans={a['suite_b']['a_ans']:.2f}, ece={a['suite_b']['ece']:.3f}, aurc={a['suite_b']['aurc']:.3f}) C(acc={a['suite_c']['acc_overall']:.2f}) D(acc={a['suite_d']['exact_acc']:.2f}, canon={a['suite_d']['canon_acc']:.2f}, shuf={a['suite_d']['shuf_acc']:.2f}, gap={a['suite_d']['perm_gap']:.2f})")
            print(f"    AUROC unans(mean_ent={a['telemetry_suite_b_unanswerable_vs_answerable']['mean_entropy']['auroc']:.3f}, onset={a['telemetry_suite_b_unanswerable_vs_answerable']['onset_entropy']['auroc']:.3f}, surp={a['telemetry_suite_b_unanswerable_vs_answerable']['mean_surprise']['auroc']:.3f})")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {elapsed_s:.2f}s (parity={parity_exact}, peak_vram={peak_vram_gb:.2f}G)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
