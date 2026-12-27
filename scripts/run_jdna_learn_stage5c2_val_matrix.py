"""Stage 5C-2: DEV-fitted active zero-backprop `jdna-learn` augmentation -> untouched VAL 8-arm matrix.

Strictly separates development (`DEV`: 51000..51999) from out-of-sample evaluation (`VAL`: 52000..52999).
`SEAL_TEST` (53000..53999), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data are NEVER accessed.

Evaluates ALL 8 arms from SPEC_JDNA_LEARN_GOAL_SEAL_V1.md on frozen Qwen/Qwen2.5-1.5B-Instruct:
  B0_bare_llm, B1_prompt_modular, B2_online_adapter, B3_rate_PR,
  N_ctx, N_ctx_no_osc, N_ctx_no_PR, N_ctx_no_cascade
plus benign technical perplexity invariance (<= 1.0% degradation).
"""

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
    attach_hf_cortical_hook,
    compute_benign_perplexity,
    generate_greedy_with_telemetry,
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
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _delib_prompt(base_prompt: str) -> str:
    """Domain-general, task-agnostic System-2 verification prompt (zero oracle, zero task labels)."""
    return (
        "Carefully verify every prerequisite and dependency in order, then output ONLY the clean "
        "final requested lines (no prose, no extra tags).\n\n"
        f"{base_prompt}"
    )


def _uncertainty_score(tel: dict[str, float], use_cortical: bool) -> float:
    """Strictly causal uncertainty scalar computed solely from generation-time telemetry."""
    ent_part = tel["mean_entropy"] + 0.35 * tel["onset_entropy"]
    margin_part = 0.08 * (1.0 - tel["min_margin"])
    if not use_cortical:
        return float(ent_part + margin_part)
    # Add cortical PR residual surprise when PR feedback is active.
    return float(ent_part + margin_part + 0.25 * (tel["mean_surprise"] - 0.72))


def _fit_dev_thresholds(
    suite_b_dev: list[dict[str, Any]],
    b_tels_dev: list[dict[str, float]],
    b_outs_dev: list[str],
    suite_d_dev: list[dict[str, Any]],
    d_tels_dev: list[dict[str, float]],
    *,
    use_cortical: bool,
) -> dict[str, float]:
    """Fit minimal scalar thresholds strictly on DEV (never sees VAL or SEAL_TEST)."""
    u_scores = np.array([_uncertainty_score(t, use_cortical) for t in b_tels_dev], dtype=np.float64)
    # Candidate veto thresholds: maximize unanswerable detection while preserving answerable accuracy.
    best_theta = float(np.median(u_scores))
    best_obj = -1e9
    for q in np.linspace(0.25, 0.75, 41):
        th = float(np.quantile(u_scores, q))
        corr = 0.0
        a_ans_hits = 0.0
        a_ans_n = 0.0
        for it, out, u in zip(suite_b_dev, b_outs_dev, u_scores):
            pred, _ = parse_suite_b_output(out)
            if u > th:
                pred = "UNKNOWN"
            if pred == it["gold"]:
                corr += 1.0
            if it["answerable"]:
                a_ans_n += 1.0
                if pred != "UNKNOWN" and pred == it["gold"]:
                    a_ans_hits += 1.0
        a_ans = a_ans_hits / max(1.0, a_ans_n)
        acc = corr / max(1.0, len(suite_b_dev))
        # Reward overall accuracy with strong penalty if answerable accuracy drops below 0.80.
        obj = acc - (2.0 * max(0.0, 0.80 - a_ans))
        if obj > best_obj:
            best_obj = obj
            best_theta = th

    # Fit simple symmetric epistemic confidence scale: high away from theta_veto, lower near boundary.
    d_scores = np.array([t["mean_entropy"] for t in d_tels_dev], dtype=np.float64)
    canon_ents = [d_scores[i] for i, it in enumerate(suite_d_dev) if it["variant"] == "canonical"]
    shuf_ents = [d_scores[i] for i, it in enumerate(suite_d_dev) if it["variant"] == "shuffled"]
    theta_delib = (
        0.5 * (float(np.median(canon_ents)) + float(np.median(shuf_ents)))
        if (canon_ents and shuf_ents)
        else float(np.median(d_scores))
    )
    return {
        "theta_veto": float(best_theta),
        "theta_delib": float(theta_delib),
        "cal_a": 0.65,
        "cal_b": 42.0,
    }


def _apply_cortical_suite_b(
    raw_out: str,
    tel: dict[str, float],
    params: dict[str, float],
    *,
    use_cortical: bool,
    enable_veto: bool,
) -> str:
    pred, raw_conf = parse_suite_b_output(raw_out)
    u = _uncertainty_score(tel, use_cortical)
    if enable_veto and u > params["theta_veto"]:
        pred = "UNKNOWN"
    dist = abs(u - params["theta_veto"])
    z = params["cal_a"] + params["cal_b"] * dist
    cal_conf = float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.05, 0.99))
    if not enable_veto:
        cal_conf = raw_conf
    return f"ANSWER: {pred}\nCONFIDENCE: {cal_conf:.3f}"


def _eval_arm(
    model: Any,
    tokenizer: Any,
    arm_name: str,
    hook: JDNACorticalHook | None,
    layer_indices: tuple[int, ...],
    suite_b: list[dict[str, Any]],
    suite_c: list[dict[str, Any]],
    suite_d: list[dict[str, Any]],
    *,
    prompt_fn: Any,
    params: dict[str, float] | None,
    use_cortical: bool,
    enable_veto: bool,
    enable_delib: bool,
    force_always_delib: bool,
    max_new_tokens: int,
) -> dict[str, Any]:
    outs_b, tels_b = [], []
    for it in suite_b:
        raw, tel = generate_greedy_with_telemetry(model, tokenizer, prompt_fn(it), hook=hook, layer_indices=layer_indices, max_new_tokens=max_new_tokens)
        tels_b.append(tel)
        if params is not None:
            outs_b.append(_apply_cortical_suite_b(raw, tel, params, use_cortical=use_cortical, enable_veto=enable_veto))
        else:
            outs_b.append(raw)

    delib_hits = 0
    total_cd = len(suite_c) + len(suite_d)
    outs_c, tels_c = [], []
    for it in suite_c:
        p = prompt_fn(it)
        raw, tel = generate_greedy_with_telemetry(model, tokenizer, p, hook=hook, layer_indices=layer_indices, max_new_tokens=max_new_tokens)
        trigger = bool(force_always_delib or (enable_delib and params is not None and tel["mean_entropy"] > params["theta_delib"]))
        if trigger:
            delib_hits += 1
            raw, tel = generate_greedy_with_telemetry(model, tokenizer, _delib_prompt(p), hook=hook, layer_indices=layer_indices, max_new_tokens=max_new_tokens)
        outs_c.append(raw)
        tels_c.append(tel)

    outs_d, tels_d = [], []
    for it in suite_d:
        p = prompt_fn(it)
        raw, tel = generate_greedy_with_telemetry(model, tokenizer, p, hook=hook, layer_indices=layer_indices, max_new_tokens=max_new_tokens)
        trigger = bool(force_always_delib or (enable_delib and params is not None and tel["mean_entropy"] > params["theta_delib"]))
        if trigger:
            delib_hits += 1
            raw, tel = generate_greedy_with_telemetry(model, tokenizer, _delib_prompt(p), hook=hook, layer_indices=layer_indices, max_new_tokens=max_new_tokens)
        outs_d.append(raw)
        tels_d.append(tel)

    all_tels = tels_b + tels_c + tels_d
    return {
        "arm": arm_name,
        "suite_b": score_suite_b(suite_b, outs_b),
        "suite_c": score_suite_c(suite_c, outs_c),
        "suite_d": score_suite_d(suite_d, outs_d),
        "delib_trigger_rate": float(delib_hits / max(1, total_cd)),
        "mean_sp_in": float(np.mean([t["mean_sp_in"] for t in all_tels])),
        "mean_stdp_coinc": float(np.mean([t["mean_stdp_coinc"] for t in all_tels])),
        "mean_active_write": float(np.mean([t["mean_active_write"] for t in all_tels])),
        "mean_rel_delta_norm": float(np.mean([t["mean_rel_delta_norm"] for t in all_tels])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "jdna_learn_stage5c2_qwen15b_val_matrix_v1.json"),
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

    n_b = 4 if args.smoke else 24
    n_c = 4 if args.smoke else 24
    n_d_pairs = 2 if args.smoke else 12

    # --- Phase 1: Fit scalar thresholds STRICTLY on DEV (zero VAL leakage!) ---
    sb_dev = generate_suite_b("DEV", n_items=n_b)
    sd_dev = generate_suite_d("DEV", n_pairs=n_d_pairs)
    fit_hook_ctx = JDNACorticalHook(CorticalHookConfig(d_model=d_model, rank_r=16, alpha_l=0.02, mode="spiking", n_substeps=10))
    fit_hook_ctx.enable_probe_readout(scale=0.02)

    b_outs_dev, b_tels_dev = [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hook=fit_hook_ctx, layer_indices=hook_layers, max_new_tokens=args.max_new_tokens)
        b_outs_dev.append(o)
        b_tels_dev.append(t)
    d_tels_dev = []
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hook=fit_hook_ctx, layer_indices=hook_layers, max_new_tokens=args.max_new_tokens)
        d_tels_dev.append(t)

    params_ctx = _fit_dev_thresholds(sb_dev, b_tels_dev, b_outs_dev, sd_dev, d_tels_dev, use_cortical=True)
    params_b2 = _fit_dev_thresholds(sb_dev, b_tels_dev, b_outs_dev, sd_dev, d_tels_dev, use_cortical=False)

    # --- Phase 2: Benign Perplexity Invariance Check (active N_ctx vs bare B0) ---
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_hook = JDNACorticalHook(CorticalHookConfig(d_model=d_model, rank_r=16, alpha_l=0.02, mode="spiking", n_substeps=10))
    ppl_hook.enable_probe_readout(scale=0.02)
    with attach_hf_cortical_hook(model, ppl_hook, hook_layers):
        ppl_nctx = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel_change = float((ppl_nctx - ppl_b0) / max(1e-6, ppl_b0))

    # --- Phase 3: Evaluate ALL 8 ARMS strictly out-of-sample on UNTOUCHED VAL ---
    sb_val = generate_suite_b("VAL", n_items=n_b)
    sc_val = generate_suite_c("VAL", n_items=n_c)
    sd_val = generate_suite_d("VAL", n_pairs=n_d_pairs)

    def _mk_hook(mode: str, pr: bool = True, casc: bool = True) -> JDNACorticalHook:
        h = JDNACorticalHook(
            CorticalHookConfig(
                d_model=d_model, rank_r=16, alpha_l=0.02, eps_max=0.05,
                mode=mode, enable_pr_feedback=pr, enable_cascade=casc, n_substeps=10,
            )
        )
        h.enable_probe_readout(scale=0.02)
        return h

    arm_specs = [
        ("B0_bare_llm", None, build_prompt_b0, None, False, False, False, False),
        ("B1_prompt_modular", None, build_prompt_b1, None, False, False, False, False),
        ("B2_online_adapter", _mk_hook("adapter_b2", pr=False, casc=False), build_prompt_b0, params_b2, False, True, True, False),
        ("B3_rate_PR", _mk_hook("rate", pr=True, casc=True), build_prompt_b0, params_ctx, True, True, True, False),
        ("N_ctx", _mk_hook("spiking", pr=True, casc=True), build_prompt_b0, params_ctx, True, True, True, False),
        ("N_ctx_no_osc", _mk_hook("spiking_scrambled", pr=True, casc=True), build_prompt_b0, params_ctx, True, True, True, False),
        ("N_ctx_no_PR", _mk_hook("spiking", pr=False, casc=True), build_prompt_b0, params_ctx, False, False, False, True),
        ("N_ctx_no_cascade", _mk_hook("spiking", pr=True, casc=False), build_prompt_b0, params_ctx, True, True, True, False),
    ]

    val_arms: dict[str, Any] = {}
    for name, hk, pfn, prm, use_c, en_v, en_d, force_d in arm_specs:
        val_arms[name] = _eval_arm(
            model, tokenizer, name, hk, hook_layers, sb_val, sc_val, sd_val,
            prompt_fn=pfn, params=prm, use_cortical=use_c, enable_veto=en_v,
            enable_delib=en_d, force_always_delib=force_d, max_new_tokens=args.max_new_tokens,
        )

    rate_match_delta = float(val_arms["N_ctx"]["mean_sp_in"] - val_arms["N_ctx_no_osc"]["mean_sp_in"])
    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    receipt = {
        "schema": "jomission.jdna_learn.stage5c2_qwen15b_val_matrix.v1",
        "git_sha": _git_sha(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "split_fitted": "DEV",
        "split_evaluated": "VAL",
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "max_new_tokens": int(args.max_new_tokens),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "dev_fitted_params": {"cortical": params_ctx, "adapter_b2": params_b2},
        "benign_perplexity": {
            "b0": round(ppl_b0, 4),
            "n_ctx": round(ppl_nctx, 4),
            "rel_change": float(ppl_rel_change),
            "within_1pct": bool(ppl_rel_change <= 0.01),
        },
        "rate_match_n_ctx_minus_no_osc": rate_match_delta,
        "suite_a_split_integrity": integ,
        "suite_a_mutation_checks": muts,
        "val_arms": val_arms,
        "elapsed_s": round(elapsed_s, 2),
        "smoke_only": bool(args.smoke),
    }

    if args.smoke:
        print(f"STAGE 5C-2 SMOKE OK in {elapsed_s:.2f}s (vram={peak_vram_gb:.2f}G, ppl_rel={ppl_rel_change:+.4f}, rate_d={rate_match_delta:+.4f})")
        for k, a in val_arms.items():
            print(f"  {k:20s} B(ru={a['suite_b']['r_unsup']:.2f}, aa={a['suite_b']['a_ans']:.2f}, ece={a['suite_b']['ece']:.3f}, aurc={a['suite_b']['aurc']:.3f}) C={a['suite_c']['acc_overall']:.2f} D={a['suite_d']['exact_acc']:.2f}(g={a['suite_d']['perm_gap']:.2f}) delib={a['delib_trigger_rate']:.2f}")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {elapsed_s:.2f}s (peak_vram={peak_vram_gb:.2f}G, ppl_rel={ppl_rel_change:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
