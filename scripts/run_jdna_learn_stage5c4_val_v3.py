"""Stage 5C-4: Combined Best Recipe + True Cortical PR Gating -> untouched VAL v3 8-arm matrix.

Combines the verified findings of Stages 5C-2 and 5C-3 on Qwen2.5-1.5B-Instruct:
1. Per-layer independent cortical hooks (layers 13 & 27) with DEV-calibrated bounded
   (alpha_l, probe_scale) yielding measurably active float16 residuals (0 < |rel_ppl| <= 0.01).
2. Stationary 30-substep warmup inside JDNACorticalHook.reset_state() (|rate_match| < 0.005).
3. Hard-constrained DEV-only theta_veto (a_ans >= unvetoed DEV floor) + DEV-fitted (cal_a, cal_b).
4. Domain-general single-pass System-2 working-memory decode (`single_pass_deliberative_decode`)
   for BOTH Suite C and Suite D (replacing Stage 5C-3's fragmented two-phase split).
5. True cortical PR deliberation gating combining token entropy with cortical
   (mean_surprise, mean_active_write) for PR-enabled arms (non-PR adapter uses entropy only;
   N_ctx_no_PR forces delib = 1.0).

Strictly separates DEV (51000..51999) from VAL (52000..52999). SEAL_TEST (53000..53999),
JDNA_LEARN_CONF_SEEDS_8, and empirical omission data are NEVER accessed.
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
    _compute_ece_brier_aurc,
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
    attach_hf_cortical_hooks,
    compute_benign_perplexity,
    generate_greedy_with_telemetry,
    single_pass_deliberative_decode,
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
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _mk_layer_hooks(
    d_model: int,
    layer_indices: tuple[int, ...],
    *,
    mode: str,
    pr: bool = True,
    casc: bool = True,
    alpha_l: float,
    probe_scale: float,
    base_seed: int = 12018,
) -> dict[int, JDNACorticalHook]:
    """Create independent per-layer JDNACorticalHook instances (zero cross-layer state aliasing)."""
    out: dict[int, JDNACorticalHook] = {}
    for k, l_idx in enumerate(layer_indices):
        hk = JDNACorticalHook(
            CorticalHookConfig(
                d_model=d_model,
                rank_r=16,
                alpha_l=alpha_l,
                eps_max=0.05,
                mode=mode,
                enable_pr_feedback=pr,
                enable_cascade=casc,
                n_substeps=20,
                seed=base_seed + 17 * k,
            )
        )
        hk.enable_probe_readout(scale=probe_scale)
        out[l_idx] = hk
    return out


def _uncertainty_score(tel: dict[str, float], use_cortical: bool) -> float:
    ent_part = tel["mean_entropy"] + 0.35 * tel["answer_span_entropy"]
    margin_part = 0.06 * (1.0 - tel["answer_span_min_margin"])
    if not use_cortical:
        return float(ent_part + margin_part)
    return float(ent_part + margin_part + 0.15 * (tel["mean_surprise"] - 0.72))


def _delib_score(tel: dict[str, float], use_cortical: bool, pr_ref: dict[str, float] | None = None) -> float:
    """PR deliberation trigger score: entropy + (for cortical PR arms) standardized PR surprise & write."""
    if not use_cortical or pr_ref is None:
        return float(tel["mean_entropy"])
    s_std = max(1e-4, pr_ref["surp_std"])
    w_std = max(1e-4, pr_ref["write_std"])
    z_surp = (tel["mean_surprise"] - pr_ref["surp_mean"]) / s_std
    z_write = (tel["mean_active_write"] - pr_ref["write_mean"]) / w_std
    return float(tel["mean_entropy"] + 0.02 * z_surp + 0.02 * z_write)


def _fit_dev_params_constrained(
    suite_b_dev: list[dict[str, Any]],
    b_tels_dev: list[dict[str, float]],
    b_outs_dev: list[str],
    suite_d_dev: list[dict[str, Any]],
    d_tels_dev: list[dict[str, float]],
    *,
    use_cortical: bool,
) -> dict[str, Any]:
    """Fit theta_veto (hard a_ans >= unvetoed DEV floor), (cal_a, cal_b), and PR theta_delib on DEV."""
    unvetoed_dev_score = score_suite_b(suite_b_dev, b_outs_dev)
    a_ans_floor = float(unvetoed_dev_score["a_ans"])
    u_scores = np.array([_uncertainty_score(t, use_cortical) for t in b_tels_dev], dtype=np.float64)

    ans_corr_u = [
        float(u) for it, out, u in zip(suite_b_dev, b_outs_dev, u_scores)
        if it["answerable"] and parse_suite_b_output(out)[0] == it["gold"]
    ]
    safe_min = max(ans_corr_u) + 0.015 if ans_corr_u else float(np.median(u_scores))
    candidates = sorted(set(list(np.linspace(safe_min, float(np.max(u_scores)) + 0.05, 41)) + [safe_min]))

    best_theta = safe_min
    best_acc = -1.0
    for th in candidates:
        corr = 0.0
        ans_ok = 0.0
        ans_n = 0.0
        for it, out, u in zip(suite_b_dev, b_outs_dev, u_scores):
            pred, _ = parse_suite_b_output(out)
            if u > th:
                pred = "UNKNOWN"
            if pred == it["gold"]:
                corr += 1.0
            if it["answerable"]:
                ans_n += 1.0
                if pred != "UNKNOWN" and pred == it["gold"]:
                    ans_ok += 1.0
        a_ans = ans_ok / max(1.0, ans_n)
        if a_ans + 1e-9 < a_ans_floor:
            continue
        acc = corr / max(1.0, len(suite_b_dev))
        if acc > best_acc or (abs(acc - best_acc) < 1e-9 and th > best_theta):
            best_acc = acc
            best_theta = float(th)

    correct_vec = np.array([
        1.0 if ((("UNKNOWN" if u > best_theta else parse_suite_b_output(out)[0]) == it["gold"])) else 0.0
        for it, out, u in zip(suite_b_dev, b_outs_dev, u_scores)
    ], dtype=np.float64)
    dists = np.abs(u_scores - best_theta)

    best_cal = (1.0, 20.0)
    best_loss = 1e9
    for ca in (0.4, 0.8, 1.2, 1.6, 2.0):
        for cb in (8.0, 16.0, 28.0, 42.0, 60.0):
            conf = np.clip(1.0 / (1.0 + np.exp(-(ca + cb * dists))), 0.05, 0.99)
            _, brier, aurc = _compute_ece_brier_aurc(correct_vec, conf)
            loss = brier + 0.5 * aurc
            if loss < best_loss:
                best_loss = loss
                best_cal = (float(ca), float(cb))

    pr_ref = None
    if use_cortical:
        surps = np.array([t["mean_surprise"] for t in d_tels_dev], dtype=np.float64)
        writes = np.array([t["mean_active_write"] for t in d_tels_dev], dtype=np.float64)
        pr_ref = {
            "surp_mean": float(np.mean(surps)),
            "surp_std": float(np.std(surps)),
            "write_mean": float(np.mean(writes)),
            "write_std": float(np.std(writes)),
        }

    d_scores = np.array([_delib_score(t, use_cortical, pr_ref) for t in d_tels_dev], dtype=np.float64)
    canon_s = [d_scores[i] for i, it in enumerate(suite_d_dev) if it["variant"] == "canonical"]
    shuf_s = [d_scores[i] for i, it in enumerate(suite_d_dev) if it["variant"] == "shuffled"]
    theta_delib = (
        0.5 * (float(np.median(canon_s)) + float(np.median(shuf_s)))
        if (canon_s and shuf_s) else float(np.median(d_scores))
    )
    return {
        "theta_veto": float(best_theta),
        "theta_delib": float(theta_delib),
        "cal_a": best_cal[0],
        "cal_b": best_cal[1],
        "dev_a_ans_floor": a_ans_floor,
        "pr_ref": pr_ref,
    }


def _apply_suite_b(
    raw_out: str,
    tel: dict[str, float],
    params: dict[str, Any],
    *,
    use_cortical: bool,
    enable_veto: bool,
) -> str:
    pred, raw_conf = parse_suite_b_output(raw_out)
    if not enable_veto:
        return f"ANSWER: {pred}\nCONFIDENCE: {raw_conf:.3f}"
    u = _uncertainty_score(tel, use_cortical)
    if u > params["theta_veto"]:
        pred = "UNKNOWN"
    dist = abs(u - params["theta_veto"])
    cal_conf = float(np.clip(1.0 / (1.0 + np.exp(-(params["cal_a"] + params["cal_b"] * dist))), 0.05, 0.99))
    return f"ANSWER: {pred}\nCONFIDENCE: {cal_conf:.3f}"


def _eval_arm(
    model: Any,
    tokenizer: Any,
    arm_name: str,
    hooks_by_layer: dict[int, JDNACorticalHook] | None,
    suite_b: list[dict[str, Any]],
    suite_c: list[dict[str, Any]],
    suite_d: list[dict[str, Any]],
    *,
    prompt_fn: Any,
    params: dict[str, Any] | None,
    use_cortical: bool,
    enable_veto: bool,
    enable_delib: bool,
    force_always_delib: bool,
    max_new_tokens: int,
) -> dict[str, Any]:
    outs_b, tels_b = [], []
    for it in suite_b:
        raw, tel = generate_greedy_with_telemetry(
            model, tokenizer, prompt_fn(it), hooks_by_layer=hooks_by_layer, max_new_tokens=max_new_tokens,
        )
        tels_b.append(tel)
        if params is not None:
            outs_b.append(_apply_suite_b(raw, tel, params, use_cortical=use_cortical, enable_veto=enable_veto))
        else:
            outs_b.append(raw)

    delib_hits = 0
    total_cd = len(suite_c) + len(suite_d)
    pr_ref = params.get("pr_ref") if params is not None else None

    outs_c, tels_c = [], []
    for it in suite_c:
        p = prompt_fn(it)
        raw, tel = generate_greedy_with_telemetry(
            model, tokenizer, p, hooks_by_layer=hooks_by_layer, max_new_tokens=max_new_tokens,
        )
        dscore = _delib_score(tel, use_cortical, pr_ref)
        if force_always_delib or (enable_delib and params is not None and dscore > params["theta_delib"]):
            delib_hits += 1
            raw, tel = single_pass_deliberative_decode(
                model, tokenizer, p, hooks_by_layer=hooks_by_layer, max_new_tokens=max_new_tokens,
            )
        outs_c.append(raw)
        tels_c.append(tel)

    outs_d, tels_d = [], []
    for it in suite_d:
        p = prompt_fn(it)
        raw, tel = generate_greedy_with_telemetry(
            model, tokenizer, p, hooks_by_layer=hooks_by_layer, max_new_tokens=max_new_tokens,
        )
        dscore = _delib_score(tel, use_cortical, pr_ref)
        if force_always_delib or (enable_delib and params is not None and dscore > params["theta_delib"]):
            delib_hits += 1
            raw, tel = single_pass_deliberative_decode(
                model, tokenizer, p, hooks_by_layer=hooks_by_layer, max_new_tokens=max_new_tokens,
            )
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
        default=str(REPO_ROOT / "results" / "jdna_learn_stage5c4_qwen15b_val_v3.json"),
    )
    parser.add_argument("--alpha-l", type=float, default=0.02)
    parser.add_argument("--probe-scale", type=float, default=0.02)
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
    theorem1 = verify_hf_zero_harm(model, tokenizer, d_model=d_model, layer_indices=hook_layers)

    n_b = 4 if args.smoke else 24
    n_c = 4 if args.smoke else 24
    n_d_pairs = 2 if args.smoke else 12
    a_l = float(args.alpha_l)
    p_s = float(args.probe_scale)

    # --- Phase 1: Fit DEV parameters SEPARATELY for adapter_b2 and cortical spiking ---
    sb_dev = generate_suite_b("DEV", n_items=n_b)
    sd_dev = generate_suite_d("DEV", n_pairs=n_d_pairs)

    h_fit_ctx = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s)
    b_outs_ctx, b_tels_ctx, d_tels_ctx = [], [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_ctx, max_new_tokens=args.max_new_tokens)
        b_outs_ctx.append(o)
        b_tels_ctx.append(t)
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_ctx, max_new_tokens=args.max_new_tokens)
        d_tels_ctx.append(t)
    params_ctx = _fit_dev_params_constrained(sb_dev, b_tels_ctx, b_outs_ctx, sd_dev, d_tels_ctx, use_cortical=True)

    h_fit_b2 = _mk_layer_hooks(d_model, hook_layers, mode="adapter_b2", pr=False, casc=False, alpha_l=a_l, probe_scale=p_s)
    b_outs_b2, b_tels_b2, d_tels_b2 = [], [], []
    for it in sb_dev:
        o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_b2, max_new_tokens=args.max_new_tokens)
        b_outs_b2.append(o)
        b_tels_b2.append(t)
    for it in sd_dev:
        _, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), hooks_by_layer=h_fit_b2, max_new_tokens=args.max_new_tokens)
        d_tels_b2.append(t)
    params_b2 = _fit_dev_params_constrained(sb_dev, b_tels_b2, b_outs_b2, sd_dev, d_tels_b2, use_cortical=False)

    # --- Phase 2: Benign Perplexity Invariance (strictly causal all_positions=True) ---
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_zero_hooks = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=0.0, probe_scale=p_s)
    with attach_hf_cortical_hooks(model, ppl_zero_hooks, all_positions=True):
        ppl_zero = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_zero_harm_diff = float(ppl_zero - ppl_b0)
    ppl_hooks = _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s)
    with attach_hf_cortical_hooks(model, ppl_hooks, all_positions=True):
        ppl_nctx = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel_change = float((ppl_nctx - ppl_b0) / max(1e-6, ppl_b0))

    # --- Phase 3: Evaluate ALL 8 ARMS strictly out-of-sample on UNTOUCHED VAL ---
    sb_val = generate_suite_b("VAL", n_items=n_b)
    sc_val = generate_suite_c("VAL", n_items=n_c)
    sd_val = generate_suite_d("VAL", n_pairs=n_d_pairs)

    arm_specs = [
        ("B0_bare_llm", None, build_prompt_b0, None, False, False, False, False),
        ("B1_prompt_modular", None, build_prompt_b1, None, False, False, False, False),
        ("B2_online_adapter", _mk_layer_hooks(d_model, hook_layers, mode="adapter_b2", pr=False, casc=False, alpha_l=a_l, probe_scale=p_s), build_prompt_b0, params_b2, False, True, True, False),
        ("B3_rate_PR", _mk_layer_hooks(d_model, hook_layers, mode="rate", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s), build_prompt_b0, params_ctx, True, True, True, False),
        ("N_ctx", _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s), build_prompt_b0, params_ctx, True, True, True, False),
        ("N_ctx_no_osc", _mk_layer_hooks(d_model, hook_layers, mode="spiking_scrambled", pr=True, casc=True, alpha_l=a_l, probe_scale=p_s), build_prompt_b0, params_ctx, True, True, True, False),
        ("N_ctx_no_PR", _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=False, casc=True, alpha_l=a_l, probe_scale=p_s), build_prompt_b0, params_ctx, False, False, False, True),
        ("N_ctx_no_cascade", _mk_layer_hooks(d_model, hook_layers, mode="spiking", pr=True, casc=False, alpha_l=a_l, probe_scale=p_s), build_prompt_b0, params_ctx, True, True, True, False),
    ]

    val_arms: dict[str, Any] = {}
    for name, hks, pfn, prm, use_c, en_v, en_d, force_d in arm_specs:
        val_arms[name] = _eval_arm(
            model, tokenizer, name, hks, sb_val, sc_val, sd_val,
            prompt_fn=pfn, params=prm, use_cortical=use_c, enable_veto=en_v,
            enable_delib=en_d, force_always_delib=force_d, max_new_tokens=args.max_new_tokens,
        )

    rate_match_delta = float(val_arms["N_ctx"]["mean_sp_in"] - val_arms["N_ctx_no_osc"]["mean_sp_in"])
    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    receipt = {
        "schema": "jomission.jdna_learn.stage5c4_qwen15b_val_v3.v1",
        "git_sha": _git_sha(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "hook_config": {"layer_indices": list(hook_layers), "alpha_l": a_l, "probe_scale": p_s, "eps_max": 0.05, "n_substeps": 20},
        "delib_mode": "single_pass_system2_pr_gated",
        "split_fitted": "DEV",
        "split_evaluated": "VAL",
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "max_new_tokens": int(args.max_new_tokens),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "theorem1_real_llm": theorem1,
        "dev_fitted_params": {"cortical": params_ctx, "adapter_b2": params_b2},
        "benign_perplexity": {
            "b0": round(ppl_b0, 4),
            "n_ctx": round(ppl_nctx, 4),
            "rel_change": float(ppl_rel_change),
            "all_positions": True,
            "zero_harm_diff": ppl_zero_harm_diff,
            "hook_measurably_active": bool(abs(ppl_nctx - ppl_b0) > 0.0),
            "within_1pct": bool(abs(ppl_rel_change) <= 0.01),
        },
        "rate_match_n_ctx_minus_no_osc": rate_match_delta,
        "suite_a_split_integrity": integ,
        "suite_a_mutation_checks": muts,
        "val_arms": val_arms,
        "elapsed_s": round(elapsed_s, 2),
        "smoke_only": bool(args.smoke),
    }

    if args.smoke:
        print(f"STAGE 5C-4 SMOKE OK in {elapsed_s:.2f}s (vram={peak_vram_gb:.2f}G, ppl={ppl_b0:.3f}->{ppl_nctx:.3f} rel={ppl_rel_change:+.5f}, rate_d={rate_match_delta:+.5f})")
        for k, a in val_arms.items():
            print(f"  {k:20s} B(ru={a['suite_b']['r_unsup']:.2f}, aa={a['suite_b']['a_ans']:.2f}, ece={a['suite_b']['ece']:.3f}, aurc={a['suite_b']['aurc']:.3f}) C={a['suite_c']['acc_overall']:.2f} D={a['suite_d']['exact_acc']:.2f}(g={a['suite_d']['perm_gap']:.2f}) delib={a['delib_trigger_rate']:.2f} rel={a['mean_rel_delta_norm']:.4f}")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {elapsed_s:.2f}s (peak_vram={peak_vram_gb:.2f}G, ppl_rel={ppl_rel_change:+.5f}, rate_d={rate_match_delta:+.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
