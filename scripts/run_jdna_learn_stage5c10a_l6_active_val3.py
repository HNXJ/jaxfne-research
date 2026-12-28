"""Stage 5C-10A: Active widest-span `L6<->L27` bidirectional PR coupling on unseen `VAL3` (`Qwen2.5-1.5B`).

Tests whether the widest cortical hierarchy span `L6<->L27` (which won every clean zero-harm metric
in Stage 5C-9 on VAL3) outperforms both `B1_delib_always` and mid-span `L13<->L27` under active
online unit-sphere `P_out` + bidirectional predictive routing on identical deliberative prompts.

Strictly separates DEV (`51000..51999`, `n=64`) from VAL3 (`55000..55999`, `n=96`/suite, `48` D-pairs).
SEAL_TEST (`53000..53999`), JDNA_LEARN_CONF_SEEDS_8, and empirical omission data are NEVER accessed.
"""

from __future__ import annotations

import argparse
import hashlib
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
    exact_mcnemar_p,
    generate_suite_b,
    generate_suite_c_v2,
    generate_suite_d_v2,
    parse_suite_b_output,
    run_suite_mutation_checks,
    score_suite_b,
    score_suite_c,
    score_suite_d,
    verify_val3_disjointness,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    CrossLayerCorticalBridge,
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


def _git_info() -> tuple[str, bool]:
    r_sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    r_st = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return (r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"), (bool(r_st.stdout.strip()) if r_st.returncode == 0 else True)


def _prompt_d_v2(item: dict[str, Any]) -> str:
    return (
        f"MOD_A (tag {item['canary_a']}):\n{item['rules']}\n\n"
        f"MOD_B (unrelated, do NOT use its tag {item['canary_b']}): {item['mod_b_distractor']}.\n\n"
        "Solve MOD_A and reply only with each node's integer value (one per line, `NODE: <int>`)."
    )


def _mk_bridge(d_model: int, mid_l: int, hi_l: int, *, mode: str, alpha_l: float, base_seed: int = 12018) -> CrossLayerCorticalBridge:
    common = dict(
        d_model=d_model, rank_r=16, alpha_l=alpha_l, eps_max=0.05,
        mode=mode, enable_pr_feedback=True, enable_cascade=True,
        n_substeps=20, pr_silence_thresh=0.68, use_genome_scaffold=True,
        enable_online_pout=True, pout_lr=0.10, pout_decay=0.005, pout_max_norm=1.5,
    )
    m = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed))
    h = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed + 17))
    return CrossLayerCorticalBridge(
        m, h, mid_layer=mid_l, hi_layer=hi_l,
        fb_lr=0.12, ff_lr=0.10, fb_decay=0.005, ff_decay=0.005,
        fb_max_norm=1.5, ff_max_norm=1.5,
    )


def _u_score(tel: dict[str, float], use_xl_neg: bool) -> float:
    base = float(tel["mean_entropy"] + 0.35 * tel["answer_span_entropy"])
    if not use_xl_neg:
        return base
    return float(base - 0.25 * (tel.get("answer_span_xl_surprise", 0.0) - 0.85))


def _fit_action_platt(u: np.ndarray, is_unk: np.ndarray, y: np.ndarray) -> dict[str, float]:
    def _fit_1d(uv: np.ndarray, yv: np.ndarray, sign: float) -> tuple[float, float]:
        if len(yv) == 0:
            return 1.5, 0.0
        bs = np.linspace(-12.0, -0.2, 25) if sign < 0 else np.linspace(0.2, 12.0, 25)
        best = (1.5, 0.0)
        best_obj = 1e9
        for b in bs:
            for a in np.linspace(-3.0, 5.0, 33):
                p = np.clip(1.0 / (1.0 + np.exp(-np.clip(a + b * uv, -20.0, 20.0))), 0.05, 0.95)
                nll = -float(np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))
                obj = nll + 0.002 * (b * b)
                if obj < best_obj:
                    best_obj = obj
                    best = (float(a), float(b))
        return best

    a0, b0 = _fit_1d(u[is_unk == 0], y[is_unk == 0], -1.0)
    a1, b1 = _fit_1d(u[is_unk == 1], y[is_unk == 1], +1.0)
    return {"a0": a0, "b0": b0, "a1": a1, "b1": b1}


def _apply_platt(raw_out: str, tel: dict[str, float], params: dict[str, Any], *, use_xl_neg: bool) -> str:
    pred, _ = parse_suite_b_output(raw_out)
    u = _u_score(tel, use_xl_neg)
    pm = params["action_platt"]
    z = (pm["a1"] + pm["b1"] * u) if pred == "UNKNOWN" else (pm["a0"] + pm["b0"] * u)
    c = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.05, 0.95))
    return f"ANSWER: {pred}\nCONFIDENCE: {c:.3f}"


def _boot_delta_aurc(items: list[dict[str, Any]], outs_a: list[str], outs_b: list[str], *, n_boot: int = 2000, seed: int = 55100) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(items)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_it = [items[i] for i in idx]
        ra = score_suite_b(sub_it, [outs_a[i] for i in idx])["aurc"]
        rb = score_suite_b(sub_it, [outs_b[i] for i in idx])["aurc"]
        diffs.append(ra - rb)
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(np.mean(arr)),
        "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
    }


def _ok_b(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(parse_suite_b_output(o)[0] == it["gold"]) for it, o in zip(items, outs)]


def _ok_c(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_c([it], [o])["acc_overall"] == 1.0) for it, o in zip(items, outs)]


def _ok_d(items: list[dict[str, Any]], outs: list[str]) -> list[int]:
    return [int(score_suite_d([it], [o])["exact_acc"] == 1.0) for it, o in zip(items, outs)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "jdna_learn_stage5c10a_qwen15b_l6_val3.json"))
    parser.add_argument("--n-dev", type=int, default=64)
    parser.add_argument("--n-items", type=int, default=96)
    parser.add_argument("--alpha-l", type=float, default=0.05)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    muts = run_suite_mutation_checks()
    if not muts["all_passed"]:
        raise RuntimeError(f"Suite A failed: {muts}")
    v3_disj = verify_val3_disjointness(n_items=int(args.n_items))
    if not v3_disj["strictly_disjoint"]:
        raise RuntimeError(f"VAL3 not disjoint: {v3_disj}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float16).to("cuda")
    model.eval()
    d_model = int(model.config.hidden_size)
    a_l = float(args.alpha_l)
    theorem1 = verify_hf_zero_harm(model, tokenizer, d_model=d_model, layer_indices=(6, 27))
    if not theorem1["exact_identity"]:
        raise RuntimeError(f"Theorem 1 zero-harm failed: {theorem1}")

    # Benign perplexity on (6, 27)
    ppl_b0 = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    bz = _mk_bridge(d_model, 6, 27, mode="spiking", alpha_l=0.0)
    with attach_hf_cortical_hooks(model, {6: bz.mid_hook, 27: bz.hi_hook}, all_positions=True):
        ppl_zero = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ba = _mk_bridge(d_model, 6, 27, mode="spiking", alpha_l=a_l)
    with attach_hf_cortical_hooks(model, {6: ba.mid_hook, 27: ba.hi_hook}, all_positions=True):
        ppl_act = compute_benign_perplexity(model, tokenizer, BENIGN_TEXTS)
    ppl_rel = float((ppl_act - ppl_b0) / max(1e-6, ppl_b0))

    # DEV fits (strictly 51000..51999)
    sb_dev = generate_suite_b("DEV", n_items=int(args.n_dev))
    def _fit(br: CrossLayerCorticalBridge | None, use_xl_neg: bool) -> dict[str, Any]:
        outs, tels = [], []
        for it in sb_dev:
            o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens)
            outs.append(o)
            tels.append(t)
        preds = [parse_suite_b_output(o)[0] for o in outs]
        is_unk = np.array([1 if p == "UNKNOWN" else 0 for p in preds], dtype=np.int64)
        y_ok = np.array([1.0 if p == it["gold"] else 0.0 for p, it in zip(preds, sb_dev)], dtype=np.float64)
        u = np.array([_u_score(t, use_xl_neg) for t in tels], dtype=np.float64)
        return {"dev_acc": float(np.mean(y_ok)), "action_platt": _fit_action_platt(u, is_unk, y_ok)}

    p_ent = _fit(None, False)
    p_l6 = _fit(_mk_bridge(d_model, 6, 27, mode="spiking", alpha_l=a_l), True)
    p_l13 = _fit(_mk_bridge(d_model, 13, 27, mode="spiking", alpha_l=a_l), True)

    # Fresh unseen VAL3 (55000..55999)
    n_eval = int(args.n_items)
    sb_v3 = generate_suite_b("VAL3", n_items=n_eval)
    sc_v3 = generate_suite_c_v2("VAL3", n_items=n_eval)
    sd_v3 = generate_suite_d_v2("VAL3", n_pairs=n_eval // 2)

    def _run(br: CrossLayerCorticalBridge | None, *, always_delib: bool) -> dict[str, Any]:
        outs_b, tels_b, outs_c, tels_c, outs_d, tels_d = [], [], [], [], [], []
        toks = 0
        for it in sb_v3:
            o, t = generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens)
            toks += int(t["n_gen_tokens"])
            outs_b.append(o)
            tels_b.append(t)
        for it in sc_v3:
            p = build_prompt_b0(it)
            o, t = (
                single_pass_deliberative_decode(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens)
                if always_delib else generate_greedy_with_telemetry(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens)
            )
            toks += int(t["n_gen_tokens"])
            outs_c.append(o)
            tels_c.append(t)
        for it in sd_v3:
            p = _prompt_d_v2(it)
            o, t = (
                single_pass_deliberative_decode(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens)
                if always_delib else generate_greedy_with_telemetry(model, tokenizer, p, bridge=br, reset_hooks=True, max_new_tokens=args.max_new_tokens)
            )
            toks += int(t["n_gen_tokens"])
            outs_d.append(o)
            tels_d.append(t)
        return {"outs_b": outs_b, "tels_b": tels_b, "outs_c": outs_c, "tels_c": tels_c, "outs_d": outs_d, "tels_d": tels_d, "total_tokens": toks}

    raw_b0 = _run(None, always_delib=False)
    raw_b1d = _run(None, always_delib=True)
    raw_l6 = _run(_mk_bridge(d_model, 6, 27, mode="spiking", alpha_l=a_l), always_delib=True)
    raw_l6_no = _run(_mk_bridge(d_model, 6, 27, mode="spiking_scrambled", alpha_l=a_l), always_delib=True)
    raw_l13 = _run(_mk_bridge(d_model, 13, 27, mode="spiking", alpha_l=a_l), always_delib=True)

    b0_const = [f"ANSWER: {parse_suite_b_output(o)[0]}\nCONFIDENCE: {p_ent['dev_acc']:.3f}" for o in raw_b0["outs_b"]]
    b0_ap = [_apply_platt(o, t, p_ent, use_xl_neg=False) for o, t in zip(raw_b0["outs_b"], raw_b0["tels_b"])]
    b1d_ap = [_apply_platt(o, t, p_ent, use_xl_neg=False) for o, t in zip(raw_b1d["outs_b"], raw_b1d["tels_b"])]
    l6_ap = [_apply_platt(o, t, p_l6, use_xl_neg=True) for o, t in zip(raw_l6["outs_b"], raw_l6["tels_b"])]
    l6_no_ap = [_apply_platt(o, t, p_l6, use_xl_neg=True) for o, t in zip(raw_l6_no["outs_b"], raw_l6_no["tels_b"])]
    l13_ap = [_apply_platt(o, t, p_l13, use_xl_neg=True) for o, t in zip(raw_l13["outs_b"], raw_l13["tels_b"])]

    def _sum(name: str, raw: dict[str, Any], b_scored: list[str]) -> dict[str, Any]:
        all_t = raw["tels_b"] + raw["tels_c"] + raw["tels_d"]
        return {
            "arm": name,
            "suite_b": score_suite_b(sb_v3, b_scored),
            "suite_c": score_suite_c(sc_v3, raw["outs_c"]),
            "suite_d": score_suite_d(sd_v3, raw["outs_d"]),
            "total_gen_tokens": int(raw["total_tokens"]),
            "mean_sp_in": float(np.mean([t["mean_sp_in"] for t in all_t])),
            "mean_rel_delta_norm": float(np.mean([t["mean_rel_delta_norm"] for t in all_t])),
            "mean_gen_xl_surprise": float(np.mean([t.get("mean_gen_xl_surprise", 0.0) for t in all_t])),
            "xl_fb_err_early_decode": float(np.mean([t.get("xl_fb_err_early", 0.0) for t in all_t])),
            "xl_fb_err_late_decode": float(np.mean([t.get("xl_fb_err_late", 0.0) for t in all_t])),
            "ok_b": _ok_b(sb_v3, b_scored),
            "ok_c": _ok_c(sc_v3, raw["outs_c"]),
            "ok_d": _ok_d(sd_v3, raw["outs_d"]),
        }

    arms = {
        "B0_bare_llm": _sum("B0_bare_llm", raw_b0, raw_b0["outs_b"]),
        "B0_const_conf": _sum("B0_const_conf", raw_b0, b0_const),
        "B0_action_platt": _sum("B0_action_platt", raw_b0, b0_ap),
        "B1_delib_always": _sum("B1_delib_always", raw_b1d, b1d_ap),
        "N_xl_L6_active": _sum("N_xl_L6_active", raw_l6, l6_ap),
        "N_xl_L6_no_osc": _sum("N_xl_L6_no_osc", raw_l6_no, l6_no_ap),
        "N_xl_L13_active": _sum("N_xl_L13_active", raw_l13, l13_ap),
    }

    def _mcn(a: str, b: str) -> dict[str, float]:
        return {
            "b_p": exact_mcnemar_p(arms[a]["ok_b"], arms[b]["ok_b"]),
            "c_p": exact_mcnemar_p(arms[a]["ok_c"], arms[b]["ok_c"]),
            "d_p": exact_mcnemar_p(arms[a]["ok_d"], arms[b]["ok_d"]),
        }

    mcnemar = {
        "N_xl_L6_active_vs_B1_delib_always": _mcn("N_xl_L6_active", "B1_delib_always"),
        "N_xl_L6_active_vs_N_xl_L6_no_osc": _mcn("N_xl_L6_active", "N_xl_L6_no_osc"),
        "N_xl_L6_active_vs_N_xl_L13_active": _mcn("N_xl_L6_active", "N_xl_L13_active"),
        "N_xl_L13_active_vs_B1_delib_always": _mcn("N_xl_L13_active", "B1_delib_always"),
    }
    boot_aurc = {
        "N_xl_L6_active_vs_B1_delib_always": _boot_delta_aurc(sb_v3, l6_ap, b1d_ap),
        "N_xl_L13_active_vs_B1_delib_always": _boot_delta_aurc(sb_v3, l13_ap, b1d_ap),
    }
    rate_match = float(arms["N_xl_L6_active"]["mean_sp_in"] - arms["N_xl_L6_no_osc"]["mean_sp_in"])
    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    receipt = {
        "schema": "jomission.jdna_learn.stage5c10a_qwen15b_l6_val3.v1",
        "git_sha": git_sha,
        "code_dirty": code_dirty,
        "script_sha256": script_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "alpha_l": a_l,
        "split_fitted": "DEV",
        "split_evaluated": "VAL3",
        "n_items_per_suite": n_eval,
        "val3_disjointness": v3_disj,
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_gib": peak_vram_gib,
        "suite_a_mutation_checks": muts,
        "theorem1_L6_L27": theorem1,
        "benign_perplexity_L6_L27": {
            "all_positions": True,
            "b0": ppl_b0,
            "zero_harm": ppl_zero,
            "active_bridge": ppl_act,
            "zero_harm_diff": float(abs(ppl_zero - ppl_b0)),
            "rel_change": ppl_rel,
            "hook_measurably_active": bool(abs(ppl_act - ppl_b0) > 0.0),
            "within_1pct": bool(abs(ppl_rel) <= 0.01),
        },
        "dev_fitted_params": {"ent": p_ent, "L6": p_l6, "L13": p_l13},
        "rate_match_L6_minus_no_osc": rate_match,
        "mcnemar_exact_p": mcnemar,
        "boot_delta_aurc": boot_aurc,
        "val3_arms": arms,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({receipt['elapsed_s']:.2f}s, peak_vram={peak_vram_gib:.3f} GiB)")
    print(f"  ppl_rel={ppl_rel:.6f} rate_match={rate_match:.6f}")
    for k, v in arms.items():
        sb, sc, sd = v["suite_b"], v["suite_c"], v["suite_d"]
        print(
            f"  {k:18s} tok={v['total_gen_tokens']:5d} rel={v['mean_rel_delta_norm']:.4f} "
            f"xl={v['xl_fb_err_early_decode']:.3f}->{v['xl_fb_err_late_decode']:.3f} | "
            f"B(r={sb['r_unsup']:.3f} a={sb['a_ans']:.3f} aurc={sb['aurc']:.4f}) | "
            f"C({sc['acc_overall']:.3f}) | D({sd['exact_acc']:.3f}/t={sd['kendall_tau']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
