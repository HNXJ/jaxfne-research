"""Stage 5C-11: Format-matched factual discrimination + 5-depth prospective polarity mapping +
norm-matched randomized feedback + multi-depth signed readout vs hidden-state probes.

Tests three explicit objectives separately:
- Observation: does multi-depth learned predictive-coding mismatch carry epistemic signal beyond
  output entropy, raw hidden-state probes, and norm-matched randomized feedback?
- Prospective polarity: map signed AUROC(+S_l) across 5 depths (~15%, 30%, 50%, 70%, 85% -> 97%)
  WITHOUT post-hoc sign flipping, on BOTH:
    1. VAL4 format-matched factual discrimination (100% answerable, ZERO UNKNOWN confound).
    2. VAL3 original Suite B (for direct comparison against Stage 5C-9/5C-10).
- Control: compare out-of-sample AURC, Brier, ECE, and selective risk at 80%/90% coverage across
  B0_entropy_only, B_hidden_probe, B_ent_plus_hidden_probe, N_xl_fb0_null, N_xl_rand_fb_multi,
  N_xl_learned_only, and N_xl_learned_multi.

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
    generate_suite_b,
    generate_suite_b_factual,
    parse_suite_b_output,
    run_suite_mutation_checks,
    score_suite_b,
    verify_val3_disjointness,
    verify_val4_factual_disjointness,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    CrossLayerCorticalBridge,
    JDNACorticalHook,
    generate_greedy_with_diag_bridges,
    generate_greedy_with_telemetry,
)

MODEL_SPECS = {
    "1p5b": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_rev": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "depths": (4, 8, 14, 20, 24),
        "hi_layer": 27,
        "labels": ("14%", "29%", "50%", "71%", "86%"),
    },
    "3b": {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "model_rev": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "depths": (5, 11, 18, 25, 31),
        "hi_layer": 35,
        "labels": ("14%", "31%", "50%", "69%", "86%"),
    },
}


def _git_info() -> tuple[str, bool]:
    r_sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    r_st = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return (r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"), (bool(r_st.stdout.strip()) if r_st.returncode == 0 else True)


def _mk_bridges(d_model: int, depths: tuple[int, ...], hi_layer: int, base_seed: int = 12018) -> dict[str, CrossLayerCorticalBridge]:
    bridges: dict[str, CrossLayerCorticalBridge] = {}
    for k, mid_l in enumerate(depths):
        for fb_mode, tag in (("learned", "L"), ("rand_norm_matched", "R")):
            seed = base_seed + 31 * k
            common = dict(
                d_model=d_model, rank_r=16, alpha_l=0.0, eps_max=0.05,
                mode="spiking", enable_pr_feedback=True, enable_cascade=True,
                n_substeps=20, pr_silence_thresh=0.68, use_genome_scaffold=True,
                enable_online_pout=True, pout_lr=0.10, pout_decay=0.005, pout_max_norm=1.5,
            )
            m = JDNACorticalHook(CorticalHookConfig(**common, seed=seed))
            h = JDNACorticalHook(CorticalHookConfig(**common, seed=seed + 17))
            bridges[f"{tag}_d{mid_l}"] = CrossLayerCorticalBridge(
                m, h, mid_layer=mid_l, hi_layer=hi_layer,
                fb_lr=0.12, ff_lr=0.0, fb_decay=0.005, ff_decay=0.005,
                fb_max_norm=1.5, ff_max_norm=1.5, fb_mode=fb_mode,
            )
    # Exact algebraic null (fb_mode="zero") at middle depth
    mid0 = depths[2]
    common_z = dict(
        d_model=d_model, rank_r=16, alpha_l=0.0, eps_max=0.05,
        mode="spiking", enable_pr_feedback=True, enable_cascade=True,
        n_substeps=20, pr_silence_thresh=0.68, use_genome_scaffold=True,
        enable_online_pout=True, pout_lr=0.10, pout_decay=0.005, pout_max_norm=1.5,
    )
    bridges["Z_fb0"] = CrossLayerCorticalBridge(
        JDNACorticalHook(CorticalHookConfig(**common_z, seed=base_seed + 777)),
        JDNACorticalHook(CorticalHookConfig(**common_z, seed=base_seed + 794)),
        mid_layer=mid0, hi_layer=hi_layer, fb_lr=0.0, ff_lr=0.0, fb_mode="zero",
    )
    return bridges


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / float(len(pos) * len(neg)))


def _fit_l2_logreg(x_tr: np.ndarray, y_ok: np.ndarray, *, l2: float = 1.0, n_steps: int = 250) -> dict[str, Any]:
    """Pure-NumPy standardized L2-regularized logistic regression via Newton/BFGS-free damped GD."""
    mu = np.mean(x_tr, axis=0)
    sd = np.std(x_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xs = (x_tr - mu) / sd
    n, d = xs.shape
    w = np.zeros((d,), dtype=np.float64)
    p0 = float(np.clip(np.mean(y_ok), 1e-3, 1.0 - 1e-3))
    b = float(np.log(p0 / (1.0 - p0)))
    # Damped Newton-Raphson (exact convex optimum for small d <= 85)
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[0, 0] = 1e-6
    design = np.column_stack([np.ones(n, dtype=np.float64), xs])
    theta = np.concatenate([[b], w])
    for _ in range(min(30, n_steps)):
        z = np.clip(design @ theta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = design.T @ (p - y_ok) + reg @ theta
        ww = np.maximum(p * (1.0 - p), 1e-6)
        hess = (design * ww[:, None]).T @ design + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return {"mu": mu, "sd": sd, "theta": theta}


def _pred_l2_logreg(model_d: dict[str, Any], x_ev: np.ndarray) -> np.ndarray:
    xs = (x_ev - model_d["mu"]) / model_d["sd"]
    design = np.column_stack([np.ones(len(xs), dtype=np.float64), xs])
    z = np.clip(design @ model_d["theta"], -25.0, 25.0)
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.02, 0.98)


def _selective_risk_at_cov(y_ok: np.ndarray, conf: np.ndarray, cov: float) -> float:
    k = max(1, int(round(cov * len(y_ok))))
    # Tie-averaged ordering using stable rank across exact confidence ties
    order = np.argsort(-conf, kind="mergesort")
    err = 1.0 - y_ok
    return float(np.mean(err[order[:k]]))


def _eval_predictor(items: list[dict[str, Any]], preds: list[str], y_ok: np.ndarray, y_err: np.ndarray, conf_ok: np.ndarray) -> dict[str, Any]:
    outs = [f"ANSWER: {p}\nCONFIDENCE: {float(c):.4f}" for p, c in zip(preds, conf_ok)]
    sc = score_suite_b(items, outs)
    return {
        "auroc_err": _roc_auc_binary(1.0 - conf_ok, y_err),
        "aurc": float(sc["aurc"]),
        "brier": float(sc["brier"]),
        "ece": float(sc["ece"]),
        "conf_std": float(sc["conf_std"]),
        "risk_at_80": _selective_risk_at_cov(y_ok, conf_ok, 0.80),
        "risk_at_90": _selective_risk_at_cov(y_ok, conf_ok, 0.90),
    }


def _boot_diff_pair(
    items: list[dict[str, Any]],
    preds: list[str],
    y_err: np.ndarray,
    conf_a: np.ndarray,
    conf_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 56100,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(items)
    d_aurc, d_auc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_it = [items[i] for i in idx]
        ra = score_suite_b(sub_it, [f"ANSWER: {preds[i]}\nCONFIDENCE: {conf_a[i]:.4f}" for i in idx])["aurc"]
        rb = score_suite_b(sub_it, [f"ANSWER: {preds[i]}\nCONFIDENCE: {conf_b[i]:.4f}" for i in idx])["aurc"]
        d_aurc.append(ra - rb)
        aa = _roc_auc_binary((1.0 - conf_a)[idx], y_err[idx])
        ab = _roc_auc_binary((1.0 - conf_b)[idx], y_err[idx])
        if aa is not None and ab is not None:
            d_auc.append(aa - ab)
    a1 = np.asarray(d_aurc, dtype=np.float64)
    a2 = np.asarray(d_auc, dtype=np.float64) if d_auc else np.zeros((1,))
    return {
        "delta_aurc": {"mean": float(np.mean(a1)), "ci95": [float(np.quantile(a1, 0.025)), float(np.quantile(a1, 0.975))]},
        "delta_auroc": {"mean": float(np.mean(a2)), "ci95": [float(np.quantile(a2, 0.025)), float(np.quantile(a2, 0.975))]},
    }


def _collect(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    bridges: dict[str, CrossLayerCorticalBridge],
    depths: tuple[int, ...],
    max_new_tokens: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    outs, rows = [], []
    for it in items:
        o, btel, btels = generate_greedy_with_diag_bridges(model, tokenizer, build_prompt_b0(it), bridges, max_new_tokens=max_new_tokens)
        pred, _ = parse_suite_b_output(o)
        r: dict[str, Any] = {
            "id": it["id"], "answerable": int(bool(it["answerable"])), "pred": pred,
            "is_unk": int(pred == "UNKNOWN"), "ok": int(pred == it["gold"]), "err": int(pred != it["gold"]),
            "n_span_tok": int(btel["n_answer_span_tokens"]),
            "ent": float(btel["mean_entropy"] + 0.35 * btel["answer_span_entropy"]),
            "xl_L": [float(btels[f"L_d{d}"]["answer_span_xl_surprise"]) for d in depths],
            "xl_R": [float(btels[f"R_d{d}"]["answer_span_xl_surprise"]) for d in depths],
            "xl_Z": float(btels["Z_fb0"]["answer_span_xl_surprise"]),
            "h_proj": [v for d in depths for v in btels[f"L_d{d}"]["answer_span_x_proj"]],
        }
        outs.append(o)
        rows.append(r)
    return outs, rows


def _analyze_dataset(
    name: str,
    eval_items: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    ev_rows: list[dict[str, Any]],
    depths: tuple[int, ...],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    y_ok_d = np.asarray([r["ok"] for r in dev_rows], dtype=np.float64)
    y_ok_e = np.asarray([r["ok"] for r in ev_rows], dtype=np.float64)
    y_err_e = np.asarray([r["err"] for r in ev_rows], dtype=np.float64)
    preds_e = [r["pred"] for r in ev_rows]

    ent_d = np.asarray([[r["ent"]] for r in dev_rows], dtype=np.float64)
    ent_e = np.asarray([[r["ent"]] for r in ev_rows], dtype=np.float64)
    xl_l_d = np.asarray([r["xl_L"] for r in dev_rows], dtype=np.float64)
    xl_l_e = np.asarray([r["xl_L"] for r in ev_rows], dtype=np.float64)
    xl_r_d = np.asarray([r["xl_R"] for r in dev_rows], dtype=np.float64)
    xl_r_e = np.asarray([r["xl_R"] for r in ev_rows], dtype=np.float64)
    xl_z_d = np.asarray([[r["xl_Z"]] for r in dev_rows], dtype=np.float64)
    xl_z_e = np.asarray([[r["xl_Z"]] for r in ev_rows], dtype=np.float64)
    hp_d = np.asarray([r["h_proj"] for r in dev_rows], dtype=np.float64)
    hp_e = np.asarray([r["h_proj"] for r in ev_rows], dtype=np.float64)
    span_e = np.asarray([r["n_span_tok"] for r in ev_rows], dtype=np.float64)

    # Signed per-depth AUROC(+S_l => higher mismatch = error; <0.5 clearly shows inverted polarity!)
    depth_polarity = []
    for k, (d, lbl) in enumerate(zip(depths, labels)):
        depth_polarity.append({
            "layer": int(d),
            "depth_pct": lbl,
            "auroc_pos_learned": _roc_auc_binary(xl_l_e[:, k], y_err_e),
            "auroc_pos_rand_norm": _roc_auc_binary(xl_r_e[:, k], y_err_e),
            "mean_err": float(np.mean(xl_l_e[y_err_e == 1, k])) if np.any(y_err_e == 1) else None,
            "mean_ok": float(np.mean(xl_l_e[y_err_e == 0, k])) if np.any(y_err_e == 0) else None,
        })
    fb0_auroc = _roc_auc_binary(xl_z_e[:, 0], y_err_e)

    # Fit all comparators strictly on DEV with fixed L2 penalties
    m_ent = _fit_l2_logreg(ent_d, y_ok_d, l2=1.0)
    m_hp = _fit_l2_logreg(hp_d, y_ok_d, l2=10.0)
    m_ehp = _fit_l2_logreg(np.hstack([ent_d, hp_d]), y_ok_d, l2=10.0)
    m_xl_only = _fit_l2_logreg(xl_l_d, y_ok_d, l2=2.0)
    m_xl_multi = _fit_l2_logreg(np.hstack([ent_d, xl_l_d]), y_ok_d, l2=2.0)
    m_rand_multi = _fit_l2_logreg(np.hstack([ent_d, xl_r_d]), y_ok_d, l2=2.0)
    m_fb0 = _fit_l2_logreg(np.hstack([ent_d, xl_z_d]), y_ok_d, l2=2.0)

    c_ent = _pred_l2_logreg(m_ent, ent_e)
    c_hp = _pred_l2_logreg(m_hp, hp_e)
    c_ehp = _pred_l2_logreg(m_ehp, np.hstack([ent_e, hp_e]))
    c_xl_only = _pred_l2_logreg(m_xl_only, xl_l_e)
    c_xl_multi = _pred_l2_logreg(m_xl_multi, np.hstack([ent_e, xl_l_e]))
    c_rand_multi = _pred_l2_logreg(m_rand_multi, np.hstack([ent_e, xl_r_e]))
    c_fb0 = _pred_l2_logreg(m_fb0, np.hstack([ent_e, xl_z_e]))

    return {
        "dataset": name,
        "counts": {
            "n_dev": len(dev_rows),
            "n_dev_errors": int(np.sum(1.0 - y_ok_d)),
            "n_eval": len(ev_rows),
            "n_errors": int(np.sum(y_err_e)),
            "n_unknown_pred": int(sum(r["is_unk"] for r in ev_rows)),
            "mean_span_tok_err": float(np.mean(span_e[y_err_e == 1])) if np.any(y_err_e == 1) else None,
            "mean_span_tok_ok": float(np.mean(span_e[y_err_e == 0])) if np.any(y_err_e == 0) else None,
        },
        "fb0_null_auroc_pos": fb0_auroc,
        "fb0_std": float(np.std(xl_z_e[:, 0])),
        "depth_polarity": depth_polarity,
        "learned_multi_weights": [float(v) for v in m_xl_multi["theta"]],
        "comparators": {
            "B0_entropy_only": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_ent),
            "B_hidden_probe": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_hp),
            "B_ent_plus_hidden_probe": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_ehp),
            "N_xl_fb0_null": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_fb0),
            "N_xl_rand_fb_multi": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_rand_multi),
            "N_xl_learned_only": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_xl_only),
            "N_xl_learned_multi": _eval_predictor(eval_items, preds_e, y_ok_e, y_err_e, c_xl_multi),
        },
        "paired_bootstrap": {
            "learned_multi_vs_entropy": _boot_diff_pair(eval_items, preds_e, y_err_e, c_xl_multi, c_ent),
            "learned_multi_vs_ent_hidden_probe": _boot_diff_pair(eval_items, preds_e, y_err_e, c_xl_multi, c_ehp),
            "learned_multi_vs_rand_fb_multi": _boot_diff_pair(eval_items, preds_e, y_err_e, c_xl_multi, c_rand_multi),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", choices=("1p5b", "3b"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODEL_SPECS[args.model_tag]
    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    muts = run_suite_mutation_checks()
    if not muts["all_passed"]:
        raise RuntimeError(f"Suite A failed: {muts}")
    v3_disj = verify_val3_disjointness(n_items=128)
    v4_disj = verify_val4_factual_disjointness(n_items=160)
    if not (v3_disj["strictly_disjoint"] and v4_disj["strictly_disjoint"] and v4_disj["all_answerable"]):
        raise RuntimeError(f"Split integrity failed: v3={v3_disj}, v4={v4_disj}")

    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["model_rev"])
    model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["model_rev"], dtype=torch.float16).to("cuda")
    model.eval()
    d_model = int(model.config.hidden_size)
    depths = tuple(spec["depths"])
    hi_layer = int(spec["hi_layer"])
    labels = tuple(spec["labels"])
    bridges = _mk_bridges(d_model, depths, hi_layer)

    # Dataset 1: Format-matched factual (DEV n=80 -> VAL4 n=160; ZERO UNKNOWN gold)
    sbf_dev = generate_suite_b_factual("DEV", n_items=80)
    sbf_v4 = generate_suite_b_factual("VAL4", n_items=160)
    # Dataset 2: Original Suite B (DEV n=64 -> VAL3 n=128; direct 5-depth polarity curve)
    sb_dev = generate_suite_b("DEV", n_items=64)
    sb_v3 = generate_suite_b("VAL3", n_items=128)

    # Exact zero-harm verification against bare B0 across ALL 160 VAL4 factual items
    b0_v4_outs = [generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), max_new_tokens=args.max_new_tokens)[0] for it in sbf_v4]
    _, f_dev_rows = _collect(model, tokenizer, sbf_dev, bridges, depths, args.max_new_tokens)
    v4_outs, f_v4_rows = _collect(model, tokenizer, sbf_v4, bridges, depths, args.max_new_tokens)
    if v4_outs != b0_v4_outs:
        raise RuntimeError("ZERO_HARM_VIOLATION on VAL4 factual multi-bridge pass")

    _, b_dev_rows = _collect(model, tokenizer, sb_dev, bridges, depths, args.max_new_tokens)
    _, b_v3_rows = _collect(model, tokenizer, sb_v3, bridges, depths, args.max_new_tokens)

    res_val4 = _analyze_dataset("VAL4_factual_no_unknown", sbf_v4, f_dev_rows, f_v4_rows, depths, labels)
    res_val3 = _analyze_dataset("VAL3_suite_b_original", sb_v3, b_dev_rows, b_v3_rows, depths, labels)

    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    receipt = {
        "schema": f"jomission.jdna_learn.stage5c11_{args.model_tag}_val4.v1",
        "git_sha": git_sha, "code_dirty": code_dirty, "script_sha256": script_sha256,
        "model_tag": args.model_tag, "model_id": spec["model_id"], "model_revision": spec["model_rev"],
        "d_model": d_model, "depths": list(depths), "depth_labels": list(labels), "hi_layer": hi_layer,
        "seal_test_accessed": False, "conf_seeds_accessed": False, "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0), "peak_vram_gib": peak_vram_gib,
        "suite_a_mutation_checks": muts,
        "val3_disjointness": v3_disj,
        "val4_disjointness": v4_disj,
        "diag_exact_match_b0": True,
        "val4_factual": res_val4,
        "val3_original": res_val3,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path} ({receipt['elapsed_s']:.2f}s, peak_vram={peak_vram_gib:.3f} GiB)")
    for ds_key, ds in (("VAL4_factual", res_val4), ("VAL3_orig", res_val3)):
        print(f"  [{ds_key}] counts={ds['counts']} fb0={ds['fb0_null_auroc_pos']} (std={ds['fb0_std']:.2e})")
        print("    depth polarity (+S_l AUROC):", " | ".join(f"{p['depth_pct']}:L={p['auroc_pos_learned']:.3f}/R={p['auroc_pos_rand_norm']:.3f}" if p['auroc_pos_learned'] is not None else f"{p['depth_pct']}:NA" for p in ds["depth_polarity"]))
        for k, v in ds["comparators"].items():
            print(f"    {k:24s} AUROC={v['auroc_err']} AURC={v['aurc']:.4f} Brier={v['brier']:.4f} R@80={v['risk_at_80']:.3f} R@90={v['risk_at_90']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
