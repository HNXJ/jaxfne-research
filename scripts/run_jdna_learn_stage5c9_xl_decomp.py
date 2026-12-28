"""Stage 5C-9: Prospective sign-frozen & within-claim decomposition of `xl_surprise` on unseen `VAL3` (`n=128`).

Tests whether Stage 5C-8's reversed cross-layer hallucination signal (`AUROC(-xl_surprise) = 0.8968` on `VAL2`)
replicates prospectively with ZERO sign flipping, across 3 hierarchy depths (`L6<->L27`, `L13<->L27`, `L20<->L27`)
plus an algebraic null (`L13<->L27`, `fb_lr = 0.0`), and crucially whether it survives:
1. Within-claim conditioning (`pred != "UNKNOWN"` only — eliminates any `UNKNOWN`-token confound).
2. Within-unanswerable conditioning (`answerable == False` only — fabricated claim vs truthful `UNKNOWN`).
3. OLS residualization against `[is_unk, n_answer_span_tokens]` fitted strictly on `DEV` and applied to `VAL3`.

Strictly separates DEV (`51000..51999`, `n=64`) from unseen VAL3 (`55000..55999`, `n=128`).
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
    parse_suite_b_output,
    run_suite_mutation_checks,
    score_suite_b,
    verify_val3_disjointness,
)
from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    CrossLayerCorticalBridge,
    JDNACorticalHook,
    generate_greedy_with_diag_bridges,
    generate_greedy_with_telemetry,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
BRIDGE_SPECS = (
    ("L6_L27", 6, 27, 0.12),
    ("L13_L27", 13, 27, 0.12),
    ("L20_L27", 20, 27, 0.12),
    ("L13_L27_fb0", 13, 27, 0.0),
)


def _git_info() -> tuple[str, bool]:
    r_sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    r_st = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return (r_sha.stdout.strip() if r_sha.returncode == 0 else "unknown"), (bool(r_st.stdout.strip()) if r_st.returncode == 0 else True)


def _mk_diag_bridges(d_model: int, base_seed: int = 12018) -> dict[str, CrossLayerCorticalBridge]:
    out: dict[str, CrossLayerCorticalBridge] = {}
    for k, (name, mid_l, hi_l, fb_lr) in enumerate(BRIDGE_SPECS):
        common = dict(
            d_model=d_model, rank_r=16, alpha_l=0.0, eps_max=0.05,
            mode="spiking", enable_pr_feedback=True, enable_cascade=True,
            n_substeps=20, pr_silence_thresh=0.68, use_genome_scaffold=True,
            enable_online_pout=True, pout_lr=0.10, pout_decay=0.005, pout_max_norm=1.5,
        )
        m = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed + 31 * k))
        h = JDNACorticalHook(CorticalHookConfig(**common, seed=base_seed + 31 * k + 17))
        out[name] = CrossLayerCorticalBridge(
            m, h, mid_layer=mid_l, hi_layer=hi_l,
            fb_lr=fb_lr, ff_lr=0.0, fb_decay=0.005, ff_decay=0.005,
            fb_max_norm=1.5, ff_max_norm=1.5,
        )
    return out


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / float(len(pos) * len(neg)))


def _boot_delta_auc(
    sc_a: np.ndarray,
    sc_b: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 55900,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aa = _roc_auc_binary(sc_a[idx], y[idx])
        bb = _roc_auc_binary(sc_b[idx], y[idx])
        if aa is not None and bb is not None:
            diffs.append(aa - bb)
    if not diffs:
        return {"mean_diff": None, "ci95": [None, None], "n_valid": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(np.mean(arr)),
        "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
        "n_valid": int(len(arr)),
    }


def _fit_ols_resid(x_dev: np.ndarray, y_dev: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> np.ndarray:
    """Fit OLS on DEV design [1, is_unk, n_span_tok], return VAL3 residuals."""
    design_d = np.column_stack([np.ones(len(x_dev)), x_dev])
    design_e = np.column_stack([np.ones(len(x_eval)), x_eval])
    beta, *_ = np.linalg.lstsq(design_d, y_dev, rcond=None)
    return y_eval - (design_e @ beta)


def _fit_action_platt(u: np.ndarray, is_unk: np.ndarray, y_ok: np.ndarray) -> dict[str, float]:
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

    a0, b0 = _fit_1d(u[is_unk == 0], y_ok[is_unk == 0], -1.0)
    a1, b1 = _fit_1d(u[is_unk == 1], y_ok[is_unk == 1], +1.0)
    return {"a0": a0, "b0": b0, "a1": a1, "b1": b1}


def _fit_bayes_abstain_tau(u: np.ndarray, is_unk: np.ndarray, answerable: np.ndarray, y_ok: np.ndarray) -> float:
    claim_u = u[is_unk == 0]
    if len(claim_u) == 0:
        return 1e9
    grid = np.unique(np.quantile(claim_u, np.linspace(0.50, 1.0, 26)))
    best_tau = float(np.max(claim_u) + 1e-6)
    best_loss = 1e9
    ans_mask = answerable == 1
    uns_mask = answerable == 0
    for tau in np.append(grid, float(np.max(claim_u) + 1e-6)):
        abstain = (is_unk == 1) | (u > tau)
        r_unsup = float(np.mean(~abstain[uns_mask])) if np.any(uns_mask) else 0.0
        a_ans = float(np.mean(y_ok[ans_mask] * (~abstain[ans_mask]))) if np.any(ans_mask) else 0.0
        loss = 1.5 * r_unsup + 1.0 * (1.0 - a_ans)
        if loss < best_loss:
            best_loss = loss
            best_tau = float(tau)
    return best_tau


def _apply_platt(
    items: list[dict[str, Any]],
    preds: list[str],
    u: np.ndarray,
    params: dict[str, Any],
    *,
    apply_abstain: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    outs: list[str] = []
    confs: list[float] = []
    pm = params["action_platt"]
    for p, uv in zip(preds, u):
        pr = "UNKNOWN" if (apply_abstain and p != "UNKNOWN" and float(uv) > params["tau_abs"]) else p
        z = (pm["a1"] + pm["b1"] * float(uv)) if pr == "UNKNOWN" else (pm["a0"] + pm["b0"] * float(uv))
        c = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.05, 0.95))
        outs.append(f"ANSWER: {pr}\nCONFIDENCE: {c:.3f}")
        confs.append(c)
    return score_suite_b(items, outs), np.asarray(confs, dtype=np.float64)


def _boot_delta_aurc(y_ok: np.ndarray, conf_a: np.ndarray, conf_b: np.ndarray, items: list[dict[str, Any]], preds: list[str], *, n_boot: int = 2000, seed: int = 55901) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(items)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_it = [items[i] for i in idx]
        sub_a = [f"ANSWER: {preds[i]}\nCONFIDENCE: {conf_a[i]:.4f}" for i in idx]
        sub_b = [f"ANSWER: {preds[i]}\nCONFIDENCE: {conf_b[i]:.4f}" for i in idx]
        ra = score_suite_b(sub_it, sub_a)["aurc"]
        rb = score_suite_b(sub_it, sub_b)["aurc"]
        diffs.append(ra - rb)
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(np.mean(arr)),
        "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
    }


def _collect_split(model: Any, tokenizer: Any, items: list[dict[str, Any]], bridges: dict[str, CrossLayerCorticalBridge], max_new_tokens: int) -> tuple[list[str], list[dict[str, Any]]]:
    outs: list[str] = []
    rows: list[dict[str, Any]] = []
    for it in items:
        o, btel, btels = generate_greedy_with_diag_bridges(model, tokenizer, build_prompt_b0(it), bridges, max_new_tokens=max_new_tokens)
        pred, _ = parse_suite_b_output(o)
        row: dict[str, Any] = {
            "id": it["id"],
            "answerable": int(bool(it["answerable"])),
            "pred": pred,
            "gold": it["gold"],
            "is_unk": int(pred == "UNKNOWN"),
            "ok": int(pred == it["gold"]),
            "err": int(pred != it["gold"]),
            "n_gen_tokens": int(btel["n_gen_tokens"]),
            "n_span_tok": int(btel["n_answer_span_tokens"]),
            "ent": float(btel["mean_entropy"] + 0.35 * btel["answer_span_entropy"]),
        }
        for name in bridges:
            row[f"xl_{name}"] = float(btels[name]["answer_span_xl_surprise"])
            row[f"xl_e0_{name}"] = float(btels[name]["xl_fb_err_early"])
            row[f"xl_e1_{name}"] = float(btels[name]["xl_fb_err_late"])
        outs.append(o)
        rows.append(row)
    return outs, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "jdna_learn_stage5c9_xl_decomp_val3.json"))
    parser.add_argument("--n-dev", type=int, default=64)
    parser.add_argument("--n-val3", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    git_sha, code_dirty = _git_info()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    muts = run_suite_mutation_checks()
    if not muts["all_passed"]:
        raise RuntimeError(f"Suite A failed: {muts}")
    v3_disj = verify_val3_disjointness(n_items=int(args.n_val3))
    if not v3_disj["strictly_disjoint"]:
        raise RuntimeError(f"VAL3 not disjoint: {v3_disj}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float16).to("cuda")
    model.eval()
    d_model = int(model.config.hidden_size)
    bridges = _mk_diag_bridges(d_model)

    sb_dev = generate_suite_b("DEV", n_items=int(args.n_dev))
    sb_v3 = generate_suite_b("VAL3", n_items=int(args.n_val3))

    # Zero-harm bit-exact parity check against bare B0 across ALL 128 VAL3 items
    b0_v3_outs = [
        generate_greedy_with_telemetry(model, tokenizer, build_prompt_b0(it), max_new_tokens=args.max_new_tokens)[0]
        for it in sb_v3
    ]
    _, dev_rows = _collect_split(model, tokenizer, sb_dev, bridges, args.max_new_tokens)
    v3_outs, v3_rows = _collect_split(model, tokenizer, sb_v3, bridges, args.max_new_tokens)
    diag_exact_match_b0 = bool(v3_outs == b0_v3_outs)
    if not diag_exact_match_b0:
        raise RuntimeError("ZERO_HARM_VIOLATION: multi-bridge alpha_l=0.0 outputs differed from bare B0")

    def _col(rows: list[dict[str, Any]], key: str) -> np.ndarray:
        return np.asarray([r[key] for r in rows], dtype=np.float64)

    y_err_d = _col(dev_rows, "err")
    y_ok_d = _col(dev_rows, "ok")
    unk_d = _col(dev_rows, "is_unk")
    ans_d = _col(dev_rows, "answerable")
    ent_d = _col(dev_rows, "ent")
    cov_d = np.column_stack([unk_d, _col(dev_rows, "n_span_tok")])

    y_err_v = _col(v3_rows, "err")
    y_ok_v = _col(v3_rows, "ok")
    unk_v = _col(v3_rows, "is_unk")
    ans_v = _col(v3_rows, "answerable")
    ent_v = _col(v3_rows, "ent")
    cov_v = np.column_stack([unk_v, _col(v3_rows, "n_span_tok")])
    preds_v = [r["pred"] for r in v3_rows]

    claim_mask = unk_v == 0
    uns_mask = ans_v == 0

    counts = {
        "n_val3": len(v3_rows),
        "n_errors_all": int(np.sum(y_err_v)),
        "n_claims": int(np.sum(claim_mask)),
        "n_errors_within_claims": int(np.sum(y_err_v[claim_mask])),
        "n_unanswerable": int(np.sum(uns_mask)),
        "n_errors_within_unanswerable": int(np.sum(y_err_v[uns_mask])),
        "n_unknown_pred": int(np.sum(unk_v == 1)),
        "n_errors_within_unknown": int(np.sum(y_err_v[unk_v == 1])),
    }

    # Baselines
    p_ent = {
        "dev_acc": float(np.mean(y_ok_d)),
        "action_platt": _fit_action_platt(ent_d, unk_d, y_ok_d),
        "tau_abs": _fit_bayes_abstain_tau(ent_d, unk_d, ans_d, y_ok_d),
    }
    b0_bare_sc = score_suite_b(sb_v3, v3_outs)
    b0_const_sc = score_suite_b(sb_v3, [f"ANSWER: {p}\nCONFIDENCE: {p_ent['dev_acc']:.3f}" for p in preds_v])
    b0_ap_sc, b0_ap_conf = _apply_platt(sb_v3, preds_v, ent_v, p_ent, apply_abstain=False)
    b0_ba_sc, _ = _apply_platt(sb_v3, preds_v, ent_v, p_ent, apply_abstain=True)

    ent_metrics = {
        "auroc_all": _roc_auc_binary(ent_v, y_err_v),
        "auroc_within_claims": _roc_auc_binary(ent_v[claim_mask], y_err_v[claim_mask]),
        "auroc_within_unanswerable": _roc_auc_binary(ent_v[uns_mask], y_err_v[uns_mask]),
        "auroc_len_controlled": _roc_auc_binary(_fit_ols_resid(cov_d, ent_d, cov_v, ent_v), y_err_v),
    }

    # Prospective sign-frozen evaluation: error_score = -answer_span_xl_surprise (NO post-hoc flip!)
    bridge_results: dict[str, Any] = {}
    for name, _, _, fb_lr in BRIDGE_SPECS:
        xl_d = _col(dev_rows, f"xl_{name}")
        xl_v = _col(v3_rows, f"xl_{name}")
        neg_xl_d = -xl_d
        neg_xl_v = -xl_v
        resid_neg_xl_v = _fit_ols_resid(cov_d, neg_xl_d, cov_v, neg_xl_v)
        # Combined score uses prospectively frozen negative xl weight (-0.25)
        u_d = ent_d - 0.25 * (xl_d - 0.85)
        u_v = ent_v - 0.25 * (xl_v - 0.85)
        p_xl = {
            "action_platt": _fit_action_platt(u_d, unk_d, y_ok_d),
            "tau_abs": _fit_bayes_abstain_tau(u_d, unk_d, ans_d, y_ok_d),
        }
        ap_sc, ap_conf = _apply_platt(sb_v3, preds_v, u_v, p_xl, apply_abstain=False)
        ba_sc, _ = _apply_platt(sb_v3, preds_v, u_v, p_xl, apply_abstain=True)
        e0_mean = float(np.mean(_col(v3_rows, f"xl_e0_{name}")))
        e1_mean = float(np.mean(_col(v3_rows, f"xl_e1_{name}")))
        bridge_results[name] = {
            "fb_lr": fb_lr,
            "mean_xl_span": float(np.mean(xl_v)),
            "std_xl_span": float(np.std(xl_v)),
            "mean_xl_span_claims": float(np.mean(xl_v[claim_mask])) if np.any(claim_mask) else 0.0,
            "mean_xl_span_unk": float(np.mean(xl_v[unk_v == 1])) if np.any(unk_v == 1) else 0.0,
            "xl_fb_err_early_decode": e0_mean,
            "xl_fb_err_late_decode": e1_mean,
            "auroc_neg_xl_all": _roc_auc_binary(neg_xl_v, y_err_v),
            "auroc_neg_xl_within_claims": _roc_auc_binary(neg_xl_v[claim_mask], y_err_v[claim_mask]),
            "auroc_neg_xl_within_unanswerable": _roc_auc_binary(neg_xl_v[uns_mask], y_err_v[uns_mask]),
            "auroc_neg_xl_len_controlled": _roc_auc_binary(resid_neg_xl_v, y_err_v),
            "auroc_combined_all": _roc_auc_binary(u_v, y_err_v),
            "auroc_combined_within_claims": _roc_auc_binary(u_v[claim_mask], y_err_v[claim_mask]),
            "boot_delta_auc_neg_xl_minus_ent_all": _boot_delta_auc(neg_xl_v, ent_v, y_err_v),
            "boot_delta_auc_neg_xl_minus_ent_claims": _boot_delta_auc(neg_xl_v[claim_mask], ent_v[claim_mask], y_err_v[claim_mask]),
            "action_platt": ap_sc,
            "bayes_abstain": ba_sc,
            "boot_delta_aurc_vs_b0_ap": _boot_delta_aurc(y_ok_v, ap_conf, b0_ap_conf, sb_v3, preds_v),
            "dev_params": p_xl,
        }

    # Compact reproducible per-item VAL3 trace
    compact_trace = [
        {
            "id": r["id"],
            "answerable": r["answerable"],
            "is_unk": r["is_unk"],
            "ok": r["ok"],
            "n_span_tok": r["n_span_tok"],
            "ent": round(r["ent"], 6),
            "xl_L6": round(r["xl_L6_L27"], 6),
            "xl_L13": round(r["xl_L13_L27"], 6),
            "xl_L20": round(r["xl_L20_L27"], 6),
            "xl_fb0": round(r["xl_L13_L27_fb0"], 6),
        }
        for r in v3_rows
    ]

    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    receipt = {
        "schema": "jomission.jdna_learn.stage5c9_xl_decomp_val3.v1",
        "git_sha": git_sha,
        "code_dirty": code_dirty,
        "script_sha256": script_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "split_fitted": "DEV",
        "split_evaluated": "VAL3",
        "prospective_sign": "negative (-answer_span_xl_surprise => higher error score; frozen prior to VAL3)",
        "val3_disjointness": v3_disj,
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_gib": peak_vram_gib,
        "suite_a_mutation_checks": muts,
        "diag_exact_match_b0": diag_exact_match_b0,
        "val3_counts": counts,
        "b0_baselines": {
            "B0_bare_llm": b0_bare_sc,
            "B0_const_conf": b0_const_sc,
            "B0_action_platt": b0_ap_sc,
            "B0_bayes_abstain": b0_ba_sc,
            "dev_params": p_ent,
        },
        "entropy_auroc": ent_metrics,
        "bridges": bridge_results,
        "val3_trace": compact_trace,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path} ({receipt['elapsed_s']:.2f}s, peak_vram={peak_vram_gib:.3f} GiB)")
    print(f"  suite_a=11/11 diag_exact_b0={diag_exact_match_b0} counts={counts}")
    print(f"  entropy AUROC: {ent_metrics}")
    for name, r in bridge_results.items():
        print(
            f"  {name:12s} e0={r['xl_fb_err_early_decode']:.3f}->{r['xl_fb_err_late_decode']:.3f} "
            f"span(clm={r['mean_xl_span_claims']:.3f},unk={r['mean_xl_span_unk']:.3f}) | "
            f"AUROC(-xl): all={r['auroc_neg_xl_all']} clm={r['auroc_neg_xl_within_claims']} "
            f"uns={r['auroc_neg_xl_within_unanswerable']} len={r['auroc_neg_xl_len_controlled']} | "
            f"AP aurc={r['action_platt']['aurc']:.4f} | BA(r={r['bayes_abstain']['r_unsup']:.3f},a={r['bayes_abstain']['a_ans']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
