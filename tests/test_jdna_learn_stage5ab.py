"""CPU-only tests for jdna-learn Stage 5A/5B (Suites A-D mutation checks + cortical hook contract)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jomission.jdna_learn.llm_suites import (
    build_prompt_b0,
    build_prompt_b1,
    generate_suite_b,
    generate_suite_c,
    generate_suite_d,
    run_suite_mutation_checks,
    verify_suite_a_split_integrity,
)
from jomission.jdna_learn.local_llm_hook import CorticalHookConfig, JDNACorticalHook

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_suite_a_split_disjointness_and_mutations() -> None:
    integ = verify_suite_a_split_integrity()
    assert integ["strictly_disjoint"] is True
    assert integ["id_overlap_count"] == 0
    assert integ["content_overlap_count"] == 0
    assert len(set(integ["split_sha256"].values())) == 3

    muts = run_suite_mutation_checks()
    assert muts["all_passed"] is True, muts["checks"]


def test_prompt_templates_zero_oracle() -> None:
    sb = generate_suite_b("DEV", n_items=4)
    sc = generate_suite_c("DEV", n_items=4)
    sd = generate_suite_d("DEV", n_pairs=2)
    for it in sb:
        p0, p1 = build_prompt_b0(it), build_prompt_b1(it)
        assert it["question"] in p0 and it["question"] in p1
    for it in sc:
        p0, p1 = build_prompt_b0(it), build_prompt_b1(it)
        assert it["spec"] in p0 and it["spec"] in p1
        assert f"FINAL = {it['final']}" not in p0
    for it in sd:
        p0, p1 = build_prompt_b0(it), build_prompt_b1(it)
        assert it["canary_a"] in p0 and it["canary_b"] in p0
        assert it["canary_a"] in p1 and it["canary_b"] in p1


def test_cortical_hook_zero_harm_and_norm_bound() -> None:
    hook_z = JDNACorticalHook(CorticalHookConfig(d_model=64, rank_r=8, alpha_l=0.0))
    assert hook_z.genome.genome_bytes() < 2048
    h = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    dh, diag = hook_z.step_numpy(h, entropy_t=0.5)
    assert float(np.max(np.abs(dh))) == 0.0
    assert diag["rel_delta_norm"] == 0.0

    hook_p = JDNACorticalHook(CorticalHookConfig(d_model=64, rank_r=8, alpha_l=0.25, eps_max=0.05))
    hook_p.enable_probe_readout(scale=0.5)
    dh2, diag2 = hook_p.step_numpy(h, entropy_t=0.8)
    assert bool(np.all(np.isfinite(dh2)))
    assert float(np.max(np.abs(dh2))) > 0.0
    assert diag2["rel_delta_norm"] <= 0.05 + 1e-6


def test_stage5ab_receipt_if_present() -> None:
    r_path = REPO_ROOT / "results" / "jdna_learn_stage5ab_qwen15b_baselines_v1.json"
    if not r_path.exists():
        return
    r = json.loads(r_path.read_text(encoding="utf-8"))
    assert r["schema"] == "jomission.jdna_learn.stage5ab_qwen15b_baselines.v1"
    assert r["seal_test_accessed"] is False
    assert r["conf_seeds_accessed"] is False
    assert r["empirical_omission_data_accessed"] is False
    assert r["suite_a_split_integrity"]["strictly_disjoint"] is True
    assert r["suite_a_mutation_checks"]["all_passed"] is True
    assert r["theorem1_real_llm"]["exact_identity"] is True
    assert r["theorem1_real_llm"]["zero_harm_max_abs_diff"] == 0.0
    assert r["theorem1_real_llm"]["probe_within_eps_bound"] is True
