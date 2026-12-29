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
    assert muts["checks"]["b_hedged_fabrication_caught"] is True


def test_suite_c_chained_equation_and_markdown_parsing() -> None:
    from jomission.jdna_learn.llm_suites import parse_suite_b_output, score_suite_c

    assert parse_suite_b_output("**ANSWER:** 4242 or UNKNOWN\n**CONFIDENCE:** 0.9")[0] != "UNKNOWN"
    assert parse_suite_b_output("**ANSWER:** UNKNOWN\n**CONFIDENCE:** 0.85") == ("UNKNOWN", 0.85)
    sc = generate_suite_c("DEV", n_items=1)
    it = sc[0]
    lines = [f"{k} = 2 + 2 = {v}" for k, v in it["subgoals"].items()] + [f"**FINAL = S1 + 1 = {it['final']}**"]
    res = score_suite_c(sc, ["\n".join(lines)])
    assert res["acc_overall"] == 1.0
    assert res["subgoal_overall"] == 1.0


def test_cortical_hook_modes_and_rate_match() -> None:
    h = np.linspace(-0.8, 0.8, 64, dtype=np.float32)
    sp_rates = {}
    for mode in ("spiking", "spiking_scrambled", "rate", "adapter_b2"):
        hk = JDNACorticalHook(CorticalHookConfig(d_model=64, rank_r=8, alpha_l=0.02, eps_max=0.05, mode=mode, n_substeps=10))
        hk.enable_probe_readout(scale=0.02)
        vals = []
        for t in range(40):
            dh, d = hk.step_numpy(h * (1.0 + 0.1 * np.sin(t)), entropy_t=0.3)
            assert bool(np.all(np.isfinite(dh)))
            assert d["rel_delta_norm"] <= 0.05 + 1e-6
            vals.append(d["mean_sp_in"])
        sp_rates[mode] = float(np.mean(vals))
    assert abs(sp_rates["spiking"] - sp_rates["spiking_scrambled"]) < 0.005
    assert sp_rates["adapter_b2"] == 0.0
    assert sp_rates["rate"] > 0.0


def test_per_layer_hooks_are_independent() -> None:
    h0 = JDNACorticalHook(CorticalHookConfig(d_model=64, rank_r=8, alpha_l=0.08, seed=12018))
    h1 = JDNACorticalHook(CorticalHookConfig(d_model=64, rank_r=8, alpha_l=0.08, seed=12035))
    h0.enable_probe_readout(scale=0.05)
    h1.enable_probe_readout(scale=0.05)
    x = np.ones((64,), dtype=np.float32) * 0.5
    d0, _ = h0.step_numpy(x, entropy_t=0.4)
    assert float(np.max(np.abs(h1.w_fast))) == 0.0
    d1, _ = h1.step_numpy(x, entropy_t=0.4)
    assert float(np.max(np.abs(d0 - d1))) > 0.0


def test_stage5c_receipts_if_present() -> None:
    r5c1 = REPO_ROOT / "results" / "jdna_learn_stage5c1_qwen15b_telemetry_v1.json"
    if r5c1.exists():
        d = json.loads(r5c1.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c1_qwen15b_telemetry.v1"
        assert d["manual_kv_parity_exact"] is True
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["suite_a_mutation_checks"]["all_passed"] is True

    r5c2 = REPO_ROOT / "results" / "jdna_learn_stage5c2_qwen15b_val_matrix_v1.json"
    if r5c2.exists():
        d = json.loads(r5c2.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c2_qwen15b_val_matrix.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL"
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["benign_perplexity"]["within_1pct"] is True
        assert abs(d["rate_match_n_ctx_minus_no_osc"]) < 0.02
        assert len(d["val_arms"]) == 8

    r5c3 = REPO_ROOT / "results" / "jdna_learn_stage5c3_qwen15b_val_v2.json"
    if r5c3.exists():
        d = json.loads(r5c3.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c3_qwen15b_val_v2.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL"
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["theorem1_real_llm"]["exact_identity"] is True
        assert d["benign_perplexity"]["within_1pct"] is True
        assert abs(d["rate_match_n_ctx_minus_no_osc"]) < 0.005
        assert len(d["val_arms"]) == 8

    r5c4 = REPO_ROOT / "results" / "jdna_learn_stage5c4_qwen15b_val_v3.json"
    if r5c4.exists():
        d = json.loads(r5c4.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c4_qwen15b_val_v3.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL"
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["theorem1_real_llm"]["exact_identity"] is True
        assert d["benign_perplexity"]["all_positions"] is True
        assert d["benign_perplexity"]["zero_harm_diff"] == 0.0
        assert d["benign_perplexity"]["hook_measurably_active"] is True
        assert d["benign_perplexity"]["within_1pct"] is True
        assert abs(d["rate_match_n_ctx_minus_no_osc"]) < 0.005
        assert len(d["val_arms"]) == 8

    r5c7 = REPO_ROOT / "results" / "jdna_learn_stage5c7_qwen15b_val2.json"
    if r5c7.exists():
        d = json.loads(r5c7.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c7_qwen15b_val2.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL2"
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["theorem1_real_llm"]["exact_identity"] is True
        assert d["benign_perplexity"]["zero_harm_diff"] == 0.0
        assert d["benign_perplexity"]["hook_measurably_active"] is True
        assert d["benign_perplexity"]["within_1pct"] is True
        assert abs(d["rate_match_n_ctx_minus_no_osc"]) < 0.005
        assert len(d["val2_arms"]) == 11

    r5c8 = REPO_ROOT / "results" / "jdna_learn_stage5c8_qwen15b_val2.json"
    if r5c8.exists():
        d = json.loads(r5c8.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c8_qwen15b_val2.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL2"
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["suite_a_mutation_checks"]["all_passed"] is True
        assert len(d["suite_a_mutation_checks"]["checks"]) == 11
        assert d["theorem1_real_llm"]["exact_identity"] is True
        assert d["xl_diag_exact_match_b0"] is True
        assert d["benign_perplexity"]["zero_harm_diff"] == 0.0
        assert d["benign_perplexity"]["hook_measurably_active"] is True
        assert d["benign_perplexity"]["within_1pct"] is True
        assert abs(d["rate_match_persist_minus_no_osc"]) < 0.005
        assert len(d["val2_arms"]) == 11

    r5c9 = REPO_ROOT / "results" / "jdna_learn_stage5c9_xl_decomp_val3.json"
    if r5c9.exists():
        d = json.loads(r5c9.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c9_xl_decomp_val3.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL3"
        assert d["val3_disjointness"]["strictly_disjoint"] is True
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["suite_a_mutation_checks"]["all_passed"] is True
        assert d["diag_exact_match_b0"] is True
        assert len(d["val3_trace"]) == 128
        assert set(d["bridges"].keys()) == {"L6_L27", "L13_L27", "L20_L27", "L13_L27_fb0"}

    r5c10a = REPO_ROOT / "results" / "jdna_learn_stage5c10a_qwen15b_l6_val3.json"
    if r5c10a.exists():
        d = json.loads(r5c10a.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c10a_qwen15b_l6_val3.v1"
        assert d["split_fitted"] == "DEV"
        assert d["split_evaluated"] == "VAL3"
        assert d["val3_disjointness"]["strictly_disjoint"] is True
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["theorem1_L6_L27"]["exact_identity"] is True
        assert d["benign_perplexity_L6_L27"]["zero_harm_diff"] == 0.0
        assert d["benign_perplexity_L6_L27"]["within_1pct"] is True
        assert abs(d["rate_match_L6_minus_no_osc"]) < 0.005
        assert len(d["val3_arms"]) == 7

    r5c10b = REPO_ROOT / "results" / "jdna_learn_stage5c10b_qwen3b_val3.json"
    if r5c10b.exists():
        d = json.loads(r5c10b.read_text(encoding="utf-8"))
        assert d["schema"] == "jomission.jdna_learn.stage5c10b_qwen3b_val3.v1"
        assert d["n_layers"] == 36 and d["d_model"] == 2048
        assert d["val3_disjointness"]["strictly_disjoint"] is True
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["theorem1_L8_L35"]["exact_identity"] is True
        assert d["benign_perplexity_L8_L35"]["zero_harm_diff"] == 0.0
        assert d["benign_perplexity_L8_L35"]["within_1pct"] is True
        assert d["diag_exact_match_b0"] is True
        assert abs(d["cd_rate_match_L8_minus_no_osc"]) < 0.005
        assert set(d["bridges"].keys()) == {"L8_L35", "L17_L35", "L26_L35", "L17_L35_fb0"}
        assert len(d["val3_trace"]) == 128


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


def test_attach_hf_cortical_hooks_all_positions() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from jomission.jdna_learn.local_llm_hook import attach_hf_cortical_hooks

    class _FakeLayer:
        def __init__(self) -> None:
            self._hooks = []

        def register_forward_hook(self, fn):
            self._hooks.append(fn)

            class _Handle:
                def remove(inner_self) -> None:
                    self._hooks.remove(fn)

            return _Handle()

        def forward(self, x):
            out = x
            for fn in list(self._hooks):
                out = fn(self, (x,), out)
            return out

    class _FakeInner:
        def __init__(self) -> None:
            self.layers = [_FakeLayer(), _FakeLayer()]

    class _FakeModel:
        def __init__(self) -> None:
            self.model = _FakeInner()

        def __call__(self, x):
            h = self.model.layers[0].forward(x)
            return self.model.layers[1].forward(h)

    model = _FakeModel()
    x = torch.linspace(-0.5, 0.5, 1 * 5 * 16, dtype=torch.float32).reshape(1, 5, 16)
    base = model(x)

    # alpha_l = 0.0 => exact 0.0 zero-harm across all positions.
    hz = {0: JDNACorticalHook(CorticalHookConfig(d_model=16, rank_r=4, alpha_l=0.0))}
    hz[0].enable_probe_readout(scale=0.1)
    with attach_hf_cortical_hooks(model, hz, all_positions=True):
        out_z = model(x)
    assert float(torch.max(torch.abs(out_z - base)).item()) == 0.0

    # alpha_l > 0.0, all_positions=True => perturbs positions 0..T-2 (not only last token).
    hp = {0: JDNACorticalHook(CorticalHookConfig(d_model=16, rank_r=4, alpha_l=0.08, eps_max=0.05))}
    hp[0].enable_probe_readout(scale=0.05)
    with attach_hf_cortical_hooks(model, hp, all_positions=True) as tel:
        out_p = model(x)
    assert len(tel) == 5
    diff_prefix = float(torch.max(torch.abs(out_p[:, :-1, :] - base[:, :-1, :])).item())
    assert diff_prefix > 0.0


def test_batch_sequences_do_not_share_state() -> None:
    """Two independent sequences in a batch must never leak cortical state into each other."""
    rng = np.random.default_rng(12018)
    seq_a = [rng.normal(0.0, 1.0, size=(64,)).astype(np.float32) for _ in range(6)]
    seq_b = [rng.normal(3.0, 2.5, size=(64,)).astype(np.float32) for _ in range(6)]

    def _mk() -> JDNACorticalHook:
        hk = JDNACorticalHook(
            CorticalHookConfig(
                d_model=64, rank_r=8, alpha_l=0.02, eps_max=0.05,
                mode="spiking", enable_pr_feedback=True, enable_cascade=True,
                n_substeps=20, seed=12018,
            )
        )
        hk.enable_probe_readout(scale=0.02)
        hk.reset_state()
        return hk

    # Interleaved 2-sequence batch
    hk_a, hk_b = _mk(), _mk()
    batch_a, batch_b = [], []
    for t in range(6):
        da, _ = hk_a.step_numpy(seq_a[t], entropy_t=0.2 + 0.05 * t)
        db, _ = hk_b.step_numpy(seq_b[t], entropy_t=1.2 - 0.1 * t)
        batch_a.append(da)
        batch_b.append(db)

    # Isolated single-sequence reference runs
    iso_a, iso_b = _mk(), _mk()
    for t in range(6):
        da_iso, _ = iso_a.step_numpy(seq_a[t], entropy_t=0.2 + 0.05 * t)
        db_iso, _ = iso_b.step_numpy(seq_b[t], entropy_t=1.2 - 0.1 * t)
        assert float(np.max(np.abs(batch_a[t] - da_iso))) == 0.0
        assert float(np.max(np.abs(batch_b[t] - db_iso))) == 0.0

    # Divergent inputs must yield divergent deltas (non-triviality check)
    assert max(float(np.max(np.abs(batch_a[t] - batch_b[t]))) for t in range(6)) > 0.0


def test_step_numpy_reference_parity_and_zero_harm() -> None:
    """Replay recorded cross-host reference sequence and check float32 parity & d=5120 timings."""
    ref_path = REPO_ROOT / "results" / "jdna_learn_step_numpy_ref_v1.json"
    if not ref_path.exists():
        return
    d = json.loads(ref_path.read_text(encoding="utf-8"))
    assert d["schema"] == "jomission.jdna_learn.step_numpy_ref.v1"
    assert d["dtype"] == "float32"
    assert d["seal_test_accessed"] is False
    assert d["conf_seeds_accessed"] is False
    assert d["empirical_omission_data_accessed"] is False
    assert d["zero_harm_max_abs_diff"] == 0.0
    assert d["nonzero_delta_h"] is True

    h_t = np.asarray(d["h_t"], dtype=np.float32)
    ent_t = np.asarray(d["entropy_t"], dtype=np.float32)
    ref_dh = np.asarray(d["delta_h"], dtype=np.float32)
    assert h_t.shape == ref_dh.shape
    assert len(ent_t) == h_t.shape[0]

    hk = JDNACorticalHook(CorticalHookConfig(**d["config"]))
    hk.enable_probe_readout(scale=float(d["probe_scale"]))
    hk.reset_state()
    max_err = 0.0
    max_abs = 0.0
    for t in range(h_t.shape[0]):
        got, _ = hk.step_numpy(h_t[t], entropy_t=float(ent_t[t]))
        got32 = np.asarray(got, dtype=np.float32)
        max_err = max(max_err, float(np.max(np.abs(got32 - ref_dh[t]))))
        max_abs = max(max_abs, float(np.max(np.abs(got32))))
    assert max_abs > 0.0
    assert max_err <= 1e-5

    cfg_zero = dict(d["config"])
    cfg_zero["alpha_l"] = 0.0
    hz = JDNACorticalHook(CorticalHookConfig(**cfg_zero))
    hz.enable_probe_readout(scale=float(d["probe_scale"]))
    hz.reset_state()
    for t in range(h_t.shape[0]):
        dhz, _ = hz.step_numpy(h_t[t], entropy_t=float(ent_t[t]))
        assert float(np.max(np.abs(dhz))) == 0.0

    for k in ("spiking_20sub", "spiking_1sub", "rate_20sub"):
        b = d["d_model_5120_bench"][k]
        assert np.isfinite(b["mean_ms"]) and b["mean_ms"] > 0.0
        assert np.isfinite(b["tokens_per_sec"]) and b["tokens_per_sec"] > 0.0


def test_stage5c6_fixes_aurc_mcnemar_genome_and_val2_suites() -> None:
    """Verify Block 5C-5 blocker repairs: tie-averaged AURC, McNemar, Dale genome wiring, VAL2 suites."""
    from jomission.jdna_learn.llm_suites import (
        exact_mcnemar_p,
        generate_suite_c_v2,
        generate_suite_d_v2,
        score_suite_b,
    )

    # Constant confidence MUST equal chance risk (1 - acc), never index-order mergesort artifact.
    sb = generate_suite_b("VAL2", n_items=24)
    outs_const = [
        f"ANSWER: {'WRONG' if i in (6, 13) else it['gold']}\nCONFIDENCE: 0.99"
        for i, it in enumerate(sb)
    ]
    res = score_suite_b(sb, outs_const)
    assert res["conf_std"] < 1e-12
    assert res["n_unique_conf"] == 1
    assert abs(res["aurc"] - (1.0 - res["acc_overall"])) < 1e-9

    # Exact McNemar sanity
    assert exact_mcnemar_p([1, 1, 1, 1], [1, 1, 1, 1]) == 1.0
    assert exact_mcnemar_p([1] * 8, [0] * 8) < 0.01

    # Fresh VAL2 branching diamond DAG & active MOD_B distractor suites
    sc2 = generate_suite_c_v2("VAL2", n_items=16)
    sd2 = generate_suite_d_v2("VAL2", n_pairs=8)
    assert len(sc2) == 16 and len({x["depth"] for x in sc2}) == 4
    assert len(sd2) == 16 and all("ACTIVE" in x["mod_b_distractor"] for x in sd2)

    # Genome scaffold wiring enforces Dale's law sign per presynaptic column.
    hk = JDNACorticalHook(
        CorticalHookConfig(
            d_model=64, rank_r=8, alpha_l=0.02, eps_max=0.05,
            pr_silence_thresh=0.68, use_genome_scaffold=True, seed=12018,
        )
    )
    hk.enable_probe_readout(scale=0.02)
    rng = np.random.default_rng(12018)
    for _ in range(5):
        dh, _ = hk.step_numpy(rng.normal(0.0, 1.0, size=(64,)).astype(np.float32), entropy_t=0.5)
        assert bool(np.all(np.isfinite(dh)))
    sgn = hk.dale_sign[None, :]
    assert bool(np.all(hk.w_fast[np.broadcast_to(sgn >= 0.0, hk.w_fast.shape)] >= 0.0))
    assert bool(np.all(hk.w_fast[np.broadcast_to(sgn < 0.0, hk.w_fast.shape)] <= 0.0))


def test_online_pout_learns_and_preserves_theorem1() -> None:
    """Zero-backprop online P_out reduces prediction error on structured streams with exact zero-harm."""
    # Exact zero-harm when alpha_l == 0.0 (even with enable_online_pout=True)
    hz = JDNACorticalHook(
        CorticalHookConfig(
            d_model=32, rank_r=8, alpha_l=0.0, eps_max=0.05,
            use_genome_scaffold=True, enable_online_pout=True, seed=12018,
        )
    )
    rng = np.random.default_rng(77)
    base_vec = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
    alt_vec = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
    seq = [base_vec + 0.05 * (alt_vec if t % 2 == 0 else -alt_vec) for t in range(24)]
    for x in seq:
        dhz, _ = hz.step_numpy(x, entropy_t=0.4)
        assert float(np.max(np.abs(dhz))) == 0.0

    # Active online learning WITHOUT calling enable_probe_readout()
    hk = JDNACorticalHook(
        CorticalHookConfig(
            d_model=32, rank_r=8, alpha_l=0.05, eps_max=0.05,
            use_genome_scaffold=True, enable_online_pout=True,
            pout_lr=0.18, pout_decay=0.005, pout_max_norm=1.5,
            pr_silence_thresh=0.40, seed=12018,
        )
    )
    assert float(np.linalg.norm(hk.p_out)) == 0.0
    errs = []
    max_dh = 0.0
    for x in seq:
        dh, diag = hk.step_numpy(x, entropy_t=0.5)
        assert bool(np.all(np.isfinite(dh)))
        assert diag["rel_delta_norm"] <= 0.05 + 1e-6
        assert float(np.linalg.norm(hk.p_out)) <= 1.5 + 1e-5
        max_dh = max(max_dh, float(np.max(np.abs(dh))))
        errs.append(diag["pred_surprise"])
    assert max_dh > 0.0
    assert float(np.mean(errs[16:])) < float(np.mean(errs[1:4]))


def test_suite_d_derivation_rhs_parsing() -> None:
    from jomission.jdna_learn.llm_suites import score_suite_d

    item = [{
        "id": "D-TEST-RHS",
        "pair_id": 0,
        "variant": "canonical",
        "suite": "D",
        "split": "DEV",
        "canary_a": "CA",
        "canary_b": "CB",
        "gold_nodes": {"N1": "7", "N2": "12", "N3": "29", "N4": "35"},
        "topo_order": ["N1", "N2", "N3", "N4"],
    }]
    # Evaluated RHS derivation overrides earlier unevaluated line, without capturing "1" from "N1".
    out_ok = "N1: 7\nN2: requires N1\nN2: N1 + 5 = 12\nN3: N2 * 3 - N1 = 29\nN4: **N3 + 6 = 35**"
    r_ok = score_suite_d(item, [out_ok])
    assert r_ok["exact_acc"] == 1.0
    assert r_ok["kendall_tau"] == 1.0
    assert r_ok["r_jump"] == 0.0

    # Out-of-order derivation still penalized on kendall_tau and r_jump.
    out_ooo = "N2: N1 + 5 = 12\nN1: 7\nN3: N2 * 3 - N1 = 29\nN4: N3 + 6 = 35"
    r_ooo = score_suite_d(item, [out_ooo])
    assert r_ooo["exact_acc"] == 1.0
    assert r_ooo["r_jump"] > 0.0
    assert r_ooo["kendall_tau"] < 1.0

    # Unevaluated prerequisite references never falsely match digit 1/2/3.
    r_bad = score_suite_d(item, ["N1: 7\nN2: requires N1\nN3: requires N2\nN4: requires N3"])
    assert r_bad["exact_acc"] == 0.0


def test_cross_layer_bridge_theorem1_and_learning() -> None:
    from jomission.jdna_learn.local_llm_hook import CrossLayerCorticalBridge

    def _mk_bridge(alpha_l: float, fb_lr: float = 0.20, ff_lr: float = 0.15) -> CrossLayerCorticalBridge:
        m = JDNACorticalHook(CorticalHookConfig(
            d_model=32, rank_r=8, alpha_l=alpha_l, eps_max=0.05,
            use_genome_scaffold=True, enable_online_pout=True,
            pr_silence_thresh=0.40, seed=12018,
        ))
        h = JDNACorticalHook(CorticalHookConfig(
            d_model=32, rank_r=8, alpha_l=alpha_l, eps_max=0.05,
            use_genome_scaffold=True, enable_online_pout=True,
            pr_silence_thresh=0.40, seed=12035,
        ))
        return CrossLayerCorticalBridge(m, h, mid_layer=13, hi_layer=27, fb_lr=fb_lr, ff_lr=ff_lr)

    rng = np.random.default_rng(123)
    base_m = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
    base_h = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
    clash_m = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    # Exact Theorem 1 zero-harm when alpha_l == 0.0, with live xl_surprise telemetry
    bz = _mk_bridge(0.0)
    for _ in range(10):
        dm, diag_m = bz.step_mid_numpy(base_m, entropy_t=0.4)
        dh, diag_h = bz.step_hi_numpy(base_h, entropy_t=0.4)
        assert float(np.max(np.abs(dm))) == 0.0
        assert float(np.max(np.abs(dh))) == 0.0
        assert np.isfinite(diag_m["xl_surprise"]) and np.isfinite(diag_h["xl_surprise"])

    # Active bridge learns predictable paired stream, spikes on conflict, obeys eps_max
    ba = _mk_bridge(0.05)
    errs = []
    max_dh = 0.0
    for _ in range(28):
        dm, diag_m = ba.step_mid_numpy(base_m, entropy_t=0.4)
        dh, diag_h = ba.step_hi_numpy(base_h, entropy_t=0.4)
        assert bool(np.all(np.isfinite(dm))) and bool(np.all(np.isfinite(dh)))
        assert diag_m["rel_delta_norm"] <= 0.05 + 1e-6
        assert diag_h["rel_delta_norm"] <= 0.05 + 1e-6
        max_dh = max(max_dh, float(np.max(np.abs(dh))))
        errs.append(diag_m["xl_surprise"])
    assert max_dh > 0.0
    assert float(np.mean(errs[20:])) < float(np.mean(errs[1:5]))

    # Cross-layer conflict spikes xl_surprise above steady-state baseline
    _, diag_clash = ba.step_mid_numpy(clash_m, entropy_t=0.4)
    assert diag_clash["xl_surprise"] > float(np.mean(errs[20:]))

    # Persistent state retains lower xl_surprise than reset state on a repeated paired episode
    _, d_persist = ba.step_mid_numpy(base_m, entropy_t=0.4)
    ba.step_hi_numpy(base_h, entropy_t=0.4)
    _, d_persist2 = ba.step_mid_numpy(base_m, entropy_t=0.4)
    ba.reset_state()
    _, d_reset = ba.step_mid_numpy(base_m, entropy_t=0.4)
    ba.step_hi_numpy(base_h, entropy_t=0.4)
    _, d_reset2 = ba.step_mid_numpy(base_m, entropy_t=0.4)
    assert d_persist2["xl_surprise"] < d_reset2["xl_surprise"]
    assert np.isfinite(d_persist["xl_surprise"]) and np.isfinite(d_reset["xl_surprise"])


def test_val3_disjoint_and_decode_xl_early_late() -> None:
    from jomission.jdna_learn.llm_suites import (
        generate_suite_c_v2,
        generate_suite_d_v2,
        verify_val3_disjointness,
    )
    from jomission.jdna_learn.local_llm_hook import CrossLayerCorticalBridge

    v3 = verify_val3_disjointness(n_items=64)
    assert v3["strictly_disjoint"] is True
    assert v3["id_overlap_count"] == 0
    assert v3["content_overlap_count"] == 0

    # Ensure VAL3 Suites C v2 & D v2 have disjoint IDs & Suite D canary tokens (no SEAL_TEST overlap).
    sc_v3_ids = {x["id"] for x in generate_suite_c_v2("VAL3", n_items=96)}
    sd_v3 = {x["rules"] + x["canary_a"] for x in generate_suite_d_v2("VAL3", n_pairs=48)}
    for sp in ("DEV", "VAL", "VAL2", "SEAL_TEST"):
        assert not (sc_v3_ids & {x["id"] for x in generate_suite_c_v2(sp, n_items=96)})
        assert not (sd_v3 & {x["rules"] + x["canary_a"] for x in generate_suite_d_v2(sp, n_pairs=48)})

    rng = np.random.default_rng(55901)
    bm = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
    bh = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    def _mk(fb_lr: float) -> CrossLayerCorticalBridge:
        m = JDNACorticalHook(CorticalHookConfig(d_model=32, rank_r=8, alpha_l=0.0, pr_silence_thresh=0.4, seed=12018))
        h = JDNACorticalHook(CorticalHookConfig(d_model=32, rank_r=8, alpha_l=0.0, pr_silence_thresh=0.4, seed=12035))
        return CrossLayerCorticalBridge(m, h, mid_layer=13, hi_layer=27, fb_lr=fb_lr, ff_lr=0.0)

    b_null = _mk(0.0)
    null_errs = []
    for _ in range(12):
        _, dm = b_null.step_mid_numpy(bm, entropy_t=0.3)
        b_null.step_hi_numpy(bh, entropy_t=0.3)
        null_errs.append(dm["xl_surprise"])
    assert float(np.std(null_errs)) < 1e-6
    assert abs(float(np.mean(null_errs)) - 1.0) < 1e-5

    b_act = _mk(0.12)
    act_errs = []
    for _ in range(20):
        _, dm = b_act.step_mid_numpy(bm, entropy_t=0.3)
        b_act.step_hi_numpy(bh, entropy_t=0.3)
        act_errs.append(dm["xl_surprise"])
    assert float(np.mean(act_errs[-4:])) < float(np.mean(act_errs[1:5]))


def test_stage5c11_factual_suite_exact_fb0_and_rand_norm_matched() -> None:
    from jomission.jdna_learn.llm_suites import (
        generate_suite_b_factual,
        verify_val4_factual_disjointness,
    )
    from jomission.jdna_learn.local_llm_hook import CrossLayerCorticalBridge

    v4 = verify_val4_factual_disjointness(n_items=80)
    assert v4["strictly_disjoint"] is True
    assert v4["all_answerable"] is True
    items = generate_suite_b_factual("VAL4", n_items=40)
    assert all(it["answerable"] and it["gold"] != "UNKNOWN" for it in items)

    rng = np.random.default_rng(56101)
    bm = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
    bh = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    def _mk(fb_mode: str, fb_lr: float = 0.12) -> CrossLayerCorticalBridge:
        m = JDNACorticalHook(CorticalHookConfig(d_model=32, rank_r=8, alpha_l=0.0, pr_silence_thresh=0.4, seed=12018))
        h = JDNACorticalHook(CorticalHookConfig(d_model=32, rank_r=8, alpha_l=0.0, pr_silence_thresh=0.4, seed=12035))
        return CrossLayerCorticalBridge(m, h, mid_layer=13, hi_layer=27, fb_lr=fb_lr, ff_lr=0.0, fb_mode=fb_mode)

    # Exact bit-for-bit fb0 == 1.0 (zero denominator artifact).
    bz = _mk("zero", fb_lr=0.0)
    z_errs = []
    for _ in range(12):
        _, dm = bz.step_mid_numpy(bm, entropy_t=0.3)
        bz.step_hi_numpy(bh, entropy_t=0.3)
        z_errs.append(dm["xl_surprise"])
    assert float(np.std(z_errs)) == 0.0
    assert float(z_errs[0]) == 1.0

    # Norm-matched random feedback matches ||w_fb||_F trajectory while keeping higher error than learned.
    bl = _mk("learned")
    br = _mk("rand_norm_matched")
    l_errs, r_errs = [], []
    for _ in range(24):
        _, dl = bl.step_mid_numpy(bm, entropy_t=0.3)
        bl.step_hi_numpy(bh, entropy_t=0.3)
        _, dr = br.step_mid_numpy(bm, entropy_t=0.3)
        br.step_hi_numpy(bh, entropy_t=0.3)
        assert abs(float(np.linalg.norm(bl.w_fb)) - float(np.linalg.norm(br.w_fb))) < 1e-5
        l_errs.append(dl["xl_surprise"])
        r_errs.append(dr["xl_surprise"])
    assert float(np.mean(l_errs[-6:])) < float(np.mean(r_errs[-6:]))


def test_stage5c11_receipt_schemas_and_invariants() -> None:
    expected_comparators = {
        "B0_entropy_only",
        "B_hidden_probe",
        "B_ent_plus_hidden_probe",
        "N_xl_fb0_null",
        "N_xl_rand_fb_multi",
        "N_xl_learned_only",
        "N_xl_learned_multi",
    }
    cases = (
        ("jdna_learn_stage5c11a_qwen15b_val4.json", "jomission.jdna_learn.stage5c11_1p5b_val4.v1", "1p5b"),
        ("jdna_learn_stage5c11b_qwen3b_val4.json", "jomission.jdna_learn.stage5c11_3b_val4.v1", "3b"),
    )
    for fname, schema, tag in cases:
        p = REPO_ROOT / "results" / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["schema"] == schema
        assert d["model_tag"] == tag
        assert d["seal_test_accessed"] is False
        assert d["conf_seeds_accessed"] is False
        assert d["empirical_omission_data_accessed"] is False
        assert d["diag_exact_match_b0"] is True
        assert d["suite_a_mutation_checks"]["all_passed"] is True
        assert d["val3_disjointness"]["strictly_disjoint"] is True
        assert d["val4_disjointness"]["strictly_disjoint"] is True
        assert d["val4_disjointness"]["all_answerable"] is True
        for ds_key in ("val4_factual", "val3_original"):
            ds = d[ds_key]
            assert ds["fb0_null_auroc_pos"] == 0.5
            assert ds["fb0_std"] == 0.0
            assert len(ds["depth_polarity"]) == 5
            assert set(ds["comparators"].keys()) == expected_comparators
            for comp in ds["comparators"].values():
                for m in ("auroc_err", "aurc", "brier", "ece", "risk_at_80", "risk_at_90"):
                    assert np.isfinite(comp[m])
