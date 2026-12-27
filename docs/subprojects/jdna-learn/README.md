# `jdna-learn` — Decompress and Fit

Modular, neurobiologically plausible, self-supervised, adaptive cortical augmentation node (`jaxfne==0.5.19`) designed to attach to **some or all parameters and/or activation streams** of an arbitrary existing model `M` (regressor, classifier, neural network, Transformer/LLM, spiking circuit, or control policy).

Core principle (**"Decompress and Fit"**):
1. **Decompress:** a compact (`< 2 KB`) biological `JDNA(A, L, N)` genome decompresses on the fly into an `A`-area, `L`-layer (`L = 6` canonical), `N`-neuron Predictive Routing scaffold with zero uncompressed weight-matrix RAM.
2. **Fit:** a unified 4-timescale Hebbian/HDP plasticity stack (`jaxfne.hdp_rule`) continuously adapts the node and modulates `M`'s tapped parameters/activations **without backpropagating through `M`**.

## Primary Documents
- Stage 0 Mathematical & Architectural Specification: [`SPEC_STAGE0_JDNA_LEARN_V1.md`](SPEC_STAGE0_JDNA_LEARN_V1.md)
- Stage 1A Rung 1 Synthesis (equations, Mermaid flowcharts, 8-seed results): [`SYNTHESIS_STAGE1_RUNG1_V1.md`](SYNTHESIS_STAGE1_RUNG1_V1.md)
- Stage 1B Rung 1 v2 & Stage 2 Rung 2 Frozen 4-Layer Transformer Synthesis: [`SYNTHESIS_STAGE1B_AND_RUNG2_TRANSFORMER_V1.md`](SYNTHESIS_STAGE1B_AND_RUNG2_TRANSFORMER_V1.md)
- Stage 2B Endogenous CTC & Stage 3 Rung 3 Embodied Game Synthesis: [`SYNTHESIS_STAGE2B_CTC_AND_RUNG3_GAME_V1.md`](SYNTHESIS_STAGE2B_CTC_AND_RUNG3_GAME_V1.md)
- Stage 2C Delayed Scalar-Population CTC & Stage 4 (`F_large` + `10-6-100k` Codec) Synthesis: [`SYNTHESIS_STAGE2C_AND_STAGE4_SCALEUP_V1.md`](SYNTHESIS_STAGE2C_AND_STAGE4_SCALEUP_V1.md)
- Prospective Confirmation Specification (**`UNSIGNED — OWNER-HELD`**): [`SPEC_JDNA_LEARN_PROSPECTIVE_CONFIRM_V1.md`](SPEC_JDNA_LEARN_PROSPECTIVE_CONFIRM_V1.md)
- **Perfect Goal Seal Specification (`>= 96/100` Tri-Model High-Thinking Skeptical Panel):** [`SPEC_JDNA_LEARN_GOAL_SEAL_V1.md`](SPEC_JDNA_LEARN_GOAL_SEAL_V1.md)
- Stage 5A/5B Real Local LLM (`Qwen2.5-1.5B-Instruct`) Theorem 1 & `DEV` Suites A–D Baselines: [`SYNTHESIS_STAGE5AB_LOCAL_LLM_BASELINES_V1.md`](SYNTHESIS_STAGE5AB_LOCAL_LLM_BASELINES_V1.md)
- Stage 5C Causal Telemetry Discovery & Out-of-Sample `VAL` 8-Arm Matrix: [`SYNTHESIS_STAGE5C_LOCAL_LLM_VAL_MATRIX_V1.md`](SYNTHESIS_STAGE5C_LOCAL_LLM_VAL_MATRIX_V1.md)
- Code: [`jomission/jdna_learn/`](../../../jomission/jdna_learn/) · Receipts: [`jdna_learn_stage1_rung1_v1.json`](../../../results/jdna_learn_stage1_rung1_v1.json), [`jdna_learn_stage1b_rung1_v2.json`](../../../results/jdna_learn_stage1b_rung1_v2.json), [`jdna_learn_stage2_rung2_transformer_v1.json`](../../../results/jdna_learn_stage2_rung2_transformer_v1.json), [`jdna_learn_stage2b_rung2_ctc_v1.json`](../../../results/jdna_learn_stage2b_rung2_ctc_v1.json), [`jdna_learn_stage3_rung3_game_v1.json`](../../../results/jdna_learn_stage3_rung3_game_v1.json), [`jdna_learn_stage2c_delayed_ctc_v1.json`](../../../results/jdna_learn_stage2c_delayed_ctc_v1.json), [`jdna_learn_stage4_scaleup_v1.json`](../../../results/jdna_learn_stage4_scaleup_v1.json), [`jdna_learn_stage5ab_qwen15b_baselines_v1.json`](../../../results/jdna_learn_stage5ab_qwen15b_baselines_v1.json), [`jdna_learn_stage5c1_qwen15b_telemetry_v1.json`](../../../results/jdna_learn_stage5c1_qwen15b_telemetry_v1.json), [`jdna_learn_stage5c2_qwen15b_val_matrix_v1.json`](../../../results/jdna_learn_stage5c2_qwen15b_val_matrix_v1.json)

## Governance & Provenance
- **Series:** `S8` (Integrated Multiscale Cortical City & Autonomous Contests, [`manifests/series_catalog.json`](../../../manifests/series_catalog.json))
- **Execution authority:** `jaxfne==0.5.19` (`results/jaxfne_0519_migration.json`)
- **Stage:** Stages 0–5C-2 complete (`Qwen2.5-1.5B-Instruct` out-of-sample `VAL` 8-arm matrix sealed: Suite B `r_unsup 0.083->0.000, ECE 0.542->0.108`, Suite C `0.625->0.792` at `45.8%` fewer System-2 calls, `ppl +0.00%`; honest `a_ans`, `Suite D`, and `B2/B3/N_ctx` attribution gaps preserved; `SEAL_TEST` and `JDNA_LEARN_CONF_SEEDS_8` strictly locked)
- **Seed banks:**
  - Development: `JDNA_LEARN_DEV_SEEDS_8 = [12018, 12019, 12020, 12021, 12022, 12023, 12024, 12025]`
  - Reserved confirmation (owner-locked): `JDNA_LEARN_CONF_SEEDS_8 = [12027, 12028, 12029, 12030, 12031, 12032, 12033, 12034]`
- **Firewall:** strict empirical omission firewall (`empirical_omission_data_accessed = False`; no empirical omission data may enter `jdna-learn`).
