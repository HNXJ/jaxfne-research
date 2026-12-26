"""jdna-learn: 'Decompress and Fit' modular cortical augmentation node.

Stage 1A package implementing:
- ``codec``: 4-factor Dale-law JDNA(A, L, N) decompression codec (< 2 KB genome)
- ``hdp_cascade``: 4-timescale Hebbian/HDP cascade + spiking/rate/scrambled cores
- ``coupling``: subset & all-parameter model coupling + Theorem 1 ISS verifiers
- ``rung1_benchmark``: Rung 1 nonstationary rule-switching, revisit & scale-shock benchmark
"""

from .codec import (
    CELL_CLASSES,
    LAYER_NAMES,
    DecompressedScaffold,
    JDNAGenome,
    canonical_genome,
    decompress_scaffold,
    expected_memory_accounting,
)
from .coupling import (
    CouplingConfig,
    apply_all_param_mlp,
    apply_subset_param_mlp,
    compute_parallel_small_gain,
    compute_series_spectral_radius,
    verify_zero_harm_identity,
)
from .hdp_cascade import (
    HDP_RULE_NAME,
    CorticalRunConfig,
    init_cortical_state,
    register_jdna_learn_hdp_rule,
    run_cortical_step,
)
from .llm_suites import (
    build_prompt_b0,
    build_prompt_b1,
    generate_suite_b,
    generate_suite_c,
    generate_suite_d,
    run_suite_mutation_checks,
    score_suite_b,
    score_suite_c,
    score_suite_d,
    verify_suite_a_split_integrity,
)
from .local_llm_hook import CorticalHookConfig, JDNACorticalHook

from .rung1_v2_benchmark import run_rung1_v2_suite
from .rung2_ctc_benchmark import run_rung2_ctc_suite
from .rung2_delayed_ctc import run_rung2_delayed_ctc_suite
from .rung2_transformer import (
    compute_transformer_series_spectral_radius,
    init_transformer_params,
    run_rung2_suite,
    transformer_forward_taps,
    verify_transformer_zero_harm,
)
from .rung3_game import pretrain_policy_p0, run_rung3_game_suite, verify_policy_zero_harm
from .stage4_scaleup import (
    compute_large_transformer_series_spectral_radius,
    run_stage4_scaleup_suite,
    verify_codec_10_6_100k,
    verify_large_transformer_zero_harm,
)

__all__ = [
    "CELL_CLASSES",
    "LAYER_NAMES",
    "HDP_RULE_NAME",
    "CorticalHookConfig",
    "CouplingConfig",
    "CorticalRunConfig",
    "DecompressedScaffold",
    "JDNACorticalHook",
    "JDNAGenome",
    "apply_all_param_mlp",
    "apply_subset_param_mlp",
    "build_prompt_b0",
    "build_prompt_b1",
    "canonical_genome",
    "compute_large_transformer_series_spectral_radius",
    "compute_parallel_small_gain",
    "compute_series_spectral_radius",
    "compute_transformer_series_spectral_radius",
    "decompress_scaffold",
    "expected_memory_accounting",
    "generate_suite_b",
    "generate_suite_c",
    "generate_suite_d",
    "init_cortical_state",
    "init_transformer_params",
    "pretrain_policy_p0",
    "register_jdna_learn_hdp_rule",
    "run_cortical_step",
    "run_rung1_v2_suite",
    "run_rung2_ctc_suite",
    "run_rung2_delayed_ctc_suite",
    "run_rung2_suite",
    "run_rung3_game_suite",
    "run_stage4_scaleup_suite",
    "run_suite_mutation_checks",
    "score_suite_b",
    "score_suite_c",
    "score_suite_d",
    "transformer_forward_taps",
    "verify_codec_10_6_100k",
    "verify_large_transformer_zero_harm",
    "verify_policy_zero_harm",
    "verify_suite_a_split_integrity",
    "verify_transformer_zero_harm",
    "verify_zero_harm_identity",
]
