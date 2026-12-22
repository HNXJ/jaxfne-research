"""Fixation-OGLO Stage 0–1 blind omission screening package.

Strict blind omission firewall: zero empirical omission data accessed.
Frozen Fixation-GLO (B8_A at 2f8b1ac9) is read-only and never modified.
"""

from jomission.fixation_oglo.oglo_paradigm import (
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
    TOKEN_A,
    TOKEN_B,
    TOKEN_X,
    generate_oglo_12cond_block,
    validate_oglo_dev_seeds,
)
from jomission.fixation_oglo.oglo_mechanisms import (
    OGLO_STAGE0_ARMS,
    exact_damped_osc_step_np,
    run_oglo_analytical_screen,
    run_oglo_arm_full288,
)
from jomission.fixation_oglo.oglo_stage1 import (
    OGLO_STAGE1_ARM_NAMES,
    OGLO_STAGE1_ARMS,
    compute_stage1_contrasts,
    run_oglo_stage1_analytical_screen,
    run_oglo_stage1_arm_full288,
    verify_theorem_oglo1_convexity_np,
)
from jomission.fixation_oglo.oglo_stage2 import (
    OGLO_STAGE2_ARM_NAMES,
    OGLO_STAGE2_ARMS,
    compute_stage2_contrasts,
    run_oglo_stage2_arm_full288,
)
from jomission.fixation_oglo.oglo_stage3 import (
    OGLO_STAGE3_ARM_NAMES,
    OGLO_STAGE3_ARMS,
    compute_stage3_contrasts,
    run_oglo_stage3_arm_full288,
    verify_theorem_oglo2_divnorm_np,
)
from jomission.fixation_oglo.oglo_stage4 import (
    OGLO_STAGE4_ARM_NAMES,
    OGLO_STAGE4_ARMS,
    compute_stage4_contrasts,
    run_oglo_stage4_arm_full288,
)
from jomission.fixation_oglo.oglo_5area import (
    AREAS_5,
    OGLO5_CONF_SEEDS_8,
    OGLO5_DEV_SEEDS_8,
    OGLO5_STAGE0_ARM_NAMES,
    OGLO5_STAGE0_ARMS,
    build_5area_weights,
    compute_5area_contrasts,
    run_oglo_5area_arm,
    validate_oglo5_dev_seeds,
)

__all__ = [
    "AREAS_5",
    "OGLO5_CONF_SEEDS_8",
    "OGLO5_DEV_SEEDS_8",
    "OGLO5_STAGE0_ARMS",
    "OGLO5_STAGE0_ARM_NAMES",
    "OGLO_CONF_SEEDS_8",
    "OGLO_DEV_SEEDS_8",
    "OGLO_STAGE0_ARMS",
    "OGLO_STAGE1_ARMS",
    "OGLO_STAGE1_ARM_NAMES",
    "OGLO_STAGE2_ARMS",
    "OGLO_STAGE2_ARM_NAMES",
    "OGLO_STAGE3_ARMS",
    "OGLO_STAGE3_ARM_NAMES",
    "OGLO_STAGE4_ARMS",
    "OGLO_STAGE4_ARM_NAMES",
    "TOKEN_A",
    "TOKEN_B",
    "TOKEN_X",
    "build_5area_weights",
    "compute_5area_contrasts",
    "compute_stage1_contrasts",
    "compute_stage2_contrasts",
    "compute_stage3_contrasts",
    "compute_stage4_contrasts",
    "exact_damped_osc_step_np",
    "generate_oglo_12cond_block",
    "run_oglo_5area_arm",
    "run_oglo_analytical_screen",
    "run_oglo_arm_full288",
    "run_oglo_stage1_analytical_screen",
    "run_oglo_stage1_arm_full288",
    "run_oglo_stage2_arm_full288",
    "run_oglo_stage3_arm_full288",
    "run_oglo_stage4_arm_full288",
    "validate_oglo5_dev_seeds",
    "validate_oglo_dev_seeds",
    "verify_theorem_oglo1_convexity_np",
    "verify_theorem_oglo2_divnorm_np",
]
