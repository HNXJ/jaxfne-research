"""Shared multi-area laminar cortical hierarchy, gain budgeting & variance-reduction engine."""
from .gain_budget import (
    AREAS_7,
    compute_gain_budget_factors,
    crn_paired_contrast_with_control_variate,
    exact_sign_flip_p,
    holm_bonferroni,
    scale_hierarchy_weights_1_over_sqrt_n,
    solve_mean_field_fixed_point,
)
from .hierarchy_7area import (
    GLO_7AREA_DEV_8,
    OGLO_7AREA_DEV_8,
    Hierarchy7Config,
    validate_glo7_dev_seeds,
    validate_oglo7_dev_seeds,
)

__all__ = [
    "AREAS_7",
    "GLO_7AREA_DEV_8",
    "OGLO_7AREA_DEV_8",
    "Hierarchy7Config",
    "compute_gain_budget_factors",
    "crn_paired_contrast_with_control_variate",
    "exact_sign_flip_p",
    "holm_bonferroni",
    "scale_hierarchy_weights_1_over_sqrt_n",
    "solve_mean_field_fixed_point",
    "validate_glo7_dev_seeds",
    "validate_oglo7_dev_seeds",
]
