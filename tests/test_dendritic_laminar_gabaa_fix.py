"""Regression test verifying tau_gabaa_ms controls s_pv decay in dendritic_laminar_circuit."""
from __future__ import annotations

import jax
import numpy as np

from jomission.integrated.dendritic_laminar_circuit import (
    DendriticLaminarConfig,
    _simulate_single_seed_impl,
)


def test_tau_gabaa_ms_changes_somatic_and_firing_dynamics() -> None:
    """Changing tau_gabaa_ms (4.0 vs 20.0 ms) must alter PV-mediated somatic inhibition."""
    key = jax.random.PRNGKey(10351)
    common_args = (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0)
    out_fast = _simulate_single_seed_impl(
        key,
        DendriticLaminarConfig(duration_ms=200.0, warmup_ms=50.0, tau_gabaa_ms=4.0),
        *common_args,
    )
    out_slow = _simulate_single_seed_impl(
        key,
        DendriticLaminarConfig(duration_ms=200.0, warmup_ms=50.0, tau_gabaa_ms=20.0),
        *common_args,
    )
    vs_diff = float(np.max(np.abs(np.asarray(out_fast["v_s_mV"]) - np.asarray(out_slow["v_s_mV"]))))
    re_diff = float(np.max(np.abs(np.asarray(out_fast["r_e"]) - np.asarray(out_slow["r_e"]))))
    assert vs_diff > 0.0, "tau_gabaa_ms had zero effect on somatic voltage v_s_mV"
    assert re_diff > 0.0, "tau_gabaa_ms had zero effect on excitatory firing rate r_e"
    # Slower GABA_A decay produces stronger sustained PV inhibition -> lower mean E rate
    assert float(np.mean(np.asarray(out_slow["r_e"]))) < float(
        np.mean(np.asarray(out_fast["r_e"]))
    )
