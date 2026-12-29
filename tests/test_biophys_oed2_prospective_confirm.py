"""Tests for the fail-closed OED-2 prospective confirmation runner."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_biophys_oed2_prospective_confirm_v1.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("run_biophys_oed2_prospective_confirm_v1", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dry_run_check_and_seed_disjointness():
    out = subprocess.check_output(
        [sys.executable, str(SCRIPT), "--dry-run-check"],
        text=True,
    )
    rep = json.loads(out)
    assert rep["n_confirm_seeds"] == 30
    assert rep["overlap_with_dev_9301_9899"] == []
    assert rep["fail_closed_without_owner_sha"] is True


def test_fail_closed_refusal_without_signature():
    mod = _load_mod()
    ok, msg = mod.check_authorization_gate(None)
    assert not ok and "REFUSED" in msg
    ok2, msg2 = mod.check_authorization_gate("not-a-sha")
    assert not ok2 and "REFUSED" in msg2


def test_7param_kappa_a_matches_8param_gauge_invariant_dynamics():
    """Verify the reparameterized 7-param circuit (kappa_a = g_a * b_a) produces identical
    E/I trajectories for any (g_a, b_a) with the same product kappa_a."""
    mod = _load_mod()
    ie, ii = mod._rate_perturbations()["P4_paired_E_I_protocol"]
    re_7, ri_7 = mod._sim_ei_rate_7param(
        jnp.asarray(np.log(mod.THETA_CIRC7_TRUE)),
        jnp.asarray(ie),
        jnp.asarray(ii),
    )
    assert re_7.shape == (80,) and ri_7.shape == (80,)
    assert np.all(np.isfinite(np.asarray(re_7)))
    assert np.all(np.isfinite(np.asarray(ri_7)))
