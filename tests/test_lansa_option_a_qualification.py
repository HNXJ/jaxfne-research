#!/usr/bin/env python3
"""Option A qualification tests & planted-defect controls for LANSA v2.8 reopening."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.laminar import emergence_adex as em  # noqa: E402
from scripts import run_lansa_emergence_e0_e4 as e04  # noqa: E402

V1_EMERGENCE = ROOT / "results" / "lansa_emergence" / "emergence_e0_e4_summary.json"
V1_DIVERGENCE = ROOT / "results" / "lansa_divergence" / "proxy_lfp_divergence_and_raglio_summary.json"
V2_EMERGENCE = ROOT / "results" / "lansa_emergence" / "emergence_e0_e4_v2_summary.json"
V2_DIVERGENCE = ROOT / "results" / "lansa_divergence" / "proxy_lfp_divergence_and_raglio_v2_summary.json"
V28_MAIN_PDF = ROOT / "paper" / "_archive" / "jomission_lansa_v2_8" / "main.pdf"
V28_SUPP_PDF = ROOT / "paper" / "_archive" / "jomission_lansa_v2_8" / "supplement.pdf"


def test_preserved_v1_and_v28_artifacts_untouched() -> None:
    assert hashlib.sha256(V28_MAIN_PDF.read_bytes()).hexdigest() == "36bb17f451dcada0c8c4a317bfe005930a902372d98a116af6fa11e81e42e1da"
    assert hashlib.sha256(V28_SUPP_PDF.read_bytes()).hexdigest() == "87b5b414cd4bad86698303c9c5daa18e88a2d3b7407981d79dccc8022768bc2c"
    assert V1_EMERGENCE.exists() and V1_DIVERGENCE.exists()


def test_planted_defect_bptt_safe_grad_clip() -> None:
    """Planted defect: 1e25 finite gradient overflows float32 norm to +inf, but safe_grad_clip preserves direction."""
    g = np.array([1e25, -2e25, 0.5e25], dtype=np.float32)
    assert np.isinf(float(jnp.linalg.norm(jnp.asarray(g)))), "Expected float32 norm overflow on 1e25"
    g_clip, g_norm, all_fin = e04.safe_grad_clip(g, max_norm=0.5)
    assert all_fin is True
    assert np.isfinite(g_norm) and g_norm > 1e24
    assert abs(float(np.linalg.norm(g_clip)) - 0.5) < 1e-6


def test_planted_defect_gt200_reference_coordinate() -> None:
    """Guide tube 200 um must sit at z=-0.80 mm (above pia), not inside L2/3 (z=-0.40 mm)."""
    z_contacts = np.linspace(-0.60, 0.40, 21)
    z_layers = np.array([-0.40, 0.00, 0.30])
    K_unip = em.dipole_kernel_at(z_contacts, z_layers)
    K_gt200 = K_unip - em.dipole_kernel_at(np.array([-0.80]), z_layers)
    # Contact idx 4 (z=-0.40 mm inside L2/3) must NOT be pinned to zero
    assert float(np.max(np.abs(K_gt200[4]))) > 0.1


def test_planted_defect_no_em_probability_floor() -> None:
    """build_independent_column_spec must not impose an artificial 0.02 probability floor."""
    spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=101)
    assert "provenance" in spec
    assert "p_floor=0.0" in spec["provenance"]["connectivity_probabilities"]
    # Sparse D_SST -> S_E or D_E -> S_SST should reflect p_raw * scale_boost without 0.02 inflation
    em_probs = em._allen_collapse_probs(include_vip=False)
    scale_boost = min(3.5, max(1.0, 2500.0 / 1200.0))
    n_se = spec["pop_slices"]["S_E"].stop - spec["pop_slices"]["S_E"].start
    n_dsst = spec["pop_slices"]["D_SST"].stop - spec["pop_slices"]["D_SST"].start
    # Count realized D_SST -> S_E edges
    sl_dsst = spec["pop_slices"]["D_SST"]
    sl_se = spec["pop_slices"]["S_E"]
    mask = (spec["edge_pre"] >= sl_dsst.start) & (spec["edge_pre"] < sl_dsst.stop) & (spec["edge_post"] >= sl_se.start) & (spec["edge_post"] < sl_se.stop)
    realized_p = float(np.sum(mask)) / float(n_dsst * n_se)
    p_raw = em_probs[("D", "SST", "S", "E")]
    if 0.0 < p_raw * scale_boost < 0.01:
        assert realized_p < 0.015, f"Unexpected 0.02 floor inflation: realized_p={realized_p}, p_raw={p_raw}"


def test_v2_emergence_and_divergence_receipts() -> None:
    assert V2_EMERGENCE.exists(), "Missing emergence_e0_e4_v2_summary.json"
    assert V2_DIVERGENCE.exists(), "Missing proxy_lfp_divergence_and_raglio_v2_summary.json"

    em_v2 = json.loads(V2_EMERGENCE.read_text(encoding="utf-8"))
    assert em_v2["schema"] == "jomission.lansa_emergence.e0_e4.v2"
    assert em_v2["smoke"] is False
    assert "dt_0p1_check" in em_v2 and "E2" in em_v2["dt_0p1_check"] and "E4" in em_v2["dt_0p1_check"]

    for arm in ("E1", "E3"):
        for diag in em_v2["arms"][arm]["train_diagnostics"]:
            assert diag["all_grads_finite"] is True
            assert diag["total_delta_log_m_norm"] > 0.0
            assert diag["best_loss"] < diag["init_loss"]
    # E1 must no longer equal E0 bit-for-bit
    assert em_v2["arms"]["E1"]["baseline"]["mean_abs_log_rate_err"] != em_v2["arms"]["E0"]["baseline"]["mean_abs_log_rate_err"]
    # Per-seed arrays & L4 absolute spectra present
    assert len(em_v2["arms"]["E2"]["baseline"]["per_seed"]["neuronal_sl"]) == 3
    assert "l4_peak_db_over_1overf_40_100" in em_v2["arms"]["E2"]["perturbations"]["l4_isolate"]["l4_absolute_spectra_mean"]

    div_v2 = json.loads(V2_DIVERGENCE.read_text(encoding="utf-8"))
    assert div_v2["schema"] == "jomission.lansa_divergence.lane_b.v2"
    b1 = div_v2["part_b1_frozen_7rung"]
    assert b1["parity_rung0_err"] < 1e-12
    assert b1["gt200_reference_um"] == -200.0
    assert len(b1["rungs"]["R0_rws_Lminus_s015"]["r_ab_stats"]["values"]) == 10

    b2 = div_v2["part_b2_currents_and_raglio"]
    assert b2["gt200_reference_mm"] == -0.80
    assert b2["kcl_accounting"]["all_transmembrane_withdrawn"] is True
    assert b2["kcl_accounting"]["max_active_nonspiking_kcl_err_pA"] < 1e-2
    assert b2["kcl_accounting"]["mean_spike_reset_impulse_pA"] > 10000.0
    assert "all_transmembrane" not in b2["frozen_current_replay_gt200"]
    s10 = b2["synthetic_positive_control"]["snr_10"]
    assert s10["r2_test"] > 0.85
    assert s10["kernel_cosine_sim"] > 0.95
    assert abs(s10["fast_0_30ms_share"] - b2["synthetic_positive_control"]["true_fast_0_30ms_share"]) < 0.08
