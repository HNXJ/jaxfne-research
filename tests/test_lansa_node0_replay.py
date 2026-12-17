#!/usr/bin/env python3
"""Unit & synthetic tests for Node 0 Forward-LFP & Burst-Conditioned Replay."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

hc = importlib.import_module("jaxfne.fields.hagen2016_cells")
import e2_scorer as sc  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402


def test_ampa_split_weights_partitions_dendrites():
    cell = hc.hagen2016_cell("L5E", n0q.TARGET_BOUNDS_HAGEN_1750, merge=1)
    w70 = n0r.ampa_split_weights(cell, 0.70)
    w30 = n0r.ampa_split_weights(cell, 0.30)
    assert w70[0] == 0.0 and w30[0] == 0.0
    assert np.isclose(w70.sum(), 1.0, atol=1e-12)
    assert np.isclose(w30.sum(), 1.0, atol=1e-12)
    soma = float(cell.mid[0])
    basal = (np.arange(cell.n_comp) > 0) & (cell.mid > soma)
    assert np.isclose(w70[basal].sum(), 0.70, atol=1e-12)
    assert np.isclose(w30[basal].sum(), 0.30, atol=1e-12)


def test_all_node0_kernels_kirchhoff_and_distinctness():
    kernels, max_kerr = n0r.build_all_node0_kernels()
    assert max_kerr < 1e-12
    assert set(kernels.keys()) == set(n0r.PRIMARY_BRACKETS)
    p = kernels["primary"]
    assert p.shape == (21, 150, 9)
    assert kernels["ref_bipolar"].shape == (20, 150, 9)
    for name, K in kernels.items():
        if name == "primary" or name == "ref_bipolar":
            continue
        diff = float(np.linalg.norm(K - p) / np.linalg.norm(p))
        assert diff > 1e-3, f"Bracket {name} collapsed to primary (diff={diff})"


def test_score_forward_power_21_and_20_ch_and_common_mode_null():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((6, 150, 9, 9)) + 1j * rng.standard_normal((6, 150, 9, 9))
    S = np.einsum("wfui,wfvi->wfuv", A, A.conj())

    K_prim, _ = n0r.build_9ch_hagen_kernel()
    K_bip, _ = n0r.build_9ch_hagen_kernel(reference_mode="bipolar")
    r21 = n0r.score_forward_power(S, K_prim)
    r20 = n0r.score_forward_power(S, K_bip, proto_target=n0r.PROTO_BIPOLAR, channels_grid=n0r.CHANNELS_BIPOLAR)
    assert r21["decomp_rel_err"] < 1e-12
    assert r20["decomp_rel_err"] < 1e-12
    assert np.isclose(sum(r21["frac_ab"].values()), 1.0, atol=1e-12)
    assert np.isclose(sum(r21["frac_gm"].values()), 1.0, atol=1e-12)


def test_burst_parseval_and_500ms_window_stratification():
    rng = np.random.default_rng(5)
    I_1ms = rng.standard_normal((6000, 9))
    mask = np.zeros(6000, dtype=bool)
    mask[1000:1100] = True
    w_b = n0q._smooth_taper_mask(mask, taper_ms=10)
    w_ib = 1.0 - w_b

    _, F_tot = rws.dpss_rfft(I_1ms)
    _, F_b = rws.dpss_rfft(I_1ms * w_b[:, None])
    _, F_ib = rws.dpss_rfft(I_1ms * w_ib[:, None])
    rel_err = float(np.max(np.abs(F_tot - (F_b + F_ib))) / np.max(np.abs(F_tot)))
    assert rel_err < 1e-12

    K_prim, _ = n0r.build_9ch_hagen_kernel()
    w5 = n0r.score_500ms_windows(I_1ms, K_prim, mask)
    assert w5["burst_500ms"]["n_win"] == 1
    assert w5["interburst_500ms"]["n_win"] == 11
    assert w5["all_500ms"]["n_win"] == 12


def test_stats_exact_perm_and_holm():
    a = [2.0, 2.2, 2.1, 2.3, 2.4]
    b = [1.0, 1.1, 1.0, 1.2, 1.1]
    ps = n0r.paired_stats(a, b)
    assert ps["n"] == 5 and ps["mean_diff"] > 0.9
    # With 5 strictly positive diffs, exact two-sided permutation p = 2 / 32 = 0.0625
    assert np.isclose(ps["p_perm_exact"], 2.0 / 32.0, atol=1e-12)
    adj = n0r.holm_bonferroni([0.001, 0.02, 0.04])
    assert np.allclose(adj, [0.003, 0.04, 0.04])


def test_fail_closed_bad_kernel_mode():
    with pytest.raises(ValueError):
        n0r.build_9ch_hagen_kernel(l4_mode="bad")
    with pytest.raises(ValueError):
        n0r.build_9ch_hagen_kernel(deep_mode="bad")


def test_node0_replay_summary_receipt():
    import json

    p = ROOT / "results" / "lansa_nulls" / "node0_replay" / "summary.json"
    assert p.is_file(), f"Missing {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["all_ok"] is True
    prov = d["provenance_and_stop_states"]
    assert prov["n_primary_archives"] == 68
    assert prov["n_primary_distinct_sha256"] == 65
    assert prov["n_o38s_distinct_archives"] == 45
    assert prov["max_kirchhoff_err"] < 1e-12
    assert prov["max_decomp_err"] < 1e-12
    assert prov["max_route_a_rws_parity_err"] < 1e-12
    assert prov["max_burst_parseval_err"] < 1e-12
    assert prov["max_burst_power_err"] < 1e-12
    for fn in (
        "fig1_node0_spectrolaminar_profiles.png",
        "fig2_node0_mechanism_ordering_and_brackets.png",
        "fig3_node0_burst_and_reference.png",
        "fig4_node0_o38s_secondary_cohort.png",
    ):
        assert (ROOT / "results" / "lansa_nulls" / "node0_replay" / "figures" / fn).is_file()
