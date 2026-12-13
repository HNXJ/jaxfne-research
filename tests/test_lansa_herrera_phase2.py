"""Strictly read-only tests for G-LANSA Phase 2 (lansa_herrera_phase2_v1.json)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"
FIG_DIR = ROOT / "docs" / "laminar_motif" / "figures"


def test_lansa_herrera_phase2_schema_and_invariants() -> None:
    assert OUT_JSON.exists(), f"Missing {OUT_JSON}"
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "lansa_herrera_phase2_v1"
    assert data["cached_jit_bit_identical"] is True
    assert data["seeds"] == [0, 1, 2]
    assert data["n_total_canonical"] == 1350

    mod_a = data["moduleA_hypotheses"]
    for h in (
        "H0_untrained_async",
        "H1_like_to_like_tuned",
        "H2_physiologic_rec_balance",
        "H3_canonical_macaque_ephaptic",
    ):
        assert h in mod_a
        assert len(mod_a[h]["per_seed"]) == 3
        assert mod_a[h]["summary"]["all_finite"] is True
        for r in mod_a[h]["per_seed"]:
            assert r["all_finite"] is True
            assert r["C_eph_max_abs"] > 0.0

    # H3 recovers both Herrera D/S_ab > 1 and M/D_gm > 1 spectrum-blindly
    h3_sm = mod_a["H3_canonical_macaque_ephaptic"]["summary"]
    assert h3_sm["D_over_S_ab_herrera"]["mean"] > 1.0
    assert h3_sm["M_over_D_gm50_80_herrera"]["mean"] > 1.0
    assert h3_sm["mean_e_pairwise_sync_10ms"]["mean"] > mod_a["H0_untrained_async"]["summary"]["mean_e_pairwise_sync_10ms"]["mean"]

    # Module B: 8 grating directions + natural scenes + spont
    mod_b = data["moduleB_spont_gratings_natural"]
    assert mod_b["spontaneous"]["summary"]["all_finite"] is True
    assert mod_b["natural_scenes"]["summary"]["all_finite"] is True
    assert len(mod_b["drifting_gratings_8dirs_seed0"]) == 8

    # Module C: 6 contrast & 6 TF points
    mod_c = data["moduleC_contrast_and_tf"]
    assert len(mod_c["contrast_sweep"]) == 6
    assert len(mod_c["tf_sweep"]) == 6

    # Module D: 3 whole-column + 7 layer-specific silencing
    mod_d = data["moduleD_silencing"]
    assert len(mod_d["whole_column"]) == 3
    assert len(mod_d["layer_specific"]) == 7

    # Module E: L4 & swaps (n=3 seeds each)
    mod_e = data["moduleE_l4_and_swaps"]
    for k in ("l4_isolated_M", "l4_silenced_M", "l4_pv_sst_tau_swap", "l4_d_synaptic_weight_swap"):
        assert len(mod_e[k]["per_seed"]) == 3
        assert mod_e[k]["summary"]["all_finite"] is True

    # Module F: canonical eph1 (0, 1, 20) with C_eph_max_abs > 0 for alpha > 0
    mod_f = data["moduleF_ephaptic_ablations"]
    for a_key, is_pos in (("alpha_0", False), ("alpha_1", True), ("alpha_20", True)):
        assert len(mod_f[a_key]["per_seed"]) == 3
        assert mod_f[a_key]["summary"]["all_finite"] is True
        if is_pos:
            for r in mod_f[a_key]["per_seed"]:
                assert r["C_eph_max_abs"] > 0.0

    # Module G: 3-point finite-size scaling
    mod_g = data["moduleG_finite_size_scaling"]
    for nk in ("N_1350", "N_2700", "N_4050"):
        assert mod_g[nk]["all_finite"] is True
        assert mod_g[nk]["C_eph_max_abs"] > 0.0

    # Module H: SV diagnostic explicitly qualified
    sv = data["moduleH_herrera_comparison_and_sv"]["unstructured_sv_diagnostic_H3"]
    assert sv["is_complete_nyquist_certificate"] is False


def test_lansa_herrera_phase2_figures_exist() -> None:
    for fn in (
        "fig_h1_herrera_spont_grating_and_hypotheses.png",
        "fig_h2_herrera_contrast_tf_silencing.png",
        "fig_h3_herrera_l4_ephaptic_scaling.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10000, f"Missing or empty figure {p}"
