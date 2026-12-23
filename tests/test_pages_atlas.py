"""Tests for the restored Jomission Scientific Atlas & public-artifact allowlist."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import build_pages as bp  # noqa: E402
import export_atlas_data as ead  # noqa: E402


def test_public_allowlist_schema_auto_derivation_and_drive_urls():
    al_path = REPO / "manifests/public_pages_allowlist.json"
    vocab = json.loads((REPO / "manifests/vocabulary.json").read_text(encoding="utf-8"))
    al = json.loads(al_path.read_text(encoding="utf-8"))
    assert al["schema"] == "jomission.public_pages_allowlist.v1"
    assert al["gdrive_root_folder"]["access"] == "anyoneWithLink:reader"
    assert al["gdrive_root_folder"]["url"].startswith("https://drive.google.com/drive/folders/")

    classes = set(vocab["evidence_classes"])
    statuses = set(vocab["status_labels"])
    valid_auth = {"PENDING_OWNER_MANUSCRIPT_RELEASE", "AUTHORIZED_COMPANION_FIGURE", "HELD_FROZEN_BASELINE"}
    authorized_figs = []
    pending_manuscripts = set()
    for art in al["artifacts"]:
        assert art["evidence_class"] in classes
        if art.get("status") is not None:
            assert art["status"] in statuses
        assert art.get("authorization_status") in valid_auth
        # Zero parallel manual duplication of sha256/bytes/source_commit in allowlist JSON
        assert "sha256" not in art
        assert "bytes" not in art
        assert "source_commit" not in art

        resolved = bp._resolve_allowlist_artifact(art)
        local_file = REPO / art["local_path"]
        if local_file.is_file():
            assert resolved["sha256"] == hashlib.sha256(local_file.read_bytes()).hexdigest()
            assert resolved["bytes"] == local_file.stat().st_size
        else:
            # Gitignored metadata-only held baselines are absent in fresh checkouts.
            assert not art.get("hosted", True) and art.get("expected_sha256"), (
                f"Missing allowlisted file: {art['local_path']}"
            )
            assert resolved["sha256"] == art["expected_sha256"]
            assert resolved["bytes"] is None
        assert len(resolved["source_commit"]) >= 7

        if art["authorization_status"] in {"PENDING_OWNER_MANUSCRIPT_RELEASE", "HELD_FROZEN_BASELINE"}:
            assert art["hosted"] is False
            assert art["public_safe"] is False
            assert art["public_url"] is None
            assert art["gdrive_file_id"] is None
            assert art["storage"] == "metadata_only"
            if art["authorization_status"] == "PENDING_OWNER_MANUSCRIPT_RELEASE":
                pending_manuscripts.add(art["id"])
        else:
            authorized_figs.append(art["id"])
            assert art["hosted"] is True
            assert art["public_safe"] is True
            assert art["storage"] == "gdrive_public_readonly"
            assert art["gdrive_file_id"] is not None
            assert art["public_url"] is not None

        if art.get("public_url") is not None:
            assert art["public_url"].startswith("https://drive.google.com/file/d/")
            assert "uc?export" not in art["public_url"]
        if art["id"] == "lansa-v1-frozen-baseline":
            assert resolved["sha256"] == "abb150e591655215baf69b32583e7332a62866cc5933d0305bbcc488a841d8f4"

    assert len(authorized_figs) == 6
    assert pending_manuscripts == {"lansa-v2-manuscript", "fixation-v1-manuscript", "propofol-v8-manuscript"}


def test_atlas_js_has_no_hardcoded_derived_constants():
    js_txt = (REPO / "site-src/atlas.js").read_text(encoding="utf-8")
    for literal in ("0.8936", "0.8048", "12.822", "+12.8 nS"):
        assert literal not in js_txt, f"Hardcoded derived constant {literal!r} in atlas.js"


def test_atlas_bundle_deterministic_sanitized_and_faithful(tmp_path):
    old = os.environ.get("JOMISSION_PAGES_COMMIT")
    os.environ["JOMISSION_PAGES_COMMIT"] = "testsha00"
    try:
        out1 = tmp_path / "s1"
        out2 = tmp_path / "s2"
        bp.build(str(out1))
        bp.build(str(out2))
    finally:
        if old is None:
            os.environ.pop("JOMISSION_PAGES_COMMIT", None)
        else:
            os.environ["JOMISSION_PAGES_COMMIT"] = old

    b1 = (out1 / "data/atlas/atlas_bundle.json").read_bytes()
    b2 = (out2 / "data/atlas/atlas_bundle.json").read_bytes()
    assert b1 == b2
    assert (out1 / "atlas.js").read_bytes() == (out2 / "atlas.js").read_bytes()

    bundle = json.loads(b1.decode("utf-8"))
    # Strict RFC 8259 compliance (no Infinity/NaN for browser JSON.parse)
    json.dumps(bundle, allow_nan=False)
    assert bundle["schema"] == "jomission.scientific_atlas_bundle.v1"
    assert bundle["zero_new_simulations"] is True
    assert bundle["fixation_dynamics"]["held_out_seed_2026_touched"] is False

    # Key scientific values & missingness invariants
    areas = bundle["chen2023_anatomy"]["areas"]
    for agran in ("F1", "F2", "F7"):
        assert areas[agran]["agranular"] is True
        assert areas[agran]["layers_6"]["L4"] is None
    assert abs(bundle["chen2023_anatomy"]["missingness_inventory"]["v4_portal_layer_coverage_ratio"] - 0.40677429) < 1e-6
    t4a = bundle["dipole_and_admittance"]["h_cl1_t4_spatial_currents"]["theorem_t4_a_population_ratio_invariance"]
    assert abs(t4a["global_max_r_ab_across_all_arms_and_refs"] - 0.22825357) < 1e-6
    assert abs(bundle["fixation_dynamics"]["stability"]["nominal_critical_delay_s"] - 0.80477941) < 1e-6

    # Firewall across ALL built assets; absolute path check on .html/.svg/.css/.js and atlas_bundle.json
    manifest = json.loads((REPO / "site-src/manifest.json").read_text(encoding="utf-8"))
    prohibited = [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in manifest["prohibited_strings"]]
    for root, _, files in os.walk(out1):
        for fn in files:
            p = Path(root) / fn
            suf = p.suffix.lower()
            if suf in {".html", ".svg", ".json", ".js", ".css"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if suf in {".html", ".svg", ".js", ".css"} or fn == "atlas_bundle.json":
                    assert not ead.ABS_PATH_RE.search(txt), f"Absolute path leak in {fn}"
                for pat in prohibited:
                    assert not pat.search(txt), f"Firewall hit {pat.pattern!r} in {fn}"


def test_six_new_atlas_pages_present(tmp_path):
    old = os.environ.get("JOMISSION_PAGES_COMMIT")
    os.environ["JOMISSION_PAGES_COMMIT"] = "testsha00"
    try:
        out = tmp_path / "site"
        bp.build(str(out))
    finally:
        if old is None:
            os.environ.pop("JOMISSION_PAGES_COMMIT", None)
        else:
            os.environ["JOMISSION_PAGES_COMMIT"] = old

    idx_html = (out / "index.html").read_text(encoding="utf-8")
    assert "<h1>Dashboard</h1>" in idx_html
    assert 'data-widget="dashboard_overview"' in idx_html
    for nav_label in ("Dashboard", "LANSA", "Anatomy", "Circuitry", "Biophysics", "Fixation", "Publications"):
        assert nav_label in idx_html, f"Unified nav label {nav_label!r} missing from index.html"

    for slug in ("lansa-profiles", "chen2023-anatomy", "network-equations", "dipole-explorer", "fixation-dynamics", "propofol", "manuscripts"):
        p = out / f"{slug}.html"
        assert p.is_file()
        html_txt = p.read_text(encoding="utf-8")
        assert 'src="atlas.js"' in html_txt
        assert "nav-toggle" in html_txt


def test_propofol_v8_atlas_page_and_bundle(tmp_path):
    old = os.environ.get("JOMISSION_PAGES_COMMIT")
    os.environ["JOMISSION_PAGES_COMMIT"] = "testsha00"
    try:
        out = tmp_path / "site"
        bp.build(str(out))
    finally:
        if old is None:
            os.environ.pop("JOMISSION_PAGES_COMMIT", None)
        else:
            os.environ["JOMISSION_PAGES_COMMIT"] = old

    idx_html = (out / "index.html").read_text(encoding="utf-8")
    assert "Multiscale Propofol" in idx_html
    assert 'href="propofol.html"' in idx_html
    assert 'data-widget="ecosystem_architecture"' in idx_html

    prop_html = (out / "propofol.html").read_text(encoding="utf-8")
    assert "<h1>Multiscale Propofol</h1>" in prop_html
    assert "PENDING_OWNER_MANUSCRIPT_RELEASE" in prop_html
    assert "<svg " in prop_html
    assert "https://jaxfne.readthedocs.io/en/latest/" in prop_html
    assert "https://github.com/HNXJ/ocma" in prop_html

    expected_media = [
        ("paper/jomission_propofol_multiscale/figures/fig1_component_qual_and_pe_dissection.png", "paper/jomission_propofol_multiscale/figures/fig1_component_qual_and_pe_dissection.png"),
        ("paper/jomission_propofol_multiscale/figures/fig6_closed_loop_pac_popsize_eeg_audit.png", "paper/jomission_propofol_multiscale/figures/fig6_closed_loop_pac_popsize_eeg_audit.png"),
        ("propofol/fig9_v2_silencing_and_m0_m4_coherence_ladder.png", "results/propofol/fig9_v2_silencing_and_m0_m4_coherence_ladder.png"),
        ("propofol/fig12_v4_heterog_suppression_and_6model_ladder.png", "results/propofol/fig12_v4_heterog_suppression_and_6model_ladder.png"),
        ("propofol/fig16_v7_automata_qualification.png", "results/propofol/fig16_v7_automata_qualification.png"),
        ("propofol/fig17_v8_endog_bandpass_xanimal_oed.png", "results/propofol/fig17_v8_endog_bandpass_xanimal_oed.png"),
    ]
    for rel_media, rel_src in expected_media:
        assert f"assets/media/{rel_media}" in prop_html
        built = out / "assets/media" / rel_media
        src = REPO / rel_src
        assert built.is_file(), f"Missing built media: {built}"
        assert built.read_bytes() == src.read_bytes()

    bundle = json.loads((out / "data/atlas/atlas_bundle.json").read_text(encoding="utf-8"))
    assert "ecosystem_architecture" in bundle
    assert "propofol_v8" in bundle
    pv = bundle["propofol_v8"]
    v8_raw = json.loads((REPO / "results/propofol/propofol_v8_automata_qual_v1.json").read_text(encoding="utf-8"))
    assert abs(pv["block1_endog_bandpass"]["models"]["M5b_endog_tc_closedloop"]["inband_rmse_seedavg"]
               - v8_raw["block1_endog_bandpass"]["models"]["M5b_endog_tc_closedloop"]["inband_rmse_seedavg"]) < 1e-5
    assert pv["block1_endog_bandpass"]["exact_controls_M5b"]["matched_prng_zero_drive_null_max_abs_dcoh"] == 0.0
    p7b = pv["block3_robust_oed"]["protocols_cross_ridge"]["P7b_dopt_6seg"]
    assert p7b["interp_both"] is True
    assert abs(p7b["ke0_0p05_logdet"] - v8_raw["block3_identifiability_and_p7b_oed"]["protocols_cross_ridge"]["P7b_dopt_6seg"]["at_ke0_0p05"]["fim_logdet_norm"]) < 1e-3
