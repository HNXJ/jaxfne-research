#!/usr/bin/env python3
"""Test 4 (SEAL_RWS_SCAN.md): RWS sign reversal, spectral decomposition, and 42-point signed rho scan.

Retrospective sensitivity analysis on the 21 distinct non-EPH saved runs. Sealed verdicts stay unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.signal.windows import dpss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e2_mid_gamma as mg  # noqa: E402
import e2_motif_figure as mf  # noqa: E402
import e2_scorer as sc  # noqa: E402
import e2_t8a as t8a  # noqa: E402

sys.path.insert(0, str(ROOT))
from jomission.laminar import caminos_e0 as c0  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_nulls" / "rws_scan"
RECEIPT_PATH = ROOT / "docs" / "receipts" / "null_rws_scan_2026-12-04.md"
SEAL_PATH = ROOT / "docs" / "laminar_motif" / "SEAL_RWS_SCAN.md"
POISSON_SEAL_PATH = ROOT / "docs" / "laminar_motif" / "SEAL_NULL_POISSON.md"

V_REFS = (-70.0, -65.0, -60.0, -55.0)
ALPHAS = (1.0, 1.25, 1.5, 1.65, 2.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_seal_inputs() -> list[dict]:
    txt = POISSON_SEAL_PATH.read_text(encoding="utf-8")
    rows = []
    for m in re.finditer(r"^\|\s*(\d+)\s*\|\s*([^|\s]+)\s*\|\s*([0-9a-f]{64})\s*\|", txt, re.M):
        idx = int(m.group(1))
        tag = m.group(2)
        h = m.group(3)
        npz_dir = ROOT / "paper" / "_archive" / "jomission_lansa" / "data" / "weight_runs" if idx >= 19 else mf.D
        rows.append({
            "idx": idx,
            "tag": tag,
            "sha256": h,
            "npz_path": npz_dir / f"{tag}.npz",
            "rec_path": npz_dir / f"{tag}.json",
            "verdict_path": mf.D / f"{tag}_verdict.json",
        })
    assert len(rows) == 21, f"Expected 21 distinct runs in seal, got {len(rows)}"
    return rows


def extract_ampa_gaba(g: np.ndarray, dt_ms: float, rec: dict, units: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return unscaled (g_A(t - 6 ms), g_G(t)) [T - d, U] in nS."""
    d = int(round(mf.RWS_DELAY_MS / dt_ms))
    if "g_columns" in rec:
        cols, rev = rec["g_columns"], np.asarray(rec["g_reversal_mV"], dtype=np.float64)
    else:
        cols = [[u, r] for u in units for r in ("ampa", "gaba")]
        rev = np.tile([c0.REV_E_MV, c0.REV_I_MV], len(units))
    unit = np.array([c[0] for c in cols])
    ga = np.stack([g[:, (unit == u) & (rev > -40)].sum(axis=1) for u in units], axis=1)
    gg = np.stack([g[:, (unit == u) & (rev <= -40)].sum(axis=1) for u in units], axis=1)
    return ga[:-d], gg[d:]


def bin_1ms_post_discard(arr: np.ndarray, dt_ms: float, discard_s: float) -> np.ndarray:
    arr = arr[int(round(discard_s * 1000.0 / dt_ms)):]
    k = int(round(1.0 / dt_ms))
    n1 = arr.shape[0] // k
    return arr[: n1 * k].reshape(n1, k, -1).mean(axis=1)


def dpss_rfft(x_1ms: np.ndarray, fs: float = 1000.0, nper: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    nw = mf.SMOOTH_HZ * nper / fs
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))
    F_list = []
    for i in range(x_1ms.shape[0] // nper):
        seg = x_1ms[i * nper:(i + 1) * nper]
        F_seg = np.fft.rfft(tapers[:, :, None] * (seg - seg.mean(axis=0))[None], axis=1)
        F_list.append(F_seg)
    return np.fft.rfftfreq(nper, 1.0 / fs), np.asarray(F_list)  # [W, K, f, U]


def crossing_from_S(f: np.ndarray, S: np.ndarray, K: np.ndarray) -> bool:
    return bool(mf.score(f, S, K, mf.CHANNELS, mf.BANDS[mf.FIG_BANDS])["crossing_2se"])


def k3_synthetic_check() -> dict:
    """K3: synthetic signal with rho_eff=0.60 and weighted amplitude ratio 1.00 -> P+/PA=3.20, P-/PA=0.80."""
    n = 6000
    t = (np.arange(n)[:, None]) / 1000.0
    c = np.cos(2.0 * np.pi * 80.0 * t)
    s = np.sin(2.0 * np.pi * 80.0 * t)
    g_a = (1.0 / 65.0) * c
    g_g = (1.0 / 24.75) * (0.60 * c + 0.80 * s)
    _, F_a = dpss_rfft(g_a)
    _, F_g = dpss_rfft(g_g)
    S_aa = np.einsum("wkfu,wkfv->wfuv", F_a, F_a.conj()).real / F_a.shape[1]
    S_gg = np.einsum("wkfu,wkfv->wfuv", F_g, F_g.conj()).real / F_g.shape[1]
    S_ag = np.einsum("wkfu,wkfv->wfuv", F_a, F_g.conj()) / F_a.shape[1]
    a, b = 65.0, 24.75
    P_A = (a ** 2) * S_aa.mean(axis=0)[:, 0, 0].sum()
    P_G = (b ** 2) * S_gg.mean(axis=0)[:, 0, 0].sum()
    P_AG = 2.0 * a * b * S_ag.mean(axis=0)[:, 0, 0].real.sum()
    ratio_plus = float((P_A + P_G + P_AG) / P_A)
    ratio_minus = float((P_A + P_G - P_AG) / P_A)
    rho_meas = float(P_AG / (2.0 * np.sqrt(P_A * P_G)))
    r_meas = float(np.sqrt(P_G / P_A))
    exact_plus = 1.0 + r_meas ** 2 + 2.0 * r_meas * rho_meas
    exact_minus = 1.0 + r_meas ** 2 - 2.0 * r_meas * rho_meas
    assert max(abs(ratio_plus - exact_plus), abs(ratio_minus - exact_minus)) < 1e-12
    err = max(abs(ratio_plus - 3.20), abs(ratio_minus - 0.80))
    assert err < 1e-4, f"K3 failed: plus={ratio_plus}, minus={ratio_minus}, err={err}"
    return {"pass": True, "ratio_plus": ratio_plus, "ratio_minus": ratio_minus, "max_err": float(err)}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = parse_seal_inputs()

    # Verify input hashes
    for r in runs:
        h = sha256_file(r["npz_path"])
        if h != r["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {r['tag']}: {h} != {r['sha256']}")

    k3 = k3_synthetic_check()

    # Build 42-point grid
    grid = []
    seen_rho = {}
    for sgn, label in ((-1, "subtractive"), (1, "additive")):
        for vref in V_REFS:
            for alpha in ALPHAS:
                c_a = abs(vref)
                c_g = alpha * abs(vref - (-80.0))
                rho = sgn * alpha * abs(vref - (-80.0)) / abs(vref)
                grid.append({
                    "id": f"{'sub' if sgn < 0 else 'add'}_V{int(abs(vref))}_a{alpha}",
                    "sign": sgn,
                    "mode": label,
                    "V_ref_mV": vref,
                    "alpha": alpha,
                    "c_A": c_a,
                    "c_G": c_g,
                    "rho_signed": rho,
                })
    # Plus pure AMPA and pure GABA limits
    grid.append({"id": "pure_ampa", "sign": 0, "mode": "pure_ampa", "V_ref_mV": -65.0, "alpha": 0.0, "c_A": 65.0, "c_G": 0.0, "rho_signed": 0.0})
    grid.append({"id": "pure_gaba", "sign": 1, "mode": "pure_gaba", "V_ref_mV": -65.0, "alpha": 1.65, "c_A": 0.0, "c_G": 24.75, "rho_signed": None})

    k1_max_diff = 0.0
    k2_max_rel_err = 0.0

    part_a_runs = {}
    grid_results = {}
    # Store spectra under L+ and L- for T8B gain decomposition
    t8b_spectra = {"subtractive": {}, "additive": {}}
    t8b_K = None
    t8b_nE = {}

    F_idx = sc.F
    AB_mask = (F_idx >= 10) & (F_idx <= 30)
    GM_mask = (F_idx >= 50) & (F_idx <= 150)
    MID_contacts = (mf.CHANNELS >= -0.2 - 1e-9) & (mf.CHANNELS <= 0.0 + 1e-9)

    for r in runs:
        tag = r["tag"]
        z = np.load(r["npz_path"])
        rec = json.loads(r["rec_path"].read_text(encoding="utf-8"))
        verd = json.loads(r["verdict_path"].read_text(encoding="utf-8"))
        units = list(rec["units"]) if "units" in rec else list(rec["sizes"])
        depth = rec.get("depth_rel_L4") or mf.cs.layout("e2_3unit")[3]
        zu = np.array([depth[u] for u in units])
        K = np.exp(-((mf.CHANNELS[:, None] - zu[None, :]) ** 2) / (2 * mf.SIGMA ** 2))
        discard_s = float(verd["discard_s"])

        ga, gg = extract_ampa_gaba(z["g_nS"].astype(np.float64), rec["dt_ms"], rec, units)
        ga_1ms = bin_1ms_post_discard(ga, rec["dt_ms"], discard_s)
        gg_1ms = bin_1ms_post_discard(gg, rec["dt_ms"], discard_s)
        f, F_a = dpss_rfft(ga_1ms)
        _, F_g = dpss_rfft(gg_1ms)

        K_tapers = F_a.shape[1]
        S_aa = np.einsum("wkfu,wkfv->wfuv", F_a, F_a.conj()) / K_tapers
        S_gg = np.einsum("wkfu,wkfv->wfuv", F_g, F_g.conj()) / K_tapers
        S_ag = np.einsum("wkfu,wkfv->wfuv", F_a, F_g.conj()) / K_tapers
        S_ga = np.swapaxes(S_ag, -2, -1).conj()

        # K1: verify baseline subtractive against mf.rws + stored verdict
        x_direct = bin_1ms_post_discard(mf.rws(z["g_nS"].astype(np.float64), rec["dt_ms"], rec, units), rec["dt_ms"], discard_s)
        _, S_direct = mf.cross_spectra(x_direct, 1000.0, 1000)
        S_sub_base = (65.0 ** 2) * S_aa + (24.75 ** 2) * S_gg - 65.0 * 24.75 * (S_ag + S_ga)
        k1_spec_err = float(np.max(np.abs(S_sub_base - S_direct)) / np.max(np.abs(S_direct)))
        assert k1_spec_err < 1e-12, f"K1 spec rel err for {tag}: {k1_spec_err}"

        R_sub = sc.rp_map(S_sub_base.mean(axis=0), K)
        rab_sub, rgm_sub = sc.band_r(R_sub, mf.BANDS[mf.FIG_BANDS])
        rp_sub = sc.r_proto(R_sub)
        cr_sub = crossing_from_S(f, S_sub_base, K)
        d_ver = max(abs(rab_sub - verd["r_ab"]), abs(rgm_sub - verd["r_gm"]), abs(rp_sub - verd["r_proto"]))
        k1_max_diff = max(k1_max_diff, d_ver)
        assert d_ver < 1e-9 and cr_sub == bool(verd["crossing_2se"]), f"K1 verdict mismatch for {tag}: {d_ver}, {cr_sub} vs {verd['crossing_2se']}"

        # Additive baseline (L+)
        S_add_base = (65.0 ** 2) * S_aa + (24.75 ** 2) * S_gg + 65.0 * 24.75 * (S_ag + S_ga)
        R_add = sc.rp_map(S_add_base.mean(axis=0), K)
        rab_add, rgm_add = sc.band_r(R_add, mf.BANDS[mf.FIG_BANDS])
        rp_add = sc.r_proto(R_add)
        cr_add = crossing_from_S(f, S_add_base, K)
        mg_sub = mg.band_means(R_sub)
        mg_add = mg.band_means(R_add)

        # K2 + spectral decomposition at contact level and unit level
        Sm_aa = S_aa.mean(axis=0)[F_idx]
        Sm_gg = S_gg.mean(axis=0)[F_idx]
        Sm_ag = S_ag.mean(axis=0)[F_idx]
        Sm_ga = S_ga.mean(axis=0)[F_idx]
        P_AA = (65.0 ** 2) * mf.probe_power(Sm_aa, K)  # [21, 150]
        P_GG = (24.75 ** 2) * mf.probe_power(Sm_gg, K)
        P_cross = 65.0 * 24.75 * mf.probe_power(Sm_ag + Sm_ga, K)  # = 2ab Re S_AG projected
        P_sub_c = mf.probe_power(S_sub_base.mean(axis=0)[F_idx], K)
        P_add_c = mf.probe_power(S_add_base.mean(axis=0)[F_idx], K)

        rel_err = float(max(
            np.max(np.abs(P_sub_c - (P_AA + P_GG - P_cross))) / np.max(P_sub_c),
            np.max(np.abs(P_add_c - (P_AA + P_GG + P_cross))) / np.max(P_add_c),
        ))
        k2_max_rel_err = max(k2_max_rel_err, rel_err)
        assert rel_err < 1e-9, f"K2 failed for {tag}: {rel_err}"

        # Unit-level decomposition (10-30 Hz and 50-150 Hz)
        unit_decomp = {}
        for ui, u in enumerate(units):
            unit_decomp[u] = {}
            for bname, bmask in (("ab", AB_mask), ("gm", GM_mask)):
                pa = float((65.0 ** 2) * Sm_aa[bmask, ui, ui].real.sum())
                pg = float((24.75 ** 2) * Sm_gg[bmask, ui, ui].real.sum())
                pc = float(2.0 * 65.0 * 24.75 * Sm_ag[bmask, ui, ui].real.sum())
                p_sub_u = pa + pg - pc
                p_add_u = pa + pg + pc
                rho_eff = pc / (2.0 * np.sqrt(pa * pg)) if (pa > 0 and pg > 0) else 0.0
                amp_ratio = np.sqrt(pg / pa) if pa > 0 else 0.0
                unit_decomp[u][bname] = {
                    "P_A": pa, "P_G": pg, "P_cross_signed": pc,
                    "P_sub": p_sub_u, "P_add": p_add_u,
                    "add_over_sub": p_add_u / p_sub_u if p_sub_u > 0 else None,
                    "rho_eff": float(rho_eff),
                    "amp_ratio_G_over_A": float(amp_ratio),
                }

        # Mid-depth contacts (-0.2 to 0) decomposition in gamma (50-150 Hz)
        pa_mid = float(P_AA[MID_contacts][:, GM_mask].sum())
        pg_mid = float(P_GG[MID_contacts][:, GM_mask].sum())
        pc_mid = float(P_cross[MID_contacts][:, GM_mask].sum())

        part_a_runs[tag] = {
            "subtractive": {
                "r_ab": float(rab_sub), "r_gm": float(rgm_sub), "r_proto": float(rp_sub),
                "mid_gamma": float(mg_sub["mid [-0.2,0]"]), "crossing_2se": cr_sub,
            },
            "additive": {
                "r_ab": float(rab_add), "r_gm": float(rgm_add), "r_proto": float(rp_add),
                "mid_gamma": float(mg_add["mid [-0.2,0]"]), "crossing_2se": cr_add,
            },
            "delta_add_minus_sub": {
                "r_ab": float(rab_add - rab_sub), "r_gm": float(rgm_add - rgm_sub),
                "r_proto": float(rp_add - rp_sub),
                "mid_gamma": float(mg_add["mid [-0.2,0]"] - mg_sub["mid [-0.2,0]"]),
            },
            "mid_gamma_contacts_power": {
                "P_A": pa_mid, "P_G": pg_mid, "P_cross_signed": pc_mid,
                "P_sub": pa_mid + pg_mid - pc_mid, "P_add": pa_mid + pg_mid + pc_mid,
                "rho_eff": float(pc_mid / (2.0 * np.sqrt(pa_mid * pg_mid))),
                "amp_ratio_G_over_A": float(np.sqrt(pg_mid / pa_mid)),
            },
            "units": unit_decomp,
        }

        if tag.startswith("t8b_"):
            t8b_K = K
            t8b_spectra["subtractive"][tag] = S_sub_base.mean(axis=0)
            t8b_spectra["additive"][tag] = S_add_base.mean(axis=0)
            t8b_nE[tag] = np.array([rec["sizes"][u]["E"] for u in units], dtype=float)

        # Part B: 42-point grid (S_aa, S_gg, S_ag, S_ga are unscaled nS spectra, so scale by ca and cg directly)
        grid_results[tag] = []
        for gcell in grid:
            ca, cg, sgn = gcell["c_A"], gcell["c_G"], gcell["sign"]
            S_g = (ca ** 2) * S_aa + (cg ** 2) * S_gg
            if sgn != 0 and ca > 0 and cg > 0:
                S_g = S_g + sgn * ca * cg * (S_ag + S_ga)
            R_g = sc.rp_map(S_g.mean(axis=0), K)
            rab_g, rgm_g = sc.band_r(R_g, mf.BANDS[mf.FIG_BANDS])
            rp_g = sc.r_proto(R_g)
            mg_g = mg.band_means(R_g)["mid [-0.2,0]"]
            if gcell["id"] == "sub_V65_a1.65":
                assert max(abs(rab_g - rab_sub), abs(rgm_g - rgm_sub), abs(rp_g - rp_sub),
                           abs(mg_g - mg_sub["mid [-0.2,0]"])) < 1e-12, f"K1-grid mismatch for {tag}"
            grid_results[tag].append({
                "id": gcell["id"], "rho_signed": gcell["rho_signed"],
                "r_ab": float(rab_g), "r_gm": float(rgm_g), "r_proto": float(rp_g),
                "mid_gamma": float(mg_g),
            })

    # T8B gain decomposition under subtractive vs additive
    t8b_compare = {}
    for mode in ("subtractive", "additive"):
        t8b_compare[mode] = {}
        for arm in ("dflat", "drev", "rflat", "rrev"):
            per_s = []
            for s in (1, 2, 3):
                rt = f"t8b_ref_n4000_s{s}_T8"
                ct = f"t8b_{arm}_n4000_s{s}_T8"
                ps = t8a.per_seed(t8b_spectra[mode][rt], t8b_spectra[mode][ct], t8b_K, t8b_nE[rt], t8b_nE[ct])
                per_s.append(ps)
            e_gm_lbl = t8a.screen([x["e"]["r_gm"] for x in per_s])
            d_any = any(t8a.screen([x["D"][i] for x in per_s]) == "nonzero" for i in range(3))
            c_any = any(t8a.screen([x["dC"][p][b] for x in per_s]) == "nonzero" for p in ("01", "02", "12") for b in ("ab", "gm"))
            cls = t8a.classify(e_gm_lbl, d_any, c_any)
            phis_gm = [x["phi"]["r_gm"] for x in per_s if x["phi"]["r_gm"] is not None]
            phis_ab = [x["phi"]["r_ab"] for x in per_s if x["phi"]["r_ab"] is not None]
            t8b_compare[mode][arm] = {
                "class": cls,
                "phi_r_gm": phis_gm,
                "phi_r_ab": phis_ab,
                "D_mean": np.mean([x["D"] for x in per_s], axis=0).tolist(),
                "a_mean": np.mean([x["a"] for x in per_s], axis=0).tolist(),
            }

    # Weight-dependence check across all 42 grid cells
    ref_t8 = [f"t8_ref_n4000_s{s}_T8" for s in (1, 2, 3)]
    ref_t8b = [f"t8b_ref_n4000_s{s}_T8" for s in (1, 2, 3)]
    n_cells = len(grid)
    ref_pass_cells = []
    max_mid_gamma = {"val": -1.0, "tag": None, "cell": None}
    max_rgm_ref = {"val": -1.0, "tag": None, "cell": None}
    for ci, gcell in enumerate(grid):
        c_t8 = sum(1 for t in ref_t8 if grid_results[t][ci]["r_gm"] >= 0.6)
        c_t8b = sum(1 for t in ref_t8b if grid_results[t][ci]["r_gm"] >= 0.6)
        if c_t8 >= 2 or c_t8b >= 2:
            ref_pass_cells.append({"cell": gcell["id"], "t8_ge_06": c_t8, "t8b_ge_06": c_t8b})
        for r in runs:
            v = grid_results[r["tag"]][ci]
            if v["mid_gamma"] > max_mid_gamma["val"]:
                max_mid_gamma = {"val": v["mid_gamma"], "tag": r["tag"], "cell": gcell["id"]}
            if r["tag"] in (ref_t8 + ref_t8b) and v["r_gm"] > max_rgm_ref["val"]:
                max_rgm_ref = {"val": v["r_gm"], "tag": r["tag"], "cell": gcell["id"]}

    weight_dep = bool(ref_pass_cells or max_mid_gamma["val"] >= 0.85)
    verdict_label = "weight-dependent" if weight_dep else "not weight-dependent over the grid"

    summary = {
        "schema": "jomission.rws_scan.v1",
        "seal": "docs/laminar_motif/SEAL_RWS_SCAN.md",
        "known_answer": {
            "K1_max_verdict_diff": float(k1_max_diff),
            "K2_max_rel_spectral_err": float(k2_max_rel_err),
            "K3_synthetic": k3,
            "all_pass": True,
        },
        "n_runs": len(runs),
        "n_grid_cells": n_cells,
        "weight_dependence_call": verdict_label,
        "ref_rgm_ge_06_cells": ref_pass_cells,
        "max_mid_gamma_over_grid": max_mid_gamma,
        "max_ref_rgm_over_grid": max_rgm_ref,
        "t8b_compare": t8b_compare,
        "part_a_runs": part_a_runs,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (OUT_DIR / "grid_42.json").write_text(json.dumps({"grid": grid, "runs": grid_results}, indent=1) + "\n", encoding="utf-8")

    # Write concise receipt
    lines = [
        "# Receipt: Test 4 `rws_scan` — RWS Sign Reversal, Spectral Decomposition, and Signed $\\rho$ Scan (2026-12-04)",
        "",
        "Seal `docs/laminar_motif/SEAL_RWS_SCAN.md` governs. Retrospective sensitivity analysis; all sealed verdicts unchanged.",
        "",
        "## Known-Answer Checks (all PASS)",
        f"- **K1:** Baseline $L_-$ reproduces stored `<tag>_verdict.json` across all 21 runs (max abs diff `{k1_max_diff:.3e}`, `crossing_2se` 21/21 exact).",
        f"- **K2:** Spectral identity $|P_\\pm - (P_A + P_G \\pm P_\\text{{cross}})|/\\max P$ max rel err `{k2_max_rel_err:.3e}` (< 1e-9).",
        f"- **K3:** Synthetic $\\rho_\\text{{eff}}=0.60$, amplitude ratio $1.00$ -> $P_+/P_A = {k3['ratio_plus']:.6f}$ (expected 3.20), $P_-/P_A = {k3['ratio_minus']:.6f}$ (expected 0.80).",
        "",
        "## Part A — Baseline Sign Reversal ($L_+$ additive vs $L_-$ subtractive)",
        "",
        "| Run | $r_{ab}$ ($L_- \\to L_+$) | $r_{gm}$ ($L_- \\to L_+$) | mid-$\\gamma$ ($L_- \\to L_+$) | crossing ($L_- \\to L_+$) |",
        "|---|---|---|---|---|",
    ]
    for r in runs:
        t = r["tag"]
        s, a = part_a_runs[t]["subtractive"], part_a_runs[t]["additive"]
        lines.append(f"| `{t}` | {s['r_ab']:.3f} -> {a['r_ab']:.3f} | {s['r_gm']:.3f} -> {a['r_gm']:.3f} | {s['mid_gamma']:.3f} -> {a['mid_gamma']:.3f} | {s['crossing_2se']} -> {a['crossing_2se']} |")
    lines += [
        "",
        "## T8B Gain Decomposition ($L_-$ vs $L_+$)",
        "",
        "| Arm | $L_-$ class | $L_+$ class | $L_-$ $\\varphi_{r_{gm}}$ | $L_+$ $\\varphi_{r_{gm}}$ | $L_-$ $\\varphi_{r_{ab}}$ | $L_+$ $\\varphi_{r_{ab}}$ |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ("dflat", "drev", "rflat", "rrev"):
        sm, ad = t8b_compare["subtractive"][arm], t8b_compare["additive"][arm]
        lines.append(f"| `{arm}` | {sm['class']} | {ad['class']} | {[round(x,3) for x in sm['phi_r_gm']]} | {[round(x,3) for x in ad['phi_r_gm']]} | {[round(x,3) for x in sm['phi_r_ab']]} | {[round(x,3) for x in ad['phi_r_ab']]} |")
    lines += [
        "",
        "## Part B — 42-Point Signed $\\rho$ Scan",
        f"- **Weight-dependence call:** **{verdict_label}**",
        f"- Reference cells with $r_{{gm}} \\ge 0.6$ on $\\ge 2/3$ seeds: `{len(ref_pass_cells)}` ({ref_pass_cells[:5]})",
        f"- Max reference $r_{{gm}}$ over 42-point grid: `{max_rgm_ref['val']:.4f}` (`{max_rgm_ref['tag']}`, `{max_rgm_ref['cell']}`)",
        f"- Max mid-depth gamma over 42-point grid: `{max_mid_gamma['val']:.4f}` (`{max_mid_gamma['tag']}`, `{max_mid_gamma['cell']}`)",
    ]
    RECEIPT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"RWS_SCAN_PASS: call='{verdict_label}', max_ref_rgm={max_rgm_ref['val']:.4f}, max_mid_gm={max_mid_gamma['val']:.4f}, k1={k1_max_diff:.2e}, k2={k2_max_rel_err:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
