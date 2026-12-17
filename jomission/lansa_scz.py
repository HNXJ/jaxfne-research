"""Prospective LANSA-SCZ analytical pipeline (SCZ-P0 to SCZ-P2).

Implements:
  - Provenance-tracked loading of Mulvey et al. (2025, PMC12154732) media-2.xlsx
    with strict anti-fabrication FileNotFoundError when absent.
  - Hierarchical DerSimonian-Laird log-response-ratio (LRR) meta-analysis with
    overlapping-cohort clustering.
  - Seven-arm PFC Campbell + Rall-cable evaluation separating population-density
    scaling (d_{c,l}) from functional synaptic-strength scaling (s_{c,l}), plus
    matched-total-deficit Spatial-Control and degree_mode contrast.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p9_campbell_anatomy as p9  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import CHANNEL_ORDER_12  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO  # noqa: E402

TENSOR_JSON = ROOT / "results" / "anatomy" / "macaque_population_tensor.json"
P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
DEFAULT_XLSX_PATH = ROOT / "data" / "external" / "mulvey2025" / "media-2.xlsx"

POP_NAMES_12 = [f"{lay}_{ct}" for lay in ("S", "M", "D") for ct in ("E", "PV", "SST", "VIP")]


@dataclass(frozen=True)
class StudyRecord:
    """Single study/layer/cell-type group comparison record."""

    cohort_id: str
    cell_type: str
    layer: str
    hc_mean: float
    hc_sd: float
    hc_n: int
    scz_mean: float
    scz_sd: float
    scz_n: int


def load_mulvey_spreadsheet(xlsx_path: pathlib.Path | str = DEFAULT_XLSX_PATH) -> dict[str, Any]:
    """Load Mulvey et al. (PMC12154732) media-2.xlsx with SHA-256 provenance.

    Raises FileNotFoundError if the file is absent (never fabricates Mulvey data).
    """
    path = pathlib.Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Mulvey et al. (PMC12154732) supplementary workbook at {path}. "
            "Automated fetch is blocked by a Google reCAPTCHA gate on PMC; download "
            "media-2.xlsx manually from https://pmc.ncbi.nlm.nih.gov/articles/PMC12154732/ "
            f"and place it at {path}."
        )
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        import openpyxl  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("openpyxl is required to parse media-2.xlsx") from exc

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets: dict[str, list[list[Any]]] = {}
    for name in wb.sheetnames:
        ws = wb[name]
        sheets[name] = [list(row) for row in ws.iter_rows(values_only=True)]
    wb.close()
    return {
        "path": str(path),
        "sha256": sha256,
        "bytes": len(raw_bytes),
        "sheet_names": list(sheets.keys()),
        "sheets": sheets,
    }


def fit_hierarchical_lrr(records: list[StudyRecord]) -> dict[str, Any]:
    """Cluster overlapping cohorts, then fit DerSimonian-Laird random-effects LRR."""
    from scipy import stats

    if not records:
        raise ValueError("records must be non-empty")

    clusters: dict[str, list[tuple[float, float]]] = {}
    for rec in records:
        if not (
            math.isfinite(rec.hc_mean)
            and math.isfinite(rec.scz_mean)
            and rec.hc_mean > 0.0
            and rec.scz_mean > 0.0
        ):
            raise ValueError("Group means must be finite and strictly positive for log response ratio")
        if not (
            math.isfinite(rec.hc_sd)
            and math.isfinite(rec.scz_sd)
            and rec.hc_sd >= 0.0
            and rec.scz_sd >= 0.0
        ):
            raise ValueError("Group SDs must be finite and non-negative")
        if rec.hc_n <= 0 or rec.scz_n <= 0:
            raise ValueError("Sample sizes must be positive")
        lrr = math.log(rec.scz_mean / rec.hc_mean)
        var = (rec.scz_sd ** 2) / (rec.scz_n * (rec.scz_mean ** 2)) + (rec.hc_sd ** 2) / (rec.hc_n * (rec.hc_mean ** 2))
        var = max(var, 1e-12)
        clusters.setdefault(rec.cohort_id, []).append((lrr, var))

    # Inverse-variance pool within each cohort cluster
    cluster_est: list[tuple[float, float]] = []
    for _cid, items in clusters.items():
        ws = [1.0 / v for _, v in items]
        w_sum = sum(ws)
        y_c = sum(w * y for (y, _), w in zip(items, ws)) / w_sum
        v_c = 1.0 / w_sum
        cluster_est.append((y_c, v_c))

    k = len(cluster_est)
    w_fe = np.array([1.0 / v for _, v in cluster_est], dtype=np.float64)
    y_arr = np.array([y for y, _ in cluster_est], dtype=np.float64)
    theta_fe = float(np.sum(w_fe * y_arr) / np.sum(w_fe))

    if k == 1:
        q = 0.0
        df_int = 0
        tau2 = 0.0
        i2 = 0.0
        theta_re = theta_fe
        se_re = float(math.sqrt(1.0 / np.sum(w_fe)))
        hksj_se = None
        hksj_ci_lo = None
        hksj_ci_hi = None
    else:
        q = float(np.sum(w_fe * (y_arr - theta_fe) ** 2))
        df_int = k - 1
        df = float(df_int)
        c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
        tau2 = max(0.0, (q - df) / max(c_denom, 1e-12))
        i2 = max(0.0, (q - df) / q) if q > 1e-12 else 0.0
        w_re = 1.0 / (np.array([v for _, v in cluster_est], dtype=np.float64) + tau2)
        w_re_sum = float(np.sum(w_re))
        theta_re = float(np.sum(w_re * y_arr) / w_re_sum)
        se_re = float(math.sqrt(1.0 / w_re_sum))
        q_hksj = max(1.0, float(np.sum(w_re * (y_arr - theta_re) ** 2)) / df)
        hksj_se = float(math.sqrt(q_hksj / w_re_sum))
        t_crit = float(stats.t.ppf(0.975, df_int))
        hksj_ci_lo = theta_re - t_crit * hksj_se
        hksj_ci_hi = theta_re + t_crit * hksj_se

    ci_lo = theta_re - 1.959963984540054 * se_re
    ci_hi = theta_re + 1.959963984540054 * se_re
    return {
        "n_records": len(records),
        "n_clusters": k,
        "q_stat": q,
        "df": df_int,
        "pooled_lrr": theta_re,
        "se": se_re,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "tau2": tau2,
        "i2": i2,
        "ratio": math.exp(theta_re),
        "ratio_ci95_low": math.exp(ci_lo),
        "ratio_ci95_high": math.exp(ci_hi),
        "hksj_se": hksj_se,
        "hksj_ci95_low": hksj_ci_lo,
        "hksj_ci95_high": hksj_ci_hi,
        "hksj_ratio_ci95_low": math.exp(hksj_ci_lo) if hksj_ci_lo is not None else None,
        "hksj_ratio_ci95_high": math.exp(hksj_ci_hi) if hksj_ci_hi is not None else None,
    }


def _build_spatial_control_counts(
    healthy_counts: dict[str, int],
    scz_d_counts: dict[str, int],
) -> dict[str, int]:
    """Redistribute the total inhibitory deficit across S/M/D layers, conserving total count exactly."""
    out = dict(healthy_counts)
    layers = ("S", "M", "D")
    for ct in ("PV", "SST", "VIP"):
        hc_tot = sum(int(healthy_counts[f"{lay}_{ct}"]) for lay in layers)
        scz_tot = sum(int(scz_d_counts[f"{lay}_{ct}"]) for lay in layers)
        if hc_tot <= 0 or scz_tot == hc_tot:
            continue
        if scz_tot < len(layers):
            raise ValueError(f"scz_tot={scz_tot} for {ct} cannot preserve >= 1 cell per layer")
        # Constrained Hamilton (largest-remainder) apportionment above the 1-cell/layer floor.
        rem_tot = scz_tot - len(layers)
        raw_rem = {
            lay: float(rem_tot) * (float(healthy_counts[f"{lay}_{ct}"]) / float(hc_tot))
            for lay in layers
        }
        floors = {lay: int(math.floor(raw_rem[lay])) for lay in layers}
        leftover = rem_tot - sum(floors.values())
        order = sorted(layers, key=lambda l: (raw_rem[l] - floors[l], healthy_counts[f"{l}_{ct}"]), reverse=True)
        for lay in order[:leftover]:
            floors[lay] += 1
        for lay in layers:
            out[f"{lay}_{ct}"] = 1 + floors[lay]
    return out


def _compute_campbell_with_strength(
    K_pia: np.ndarray,
    counts: dict[str, int],
    s_by_pop: dict[str, float],
    rates_hz: dict[str, float],
    base_counts: dict[str, int],
    base_edges: dict[str, int],
    degree_mode: str = "proportional",
    target_map: np.ndarray | None = None,
    reference_counts: dict[str, int] | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate Campbell forward spectrum with separate density counts and presynaptic strength s_{c,l}."""
    if degree_mode not in ("proportional", "compensated"):
        raise ValueError(f"Unsupported degree_mode: {degree_mode!r}")
    ref_counts = base_counts if reference_counts is None else reference_counts

    omega = 2.0 * math.pi * (FREQS / 1000.0)
    S_12 = np.zeros((FREQS.size, 12, 12), dtype=np.complex128)
    for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
        n_post = max(1, int(counts[f"{lay}_E"]))
        tau = float(p9.BASELINE_TAUS[(lay, comp)])
        dv = 58.0 if comp.startswith("AMPA") else 22.0
        psd_single_cell = np.zeros(FREQS.size, dtype=np.float64)
        for pname_pre in POP_NAMES_12:
            lay_pre, ct_pre = pname_pre.split("_")
            if comp.startswith("AMPA") and ct_pre != "E":
                continue
            if comp == "GABA_PV" and ct_pre != "PV":
                continue
            if comp == "GABA_SST_VIP" and ct_pre not in ("SST", "VIP"):
                continue
            edge_key = f"{pname_pre}->{lay}_E"
            base_pre = max(1, int(base_counts[pname_pre]))
            base_post = max(1, int(base_counts[f"{lay}_E"]))
            ref_pre = max(1, int(ref_counts[pname_pre]))
            k_in_base = float(base_edges.get(edge_key, 0)) / float(base_post)
            k_in_ref = k_in_base * (float(ref_pre) / float(base_pre))
            k_in = k_in_ref * (float(counts[pname_pre]) / float(ref_pre)) if degree_mode == "proportional" else k_in_ref

            if comp == "AMPA_tuft":
                if not (lay_pre == "S" and lay == "D"):
                    continue
                w_syn = 2.0
            elif comp == "AMPA_basal":
                if lay_pre == "S" and lay == "D":
                    continue
                w_syn = 2.0
            elif comp == "GABA_PV":
                w_syn = 5.0 * (8.0 / float(p9.BASELINE_TAUS[(lay, "GABA_PV")]))
            elif ct_pre == "SST":
                w_syn = 5.0 * (8.0 / 15.0)
            else:
                w_syn = 5.0

            w_syn *= float(s_by_pop.get(pname_pre, 1.0))
            r_pre = float(rates_hz[pname_pre])
            tau_pre = float(p9.BASELINE_TAUS[(lay, "GABA_SST_VIP")]) * (8.0 / 15.0) if ct_pre == "VIP" else tau
            h2 = (w_syn * dv * tau_pre) ** 2 / (1.0 + (omega * tau_pre) ** 2)
            psd_single_cell += k_in * r_pre * h2
        S_12[:, ci, ci] = float(n_post) * psd_single_cell

    P_c = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
    for fi in range(FREQS.size):
        Kf = K_pia[:, :, fi, :]
        P_c[:, fi] = np.maximum(np.einsum("mci,ij,mcj->c", Kf, S_12[fi], Kf.conj()).real / float(K_pia.shape[0]), 0.0)
    R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)

    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    ab_mask = (FREQS >= 10.0) & (FREQS <= 30.0)
    gm_mask = (FREQS >= 40.0) & (FREQS <= 100.0)
    s_mask = CHANNELS < -0.175
    d_mask = CHANNELS > 0.175
    ref = PROTO if target_map is None else target_map
    Y100 = ref[:, f100] / np.maximum(np.max(ref[:, f100], axis=0, keepdims=True), 1e-30)

    r_ab_max_prof = np.mean(R_c[:, ab_mask], axis=1)
    r_gm_max_prof = np.mean(R_c[:, gm_mask], axis=1)
    y_ab_max_prof = np.mean(ref[:, ab_mask] / np.maximum(np.max(ref[:, ab_mask], axis=0, keepdims=True), 1e-30), axis=1)
    y_gm_max_prof = np.mean(ref[:, gm_mask] / np.maximum(np.max(ref[:, gm_mask], axis=0, keepdims=True), 1e-30), axis=1)

    sup_contrast = float(np.mean(r_gm_max_prof[s_mask]) - np.mean(r_ab_max_prof[s_mask]))
    deep_contrast = float(np.mean(r_ab_max_prof[d_mask]) - np.mean(r_gm_max_prof[d_mask]))
    diff = r_ab_max_prof - r_gm_max_prof
    z_cross = float("nan")
    best_dist = 1e9
    for idx in range(len(CHANNELS) - 1):
        d0, d1 = diff[idx], diff[idx + 1]
        if (d0 <= 0.0 <= d1) or (d1 <= 0.0 <= d0):
            frac = 0.0 if abs(d1 - d0) < 1e-12 else abs(d0) / abs(d1 - d0)
            zc = float(CHANNELS[idx] + frac * (CHANNELS[idx + 1] - CHANNELS[idx]))
            if abs(zc) < best_dist:
                best_dist = abs(zc)
                z_cross = zc

    sc = {
        "ssim_100": float(p9._ssim_2d(R_c[:, f100], Y100)),
        "l2_err": float(np.sqrt(np.mean((R_c[:, f100] - Y100) ** 2))),
        "r_ab": float(p9._pearson(r_ab_max_prof, y_ab_max_prof)),
        "r_gm40": float(p9._pearson(r_gm_max_prof, y_gm_max_prof)),
        "M_slope": 0.5 * (sup_contrast + deep_contrast),
        "z_cross_mm": z_cross if not math.isnan(z_cross) else None,
        "ds_ab": float(P_c[d_mask][:, ab_mask].mean() / max(float(P_c[s_mask][:, ab_mask].mean()), 1e-30)),
        "sd_gm40": float(P_c[s_mask][:, gm_mask].mean() / max(float(P_c[d_mask][:, gm_mask].mean()), 1e-30)),
    }
    return sc, R_c, P_c


def load_pfc_healthy_reference() -> dict[str, Any]:
    """Load Chen 2023 macaque PFC (46d/46v mean) baseline counts, V1 Allen edges, and baseline rates."""
    tensor = json.loads(TENSOR_JSON.read_text(encoding="utf-8"))
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))
    sp_base = p9.build_macaque_allen_spec(n_total=5000, w_rec_scale=1.00, seed=1)
    c_sum = {k: 0.0 for k in POP_NAMES_12}
    for tk in ("46d", "46v"):
        ac = p9._area_counts_from_tensor(tensor["areas"][tk], n_total=5000)
        for k, v in ac.items():
            c_sum[k] += 0.5 * float(v)
    pfc_counts = {k: max(1, int(round(v))) for k, v in c_sum.items()}
    rates_base = {k: float(v["mean"]) for k, v in p5["module_a_rate_matched_baseline"]["rates_hz"].items()}
    K_base = p9.build_cable_operator(L_means=p9.BASELINE_L, d_means=p9.BASELINE_D, soma_ums=p9.BASELINE_SOMA)
    return {
        "pfc_counts": pfc_counts,
        "v1_counts": dict(sp_base["counts"]),
        "v1_edges": dict(sp_base["edge_counts"]),
        "rates_hz": rates_base,
        "K_pia": K_base,
    }


def evaluate_pfc_scz_arms(
    d_by_pop: dict[str, float],
    s_by_pop: dict[str, float],
    degree_mode: str = "proportional",
    ref_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 7 LANSA-SCZ arms on the Chen 2023 macaque PFC reference."""
    bundle = load_pfc_healthy_reference() if ref_bundle is None else ref_bundle
    hc_counts = dict(bundle["pfc_counts"])
    base_counts = dict(bundle["v1_counts"])
    base_edges = dict(bundle["v1_edges"])
    rates_hz = dict(bundle["rates_hz"])
    K_pia = bundle["K_pia"]

    scz_d_counts = {
        p: max(1, int(round(float(hc_counts[p]) * float(d_by_pop.get(p, 1.0)))))
        for p in POP_NAMES_12
    }
    spatial_counts = _build_spatial_control_counts(hc_counts, scz_d_counts)
    ones = {p: 1.0 for p in POP_NAMES_12}

    arm_specs = {
        "Healthy": (hc_counts, ones),
        "SCZ-D": (scz_d_counts, ones),
        "SCZ-F": (hc_counts, s_by_pop),
        "SCZ-DF": (scz_d_counts, s_by_pop),
        "Spatial-Control": (spatial_counts, ones),
        "Rescue-D": (hc_counts, s_by_pop),
        "Rescue-F": (scz_d_counts, ones),
    }

    arms_out: dict[str, Any] = {}
    p_healthy = None
    r_healthy = None
    for arm_name, (cnt, s_map) in arm_specs.items():
        sc, R_c, P_c = _compute_campbell_with_strength(
            K_pia=K_pia,
            counts=cnt,
            s_by_pop=s_map,
            rates_hz=rates_hz,
            base_counts=base_counts,
            base_edges=base_edges,
            degree_mode=degree_mode,
            reference_counts=hc_counts,
        )
        if arm_name == "Healthy":
            p_healthy = P_c
            r_healthy = R_c
        arms_out[arm_name] = {
            "counts": cnt,
            "total_neurons": int(sum(cnt.values())),
            "total_inhibitory": int(sum(cnt[p] for p in POP_NAMES_12 if not p.endswith("_E"))),
            "scores": sc,
            "R_norm": R_c.tolist(),
            "P_abs": P_c.tolist(),
            "delta_R_vs_Healthy": (R_c - r_healthy).tolist(),
            "delta_P_vs_Healthy": (P_c - p_healthy).tolist(),
        }
    return {
        "degree_mode": degree_mode,
        "arms": arms_out,
    }


def propagate_scz_uncertainty(
    lrr_by_pop: dict[str, tuple[float, float]],
    s_bounds_by_pop: dict[str, tuple[float, float]],
    n_draws: int = 100,
    seed: int = 20261216,
    degree_mode: str = "proportional",
    ref_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Propagate hierarchical LRR (mean, se) and functional s bounds across SCZ-DF draws."""
    if int(n_draws) <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    for p, (s_lo, s_hi) in s_bounds_by_pop.items():
        if float(s_lo) > float(s_hi):
            raise ValueError(f"Invalid s bounds for {p}: ({s_lo}, {s_hi})")

    bundle = load_pfc_healthy_reference() if ref_bundle is None else ref_bundle
    hc_counts = dict(bundle["pfc_counts"])
    base_counts = dict(bundle["v1_counts"])
    base_edges = dict(bundle["v1_edges"])
    rates_hz = dict(bundle["rates_hz"])
    K_pia = bundle["K_pia"]

    rng = np.random.default_rng(int(seed))
    ssims = []
    r_abs = []
    r_gms = []
    for _ in range(int(n_draws)):
        cnt_draw = {}
        s_draw = {}
        for p in POP_NAMES_12:
            mu_lrr, se_lrr = lrr_by_pop.get(p, (0.0, 0.0))
            d_val = math.exp(float(rng.normal(mu_lrr, se_lrr))) if se_lrr > 0.0 else math.exp(float(mu_lrr))
            cnt_draw[p] = max(1, int(round(float(hc_counts[p]) * d_val)))
            s_lo, s_hi = s_bounds_by_pop.get(p, (1.0, 1.0))
            s_draw[p] = float(rng.uniform(s_lo, s_hi))
        sc, _, _ = _compute_campbell_with_strength(
            K_pia=K_pia,
            counts=cnt_draw,
            s_by_pop=s_draw,
            rates_hz=rates_hz,
            base_counts=base_counts,
            base_edges=base_edges,
            degree_mode=degree_mode,
            reference_counts=hc_counts,
        )
        ssims.append(float(sc["ssim_100"]))
        r_abs.append(float(sc["r_ab"]))
        r_gms.append(float(sc["r_gm40"]))
    return {
        "n_draws": int(n_draws),
        "degree_mode": degree_mode,
        "ssim_100_median": float(np.median(ssims)),
        "ssim_100_iqr": [float(np.percentile(ssims, 25)), float(np.percentile(ssims, 75))],
        "r_ab_median": float(np.median(r_abs)),
        "r_gm40_median": float(np.median(r_gms)),
    }
