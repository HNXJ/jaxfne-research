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


VALID_CONSTRUCTS = ("cell_density", "neuronal_loss", "mrna_expression")

_CONSTRUCT_ALIASES = {
    "cell_density": "cell_density",
    "density": "cell_density",
    "neuronal_density": "cell_density",
    "interneuron_density": "cell_density",
    "neuronal_loss": "neuronal_loss",
    "cell_loss": "neuronal_loss",
    "loss": "neuronal_loss",
    "mrna_expression": "mrna_expression",
    "mrna": "mrna_expression",
    "expression": "mrna_expression",
    "transcript": "mrna_expression",
}

_LAYER_ALIASES = {
    "S": "S",
    "SUPERFICIAL": "S",
    "L2/3": "S",
    "L2-3": "S",
    "L2_3": "S",
    "II-III": "S",
    "M": "M",
    "MIDDLE": "M",
    "L4": "M",
    "IV": "M",
    "D": "D",
    "DEEP": "D",
    "L5/6": "D",
    "L5-6": "D",
    "L5_6": "D",
    "V-VI": "D",
}

_CELL_TYPE_ALIASES = {
    "E": "E",
    "EXC": "E",
    "EXCITATORY": "E",
    "PYR": "E",
    "PV": "PV",
    "PVALB": "PV",
    "SST": "SST",
    "SOM": "SST",
    "VIP": "VIP",
}


def _norm_header(val: Any) -> str:
    return str(val or "").strip().lower().replace("-", "_").replace(" ", "_")


def _find_col(header_map: dict[str, int], candidates: tuple[str, ...]) -> int | None:
    for cand in candidates:
        if cand in header_map:
            return header_map[cand]
    return None


def parse_mulvey_records(
    wb: dict[str, Any],
    construct: str = "cell_density",
    sheet_name: str | None = None,
) -> list[StudyRecord]:
    """Parse Mulvey et al. (PMC12154732) workbook rows into StudyRecord objects.

    Enforces strict construct separation across ``cell_density``,
    ``neuronal_loss``, and ``mrna_expression`` so distinct biological endpoints
    are never silently pooled.
    """
    if construct not in VALID_CONSTRUCTS:
        raise ValueError(f"Unsupported construct {construct!r}; expected one of {VALID_CONSTRUCTS}")
    sheets = wb.get("sheets")
    if not isinstance(sheets, dict) or not sheets:
        raise ValueError("Workbook dictionary must contain a non-empty 'sheets' mapping")

    target_sheets = [sheet_name] if sheet_name is not None else list(sheets.keys())
    records: list[StudyRecord] = []
    saw_construct_col = False

    for sname in target_sheets:
        if sname not in sheets:
            raise ValueError(f"Sheet {sname!r} not found in workbook")
        rows = sheets[sname]
        header_idx: int | None = None
        header_map: dict[str, int] = {}
        for idx, row in enumerate(rows):
            if any(cell is not None and str(cell).strip() != "" for cell in row):
                header_idx = idx
                header_map = {_norm_header(cell): col for col, cell in enumerate(row) if _norm_header(cell)}
                break
        if header_idx is None:
            continue

        c_cohort = _find_col(header_map, ("cohort_id", "cohort", "study_id", "study", "dataset"))
        c_ct = _find_col(header_map, ("cell_type", "celltype", "population", "marker", "interneuron_type"))
        c_layer = _find_col(header_map, ("layer", "cortical_layer", "lamina"))
        c_construct = _find_col(header_map, ("construct", "measure_type", "endpoint", "assay", "modality"))
        c_hc_mean = _find_col(header_map, ("hc_mean", "control_mean", "ctrl_mean"))
        c_hc_sd = _find_col(header_map, ("hc_sd", "control_sd", "ctrl_sd"))
        c_hc_n = _find_col(header_map, ("hc_n", "control_n", "ctrl_n"))
        c_scz_mean = _find_col(header_map, ("scz_mean", "sz_mean", "case_mean"))
        c_scz_sd = _find_col(header_map, ("scz_sd", "sz_sd", "case_sd"))
        c_scz_n = _find_col(header_map, ("scz_n", "sz_n", "case_n"))

        required = (c_cohort, c_ct, c_layer, c_hc_mean, c_hc_sd, c_hc_n, c_scz_mean, c_scz_sd, c_scz_n)
        if any(col is None for col in required):
            continue
        if c_construct is None:
            raise ValueError(
                f"Sheet {sname!r} is missing a 'construct' column; cannot enforce construct separation"
            )
        saw_construct_col = True

        for row in rows[header_idx + 1 :]:
            if not any(cell is not None and str(cell).strip() != "" for cell in row):
                continue
            raw_construct = _norm_header(row[c_construct])
            norm_construct = _CONSTRUCT_ALIASES.get(raw_construct)
            if norm_construct is None:
                raise ValueError(f"Unrecognized construct value {row[c_construct]!r} in sheet {sname!r}")
            if norm_construct != construct:
                continue

            raw_ct = str(row[c_ct] or "").strip().upper()
            norm_ct = _CELL_TYPE_ALIASES.get(raw_ct)
            if norm_ct is None:
                raise ValueError(f"Unrecognized cell_type {row[c_ct]!r} in sheet {sname!r}")

            raw_lay = str(row[c_layer] or "").strip().upper()
            norm_lay = _LAYER_ALIASES.get(raw_lay)
            if norm_lay is None:
                raise ValueError(f"Unrecognized layer {row[c_layer]!r} in sheet {sname!r}")

            cohort_id = str(row[c_cohort] or "").strip()
            if not cohort_id:
                raise ValueError(f"Empty cohort_id in sheet {sname!r}")

            records.append(
                StudyRecord(
                    cohort_id=cohort_id,
                    cell_type=norm_ct,
                    layer=norm_lay,
                    hc_mean=float(row[c_hc_mean]),
                    hc_sd=float(row[c_hc_sd]),
                    hc_n=int(row[c_hc_n]),
                    scz_mean=float(row[c_scz_mean]),
                    scz_sd=float(row[c_scz_sd]),
                    scz_n=int(row[c_scz_n]),
                )
            )

    if not saw_construct_col:
        raise ValueError("No valid study-record sheet with required columns and 'construct' found")
    if not records:
        raise ValueError(f"No records found for construct={construct!r}")
    return records


def _load_xlsx_stdlib(path: pathlib.Path) -> dict[str, list[list[Any]]]:
    """Minimal stdlib OOXML (.xlsx) reader fallback when openpyxl is unavailable."""
    import xml.etree.ElementTree as ET
    import zipfile

    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    def _col_idx(ref: str) -> int:
        letters = "".join(ch for ch in ref if ch.isalpha()).upper()
        idx = 0
        for ch in letters:
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        return max(0, idx - 1)

    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{ns_main}}}si"):
                parts = [t.text or "" for t in si.iter(f"{{{ns_main}}}t")]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        sheets: dict[str, list[list[Any]]] = {}
        for sh in wb_root.findall(f".//{{{ns_main}}}sheet"):
            name = sh.attrib["name"]
            rid = sh.attrib[f"{{{ns_rel}}}id"]
            target = rel_map[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            sh_root = ET.fromstring(zf.read(target))
            rows_out: list[list[Any]] = []
            for row_el in sh_root.findall(f".//{{{ns_main}}}row"):
                row_vals: dict[int, Any] = {}
                max_col = -1
                for c_el in row_el.findall(f"{{{ns_main}}}c"):
                    ref = c_el.attrib.get("r", "A1")
                    c_idx = _col_idx(ref)
                    max_col = max(max_col, c_idx)
                    c_type = c_el.attrib.get("t", "")
                    if c_type == "inlineStr":
                        t_el = c_el.find(f"{{{ns_main}}}is/{{{ns_main}}}t")
                        val: Any = t_el.text if t_el is not None else ""
                    else:
                        v_el = c_el.find(f"{{{ns_main}}}v")
                        if v_el is None or v_el.text is None:
                            val = None
                        elif c_type == "s":
                            val = shared_strings[int(v_el.text)]
                        elif c_type in ("str", "b"):
                            val = v_el.text
                        else:
                            num = float(v_el.text)
                            val = int(num) if num.is_integer() and "." not in v_el.text else num
                    row_vals[c_idx] = val
                rows_out.append([row_vals.get(i) for i in range(max_col + 1)])
            sheets[name] = rows_out
        return sheets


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
    except ImportError:
        sheets = _load_xlsx_stdlib(path)
    else:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheets = {}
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


def _summarize_metric(vals: list[float | None]) -> tuple[float | None, list[float | None]]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, [None, None]
    arr = np.asarray(clean, dtype=np.float64)
    return float(np.median(arr)), [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))]


def propagate_scz_uncertainty(
    lrr_by_pop: dict[str, tuple[float, float]],
    s_bounds_by_pop: dict[str, tuple[float, float]],
    n_draws: int = 100,
    seed: int = 20261216,
    degree_mode: str = "proportional",
    ref_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Propagate hierarchical LRR (mean, se) and functional s bounds across SCZ-D, SCZ-F, SCZ-DF, and Spatial-Control."""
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
    ones = {p: 1.0 for p in POP_NAMES_12}
    tracked_arms = ("SCZ-D", "SCZ-F", "SCZ-DF", "Spatial-Control")
    metrics = ("ssim_100", "r_ab", "r_gm40", "M_slope", "z_cross_mm", "ds_ab", "sd_gm40")
    samples: dict[str, dict[str, list[float | None]]] = {
        arm: {m: [] for m in metrics} for arm in tracked_arms
    }

    for _ in range(int(n_draws)):
        cnt_draw = {}
        s_draw = {}
        for p in POP_NAMES_12:
            mu_lrr, se_lrr = lrr_by_pop.get(p, (0.0, 0.0))
            d_val = math.exp(float(rng.normal(mu_lrr, se_lrr))) if se_lrr > 0.0 else math.exp(float(mu_lrr))
            cnt_draw[p] = max(1, int(round(float(hc_counts[p]) * d_val)))
            s_lo, s_hi = s_bounds_by_pop.get(p, (1.0, 1.0))
            s_draw[p] = float(rng.uniform(s_lo, s_hi))
        spatial_draw = _build_spatial_control_counts(hc_counts, cnt_draw)
        draw_specs = {
            "SCZ-D": (cnt_draw, ones),
            "SCZ-F": (hc_counts, s_draw),
            "SCZ-DF": (cnt_draw, s_draw),
            "Spatial-Control": (spatial_draw, ones),
        }
        for arm, (cnt, s_map) in draw_specs.items():
            sc, _, _ = _compute_campbell_with_strength(
                K_pia=K_pia,
                counts=cnt,
                s_by_pop=s_map,
                rates_hz=rates_hz,
                base_counts=base_counts,
                base_edges=base_edges,
                degree_mode=degree_mode,
                reference_counts=hc_counts,
            )
            for m in metrics:
                samples[arm][m].append(sc[m])

    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in tracked_arms:
        arm_dict: dict[str, Any] = {}
        for m in metrics:
            med, iqr = _summarize_metric(samples[arm][m])
            arm_dict[f"{m}_median"] = med
            arm_dict[f"{m}_iqr"] = iqr
        arms_summary[arm] = arm_dict

    scz_df = arms_summary["SCZ-DF"]
    return {
        "n_draws": int(n_draws),
        "degree_mode": degree_mode,
        "ssim_100_median": scz_df["ssim_100_median"],
        "ssim_100_iqr": scz_df["ssim_100_iqr"],
        "r_ab_median": scz_df["r_ab_median"],
        "r_ab_iqr": scz_df["r_ab_iqr"],
        "r_gm40_median": scz_df["r_gm40_median"],
        "r_gm40_iqr": scz_df["r_gm40_iqr"],
        "M_slope_median": scz_df["M_slope_median"],
        "M_slope_iqr": scz_df["M_slope_iqr"],
        "z_cross_mm_median": scz_df["z_cross_mm_median"],
        "z_cross_mm_iqr": scz_df["z_cross_mm_iqr"],
        "ds_ab_median": scz_df["ds_ab_median"],
        "ds_ab_iqr": scz_df["ds_ab_iqr"],
        "sd_gm40_median": scz_df["sd_gm40_median"],
        "sd_gm40_iqr": scz_df["sd_gm40_iqr"],
        "arms": arms_summary,
    }
