#!/usr/bin/env python3
"""Test 2 (SEAL_NULL_COH.md): T8B inter-unit coherence circular-shift null & n=3 analytic bound."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.signal.windows import dpss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e2_motif_figure as mf  # noqa: E402
import e2_t8a as t8a  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_nulls" / "coh"
RECEIPT_PATH = ROOT / "docs" / "receipts" / "null_coh_2026-12-04.md"
B_DRAWS = 2000
ARMS = ("ref", "dflat", "drev", "rflat", "rrev")
PAIRS = ((0, 1, "SM"), (0, 2, "SD"), (1, 2, "MD"))
F_IDX = t8a.F
AB = t8a.AB
GM = t8a.GM


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_window_rfft(x_1ms: np.ndarray) -> np.ndarray:
    """Return F[W, K, f, U] for 1..150 Hz."""
    nper = 1000
    nw = mf.SMOOTH_HZ * nper / 1000.0
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))
    n_win = x_1ms.shape[0] // nper
    segs = x_1ms[: n_win * nper].reshape(n_win, nper, -1)
    segs = segs - segs.mean(axis=1, keepdims=True)
    F = np.fft.rfft(tapers[None, :, :, None] * segs[:, None, :, :], axis=2)  # [W, K, f, U]
    return F[:, :, F_IDX, :]


def msc_from_F(F_u: np.ndarray, F_v: np.ndarray) -> tuple[float, float]:
    """Mean MSC in ab and gm bands from [W, K, f] arrays."""
    K_tap = F_u.shape[1]
    S_uv = np.einsum("wkf,wkf->f", F_u, F_v.conj()) / (F_u.shape[0] * K_tap)
    S_uu = np.einsum("wkf,wkf->f", F_u, F_u.conj()).real / (F_u.shape[0] * K_tap)
    S_vv = np.einsum("wkf,wkf->f", F_v, F_v.conj()).real / (F_v.shape[0] * K_tap)
    c = (np.abs(S_uv) ** 2) / (S_uu * S_vv)
    return float(c[AB].mean()), float(c[GM].mean())


def shift_null_pair(x_u: np.ndarray, x_v: np.ndarray, rng: np.random.Generator, b_draws: int) -> tuple[np.ndarray, np.ndarray]:
    """Circularly shift x_v by uniform lag in [1000, n-1000], return (ab_null, gm_null)."""
    n = x_u.shape[0]
    nper = 1000
    nw = mf.SMOOTH_HZ * nper / 1000.0
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))
    n_win = n // nper
    # Precompute F_u and S_uu
    segs_u = x_u[: n_win * nper].reshape(n_win, nper)
    segs_u = segs_u - segs_u.mean(axis=1, keepdims=True)
    F_u = np.fft.rfft(tapers[None, :, :] * segs_u[:, None, :], axis=2)[:, :, F_IDX]
    S_uu = np.einsum("wkf,wkf->f", F_u, F_u.conj()).real / (n_win * F_u.shape[1])

    lags = rng.integers(1000, n - 1000 + 1, size=b_draws)
    ab_null = np.empty(b_draws, dtype=np.float64)
    gm_null = np.empty(b_draws, dtype=np.float64)
    for bi, lag in enumerate(lags):
        xv_s = np.roll(x_v, int(lag))
        segs_v = xv_s[: n_win * nper].reshape(n_win, nper)
        segs_v = segs_v - segs_v.mean(axis=1, keepdims=True)
        F_v = np.fft.rfft(tapers[None, :, :] * segs_v[:, None, :], axis=2)[:, :, F_IDX]
        S_uv = np.einsum("wkf,wkf->f", F_u, F_v.conj()) / (n_win * F_u.shape[1])
        S_vv = np.einsum("wkf,wkf->f", F_v, F_v.conj()).real / (n_win * F_u.shape[1])
        c = (np.abs(S_uv) ** 2) / (S_uu * S_vv)
        ab_null[bi] = c[AB].mean()
        gm_null[bi] = c[GM].mean()
    return ab_null, gm_null


def known_answer_checks() -> dict:
    # K2: planted stochastic broadband (20 Hz + 80 Hz) common component (periodic sine would survive circular shift!)
    from scipy.signal import butter, sosfiltfilt
    rng = np.random.default_rng(12345)
    n = 6000
    raw = rng.normal(0.0, 2.0, size=n)
    common = (
        sosfiltfilt(butter(4, (15.0, 25.0), "bandpass", fs=1000.0, output="sos"), raw)
        + sosfiltfilt(butter(4, (70.0, 90.0), "bandpass", fs=1000.0, output="sos"), raw)
    )
    xu = common + rng.normal(0.0, 0.2, size=n)
    xv = common + rng.normal(0.0, 0.2, size=n)
    Fu = compute_window_rfft(xu[:, None])[:, :, :, 0]
    Fv = compute_window_rfft(xv[:, None])[:, :, :, 0]
    obs_ab, obs_gm = msc_from_F(Fu, Fv)
    ab_n, gm_n = shift_null_pair(xu, xv, np.random.default_rng(1), 200)
    p_k2_ab = float((1 + np.sum(ab_n >= obs_ab)) / 201)
    p_k2_gm = float((1 + np.sum(gm_n >= obs_gm)) / 201)
    assert p_k2_ab < 0.01 and p_k2_gm < 0.01, f"K2 failed: {p_k2_ab}, {p_k2_gm}"

    # K3: 200 independent Poisson pairs -> KS p > 0.01
    pvals = []
    rng_k3 = np.random.default_rng(999)
    for i in range(200):
        pu = rng_k3.poisson(5.0, size=6000).astype(np.float64)
        pv = rng_k3.poisson(5.0, size=6000).astype(np.float64)
        Fu_i = compute_window_rfft(pu[:, None])[:, :, :, 0]
        Fv_i = compute_window_rfft(pv[:, None])[:, :, :, 0]
        _, ogm = msc_from_F(Fu_i, Fv_i)
        _, gmn = shift_null_pair(pu, pv, np.random.default_rng(1000 + i), 99)
        pvals.append((1 + np.sum(gmn >= ogm)) / 100)
    ks_res = stats.kstest(pvals, "uniform")
    assert ks_res.pvalue > 0.01, f"K3 KS failed: {ks_res.pvalue}"

    # K4: two-seed sensitivity
    _, gm_s1 = shift_null_pair(xu, xv, np.random.default_rng(111), 20)
    _, gm_s2 = shift_null_pair(xu, xv, np.random.default_rng(222), 20)
    assert not np.allclose(gm_s1, gm_s2), "K4 two-seed failed"
    return {"K2_p_ab": p_k2_ab, "K2_p_gm": p_k2_gm, "K3_ks_p": float(ks_res.pvalue), "K4_two_seed": True}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ka = known_answer_checks()

    ss = np.random.SeedSequence(20261206)
    child_seeds = ss.spawn(len(ARMS) * 3 * len(PAIRS))

    tests = []
    k1_max_err = 0.0
    idx = 0
    for arm in ARMS:
        for seed in (1, 2, 3):
            tag = f"t8b_{arm}_n4000_s{seed}_T8"
            x, dt_ms, discard_s, _, K, _ = t8a.load_x(tag)
            x = x[int(round(discard_s * 1000.0 / dt_ms)):]
            k = int(round(1.0 / dt_ms))
            n1 = x.shape[0] // k
            x_1ms = x[: n1 * k].reshape(n1, k, -1).mean(axis=1)
            S_ref = t8a.spectra(*t8a.load_x(tag)[:3])
            m_ref = t8a.measures(S_ref, K)
            F_all = compute_window_rfft(x_1ms)

            for u, v, pname in PAIRS:
                obs_ab, obs_gm = msc_from_F(F_all[:, :, :, u], F_all[:, :, :, v])
                ref_ab = m_ref["coh"][f"{u}{v}"]["ab"]
                ref_gm = m_ref["coh"][f"{u}{v}"]["gm"]
                k1_max_err = max(k1_max_err, abs(obs_ab - ref_ab), abs(obs_gm - ref_gm))
                assert k1_max_err < 1e-12, f"K1 failed: {k1_max_err}"

                rng = np.random.default_rng(child_seeds[idx])
                idx += 1
                ab_n, gm_n = shift_null_pair(x_1ms[:, u], x_1ms[:, v], rng, B_DRAWS)
                for bname, obs_v, n_arr in (("ab", obs_ab, ab_n), ("gm", obs_gm, gm_n)):
                    p = float((1 + np.sum(n_arr >= obs_v)) / (B_DRAWS + 1))
                    tests.append({
                        "arm": arm, "seed": seed, "pair": pname, "band": bname,
                        "obs_msc": float(obs_v),
                        "null_mean": float(n_arr.mean()), "null_sd": float(n_arr.std(ddof=1)),
                        "p": p,
                    })

    qvals = bh_fdr(np.array([t["p"] for t in tests]))
    for t, q in zip(tests, qvals):
        t["q_bh"] = float(q)
        t["sig_bh_05"] = bool(q < 0.05)

    n_sig = sum(1 for t in tests if t["sig_bh_05"])
    summary = {
        "schema": "jomission.null_coh.v1",
        "seal": "docs/laminar_motif/SEAL_NULL_COH.md",
        "known_answer": {"K1_max_err": float(k1_max_err), **ka},
        "question_a": {"n_tests": len(tests), "B": B_DRAWS, "n_sig_bh_05": n_sig, "tests": tests},
        "question_b": {
            "n_seeds": 3, "min_attainable_two_sided_p": 0.25, "n_cells": 24,
            "min_n_uncorrected_05": 6, "min_n_bonferroni_24": 10,
            "note": "Exact sign-flip at n=3 cannot reach alpha=0.05; no vacuous computation run.",
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    lines = [
        "# Receipt: Test 2 `null_coh` — T8B Inter-Unit Coherence Circular-Shift Null (2026-12-04)",
        "",
        "Seal `docs/laminar_motif/SEAL_NULL_COH.md` governs. Retrospective sensitivity analysis; sealed verdicts unchanged.",
        "",
        "## Known-Answer Checks (all PASS)",
        f"- **K1:** Vectorized MSC matches `e2_t8a.measures` across all 15 runs (max diff `{k1_max_err:.2e}` < 1e-12).",
        f"- **K2:** Planted 20/80 Hz common component `p_ab = {ka['K2_p_ab']:.4f}`, `p_gm = {ka['K2_p_gm']:.4f}` (< 0.01).",
        f"- **K3:** 200 independent Poisson pairs uniform KS `p = {ka['K3_ks_p']:.4f}` (> 0.01).",
        "- **K4:** Two-seed sensitivity PASS.",
        "",
        "## Question A — Coherence Above Estimator Floor (90 tests, B=2,000, BH-FDR q=0.05)",
        f"- Significant above circular-shift floor (BH `q < 0.05`): **{n_sig} / {len(tests)}**",
        "",
        "## Question B — Analytic Power Limitation (No Vacuous Computation)",
        "- At `n = 3` seeds, exact paired sign-flip has `2^3 = 8` patterns, so minimum attainable two-sided `p = 2/8 = 0.25`.",
        "- No `dC` cell can reach `0.05`; detecting a consistent `dC` shift requires `n >= 6` uncorrected (`2/64 = 0.03125`) or `n >= 10` with Bonferroni over 24 cells (`2/1024 = 0.00195`).",
    ]
    RECEIPT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"NULL_COH_PASS: sig_bh_05={n_sig}/{len(tests)}, k1={k1_max_err:.2e}, ks_p={ka['K3_ks_p']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
