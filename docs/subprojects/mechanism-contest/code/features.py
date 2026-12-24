"""Summary statistics of one circuit in two states, for the reference solver of gate G2. NumPy only.

Input: spike counts ``[chunk, ms, cell]`` of the recorded cells, 250 ms chunks: rest, then trials of four chunks
(current into E, pause, current into I, pause). The first OBS_E cells are excitatory.
"""
from __future__ import annotations

import numpy as np

OBS_E = 100
CHUNK = 250
EDGES = (0, 5, 10, 20, 40, 80, 160, 250)  # ms after current on and off
BANDS = ((2, 6), (6, 12), (12, 20), (20, 35), (35, 60), (60, 100), (100, 160), (160, 250), (250, 400))  # Hz
LAGS = (1, 2, 3, 4, 5, 7, 10, 15, 25)  # ms


def _log(x, floor):
    return np.log(np.maximum(x, 0) + floor)


def cv_isi(s):
    """Median over cells of the coefficient of variation of interspike intervals; cells with fewer than 5 spikes are left out."""
    out = []
    for c in range(s.shape[1]):
        t = np.flatnonzero(s[:, c])
        if t.size >= 5:
            d = np.diff(t)
            out.append(d.std() / d.mean())
    return float(np.median(out)) if out else 0.0


def spectrum(x):
    """Welch power of a population count per ms, 500 ms windows, divided by its mean (1 for Poisson)."""
    w = 500
    seg = x[: x.size // (w // 2) * (w // 2)]
    seg = np.stack([seg[i:i + w] for i in range(0, seg.size - w + 1, w // 2)])
    win = np.hanning(w)
    p = (np.abs(np.fft.rfft((seg - x.mean()) * win, axis=1)) ** 2).mean(0) / (win ** 2).sum() / max(x.mean(), 1e-3)
    f = np.fft.rfftfreq(w, 1e-3)
    return [p[(f >= a) & (f < b)].mean() for a, b in BANDS]


def lagged(x, y, lag):
    """Correlation of x at time t with y at time t + lag."""
    a, b = x[:-lag] - x.mean(), y[lag:] - y.mean()
    return float((a * b).mean() / max(x.std() * y.std(), 1e-6))


def rest_stats(s):
    """``s`` = [ms, cell] at rest. Dict of transformed statistics."""
    f = {}
    pops = {"E": s[:, :OBS_E], "I": s[:, OBS_E:]}
    pop = {}
    for k, x in pops.items():
        rate = 1e3 * x.mean(0)
        pop[k] = x.sum(1).astype(float)
        c50 = x[: x.shape[0] // 50 * 50].reshape(-1, 50, x.shape[1]).sum(1).astype(float)
        c5 = pop[k][: pop[k].size // 5 * 5].reshape(-1, 5).sum(1)
        live = c50.mean(0) > 0
        f[f"rate_{k}"] = _log(rate.mean(), .1)
        f[f"spread_{k}"] = _log(rate.std(), .1)
        f[f"cv_{k}"] = cv_isi(x)
        f[f"fano50_{k}"] = _log((c50.var(0)[live] / c50.mean(0)[live]).mean() if live.any() else 0, .01)
        f[f"sync5_{k}"] = _log(c5.var() / max(c5.mean(), 1e-3), .01)
        f[f"sync50_{k}"] = _log(c50.sum(1).var() / max(c50.sum(1).mean(), 1e-3), .01)
        f.update({f"psd_{k}_{b[0]}": _log(p, .01) for b, p in zip(BANDS, spectrum(pop[k]))})
        f.update({f"auto_{k}_{lag}": lagged(pop[k], pop[k], lag) for lag in LAGS})
    f["cross_0"] = float(np.corrcoef(pop["E"] + 1e-9 * np.arange(len(s)), pop["I"] + 1e-9 * np.arange(len(s)))[0, 1])
    f.update({f"cross_EI_{lag}": lagged(pop["E"], pop["I"], lag) for lag in LAGS})
    f.update({f"cross_IE_{lag}": lagged(pop["I"], pop["E"], lag) for lag in LAGS})
    return f


def step_stats(trials):
    """``trials`` = [trial, 4 chunks, ms, cell]. Trial-averaged rates after each current on and off."""
    f = {}
    for j, name in enumerate(("Eon", "Eoff", "Ion", "Ioff")):
        m = trials[:, j].mean(0)
        for k, x in (("E", m[:, :OBS_E]), ("I", m[:, OBS_E:])):
            r = 1e3 * x.mean(1)
            f.update({f"{name}_{k}_{a}": _log(r[a:b].mean(), 1.0) for a, b in zip(EDGES, EDGES[1:])})
    return f


def pair_features(a, b, n_rest):
    """Statistics of state A, and their change from A to B. Returns (names, values)."""
    out = {}
    fa, fb = ({**rest_stats(x[:n_rest].reshape(-1, x.shape[-1])),
               **step_stats(x[n_rest:].reshape(-1, 4, *x.shape[1:]))} for x in (a, b))
    out.update({f"A:{k}": v for k, v in fa.items()})
    out.update({f"D:{k}": fb[k] - v for k, v in fa.items()})
    ra, rb = (1e3 * x[:n_rest].mean((0, 1)) for x in (a, b))
    for k, sel in (("E", slice(0, OBS_E)), ("I", slice(OBS_E, None))):  # the same cells are recorded in both states
        x, y = ra[sel], rb[sel]
        out[f"P:slope_{k}"] = float(np.cov(x, y)[0, 1] / max(x.var(ddof=1), 1e-3))
        out[f"P:offset_{k}"] = float(y.mean() - out[f"P:slope_{k}"] * x.mean())
    names = sorted(out)
    v = np.array([out[n] for n in names], float)
    if not np.isfinite(v).all():
        raise ValueError(f"not finite: {[n for n, z in zip(names, v) if not np.isfinite(z)]}")
    return names, v
