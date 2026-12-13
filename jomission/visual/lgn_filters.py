"""Biophysical LGN moving-grating front-end (Billeh et al. 2020 / Herrera et al. 2026).

Implements:
1. Moving-grating luminance generator: I(r, t) = I0 * [1 + C * cos(k^T r - omega t + phi)].
2. Spatiotemporally separable DoG + biphasic gamma-lobe LGN filter bank (sON, sOFF, tOFF).
3. Non-negative LGN firing rates and inhomogeneous Poisson spike trains.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class LGNFilterBank:
    grid_x_deg: np.ndarray
    grid_y_deg: np.ndarray
    unit_x_deg: np.ndarray
    unit_y_deg: np.ndarray
    unit_type: tuple[str, ...]
    spatial_kernels: np.ndarray  # (n_units, n_pix)
    temporal_kernels: np.ndarray  # (n_units, n_lags)
    dt_ms: float
    r_base_hz: float
    gain_hz: float


def _gamma_lobe(t_ms: np.ndarray, tau_ms: float, order: int) -> np.ndarray:
    u = t_ms / tau_ms
    k = (u ** order) * np.exp(-u) / (tau_ms * math.factorial(order))
    s = float(np.sum(k))
    return k / max(s, 1e-12)


def build_lgn_filter_bank(
    *,
    n_grid: int = 6,
    field_deg: float = 30.0,
    n_pix: int = 24,
    dt_ms: float = 1.0,
    kernel_ms: float = 120.0,
    r_base_hz: float = 6.0,
    gain_hz: float = 35.0,
) -> LGNFilterBank:
    """Build a 2D retinotopic LGN filter bank with sON, sOFF, and tOFF subclasses."""
    coords = np.linspace(-0.5 * field_deg, 0.5 * field_deg, n_pix, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    gx_flat = gx.ravel()
    gy_flat = gy.ravel()

    centers = np.linspace(-0.35 * field_deg, 0.35 * field_deg, n_grid, dtype=np.float64)
    cx, cy = np.meshgrid(centers, centers, indexing="xy")
    cx_flat = cx.ravel()
    cy_flat = cy.ravel()

    sig_c, sig_s, w_s = 2.2, 5.5, 0.55
    t_lags = np.arange(int(round(kernel_ms / dt_ms)), dtype=np.float64) * dt_ms
    k_son = 1.0 * _gamma_lobe(t_lags, 10.0, 3) - 0.35 * _gamma_lobe(t_lags, 22.0, 5)
    k_soff = -k_son
    k_toff = -1.2 * _gamma_lobe(t_lags, 6.0, 3) + 0.9 * _gamma_lobe(t_lags, 14.0, 5)
    temp_map = {"sON": k_son, "sOFF": k_soff, "tOFF": k_toff}

    spatial_list, temp_list, ux_list, uy_list, utype_list = [], [], [], [], []
    for x0, y0 in zip(cx_flat, cy_flat):
        r2 = (gx_flat - x0) ** 2 + (gy_flat - y0) ** 2
        center = np.exp(-r2 / (2.0 * sig_c ** 2)) / (2.0 * math.pi * sig_c ** 2)
        surround = np.exp(-r2 / (2.0 * sig_s ** 2)) / (2.0 * math.pi * sig_s ** 2)
        dog = center - w_s * surround
        dog = dog / max(float(np.sum(np.abs(dog))), 1e-12)
        for stype in ("sON", "sOFF", "tOFF"):
            spatial_list.append(dog)
            temp_list.append(temp_map[stype])
            ux_list.append(float(x0))
            uy_list.append(float(y0))
            utype_list.append(stype)

    return LGNFilterBank(
        grid_x_deg=gx_flat,
        grid_y_deg=gy_flat,
        unit_x_deg=np.asarray(ux_list, dtype=np.float64),
        unit_y_deg=np.asarray(uy_list, dtype=np.float64),
        unit_type=tuple(utype_list),
        spatial_kernels=np.asarray(spatial_list, dtype=np.float64),
        temporal_kernels=np.asarray(temp_list, dtype=np.float64),
        dt_ms=float(dt_ms),
        r_base_hz=float(r_base_hz),
        gain_hz=float(gain_hz),
    )


def generate_grating_frames(
    bank: LGNFilterBank,
    *,
    duration_ms: float,
    theta_deg: float = 0.0,
    contrast: float = 0.8,
    sf_cpd: float = 0.04,
    tf_hz: float = 2.0,
    phase_rad: float = 0.0,
    i0: float = 1.0,
) -> np.ndarray:
    """Generate luminance contrast modulation I(r, t) - I0 on the bank's pixel grid."""
    n_t = int(round(duration_ms / bank.dt_ms))
    t_s = np.arange(n_t, dtype=np.float64) * (bank.dt_ms * 1e-3)
    if contrast <= 0.0:
        return np.zeros((n_t, bank.grid_x_deg.size), dtype=np.float64)
    th = math.radians(theta_deg)
    kx = 2.0 * math.pi * sf_cpd * math.cos(th)
    ky = 2.0 * math.pi * sf_cpd * math.sin(th)
    omega = 2.0 * math.pi * tf_hz
    spatial_phase = kx * bank.grid_x_deg[None, :] + ky * bank.grid_y_deg[None, :] + phase_rad
    return i0 * contrast * np.cos(spatial_phase - omega * t_s[:, None])


def generate_lgn_rates(
    bank: LGNFilterBank,
    luminance_dev: np.ndarray,
) -> np.ndarray:
    """Convolve luminance deviation with separable spatial DoG + temporal biphasic kernels -> rates (Hz)."""
    spatial_drive = luminance_dev @ bank.spatial_kernels.T  # (n_t, n_units)
    n_t, n_u = spatial_drive.shape
    resp = np.zeros((n_t, n_u), dtype=np.float64)
    for ui in range(n_u):
        conv = np.convolve(spatial_drive[:, ui], bank.temporal_kernels[ui], mode="full")[:n_t]
        resp[:, ui] = conv
    return np.maximum(0.0, bank.r_base_hz + bank.gain_hz * resp)


def generate_lgn_spikes(
    rates_hz: np.ndarray,
    dt_ms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample inhomogeneous Poisson LGN spike counts per bin."""
    lam = np.maximum(0.0, rates_hz) * (dt_ms * 1e-3)
    return rng.poisson(lam).astype(np.int32)


def lgn_population_spectrum(
    spikes: np.ndarray,
    *,
    bin_ms: float = 2.0,
    dt_ms: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch spectrum of aggregated LGN population firing rate (Herrera convention)."""
    step = max(1, int(round(bin_ms / dt_ms)))
    n_bins = spikes.shape[0] // step
    sp_b = spikes[: n_bins * step].reshape(n_bins, step, spikes.shape[1]).sum(axis=(1, 2))
    rate_hz = sp_b / (bin_ms * 1e-3)
    fs = 1000.0 / bin_ms
    nperseg = min(500, rate_hz.size)
    fw, psd = signal.welch(rate_hz - np.mean(rate_hz), fs=fs, nperseg=nperseg, scaling="spectrum")
    return fw, psd
