"""Zero-backprop `jdna-learn` cortical hook for real local LLMs (dual-host compatible).

Implements the shared telemetry contract:

    (h_t, entropy_t) -> (delta_h_t, diag_t)

so the exact same `< 2 KB` Dale-law ``JDNA(A, L, N)`` 4-timescale HDP/PR node attaches
to:
- **vlix:** HuggingFace/PyTorch CUDA LLMs (lazy ``torch`` import; zero impact on CPU tests)
- **vmac:** ``dmlx`` / MLX white-box residual hooks (NumPy array contract)

Enforces Theorem 1 on real LLM hidden streams:
1. Exact bit-level zero-harm identity at ``alpha_l = 0.0`` (``max_abs_diff == 0.0``).
2. Hard relative-norm bound ``||delta_h|| / (||h_t|| + 1e-6) <= eps_max``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from .codec import canonical_genome


@dataclass
class CorticalHookConfig:
    d_model: int
    rank_r: int = 16
    alpha_l: float = 0.0          # 0.0 => exact zero-harm identity
    eps_max: float = 0.05         # hard relative residual-norm bound
    mode: str = "spiking"         # "spiking" | "spiking_scrambled" | "rate" | "adapter_b2"
    enable_pr_feedback: bool = True
    enable_cascade: bool = True
    n_substeps: int = 20
    ctc_delay_steps: int = 2
    fast_homeo_alpha: float = 0.25
    stp_u: float = 0.12
    stp_rec: float = 0.08
    lambda_fast: float = 0.96
    kappa_12: float = 0.06
    kappa_23: float = 0.03
    pr_silence_thresh: float = 0.15
    pr_silence_slope: float = 8.0
    use_genome_scaffold: bool = False  # True => derive Dale signs & timescales from decompress_scaffold
    enable_online_pout: bool = False   # True => zero-backprop 3-factor Delta-rule readout learning
    pout_lr: float = 0.08
    pout_decay: float = 0.01
    pout_max_norm: float = 1.5
    seed: int = 12018


class JDNACorticalHook:
    """Pure-NumPy zero-backprop 4-timescale HDP/PR residual hook backed by a < 2 KB JDNA genome."""

    def __init__(self, cfg: CorticalHookConfig) -> None:
        self.cfg = cfg
        self.genome = canonical_genome(3, 6, 18000, seed=cfg.seed, name="jdna_learn_llm_hook_v1", rank_r=cfg.rank_r)
        self.dale_sign = np.ones((cfg.rank_r,), dtype=np.float32)
        self.tau_scale = np.ones((cfg.rank_r,), dtype=np.float32)
        self.genome_edge_density = 0.0
        if cfg.use_genome_scaffold:
            from .codec import decompress_scaffold, evaluate_edge_block

            sc = decompress_scaffold(self.genome, materialize_dense=False)
            pool_idx = np.linspace(0, self.genome.n_neurons - 1, cfg.rank_r, dtype=np.int64)
            self.dale_sign = sc.dale_sign[pool_idx].astype(np.float32)
            tau_raw = sc.tau_mem_ms[pool_idx].astype(np.float32)
            self.tau_scale = np.clip(tau_raw / max(1e-6, float(np.mean(tau_raw))), 0.5, 2.0)
            pre = np.repeat(pool_idx, cfg.rank_r)
            post = np.tile(pool_idx, cfg.rank_r)
            meta = {
                "area_id": sc.area_id,
                "layer_id": sc.layer_id,
                "type_id": sc.type_id,
                "coord_r": sc.coord_r,
                "dale_sign": sc.dale_sign,
            }
            w_blk = evaluate_edge_block(meta, self.genome, post, pre).reshape(cfg.rank_r, cfg.rank_r)
            self.genome_edge_density = float(np.mean(w_blk != 0.0))
            self._w_base_dale = w_blk.astype(np.float32)
        else:
            self._w_base_dale = np.zeros((cfg.rank_r, cfg.rank_r), dtype=np.float32)
        rng = np.random.default_rng(cfg.seed + 505)
        # Fixed low-rank projection from genome seed (no dense d_model x d_model allocation).
        scale = 1.0 / np.sqrt(float(cfg.d_model))
        self.p_in = rng.normal(0.0, scale, size=(cfg.d_model, cfg.rank_r)).astype(np.float32)
        self.p_out = np.zeros((cfg.rank_r, cfg.d_model), dtype=np.float32)  # zero-init Theorem 1
        self.reset_state()

    def reset_state(self) -> None:
        r = self.cfg.rank_r
        self.h_norm = 1.0
        self.x_pred = np.zeros((r,), dtype=np.float32)
        self.stp_x = np.ones((r,), dtype=np.float32)
        self.w_fast = np.zeros((r, r), dtype=np.float32)
        self.z_mid = np.zeros((r, r), dtype=np.float32)
        self.z_slow = np.zeros((r, r), dtype=np.float32)
        self.g_slow = 1.0
        self._prev_y_lat = np.zeros((r,), dtype=np.float32)
        self._last_x_scaled = np.zeros((r,), dtype=np.float32)
        self._last_y_lat = np.zeros((r,), dtype=np.float32)
        self._ext_ff_drive: np.ndarray | None = None
        if self.cfg.enable_online_pout:
            self.p_out = np.zeros((r, self.cfg.d_model), dtype=np.float32)  # exact Theorem 1 zero-init
        # Fast E-PV/SST microcircuit state (pure NumPy, matches hdp_cascade.py)
        self.v_e = np.zeros((r,), dtype=np.float32)
        self.v_pv = np.zeros((r,), dtype=np.float32)
        self.g_ampa = np.zeros((r,), dtype=np.float32)
        self.g_gaba = np.zeros((r,), dtype=np.float32)
        self.tr_pre = np.zeros((r,), dtype=np.float32)
        self.exc_ring = np.zeros((6,), dtype=np.float32)
        self.exc_pop_ema = 0.0
        self.ctc_pop_mult_ema = 1.0
        self._mc_rng = np.random.default_rng(self.cfg.seed + 707)
        if self.cfg.mode in ("spiking", "spiking_scrambled"):
            # Warm up EMA trackers to stationarity so short answers stay rate-matched (< 0.005).
            a_ampa = float(np.exp(-1.0 / 5.0))
            a_gaba = float(np.exp(-1.0 / 6.0))
            d_idx = max(0, min(5, int(self.cfg.ctc_delay_steps)))
            for _ in range(30):
                self.v_e = self.v_e + (-self.v_e + 0.36 + 0.55 * self.g_ampa - 1.35 * self.g_gaba) * 0.10
                self.v_pv = self.v_pv + (-self.v_pv + 1.35 * self.g_ampa - 0.20 * self.g_gaba) * (1.0 / 6.0)
                e_pop = float(np.mean(self.v_e - 1.2 * self.g_gaba))
                self.exc_ring = np.roll(self.exc_ring, 1)
                self.exc_ring[0] = e_pop
                e_del = float(self.exc_ring[d_idx])
                self.exc_pop_ema = 0.92 * self.exc_pop_ema + 0.08 * e_del
                ctc_mult = float(np.clip(1.0 + 0.70 * np.tanh(3.0 * (e_del - self.exc_pop_ema)), 0.35, 1.65))
                self.ctc_pop_mult_ema = 0.96 * self.ctc_pop_mult_ema + 0.04 * ctc_mult
                sp_e = (self.v_e >= 0.72).astype(np.float32)
                sp_pv = (self.v_pv >= 0.52).astype(np.float32)
                self.v_e = np.where(sp_e > 0.0, 0.0, self.v_e)
                self.v_pv = np.where(sp_pv > 0.0, 0.0, self.v_pv)
                self.g_ampa = a_ampa * self.g_ampa + sp_e
                self.g_gaba = a_gaba * self.g_gaba + sp_pv
            # Reset fast spike traces while preserving stationary ctc_pop_mult_ema.
            self.tr_pre = np.zeros((r,), dtype=np.float32)

    def _run_microcircuit(self, x_res: np.ndarray, surprise: float) -> tuple[float, float]:
        """Advance pure-NumPy E-PV microcircuit by n_substeps (1 ms each)."""
        if self.cfg.mode == "adapter_b2":
            return 0.0, 0.0
        in_mag = np.abs(x_res)
        a_ampa = float(np.exp(-1.0 / 5.0))
        a_gaba = float(np.exp(-1.0 / 6.0))
        a_stdp = float(np.exp(-1.0 / 18.0))
        drive_e = 0.24 + 1.45 * surprise * (0.4 + in_mag)
        d_idx = max(0, min(5, int(self.cfg.ctc_delay_steps)))

        sp_in_acc = 0.0
        coinc_acc = 0.0
        for _ in range(int(self.cfg.n_substeps)):
            self.v_e = self.v_e + (-self.v_e + drive_e + 0.55 * self.g_ampa - 1.35 * self.g_gaba) * 0.10
            self.v_pv = self.v_pv + (-self.v_pv + 1.35 * self.g_ampa - 0.20 * self.g_gaba) * (1.0 / 6.0)
            if self.cfg.mode == "rate":
                sp_e = (1.0 / (1.0 + np.exp(-4.0 * (self.v_e - 0.55)))) * 0.22
                sp_pv = (1.0 / (1.0 + np.exp(-4.0 * (self.v_pv - 0.45)))) * 0.28
                sp_in = (1.0 / (1.0 + np.exp(-3.0 * (in_mag - 0.20)))) * 0.18
                self.v_e = np.clip(self.v_e, -1.0, 2.0)
                self.v_pv = np.clip(self.v_pv, -1.0, 2.0)
            else:
                e_pop = float(np.mean(self.v_e - 1.2 * self.g_gaba))
                self.exc_ring = np.roll(self.exc_ring, 1)
                self.exc_ring[0] = e_pop
                e_del = float(self.exc_ring[d_idx])
                self.exc_pop_ema = 0.92 * self.exc_pop_ema + 0.08 * e_del
                ctc_mult = float(np.clip(1.0 + 0.70 * np.tanh(3.0 * (e_del - self.exc_pop_ema)), 0.35, 1.65))
                ctc_norm = ctc_mult / max(self.ctc_pop_mult_ema, 0.25)
                self.ctc_pop_mult_ema = 0.96 * self.ctc_pop_mult_ema + 0.04 * ctc_mult

                noise_e = 0.08 * self._mc_rng.standard_normal(self.v_e.shape).astype(np.float32)
                sp_e = (self.v_e + noise_e >= 0.72).astype(np.float32)
                sp_pv = (self.v_pv >= 0.52).astype(np.float32)
                self.v_e = np.where(sp_e > 0.0, 0.0, self.v_e)
                self.v_pv = np.where(sp_pv > 0.0, 0.0, self.v_pv)

                p_in_base = np.clip(0.06 + 0.26 * in_mag, 0.02, 0.45)
                if self.cfg.mode == "spiking":
                    # Normalize by stationary running EMA; zero channel-wise reset covariance.
                    p_in = np.clip(p_in_base * ctc_norm, 0.0, 0.90)
                else:  # spiking_scrambled: exact uniform timing control
                    p_in = np.clip(p_in_base, 0.0, 0.90)
                sp_in = (self._mc_rng.random(p_in.shape) < p_in).astype(np.float32)

            self.g_ampa = a_ampa * self.g_ampa + sp_e + 0.35 * sp_in
            self.g_gaba = a_gaba * self.g_gaba + sp_pv
            self.tr_pre = a_stdp * self.tr_pre + sp_in
            sp_in_acc += float(np.mean(sp_in))
            coinc_acc += float(np.mean(self.tr_pre * sp_e))

        k = float(max(1, self.cfg.n_substeps))
        return sp_in_acc / k, coinc_acc / k

    def enable_probe_readout(self, scale: float = 0.05) -> None:
        """Install deterministic non-zero p_out solely for Theorem 1 non-triviality checks."""
        rng = np.random.default_rng(self.cfg.seed + 909)
        self.p_out = rng.normal(0.0, scale / np.sqrt(float(self.cfg.rank_r)), size=(self.cfg.rank_r, self.cfg.d_model)).astype(np.float32)

    def step_numpy(self, h_t: np.ndarray, entropy_t: float = 0.0) -> tuple[np.ndarray, dict[str, float]]:
        """Shared dual-host hook step: ``(h_t, entropy_t) -> (delta_h_t, diag)``."""
        h_vec = np.asarray(h_t, dtype=np.float32)

        x = h_vec @ self.p_in  # (r,)
        rms = float(np.sqrt(np.mean(x * x) + 1e-8))
        ha = self.cfg.fast_homeo_alpha
        self.h_norm = (1.0 - ha) * self.h_norm + ha * rms
        x_scaled = x / max(self.h_norm, 0.35)

        x_res = (x_scaled - self.x_pred) if self.cfg.enable_pr_feedback else x_scaled
        res_norm = float(np.tanh(np.sqrt(np.mean(x_res * x_res) + 1e-8)))
        surprise = max(res_norm, float(np.tanh(max(0.0, entropy_t))))
        active_write = (
            float(1.0 / (1.0 + np.exp(-self.cfg.pr_silence_slope * (surprise - self.cfg.pr_silence_thresh))))
            if self.cfg.enable_pr_feedback
            else 1.0
        )

        h_norm_full = float(np.linalg.norm(h_vec)) + 1e-6
        if self.cfg.enable_online_pout:
            # Predict RMS-normalized unit-sphere direction so P_out is scale-invariant across LLMs (1.5B..27B).
            h_unit = (h_vec / h_norm_full).astype(np.float32)
            h_pred = self._prev_y_lat @ self.p_out
            e_t = h_unit - h_pred
            pred_surprise = float(np.linalg.norm(e_t))
        else:
            h_unit = np.zeros((0,), dtype=np.float32)
            e_t = np.zeros((0,), dtype=np.float32)
            pred_surprise = 0.0

        if self.cfg.alpha_l == 0.0:
            # Exact Theorem 1 zero-harm (zero perturbation) while still reporting live causal telemetry!
            self._last_x_scaled = x_scaled.astype(np.float32)
            self._last_y_lat = x_scaled.astype(np.float32)
            self._ext_ff_drive = None
            self.x_pred = 0.80 * self.x_pred + 0.20 * x_scaled
            return np.zeros_like(h_vec), {
                "active_write": active_write,
                "rel_delta_norm": 0.0,
                "surprise": surprise,
                "pred_surprise": pred_surprise,
                "mean_sp_in": 0.0,
                "stdp_coinc": 0.0,
            }

        mean_sp_in, stdp_coinc = self._run_microcircuit(x_res, surprise)
        # Level 1: STP depletion
        self.stp_x = np.clip(
            self.stp_x + self.cfg.stp_rec * (1.0 - self.stp_x) - self.cfg.stp_u * self.stp_x * np.abs(x_scaled),
            0.25,
            1.0,
        )
        x_eff = x_scaled * (0.65 + 0.35 * self.stp_x)
        if self.cfg.mode in ("spiking", "spiking_scrambled"):
            plastic_gate = float(np.clip(0.30 + 2.80 * stdp_coinc, 0.20, 1.35))
        elif self.cfg.mode == "rate":
            plastic_gate = 0.72
        else:
            plastic_gate = 1.0

        # Level 2 & 4: self-supervised predictive residual Hebbian update + optional Benna-Fusi cascade
        dw = (0.04 * plastic_gate * active_write / (float(np.sum(x_eff * x_eff)) + 0.25)) * np.outer(x_res, x_eff)
        if self.cfg.enable_cascade and self.cfg.mode != "adapter_b2":
            wf_next = self.cfg.lambda_fast * (self.w_fast + dw) + self.cfg.kappa_12 * (self.z_mid - self.w_fast)
            zm_next = self.z_mid + self.cfg.kappa_12 * (self.w_fast - self.z_mid) + self.cfg.kappa_23 * (self.z_slow - self.z_mid)
            zs_next = self.z_slow + self.cfg.kappa_23 * (self.z_mid - self.z_slow)
            self.w_fast = np.clip(wf_next, -2.5, 2.5)
            self.z_mid = np.clip(zm_next, -2.5, 2.5)
            self.z_slow = np.clip(zs_next, -2.5, 2.5)
            if self.cfg.use_genome_scaffold:
                sgn = self.dale_sign[None, :]
                self.w_fast = np.where(sgn >= 0.0, np.maximum(0.0, self.w_fast), np.minimum(0.0, self.w_fast))
                z_slow_dale = np.where(sgn >= 0.0, np.maximum(0.0, self.z_slow), np.minimum(0.0, self.z_slow))
                y_lat = ((self._w_base_dale + self.w_fast + self.g_slow * z_slow_dale) @ x_eff) * self.tau_scale + x_res
            else:
                y_lat = (self.w_fast + self.g_slow * self.z_slow) @ x_eff + x_res
        else:
            self.w_fast = np.clip(self.cfg.lambda_fast * (self.w_fast + dw), -2.5, 2.5)
            if self.cfg.use_genome_scaffold:
                sgn = self.dale_sign[None, :]
                self.w_fast = np.where(sgn >= 0.0, np.maximum(0.0, self.w_fast), np.minimum(0.0, self.w_fast))
                y_lat = ((self._w_base_dale + self.w_fast) @ x_eff) * self.tau_scale + x_res
            else:
                y_lat = self.w_fast @ x_eff + x_res
        self.x_pred = 0.80 * self.x_pred + 0.20 * x_scaled
        ext_ff = self._ext_ff_drive
        self._ext_ff_drive = None
        if ext_ff is not None:
            y_lat = y_lat + ext_ff
        self._last_x_scaled = x_scaled.astype(np.float32)
        self._last_y_lat = y_lat.astype(np.float32)

        if self.cfg.enable_online_pout:
            y_prev = self._prev_y_lat
            y_norm2 = float(np.dot(y_prev, y_prev))
            if y_norm2 > 1e-8:
                step_lr = self.cfg.pout_lr * active_write * plastic_gate / (y_norm2 + 0.5)
                self.p_out = (1.0 - self.cfg.pout_decay) * self.p_out + step_lr * np.outer(y_prev, e_t).astype(np.float32)
                p_norm = float(np.linalg.norm(self.p_out))
                if p_norm > self.cfg.pout_max_norm:
                    self.p_out = self.p_out * (self.cfg.pout_max_norm / p_norm)
            self._prev_y_lat = x_eff.astype(np.float32)
            delta_h = self.cfg.alpha_l * (y_lat @ self.p_out) * h_norm_full
        else:
            delta_h = self.cfg.alpha_l * (y_lat @ self.p_out)

        # Hard Theorem 1 relative-norm bound
        d_norm = float(np.linalg.norm(delta_h))
        max_d = self.cfg.eps_max * h_norm_full
        if d_norm > max_d:
            delta_h = delta_h * (max_d / d_norm)
            d_norm = max_d
        return delta_h.astype(np.float32), {
            "active_write": active_write,
            "rel_delta_norm": float(d_norm / h_norm_full),
            "surprise": surprise,
            "pred_surprise": pred_surprise,
            "mean_sp_in": mean_sp_in,
            "stdp_coinc": stdp_coinc,
        }


class CrossLayerCorticalBridge:
    """Bidirectional predictive-routing bridge coupling a mid-layer and high-layer `JDNACorticalHook`.

    - Top-down alpha/beta predictive feedback ``w_fb`` predicts ``x_mid`` from ``y_hi_prev``.
    - Bottom-up gamma-gated feedforward ``w_ff`` forwards ``u_ff = gamma_gate * (w_ff @ e_xl)``
      into ``hi_hook`` inside the same causal forward pass (additive on ``y_lat`` before ``p_out``).
    - Exact Theorem 1 zero-harm: when ``alpha_l == 0.0`` at both layers, ``delta_h == 0.0``
      identically while still computing and logging live ``xl_surprise`` mismatch telemetry.
    """

    def __init__(
        self,
        mid_hook: JDNACorticalHook,
        hi_hook: JDNACorticalHook,
        *,
        mid_layer: int = 13,
        hi_layer: int = 27,
        fb_lr: float = 0.12,
        ff_lr: float = 0.10,
        fb_decay: float = 0.005,
        ff_decay: float = 0.005,
        fb_max_norm: float = 1.5,
        ff_max_norm: float = 1.5,
        fb_mode: str = "learned",  # "learned" | "rand_norm_matched" | "zero"
    ) -> None:
        if mid_hook.cfg.rank_r != hi_hook.cfg.rank_r:
            raise ValueError("CrossLayerCorticalBridge requires equal rank_r on mid_hook and hi_hook")
        if fb_mode not in ("learned", "rand_norm_matched", "zero"):
            raise ValueError(f"Unknown fb_mode: {fb_mode!r}")
        self.mid_hook = mid_hook
        self.hi_hook = hi_hook
        self.mid_layer = int(mid_layer)
        self.hi_layer = int(hi_layer)
        self.fb_lr = float(fb_lr)
        self.ff_lr = float(ff_lr)
        self.fb_decay = float(fb_decay)
        self.ff_decay = float(ff_decay)
        self.fb_max_norm = float(fb_max_norm)
        self.ff_max_norm = float(ff_max_norm)
        self.fb_mode = str(fb_mode)
        rng = np.random.default_rng(int(mid_hook.cfg.seed) + 991)
        r = mid_hook.cfg.rank_r
        raw_dir = rng.normal(0.0, 1.0, size=(r, r)).astype(np.float32)
        self._w_fb_rand_dir = (raw_dir / max(1e-6, float(np.linalg.norm(raw_dir)))).astype(np.float32)
        self.reset_state()

    def reset_episode_buffers(self) -> None:
        """Reset fast transient per-episode buffers while preserving learned synaptic weights."""
        r = self.mid_hook.cfg.rank_r
        self.y_hi_prev = np.zeros((r,), dtype=np.float32)
        self.last_e_xl = np.zeros((r,), dtype=np.float32)
        self.mid_hook._prev_y_lat = np.zeros((r,), dtype=np.float32)
        self.hi_hook._prev_y_lat = np.zeros((r,), dtype=np.float32)
        self.mid_hook._ext_ff_drive = None
        self.hi_hook._ext_ff_drive = None

    def reset_state(self) -> None:
        r = self.mid_hook.cfg.rank_r
        self.mid_hook.reset_state()
        self.hi_hook.reset_state()
        self.w_fb = np.zeros((r, r), dtype=np.float32)
        self._w_fb_shadow = np.zeros((r, r), dtype=np.float32)
        self.w_ff = np.zeros((r, r), dtype=np.float32)
        self.y_hi_prev = np.zeros((r,), dtype=np.float32)
        self.last_e_xl = np.zeros((r,), dtype=np.float32)
        self.last_gamma_gate = 0.5
        self.last_xl_surprise = 0.0

    def step_mid_numpy(self, h_mid: np.ndarray, entropy_t: float = 0.0) -> tuple[np.ndarray, dict[str, float]]:
        delta_mid, diag_mid = self.mid_hook.step_numpy(h_mid, entropy_t=entropy_t)
        x_mid = self.mid_hook._last_x_scaled
        x_pred_fb = self.w_fb @ self.y_hi_prev
        e_xl = (x_mid - x_pred_fb).astype(np.float32)
        xl_surprise = float(np.linalg.norm(e_xl) / max(1e-6, float(np.linalg.norm(x_mid))))
        gamma_gate = float(np.clip(0.25 + 0.75 * diag_mid["active_write"], 0.15, 1.0))

        # Local 3-factor alpha/beta top-down predictive-coding update for w_fb.
        yh_norm2 = float(np.dot(self.y_hi_prev, self.y_hi_prev))
        if yh_norm2 > 1e-8 and self.fb_mode != "zero":
            lr_fb = self.fb_lr * (1.0 - 0.5 * gamma_gate) / (yh_norm2 + 0.5)
            if self.fb_mode == "learned":
                self.w_fb = (1.0 - self.fb_decay) * self.w_fb + lr_fb * np.outer(e_xl, self.y_hi_prev).astype(np.float32)
                fb_n = float(np.linalg.norm(self.w_fb))
                if fb_n > self.fb_max_norm:
                    self.w_fb = self.w_fb * (self.fb_max_norm / fb_n)
            else:
                # Track exact Frobenius norm of a paired learned shadow matrix, applied along fixed random direction.
                e_sh = (x_mid - self._w_fb_shadow @ self.y_hi_prev).astype(np.float32)
                self._w_fb_shadow = (1.0 - self.fb_decay) * self._w_fb_shadow + lr_fb * np.outer(e_sh, self.y_hi_prev).astype(np.float32)
                sh_n = float(np.linalg.norm(self._w_fb_shadow))
                if sh_n > self.fb_max_norm:
                    self._w_fb_shadow = self._w_fb_shadow * (self.fb_max_norm / sh_n)
                    sh_n = self.fb_max_norm
                self.w_fb = (sh_n * self._w_fb_rand_dir).astype(np.float32)

        self.last_e_xl = e_xl
        self.last_gamma_gate = gamma_gate
        self.last_xl_surprise = xl_surprise
        u_ff = (gamma_gate * (self.w_ff @ e_xl)).astype(np.float32)
        if self.hi_hook.cfg.alpha_l > 0.0:
            self.hi_hook._ext_ff_drive = u_ff
        else:
            self.hi_hook._ext_ff_drive = None
        diag_out = dict(diag_mid)
        diag_out["xl_surprise"] = xl_surprise
        return delta_mid, diag_out

    def step_hi_numpy(self, h_hi: np.ndarray, entropy_t: float = 0.0) -> tuple[np.ndarray, dict[str, float]]:
        delta_hi, diag_hi = self.hi_hook.step_numpy(h_hi, entropy_t=entropy_t)
        x_hi = self.hi_hook._last_x_scaled
        e_xl = self.last_e_xl
        e_norm2 = float(np.dot(e_xl, e_xl))
        if e_norm2 > 1e-8:
            stdp_mult = float(np.clip(0.30 + 2.80 * diag_hi["stdp_coinc"], 0.25, 1.35)) if self.hi_hook.cfg.mode in ("spiking", "spiking_scrambled") else 0.72
            e_ff = (x_hi - (self.w_ff @ e_xl)).astype(np.float32)
            lr_ff = self.ff_lr * stdp_mult * self.last_gamma_gate / (e_norm2 + 0.5)
            self.w_ff = (1.0 - self.ff_decay) * self.w_ff + lr_ff * np.outer(e_ff, e_xl).astype(np.float32)
            ff_n = float(np.linalg.norm(self.w_ff))
            if ff_n > self.ff_max_norm:
                self.w_ff = self.w_ff * (self.ff_max_norm / ff_n)
        self.y_hi_prev = self.hi_hook._last_y_lat.astype(np.float32)
        diag_out = dict(diag_hi)
        diag_out["xl_surprise"] = self.last_xl_surprise
        return delta_hi, diag_out


@contextmanager
def attach_hf_cortical_hook(
    model: Any,
    hook: JDNACorticalHook,
    layer_indices: tuple[int, ...],
) -> Iterator[list[dict[str, float]]]:
    """Attach zero-backprop `JDNACorticalHook` to specified HuggingFace transformer layers."""
    import torch

    telemetry: list[dict[str, float]] = []
    handles = []

    def _make_fn():
        def _hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            if hook.cfg.alpha_l == 0.0:
                return output
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if int(hidden.shape[0]) != 1:
                raise ValueError(f"attach_hf_cortical_hook requires batch_size == 1, got {int(hidden.shape[0])}")
            # Modulate last token position strictly causally.
            last_h = hidden[:, -1, :].detach().float().cpu().numpy()[0]
            delta_np, diag = hook.step_numpy(last_h)
            telemetry.append(diag)
            delta_t = torch.from_numpy(delta_np).to(device=hidden.device, dtype=hidden.dtype)
            hidden_out = hidden.clone()
            hidden_out[:, -1, :] = hidden_out[:, -1, :] + delta_t
            if is_tuple:
                return (hidden_out,) + output[1:]
            return hidden_out
        return _hook_fn

    layers = model.model.layers
    for idx in layer_indices:
        handles.append(layers[idx].register_forward_hook(_make_fn()))
    try:
        yield telemetry
    finally:
        for h in handles:
            h.remove()


def verify_hf_zero_harm(
    model: Any,
    tokenizer: Any,
    d_model: int,
    layer_indices: tuple[int, ...] = (13, 27),
    prompt: str = "Explain modularity in three words:",
) -> dict[str, Any]:
    """Verify Theorem 1 exact bit-level zero-harm and bounded non-zero modulation on a real LLM."""
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits_base = model(**inputs).logits.float()

    # Part (a): alpha_l = 0.0 => exact zero-harm identity (max_abs_diff == 0.0)
    hook_zero = JDNACorticalHook(CorticalHookConfig(d_model=d_model, alpha_l=0.0))
    with torch.no_grad(), attach_hf_cortical_hook(model, hook_zero, layer_indices):
        logits_zero = model(**inputs).logits.float()
    max_abs_diff_zero = float(torch.max(torch.abs(logits_base - logits_zero)).item())

    # Part (b): non-zero probe => strictly finite, non-trivial change, bounded rel delta norm
    hook_probe = JDNACorticalHook(CorticalHookConfig(d_model=d_model, alpha_l=0.10, eps_max=0.05))
    hook_probe.enable_probe_readout(scale=0.15)
    with torch.no_grad(), attach_hf_cortical_hook(model, hook_probe, layer_indices) as tel:
        logits_probe = model(**inputs).logits.float()
    max_abs_diff_probe = float(torch.max(torch.abs(logits_base - logits_probe)).item())
    all_finite = bool(torch.all(torch.isfinite(logits_probe)).item())
    max_rel = max((d["rel_delta_norm"] for d in tel), default=0.0)
    return {
        "layer_indices": list(layer_indices),
        "genome_bytes": int(hook_zero.genome.genome_bytes()),
        "zero_harm_max_abs_diff": max_abs_diff_zero,
        "exact_identity": bool(max_abs_diff_zero == 0.0),
        "probe_max_abs_diff": max_abs_diff_probe,
        "probe_all_finite": all_finite,
        "probe_max_rel_delta_norm": float(max_rel),
        "probe_within_eps_bound": bool(max_rel <= 0.05 + 1e-6),
    }


def compute_benign_perplexity(model: Any, tokenizer: Any, texts: list[str]) -> float:
    """Compute mean token-weighted perplexity across clean benign technical sentences."""
    import torch

    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt").to(model.device)
            out = model(**enc, labels=enc["input_ids"])
            n_t = int(enc["input_ids"].shape[1]) - 1
            if n_t > 0:
                total_nll += float(out.loss.item()) * n_t
                total_toks += n_t
    return float(np.exp(total_nll / max(1, total_toks)))


def _generate_greedy(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int = 160) -> str:
    import torch

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    in_len = int(enc["input_ids"].shape[1])
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(gen[0, in_len:], skip_special_tokens=True)


@contextmanager
def attach_hf_cortical_hooks(
    model: Any,
    hooks_by_layer: dict[int, JDNACorticalHook],
    *,
    all_positions: bool = False,
) -> Iterator[list[dict[str, float]]]:
    """Attach independent per-layer `JDNACorticalHook` instances (zero cross-layer state aliasing).

    When `all_positions=False` (default, KV-cached autoregressive decode), only `hidden[:, -1, :]`
    is perturbed. When `all_positions=True` (teacher-forced full-sequence passes such as
    perplexity evaluation), each layer hook is reset once per forward pass and stepped strictly
    causally across `t = 0..T-1` so positions `0..T-2` used by causal shifted loss are perturbed
    (assumes `batch_size == 1`).
    """
    import torch

    telemetry: list[dict[str, float]] = []
    handles = []

    def _make_fn(layer_hook: JDNACorticalHook):
        def _hook_fn(_module: Any, _inp: Any, output: Any) -> Any:
            if layer_hook.cfg.alpha_l == 0.0:
                return output
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if int(hidden.shape[0]) != 1:
                raise ValueError(f"attach_hf_cortical_hooks requires batch_size == 1, got {int(hidden.shape[0])}")
            if not all_positions or hidden.shape[1] <= 1:
                last_h = hidden[:, -1, :].detach().float().cpu().numpy()[0]
                delta_np, diag = layer_hook.step_numpy(last_h)
                telemetry.append(diag)
                delta_t = torch.from_numpy(delta_np).to(device=hidden.device, dtype=hidden.dtype)
                hidden_out = hidden.clone()
                hidden_out[:, -1, :] = hidden_out[:, -1, :] + delta_t
                return (hidden_out,) + output[1:] if is_tuple else hidden_out

            layer_hook.reset_state()
            hidden_out = hidden.clone()
            seq_len = int(hidden.shape[1])
            for t in range(seq_len):
                h_t = hidden[0, t, :].detach().float().cpu().numpy()
                delta_np, diag = layer_hook.step_numpy(h_t)
                telemetry.append(diag)
                delta_t = torch.from_numpy(delta_np).to(device=hidden.device, dtype=hidden.dtype)
                hidden_out[0, t, :] = hidden_out[0, t, :] + delta_t
            return (hidden_out,) + output[1:] if is_tuple else hidden_out
        return _hook_fn

    layers = model.model.layers
    for idx, lh in hooks_by_layer.items():
        handles.append(layers[idx].register_forward_hook(_make_fn(lh)))
    try:
        yield telemetry
    finally:
        for h in handles:
            h.remove()


def generate_greedy_with_telemetry(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    hook: JDNACorticalHook | None = None,
    hooks_by_layer: dict[int, JDNACorticalHook] | None = None,
    bridge: CrossLayerCorticalBridge | None = None,
    reset_hooks: bool = True,
    layer_indices: tuple[int, ...] = (13, 27),
    max_new_tokens: int = 256,
) -> tuple[str, dict[str, float]]:
    """Manual KV-cached greedy decoder emitting strictly causal per-token entropy & cortical telemetry."""
    import torch

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = enc["input_ids"]
    eos_id = tokenizer.eos_token_id

    active_hooks: dict[int, JDNACorticalHook] = {}
    if bridge is not None:
        active_hooks = {bridge.mid_layer: bridge.mid_hook, bridge.hi_layer: bridge.hi_hook}
        if reset_hooks:
            bridge.reset_state()
        else:
            bridge.reset_episode_buffers()
        for lh in active_hooks.values():
            lh._last_entropy = 0.0  # type: ignore[attr-defined]
    else:
        if hooks_by_layer is not None:
            active_hooks = dict(hooks_by_layer)
        elif hook is not None:
            active_hooks = {idx: hook for idx in layer_indices}

        seen_ids: set[int] = set()
        for lh in active_hooks.values():
            if id(lh) not in seen_ids:
                if reset_hooks:
                    lh.reset_state()
                lh._last_entropy = 0.0  # type: ignore[attr-defined]
                seen_ids.add(id(lh))

    entropies: list[float] = []
    margins: list[float] = []
    surprises: list[float] = []
    pred_surprises: list[float] = []
    xl_surprises: list[float] = []
    xl_mid_toks: list[float] = []
    writes: list[float] = []
    rel_norms: list[float] = []
    sp_ins: list[float] = []
    coincs: list[float] = []
    gen_ids: list[int] = []
    tok_strs: list[str] = []

    def _run_prefill_and_decode() -> None:
        nonlocal input_ids
        past = None
        next_in = input_ids
        for _step in range(max_new_tokens):
            with torch.no_grad():
                out = model(input_ids=next_in, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            logp = torch.log_softmax(logits, dim=-1)
            ent = float((-(probs * logp).sum()).item())
            top2 = torch.topk(probs, k=2).values
            margin = float((top2[0] - top2[1]).item())
            tok_id = int(torch.argmax(logits).item())
            entropies.append(ent)
            margins.append(margin)
            for lh in active_hooks.values():
                lh._last_entropy = ent  # type: ignore[attr-defined]
            gen_ids.append(tok_id)
            tok_strs.append(tokenizer.decode([tok_id], skip_special_tokens=False))
            if eos_id is not None and tok_id == int(eos_id):
                break
            next_in = torch.tensor([[tok_id]], dtype=input_ids.dtype, device=model.device)

    if not active_hooks:
        _run_prefill_and_decode()
    else:
        handles = []

        def _make_fn(layer_idx: int, layer_hook: JDNACorticalHook):
            def _step_one(h_np: np.ndarray, ent_val: float) -> tuple[np.ndarray, dict[str, float]]:
                if bridge is not None:
                    if layer_idx == bridge.mid_layer:
                        d_np, d_diag = bridge.step_mid_numpy(h_np, entropy_t=ent_val)
                        xl_mid_toks.append(float(d_diag.get("xl_surprise", 0.0)))
                        return d_np, d_diag
                    return bridge.step_hi_numpy(h_np, entropy_t=ent_val)
                return layer_hook.step_numpy(h_np, entropy_t=ent_val)

            def _fn(_mod: Any, _inp: Any, output: Any) -> Any:
                is_tuple = isinstance(output, tuple)
                hidden = output[0] if is_tuple else output
                ent_in = float(getattr(layer_hook, "_last_entropy", 0.0))
                if (layer_hook.cfg.enable_online_pout or bridge is not None) and int(hidden.shape[1]) > 1:
                    if int(hidden.shape[0]) != 1:
                        raise ValueError(f"generate_greedy_with_telemetry requires batch_size == 1, got {int(hidden.shape[0])}")
                    if layer_hook.cfg.alpha_l == 0.0 and bridge is None:
                        return output
                    hidden_out = hidden.clone() if layer_hook.cfg.alpha_l > 0.0 else None
                    for t_idx in range(int(hidden.shape[1])):
                        h_tok = hidden[0, t_idx, :].detach().float().cpu().numpy()
                        delta_np, diag = _step_one(h_tok, ent_in)
                        surprises.append(diag["surprise"])
                        pred_surprises.append(diag.get("pred_surprise", 0.0))
                        if "xl_surprise" in diag:
                            xl_surprises.append(float(diag["xl_surprise"]))
                        writes.append(diag["active_write"])
                        rel_norms.append(diag["rel_delta_norm"])
                        sp_ins.append(diag.get("mean_sp_in", 0.0))
                        coincs.append(diag.get("stdp_coinc", 0.0))
                        if hidden_out is not None:
                            delta_t = torch.from_numpy(delta_np).to(device=hidden.device, dtype=hidden.dtype)
                            hidden_out[0, t_idx, :] = hidden_out[0, t_idx, :] + delta_t
                    if hidden_out is None:
                        return output
                    return (hidden_out,) + output[1:] if is_tuple else hidden_out
                last_h = hidden[:, -1, :].detach().float().cpu().numpy()[0]
                delta_np, diag = _step_one(last_h, ent_in)
                surprises.append(diag["surprise"])
                pred_surprises.append(diag.get("pred_surprise", 0.0))
                if "xl_surprise" in diag:
                    xl_surprises.append(float(diag["xl_surprise"]))
                writes.append(diag["active_write"])
                rel_norms.append(diag["rel_delta_norm"])
                sp_ins.append(diag.get("mean_sp_in", 0.0))
                coincs.append(diag.get("stdp_coinc", 0.0))
                if layer_hook.cfg.alpha_l == 0.0:
                    return output
                delta_t = torch.from_numpy(delta_np).to(device=hidden.device, dtype=hidden.dtype)
                hidden_out = hidden.clone()
                hidden_out[:, -1, :] = hidden_out[:, -1, :] + delta_t
                return (hidden_out,) + output[1:] if is_tuple else hidden_out
            return _fn

        for idx, lh in active_hooks.items():
            handles.append(model.model.layers[idx].register_forward_hook(_make_fn(idx, lh)))
        try:
            _run_prefill_and_decode()
        finally:
            for h in handles:
                h.remove()

    decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
    # Causal answer-span slice: tokens on first line after `:`, else first 8 tokens.
    span_idx: list[int] = []
    after_colon = False
    for i, ts in enumerate(tok_strs):
        if after_colon:
            if "\n" in ts:
                break
            span_idx.append(i)
        elif ":" in ts:
            after_colon = True
    if not span_idx:
        span_idx = list(range(min(8, len(entropies))))

    ans_ent = float(np.mean([entropies[i] for i in span_idx])) if span_idx else 0.0
    ans_min_m = float(np.min([margins[i] for i in span_idx])) if span_idx else 0.0
    onset_e = float(np.mean(entropies[:8])) if entropies else 0.0
    # Align generated-token xl_surprise from the tail of xl_mid_toks (prefill occupies the prefix).
    n_gen = len(gen_ids)
    gen_xl = xl_mid_toks[-n_gen:] if (n_gen > 0 and len(xl_mid_toks) >= n_gen) else xl_mid_toks
    ans_xl = float(np.mean([gen_xl[i] for i in span_idx if i < len(gen_xl)])) if (span_idx and gen_xl) else 0.0
    # Compute early/late convergence from decode-only interleaved gen_xl (not prefill where y_hi_prev == 0).
    xl_src = gen_xl if gen_xl else xl_mid_toks
    k_xl = max(1, min(4, len(xl_src) // 4)) if xl_src else 0
    xl_early = float(np.mean(xl_src[:k_xl])) if k_xl > 0 else 0.0
    xl_late = float(np.mean(xl_src[-k_xl:])) if k_xl > 0 else 0.0
    tel = {
        "n_gen_tokens": float(len(gen_ids)),
        "n_answer_span_tokens": float(len(span_idx)),
        "mean_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "max_entropy": float(np.max(entropies)) if entropies else 0.0,
        "onset_entropy": onset_e,
        "answer_span_entropy": ans_ent,
        "answer_span_min_margin": ans_min_m,
        "min_margin": float(np.min(margins)) if margins else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "mean_surprise": float(np.mean(surprises)) if surprises else 0.0,
        "max_surprise": float(np.max(surprises)) if surprises else 0.0,
        "mean_pred_surprise": float(np.mean(pred_surprises)) if pred_surprises else 0.0,
        "max_pred_surprise": float(np.max(pred_surprises)) if pred_surprises else 0.0,
        "mean_xl_surprise": float(np.mean(xl_surprises)) if xl_surprises else 0.0,
        "mean_gen_xl_surprise": float(np.mean(gen_xl)) if gen_xl else 0.0,
        "max_xl_surprise": float(np.max(xl_surprises)) if xl_surprises else 0.0,
        "answer_span_xl_surprise": ans_xl,
        "xl_fb_err_early": xl_early,
        "xl_fb_err_late": xl_late,
        "mean_active_write": float(np.mean(writes)) if writes else 0.0,
        "mean_rel_delta_norm": float(np.mean(rel_norms)) if rel_norms else 0.0,
        "mean_sp_in": float(np.mean(sp_ins)) if sp_ins else 0.0,
        "mean_stdp_coinc": float(np.mean(coincs)) if coincs else 0.0,
    }
    return decoded, tel


def generate_greedy_with_diag_bridges(
    model: Any,
    tokenizer: Any,
    prompt: str,
    diag_bridges: dict[str, CrossLayerCorticalBridge],
    *,
    max_new_tokens: int = 64,
) -> tuple[str, dict[str, float], dict[str, dict[str, float]]]:
    """Single-pass greedy decode with multiple zero-harm (`alpha_l == 0.0`) diagnostic bridges.

    Strictly asserts zero perturbation on every bridge so outputs are bit-identical to bare B0,
    while recording per-bridge decode-only `gen_xl`, `answer_span_xl_surprise`, `xl_fb_err_early`,
    and `xl_fb_err_late` simultaneously.
    """
    import torch

    for name, br in diag_bridges.items():
        if br.mid_hook.cfg.alpha_l != 0.0 or br.hi_hook.cfg.alpha_l != 0.0:
            raise ValueError(f"Diagnostic bridge {name!r} must have alpha_l == 0.0 for exact zero-harm")
        br.reset_state()
        br.mid_hook._last_entropy = 0.0  # type: ignore[attr-defined]
        br.hi_hook._last_entropy = 0.0  # type: ignore[attr-defined]

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = enc["input_ids"]
    eos_id = tokenizer.eos_token_id

    entropies: list[float] = []
    margins: list[float] = []
    gen_ids: list[int] = []
    tok_strs: list[str] = []
    mid_logs: dict[str, list[float]] = {name: [] for name in diag_bridges}
    mid_x_logs: dict[str, list[np.ndarray]] = {name: [] for name in diag_bridges}

    handles = []
    for name, br in diag_bridges.items():
        def _make_mid(b_name: str, b_obj: CrossLayerCorticalBridge):
            def _fn(_mod: Any, _inp: Any, output: Any) -> Any:
                hidden = output[0] if isinstance(output, tuple) else output
                ent_in = float(getattr(b_obj.mid_hook, "_last_entropy", 0.0))
                if int(hidden.shape[1]) > 1:
                    if int(hidden.shape[0]) != 1:
                        raise ValueError("generate_greedy_with_diag_bridges requires batch_size == 1")
                    for t_idx in range(int(hidden.shape[1])):
                        h_tok = hidden[0, t_idx, :].detach().float().cpu().numpy()
                        _, diag = b_obj.step_mid_numpy(h_tok, entropy_t=ent_in)
                        mid_logs[b_name].append(float(diag["xl_surprise"]))
                        mid_x_logs[b_name].append(b_obj.mid_hook._last_x_scaled.copy())
                else:
                    last_h = hidden[:, -1, :].detach().float().cpu().numpy()[0]
                    _, diag = b_obj.step_mid_numpy(last_h, entropy_t=ent_in)
                    mid_logs[b_name].append(float(diag["xl_surprise"]))
                    mid_x_logs[b_name].append(b_obj.mid_hook._last_x_scaled.copy())
                return output
            return _fn

        def _make_hi(b_obj: CrossLayerCorticalBridge):
            def _fn(_mod: Any, _inp: Any, output: Any) -> Any:
                hidden = output[0] if isinstance(output, tuple) else output
                ent_in = float(getattr(b_obj.hi_hook, "_last_entropy", 0.0))
                if int(hidden.shape[1]) > 1:
                    for t_idx in range(int(hidden.shape[1])):
                        h_tok = hidden[0, t_idx, :].detach().float().cpu().numpy()
                        b_obj.step_hi_numpy(h_tok, entropy_t=ent_in)
                else:
                    last_h = hidden[:, -1, :].detach().float().cpu().numpy()[0]
                    b_obj.step_hi_numpy(last_h, entropy_t=ent_in)
                return output
            return _fn

        handles.append(model.model.layers[br.mid_layer].register_forward_hook(_make_mid(name, br)))
        handles.append(model.model.layers[br.hi_layer].register_forward_hook(_make_hi(br)))

    try:
        past = None
        next_in = input_ids
        for _step in range(max_new_tokens):
            with torch.no_grad():
                out = model(input_ids=next_in, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            logp = torch.log_softmax(logits, dim=-1)
            ent = float((-(probs * logp).sum()).item())
            top2 = torch.topk(probs, k=2).values
            margin = float((top2[0] - top2[1]).item())
            tok_id = int(torch.argmax(logits).item())
            entropies.append(ent)
            margins.append(margin)
            for br in diag_bridges.values():
                br.mid_hook._last_entropy = ent  # type: ignore[attr-defined]
                br.hi_hook._last_entropy = ent  # type: ignore[attr-defined]
            gen_ids.append(tok_id)
            tok_strs.append(tokenizer.decode([tok_id], skip_special_tokens=False))
            if eos_id is not None and tok_id == int(eos_id):
                break
            next_in = torch.tensor([[tok_id]], dtype=input_ids.dtype, device=model.device)
    finally:
        for h in handles:
            h.remove()

    decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
    span_idx: list[int] = []
    after_colon = False
    for i, ts in enumerate(tok_strs):
        if after_colon:
            if "\n" in ts:
                break
            span_idx.append(i)
        elif ":" in ts:
            after_colon = True
    if not span_idx:
        span_idx = list(range(min(8, len(entropies))))

    n_gen = len(gen_ids)
    base_tel = {
        "n_gen_tokens": float(n_gen),
        "n_answer_span_tokens": float(len(span_idx)),
        "mean_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "answer_span_entropy": float(np.mean([entropies[i] for i in span_idx])) if span_idx else 0.0,
        "answer_span_min_margin": float(np.min([margins[i] for i in span_idx])) if span_idx else 0.0,
    }
    br_tels: dict[str, dict[str, float]] = {}
    for name, log in mid_logs.items():
        gen_xl = log[-n_gen:] if (n_gen > 0 and len(log) >= n_gen) else log
        ans_xl = float(np.mean([gen_xl[i] for i in span_idx if i < len(gen_xl)])) if (span_idx and gen_xl) else 0.0
        k_xl = max(1, min(4, len(gen_xl) // 4)) if gen_xl else 0
        x_log = mid_x_logs[name]
        gen_x = x_log[-n_gen:] if (n_gen > 0 and len(x_log) >= n_gen) else x_log
        span_xs = [gen_x[i] for i in span_idx if i < len(gen_x)]
        mean_x = np.mean(span_xs, axis=0).astype(np.float32) if span_xs else np.zeros((diag_bridges[name].mid_hook.cfg.rank_r,), dtype=np.float32)
        br_tels[name] = {
            "mean_gen_xl_surprise": float(np.mean(gen_xl)) if gen_xl else 0.0,
            "answer_span_xl_surprise": ans_xl,
            "xl_fb_err_early": float(np.mean(gen_xl[:k_xl])) if k_xl > 0 else 0.0,
            "xl_fb_err_late": float(np.mean(gen_xl[-k_xl:])) if k_xl > 0 else 0.0,
            "answer_span_x_proj": [float(v) for v in mean_x],
        }
    return decoded, base_tel, br_tels


def two_phase_deliberative_decode(
    model: Any,
    tokenizer: Any,
    base_prompt: str,
    *,
    hooks_by_layer: dict[int, JDNACorticalHook] | None = None,
    plan_tokens: int = 128,
    exec_tokens: int = 128,
) -> tuple[str, dict[str, float]]:
    """Domain-general two-phase working-memory decode: (1) order & base plan -> (2) isolated execution."""
    plan_prompt = (
        "Step 1 (Plan ONLY, do not answer yet): List the starting values and the strict prerequisite "
        "order of items to evaluate (ignore unrelated distractors). Keep it concise.\n\n"
        f"{base_prompt}"
    )
    plan_txt, _ = generate_greedy_with_telemetry(
        model, tokenizer, plan_prompt, hooks_by_layer=hooks_by_layer, max_new_tokens=plan_tokens,
    )
    exec_prompt = (
        "Step 2 (Execute): Using your ordered plan below, compute each item strictly in order and "
        "output ONLY the exact requested final lines (no prose, no extra tags).\n\n"
        f"Plan:\n{plan_txt}\n\n"
        f"Original request:\n{base_prompt}"
    )
    return generate_greedy_with_telemetry(
        model, tokenizer, exec_prompt, hooks_by_layer=hooks_by_layer, max_new_tokens=exec_tokens,
    )


def single_pass_deliberative_decode(
    model: Any,
    tokenizer: Any,
    base_prompt: str,
    *,
    hooks_by_layer: dict[int, JDNACorticalHook] | None = None,
    bridge: CrossLayerCorticalBridge | None = None,
    reset_hooks: bool = True,
    max_new_tokens: int = 256,
) -> tuple[str, dict[str, float]]:
    """Domain-general single-pass System-2 working-memory decode.

    Uses a crisp 1-sentence instruction combining prerequisite ordering with
    clean final integer formatting (avoiding context-fragmentation errors from
    two-phase Plan -> Execute splitting and verbose multi-bullet bloat).
    """
    delib_prompt = (
        "Carefully verify every prerequisite and dependency in strict topological order starting "
        "from base items with no prerequisites (ignore unrelated distractors/tags), then output "
        "ONLY the clean evaluated final requested integer lines (no prose, no extra tags, no code fences).\n\n"
        f"{base_prompt}"
    )
    return generate_greedy_with_telemetry(
        model,
        tokenizer,
        delib_prompt,
        hooks_by_layer=hooks_by_layer,
        bridge=bridge,
        reset_hooks=reset_hooks,
        max_new_tokens=max_new_tokens,
    )


def evaluate_arm_on_dev_suites(
    model: Any,
    tokenizer: Any,
    arm_name: str,
    suite_b: list[dict[str, Any]],
    suite_c: list[dict[str, Any]],
    suite_d: list[dict[str, Any]],
    *,
    prompt_fn: Any,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    from .llm_suites import score_suite_b, score_suite_c, score_suite_d

    out_b = [_generate_greedy(model, tokenizer, prompt_fn(it), max_new_tokens=max_new_tokens) for it in suite_b]
    out_c = [_generate_greedy(model, tokenizer, prompt_fn(it), max_new_tokens=max_new_tokens) for it in suite_c]
    out_d = [_generate_greedy(model, tokenizer, prompt_fn(it), max_new_tokens=max_new_tokens) for it in suite_d]
    return {
        "arm": arm_name,
        "suite_b": score_suite_b(suite_b, out_b),
        "suite_c": score_suite_c(suite_c, out_c),
        "suite_d": score_suite_d(suite_d, out_d),
    }
