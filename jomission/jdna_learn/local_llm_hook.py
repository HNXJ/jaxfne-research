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
    fast_homeo_alpha: float = 0.25
    stp_u: float = 0.12
    stp_rec: float = 0.08
    lambda_fast: float = 0.96
    kappa_12: float = 0.06
    kappa_23: float = 0.03
    pr_silence_thresh: float = 0.15
    pr_silence_slope: float = 8.0
    seed: int = 12018


class JDNACorticalHook:
    """Pure-NumPy zero-backprop 4-timescale HDP/PR residual hook backed by a < 2 KB JDNA genome."""

    def __init__(self, cfg: CorticalHookConfig) -> None:
        self.cfg = cfg
        self.genome = canonical_genome(3, 6, 18000, seed=cfg.seed, name="jdna_learn_llm_hook_v1", rank_r=cfg.rank_r)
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

    def enable_probe_readout(self, scale: float = 0.05) -> None:
        """Install deterministic non-zero p_out solely for Theorem 1 non-triviality checks."""
        rng = np.random.default_rng(self.cfg.seed + 909)
        self.p_out = rng.normal(0.0, scale / np.sqrt(float(self.cfg.rank_r)), size=(self.cfg.rank_r, self.cfg.d_model)).astype(np.float32)

    def step_numpy(self, h_t: np.ndarray, entropy_t: float = 0.0) -> tuple[np.ndarray, dict[str, float]]:
        """Shared dual-host hook step: ``(h_t, entropy_t) -> (delta_h_t, diag)``."""
        h_vec = np.asarray(h_t, dtype=np.float32)
        if self.cfg.alpha_l == 0.0:
            return np.zeros_like(h_vec), {"active_write": 0.0, "rel_delta_norm": 0.0, "surprise": 0.0}

        x = h_vec @ self.p_in  # (r,)
        rms = float(np.sqrt(np.mean(x * x) + 1e-8))
        ha = self.cfg.fast_homeo_alpha
        self.h_norm = (1.0 - ha) * self.h_norm + ha * rms
        x_scaled = x / max(self.h_norm, 0.35)

        x_res = x_scaled - self.x_pred
        res_norm = float(np.tanh(np.sqrt(np.mean(x_res * x_res) + 1e-8)))
        surprise = max(res_norm, float(np.tanh(max(0.0, entropy_t))))
        active_write = float(1.0 / (1.0 + np.exp(-self.cfg.pr_silence_slope * (surprise - self.cfg.pr_silence_thresh))))

        # Level 1: STP depletion
        self.stp_x = np.clip(
            self.stp_x + self.cfg.stp_rec * (1.0 - self.stp_x) - self.cfg.stp_u * self.stp_x * np.abs(x_scaled),
            0.25,
            1.0,
        )
        x_eff = x_scaled * (0.65 + 0.35 * self.stp_x)
        # Level 2 & 4: self-supervised predictive residual Hebbian update + Benna-Fusi cascade
        dw = (0.04 * active_write / (float(np.sum(x_eff * x_eff)) + 0.25)) * np.outer(x_res, x_eff)
        wf_next = self.cfg.lambda_fast * (self.w_fast + dw) + self.cfg.kappa_12 * (self.z_mid - self.w_fast)
        zm_next = self.z_mid + self.cfg.kappa_12 * (self.w_fast - self.z_mid) + self.cfg.kappa_23 * (self.z_slow - self.z_mid)
        zs_next = self.z_slow + self.cfg.kappa_23 * (self.z_mid - self.z_slow)
        self.w_fast = np.clip(wf_next, -2.5, 2.5)
        self.z_mid = np.clip(zm_next, -2.5, 2.5)
        self.z_slow = np.clip(zs_next, -2.5, 2.5)
        self.x_pred = 0.80 * self.x_pred + 0.20 * x_scaled

        y_lat = (self.w_fast + self.g_slow * self.z_slow) @ x_eff + x_res
        delta_h = self.cfg.alpha_l * (y_lat @ self.p_out)

        # Hard Theorem 1 relative-norm bound
        h_norm_full = float(np.linalg.norm(h_vec)) + 1e-6
        d_norm = float(np.linalg.norm(delta_h))
        max_d = self.cfg.eps_max * h_norm_full
        if d_norm > max_d:
            delta_h = delta_h * (max_d / d_norm)
            d_norm = max_d
        return delta_h.astype(np.float32), {
            "active_write": active_write,
            "rel_delta_norm": float(d_norm / h_norm_full),
            "surprise": surprise,
        }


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
