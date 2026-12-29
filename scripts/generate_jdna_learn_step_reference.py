"""Generate the cross-host float32 `step_numpy` reference sequence & `d_model=5120` CPU benchmark.

Produces `results/jdna_learn_step_numpy_ref_v1.json` for dual-host adapter parity testing:
1. Runs one deterministic 6-token forward pass of public `Qwen/Qwen2.5-1.5B-Instruct`
   (rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, CPU float32) on a clean technical sentence
   to extract real layer-13 hidden states `h_t` (shape `[6, 1536]`) and causal token entropies
   `entropy_t` (shape `[6]`).
2. Steps `JDNACorticalHook` (`alpha_l=0.02, probe_scale=0.02, seed=12018, n_substeps=20`)
   and records exact non-zero float32 `delta_h` and `diag` per token, plus verifies exact `0.0`
   zero-harm when `alpha_l=0.0`.
3. Benchmarks `JDNACorticalHook.step_numpy` wall-clock latency at `d_model = 5120`
   (`rank_r=16`, single-thread BLAS) across `(spiking, n_substeps=20)`, `(spiking, n_substeps=1)`,
   and `(rate, n_substeps=20)`.

Zero access to `VAL`, `SEAL_TEST`, `JDNA_LEARN_CONF_SEEDS_8`, or empirical omission data.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_jdna_learn_without_jaxfne() -> None:
    try:
        import jaxfne  # noqa: F401
        return
    except ImportError:
        pass
    pkg_dir = REPO_ROOT / "jomission" / "jdna_learn"
    if "jomission" not in sys.modules:
        m_root = types.ModuleType("jomission")
        m_root.__path__ = [str(REPO_ROOT / "jomission")]
        sys.modules["jomission"] = m_root
    if "jomission.jdna_learn" not in sys.modules:
        m_sub = types.ModuleType("jomission.jdna_learn")
        m_sub.__path__ = [str(pkg_dir)]
        sys.modules["jomission.jdna_learn"] = m_sub
    for mod_name in ("codec", "llm_suites", "local_llm_hook"):
        full = f"jomission.jdna_learn.{mod_name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{mod_name}.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)


_load_jdna_learn_without_jaxfne()

from jomission.jdna_learn.local_llm_hook import (  # noqa: E402
    CorticalHookConfig,
    JDNACorticalHook,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROMPT_TEXT = "Modular software isolates independent state."
LAYER_INDEX = 13
N_TOKENS = 6


def _git_sha() -> str:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _benchmark_step(
    *,
    d_model: int,
    rank_r: int,
    mode: str,
    n_substeps: int,
    n_warmup: int = 5,
    n_steps: int = 50,
    seed: int = 12018,
) -> dict[str, Any]:
    hook = JDNACorticalHook(
        CorticalHookConfig(
            d_model=d_model,
            rank_r=rank_r,
            alpha_l=0.02,
            eps_max=0.05,
            mode=mode,
            enable_pr_feedback=True,
            enable_cascade=True,
            n_substeps=n_substeps,
            seed=seed,
        )
    )
    hook.enable_probe_readout(scale=0.02)
    hook.reset_state()
    rng = np.random.default_rng(seed + 99)
    xs = [rng.normal(0.0, 1.0, size=(d_model,)).astype(np.float32) for _ in range(n_warmup + n_steps)]
    ents = [float(0.1 + 0.05 * (i % 7)) for i in range(n_warmup + n_steps)]

    for i in range(n_warmup):
        hook.step_numpy(xs[i], entropy_t=ents[i])

    lat_ms: list[float] = []
    max_abs = 0.0
    for i in range(n_warmup, n_warmup + n_steps):
        t_start = time.perf_counter()
        dh, _ = hook.step_numpy(xs[i], entropy_t=ents[i])
        lat_ms.append((time.perf_counter() - t_start) * 1000.0)
        max_abs = max(max_abs, float(np.max(np.abs(dh))))

    arr = np.asarray(lat_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "d_model": int(d_model),
        "rank_r": int(rank_r),
        "mode": mode,
        "n_substeps": int(n_substeps),
        "n_warmup": int(n_warmup),
        "n_steps": int(n_steps),
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "tokens_per_sec": round(float(1000.0 / max(1e-9, mean_ms)), 2),
        "max_abs_delta_h": max_abs,
    }


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32)
    model.eval()

    enc = tokenizer(PROMPT_TEXT, return_tensors="pt")
    token_ids = [int(x) for x in enc["input_ids"][0].tolist()][:N_TOKENS]
    input_ids = torch.tensor([token_ids], dtype=torch.long)

    captured: list[np.ndarray] = []

    def _cap(_mod: Any, _inp: Any, output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[0].detach().float().cpu().numpy().astype(np.float32))
        return output

    handle = model.model.layers[LAYER_INDEX].register_forward_hook(_cap)
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids)
    finally:
        handle.remove()

    h_seq = captured[0]  # (T, d_model)
    logits = out.logits[0].detach().float()
    probs = torch.softmax(logits, dim=-1)
    logp = torch.log_softmax(logits, dim=-1)
    ent_seq = (-(probs * logp).sum(dim=-1)).cpu().numpy().astype(np.float32)

    cfg_kwargs = {
        "d_model": int(h_seq.shape[1]),
        "rank_r": 16,
        "alpha_l": 0.02,
        "eps_max": 0.05,
        "mode": "spiking",
        "enable_pr_feedback": True,
        "enable_cascade": True,
        "n_substeps": 20,
        "seed": 12018,
    }
    probe_scale = 0.02

    # Non-zero reference sequence
    hook_ref = JDNACorticalHook(CorticalHookConfig(**cfg_kwargs))
    hook_ref.enable_probe_readout(scale=probe_scale)
    hook_ref.reset_state()

    delta_h_list: list[list[float]] = []
    diags_list: list[dict[str, float]] = []
    max_abs_delta = 0.0
    for t in range(h_seq.shape[0]):
        dh, diag = hook_ref.step_numpy(h_seq[t], entropy_t=float(ent_seq[t]))
        dh32 = np.asarray(dh, dtype=np.float32)
        max_abs_delta = max(max_abs_delta, float(np.max(np.abs(dh32))))
        delta_h_list.append([float(v) for v in dh32.tolist()])
        diags_list.append({k: float(v) for k, v in diag.items()})

    # Exact zero-harm verification (alpha_l = 0.0)
    cfg_zero = dict(cfg_kwargs)
    cfg_zero["alpha_l"] = 0.0
    hook_zero = JDNACorticalHook(CorticalHookConfig(**cfg_zero))
    hook_zero.enable_probe_readout(scale=probe_scale)
    hook_zero.reset_state()
    zero_harm_max = 0.0
    for t in range(h_seq.shape[0]):
        dhz, _ = hook_zero.step_numpy(h_seq[t], entropy_t=float(ent_seq[t]))
        zero_harm_max = max(zero_harm_max, float(np.max(np.abs(dhz))))

    # Free model memory before benchmark
    del model

    benches = {
        "spiking_20sub": _benchmark_step(d_model=5120, rank_r=16, mode="spiking", n_substeps=20),
        "spiking_1sub": _benchmark_step(d_model=5120, rank_r=16, mode="spiking", n_substeps=1),
        "rate_20sub": _benchmark_step(d_model=5120, rank_r=16, mode="rate", n_substeps=20),
    }

    receipt = {
        "schema": "jomission.jdna_learn.step_numpy_ref.v1",
        "git_sha": _git_sha(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "prompt_text": PROMPT_TEXT,
        "token_ids": token_ids,
        "layer_index": LAYER_INDEX,
        "dtype": "float32",
        "config": cfg_kwargs,
        "probe_scale": probe_scale,
        "genome_bytes": int(hook_ref.genome.genome_bytes()),
        "zero_harm_max_abs_diff": zero_harm_max,
        "max_abs_delta_h": max_abs_delta,
        "nonzero_delta_h": bool(max_abs_delta > 0.0),
        "h_t": [[float(v) for v in row.tolist()] for row in h_seq],
        "entropy_t": [float(v) for v in ent_seq.tolist()],
        "delta_h": delta_h_list,
        "diag": diags_list,
        "d_model_5120_bench": benches,
        "seal_test_accessed": False,
        "conf_seeds_accessed": False,
        "empirical_omission_data_accessed": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = REPO_ROOT / "results" / "jdna_learn_step_numpy_ref_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (T={len(token_ids)}, d={h_seq.shape[1]}, max_abs_dh={max_abs_delta:.6f}, zero_harm={zero_harm_max})")
    for k, b in benches.items():
        print(f"  d=5120 {k:14s}: mean={b['mean_ms']:.3f}ms median={b['median_ms']:.3f}ms p95={b['p95_ms']:.3f}ms ({b['tokens_per_sec']:.1f} tok/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
