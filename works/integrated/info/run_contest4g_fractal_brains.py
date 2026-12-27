#!/usr/bin/env python3
"""Runner for Contest 4G: gcd-aligned counts vs fine inter-region E->PV weight (v7)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.integrated.fractal_contest4g import run_contest4g_fractal_brains  # noqa: E402

OUT_JSON = ROOT / "works" / "integrated" / "data" / "jdna_contest4g_fractal_brains_v7.json"
OUT_LEDGER = ROOT / "works" / "integrated" / "data" / "contest4g_fractal_ledger.jsonl"
CKPT_DIR = Path(os.environ.get("C4G_CKPT_DIR", str(Path.home() / ".cache" / "claude-tmp" / "c4g_ckpt")))


def main() -> None:
    res = run_contest4g_fractal_brains(
        ledger_path=OUT_LEDGER,
        checkpoint_dir=CKPT_DIR,
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"CONTEST4G_DONE winner={res['winner']} "
        f"n_hidden_finalists={res['n_hidden_finalists']} "
        f"elapsed={res['elapsed_s']:.1f}s out={OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
