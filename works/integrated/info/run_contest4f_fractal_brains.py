#!/usr/bin/env python3
"""Runner for Contest 4F: long-range E->PV feedforward inhibition on jaxfne>=0.5.19."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jaxfne  # noqa: E402
from jomission.integrated.fractal_contest4f import run_contest4f_fractal_brains  # noqa: E402

OUT_JSON = ROOT / "works" / "integrated" / "data" / "jdna_contest4f_fractal_brains_v6.json"
LEDGER_PATH = ROOT / "works" / "integrated" / "data" / "contest4f_fractal_ledger.jsonl"


def main() -> None:
    ver = str(getattr(jaxfne, "__version__", "0.0.0"))
    parts = tuple(int(t) for t in ver.split(".")[:3] if t.isdigit())
    if parts < (0, 5, 19):
        raise RuntimeError(f"Expected jaxfne>=0.5.19; got {ver}")

    print(f"Running Contest 4F on jaxfne=={ver}...", flush=True)
    ckpt_dir = Path(os.environ.get("C4F_CKPT_DIR", str(Path(tempfile.gettempdir()) / "c4f_ckpt")))
    result = run_contest4f_fractal_brains(ledger_path=LEDGER_PATH, checkpoint_dir=ckpt_dir)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"CONTEST4F_DONE winner={result['winner']} "
        f"n_public={len(result['public_results'])} "
        f"n_hidden_finalists={len(result['hidden_finalists'])} "
        f"elapsed={result['elapsed_s']:.1f}s out={OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
