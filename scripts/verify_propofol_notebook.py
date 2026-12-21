#!/usr/bin/env python3
"""Verify propofol workflow notebooks execute end-to-end cleanly.

Runs every code cell sequentially inside a SINGLE shared namespace from an isolated
temporary working directory (clean-CWD test) to prove zero hidden state dependencies.

Usage:
    python scripts/verify_propofol_notebook.py          # rapid receipt-inspection notebook
    python scripts/verify_propofol_notebook.py --full   # BOTH rapid and full reproduction notebooks
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAPID_NB_PATH = REPO_ROOT / "notebooks" / "propofol_multiscale_workflow.ipynb"
FULL_NB_PATH = REPO_ROOT / "notebooks" / "propofol_full_reproduction.ipynb"


def verify_notebook(nb_path: Path = RAPID_NB_PATH, repo_root: Path = REPO_ROOT) -> int:
    nb = json.loads(nb_path.read_text())
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    if not code_cells:
        raise RuntimeError(f"No code cells found in {nb_path}")
    ns: dict[str, object] = {"REPO_ROOT_OVERRIDE": str(repo_root)}
    orig_cwd = os.getcwd()
    try:
        with tempfile.TemporaryDirectory(prefix="nb_clean_cwd_") as tmpd:
            os.chdir(tmpd)
            for idx, cell in enumerate(code_cells, start=1):
                src = "".join(cell.get("source", []))
                exec(compile(src, f"{nb_path.name}#cell{idx}", "exec"), ns)
    finally:
        os.chdir(orig_cwd)
    return len(code_cells)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Verify both rapid and full reproduction notebooks.")
    args = ap.parse_args()
    n_rapid = verify_notebook(RAPID_NB_PATH, REPO_ROOT)
    print(f"NOTEBOOK_CLEAN_CWD_OK notebook=rapid cells={n_rapid}")
    if args.full:
        n_full = verify_notebook(FULL_NB_PATH, REPO_ROOT)
        print(f"NOTEBOOK_CLEAN_CWD_OK notebook=full cells={n_full}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
