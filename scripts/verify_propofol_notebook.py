#!/usr/bin/env python3
"""Verify notebooks/propofol_multiscale_workflow.ipynb executes end-to-end cleanly.

Runs every code cell sequentially inside a SINGLE shared namespace from an isolated
temporary working directory (clean-CWD test) to prove zero hidden state dependencies.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "propofol_multiscale_workflow.ipynb"


def verify_notebook(nb_path: Path = NB_PATH, repo_root: Path = REPO_ROOT) -> int:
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
    n = verify_notebook()
    print(f"NOTEBOOK_CLEAN_CWD_OK cells={n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
