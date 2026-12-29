"""Classify failure text against manifests/harness/environment_failures.json signatures."""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[2] / "manifests" / "harness" / "environment_failures.json"


@functools.lru_cache(maxsize=4)
def _load_patterns(manifest_path: Path) -> tuple[tuple[str, re.Pattern[str]], ...]:
    with open(manifest_path, encoding="utf-8") as fh:
        failures = json.load(fh)["failures"]
    return tuple(
        (f["id"], re.compile(f["match"]))
        for f in failures
        if f.get("match")
    )


def classify(text: str) -> list[str]:
    """Return ids of known environment failures whose `match` regex occurs in text."""
    return [fid for fid, pat in _load_patterns(MANIFEST) if pat.search(text)]
