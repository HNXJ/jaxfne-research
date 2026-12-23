#!/usr/bin/env python3
"""Validate and optionally synchronize summary counts in paper/_archive/jomission_lansa/CHECKLIST.md."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKLIST_PATH = ROOT / "paper" / "_archive" / "jomission_lansa" / "CHECKLIST.md"

ROW_RE = re.compile(
    r"^\| (d-\d{3}) \| ([^|]+) \| [^|]+ \| [^|]+ \| (\d+) \| (pending|done|semi-final|final) \|$",
    re.M,
)
LEDGER_RE = re.compile(r"^- (d-\d{3}) \[([^\]]+)\] .*?· disposition: (.+)$", re.M)


def _norm_disp(raw: str) -> str:
    s = raw.strip()
    for prefix in ("accepted (D6)", "fix", "Hamm decides", "rubric M3", "verify", "wait Test"):
        if s.startswith(prefix):
            return prefix
    raise ValueError(f"Unrecognized disposition: {raw!r}")


def parse_checklist(text: str) -> dict:
    rows = ROW_RE.findall(text)
    ledger = LEDGER_RE.findall(text)
    if not rows:
        raise ValueError("No table rows parsed from CHECKLIST.md")
    if len(rows) != len(ledger):
        raise ValueError(f"Table rows ({len(rows)}) != ledger entries ({len(ledger)})")

    row_ids = [r[0] for r in rows]
    ledger_ids = [l[0] for l in ledger]
    if len(set(row_ids)) != len(row_ids) or set(row_ids) != set(ledger_ids):
        raise ValueError("Table row IDs do not match ledger IDs")

    types = Counter(r[1].strip() for r in rows)
    scores = [int(r[2]) for r in rows]
    statuses = Counter(r[3] for r in rows)
    classes = Counter(l[1].strip() for l in ledger)
    disps = Counter(_norm_disp(l[2]) for l in ledger)

    n = len(rows)
    total = sum(scores)
    return {
        "n": n,
        "sum": total,
        "mean": round(total / n, 2),
        "types": types,
        "statuses": statuses,
        "classes": classes,
        "disps": disps,
    }


def render_counts_block(stats: dict) -> list[str]:
    t = stats["types"]
    c = stats["classes"]
    st = stats["statuses"]
    dp = stats["disps"]
    d6_total = c["D6-accepted"] + c["D6-accepted, E"]
    return [
        f"- Rows: {stats['n']} (paragraph {t['paragraph']}, table {t['table']}, figure {t['figure']}, caption {t['caption']}, bibliography {t['bibliography']}); d-155 and d-156 added 2026-12-04 when the E1b Methods paragraph (d-095) was split, and d-157 added 2026-12-04 for the EPH-1 Methods item.",
        f"- Class: S {c['S']} (scores 58-66; both D5 owner-held), D6-accepted {d6_total} (scores 60-68; historical provenance limitations retained without score inflation; d-080 also carries E/M5 m9 for D8), E {c['E']} (75-89; plus d-080), none {c['—']} (89).",
        f"- Status: pending {st['pending']} (2 D5 S + 50 E + 1 d-080 D6-accepted/E), done {st['done']} (100 none + 4 D6-accepted provenance-only rows: d-035, d-121, d-124, d-154), semi-final {st['semi-final']}, final {st['final']}.",
        f"- Disposition (primary): fix {dp['fix']}, rubric M3 {dp['rubric M3']}, verify {dp['verify']}, accepted (D6) {dp['accepted (D6)']}, Hamm decides {dp['Hamm decides']}, wait Test {dp['wait Test']}.",
        f"- Mean score: {stats['mean']:.2f} (table, 2026-12-05, v3; sum={stats['sum']}/{stats['n']}; unchanged under D6 finalization).",
    ]


def check_checklist_text(text: str) -> list[str]:
    errors: list[str] = []
    try:
        stats = parse_checklist(text)
    except ValueError as exc:
        return [str(exc)]

    m_sec = re.search(r"## Counts\n\n(?P<body>.*?)\Z", text, re.S)
    if not m_sec:
        return ["Missing '## Counts' section"]
    body = m_sec.group("body")

    expected = render_counts_block(stats)
    prefixes = ("- Rows:", "- Class:", "- Status:", "- Disposition (primary):", "- Mean score:")
    body_lines = body.splitlines()
    for prefix, exp_line in zip(prefixes, expected):
        actual = next((ln for ln in body_lines if ln.startswith(prefix)), None)
        if actual is None:
            errors.append(f"Missing summary line starting with {prefix!r}")
        elif actual != exp_line:
            errors.append(f"Mismatch for {prefix}:\n  expected: {exp_line}\n  actual:   {actual}")
    return errors


def sync_checklist_text(text: str) -> str:
    stats = parse_checklist(text)
    expected = render_counts_block(stats)
    prefixes = ("- Rows:", "- Class:", "- Status:", "- Disposition (primary):", "- Mean score:")
    lines = text.splitlines()
    in_counts = False
    out: list[str] = []
    idx = 0
    for ln in lines:
        if ln.strip() == "## Counts":
            in_counts = True
            out.append(ln)
            continue
        if in_counts and idx < len(prefixes) and ln.startswith(prefixes[idx]):
            out.append(expected[idx])
            idx += 1
            continue
        out.append(ln)
    if idx != len(prefixes):
        raise ValueError(f"Only replaced {idx}/{len(prefixes)} summary lines in ## Counts")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", type=Path, default=CHECKLIST_PATH)
    ap.add_argument("--sync", action="store_true", help="Rewrite ## Counts summary lines from ledger")
    args = ap.parse_args(argv)

    text = args.path.read_text(encoding="utf-8")
    if args.sync:
        updated = sync_checklist_text(text)
        args.path.write_text(updated, encoding="utf-8", newline="\n")
        text = updated

    errors = check_checklist_text(text)
    if errors:
        for e in errors:
            print(e)
        return 1
    stats = parse_checklist(text)
    print(f"CHECKLIST_CHECK_PASS: rows={stats['n']} sum={stats['sum']} mean={stats['mean']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
