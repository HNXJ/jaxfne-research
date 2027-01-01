"""Verdict of stage 1. Limits: ../SPEC_1.md. Usage: python verdict.py FOLDER --out OUT.json"""

import argparse
import json
from pathlib import Path

import numpy as np

from stream import FIRST, LINKS, SECOND, contrast, ratio

SEEDS, TRIALS = range(111, 123), 1200
OTHER = {"target": "source", "source": "target"}


def fit(runs: list, kind: str) -> dict:
    """Least squares of the 16 links of both streams on c * P + k * background, P from the counted transitions of the stream.

    target: P(source came before, given target), background constant.
    source: P(target comes next, given source), background = cues of the target / cues of the source.
    """
    rows, y = [], []
    for r in runs:
        n = np.array(r["count"])[np.ix_(FIRST, SECOND)]
        i, j = n.sum(1, keepdims=True), n.sum(0, keepdims=True)
        p, back = (n / j, np.ones_like(n)) if kind == "target" else (n / i, j / i)
        rows.append(np.stack([p.ravel(), back.ravel()], 1))
        y.append(np.array(r["links"])[np.ix_(FIRST, SECOND)].ravel())
    x, y = np.concatenate(rows), np.concatenate(y)
    k = np.linalg.lstsq(x, y, rcond=None)[0]
    return dict(c=float(k[0]), background=float(k[1]), R2=float(1 - ((y - x @ k) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def network(ordered: dict, permuted: dict, rule: str) -> dict:
    """Measures of one network and the limits it misses."""
    R, own, other = ratio(ordered["links"]), fit([ordered, permuted], rule), fit([ordered, permuted], OTHER[rule])
    X = {k: contrast(r["links"]) for k, r in (("ordered", ordered), ("permuted", permuted))}
    rest = contrast(ordered["rest_links"]) / X["ordered"]
    states = [r[k] for r in (ordered, permuted) for k in ("after", "rest")]
    limits = {
        "direction": R <= 0.75 if rule == "target" else R >= 2,
        "own probability": own["R2"] >= 0.9 and own["c"] > 0,
        "not the other": other["R2"] <= 0.5,
        "order": X["ordered"] - X["permuted"] >= 1.0,
        "quiet": all(s["sd"] <= 1.0 for s in states),
        "rate": all(s["E"] <= 1.5 * ordered["before"]["E"] for s in states),
        "held": 0.8 <= rest <= 1.25,
    }
    return dict(R=R, X=X, rest_over_trained=rest, own=own, other=other, sd=max(s["sd"] for s in states),
                E=max(s["E"] for s in states), missed=[k for k, ok in limits.items() if not ok])


def label(failures: int) -> str:
    return "supported" if failures == 0 else "undetermined" if failures <= 2 else "refuted"


def verdict(runs: list) -> dict:
    by = {(r["rule"], r["order"], r["seed"]): r for r in runs}
    assert len(by) == len(runs), "a run is given twice"
    out = {}
    for rule in OTHER:
        need = [(rule, o, s) for s in SEEDS for o in ("ordered", "permuted")]
        missing = [k for k in need if k not in by or by[k]["trials"] != TRIALS]
        if missing:
            out[rule] = dict(verdict="no verdict", missing=missing)
            continue
        nets = {s: network(by[rule, "ordered", s], by[rule, "permuted", s], rule) for s in SEEDS}
        failures = sum(bool(n["missed"]) for n in nets.values())
        out[rule] = dict(verdict=label(failures), failures=failures, of=len(nets), networks=nets)
    out["pair, reported only"] = {
        s: dict(R=ratio(by["pair", "ordered", s]["links"]), E=by["pair", "ordered", s]["after"]["E"], sd=by["pair", "ordered", s]["rest"]["sd"])
        for s in SEEDS if ("pair", "ordered", s) in by}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = [json.loads(f.read_text()) for f in sorted(a.folder.glob("*.json"))]
    result = verdict(runs)
    a.out.write_text(json.dumps(dict(**result, runs=runs)))
    for rule in OTHER:
        print(rule, {k: v for k, v in result[rule].items() if k != "networks"})
        for s, n in result[rule].get("networks", {}).items():
            print(f"  {s}: R {n['R']:.2f}, R2 own {n['own']['R2']:.3f} other {n['other']['R2']:.3f}, X {n['X']['ordered']:.2f} / {n['X']['permuted']:.2f},"
                  f" held {n['rest_over_trained']:.2f}, sd {n['sd']:.2f}, E {n['E']:.1f} {n['missed']}")
    print("pair", {s: {k: round(v, 2) for k, v in q.items()} for s, q in result["pair, reported only"].items()})


if __name__ == "__main__":
    assert len(LINKS) == 6
    main()
