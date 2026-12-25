"""Answers, failure rules and report of gate G3; also arm d.

    python g3_score.py score KEY_FILE RUNS_DIR [--arm-d FILE] [--out FILE]
    PYTHONPATH=<jaxfne clone> python g3_score.py arm-d G2_DATA_DIR PACKAGES_DIR OUT_FILE

A failed answer (missing, late, invalid, or lost to a crash) scores 2. In arm b the first draft counts when the critic or the
revision fails. The token limit of a run holds for the sum of its calls (the last attempt of each role): a run over it is late, and
neither its draft nor its final answer counts; the launcher starts no further call of it. An answer is right when the true class
has strictly the highest probability. A run is "failed" when any of its calls did not end with what it owed, or when it is over the
token limit; the paired difference is given with all complete runs and without the tasks where either arm failed. Draft and final
answer of arm b are compared over the runs that did not fail; the others are listed as left out.

Calls and runs (the calls of one arm on one task) are listed. A call that has no outcome yet (in progress, or its launcher was
killed) is listed apart, its run is not scored, and ``status`` says that the pilot is incomplete. Where ``usage_complete`` is false,
the call ended without its final usage record and ``tokens`` is a lower bound. ``minutes`` is null where the time is unknown (a call
closed on a restart, unless it had written past its time limit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ANSWERS = ("none", "w_ee", "w_ei", "w_ie", "w_ii", "b_pA", "tau_i_ms")
MAX_WORDS, SUM_TOL, BOOT = 300, 1e-3, 10_000
TOKEN_LIMIT = 150_000  # input, cache writes and output of one run


def _is_number(x):
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:  # an integer beyond the range of a float
        return False


def validate(text: str) -> dict:
    """Probabilities of a valid answer; ValueError otherwise."""
    d = json.loads(text) if isinstance(text, str) else text
    if not isinstance(d, dict):
        raise ValueError("not an object")
    p, iv, ev = d.get("probabilities"), d.get("intervals"), d.get("evidence")
    if not isinstance(p, dict) or set(p) != set(ANSWERS) or not all(_is_number(v) and 0 <= v <= 1 for v in p.values()):
        raise ValueError("probabilities: exactly the seven answers, each from 0 to 1")
    if abs(sum(p.values()) - 1) > SUM_TOL:
        raise ValueError("probabilities do not add up to 1")
    if not isinstance(iv, dict) or set(iv) != set(ANSWERS[1:]) or not all(
            isinstance(v, list) and len(v) == 2 and all(map(_is_number, v)) and 0 < v[0] <= v[1] for v in iv.values()):
        raise ValueError("intervals: [low, high] with 0 < low <= high for each of the six changes")
    if not isinstance(ev, str) or len(ev.split()) > MAX_WORDS:
        raise ValueError(f"evidence: text of at most {MAX_WORDS} words")
    return {k: float(p[k]) for k in ANSWERS}


def check(answer) -> dict | None:
    try:
        return validate(answer) if answer is not None else None
    except (ValueError, RecursionError):
        return None


def brier(p: dict, truth: str) -> float:
    return float(sum((p[k] - (k == truth)) ** 2 for k in ANSWERS))


def right(p: dict, truth: str) -> bool:
    return all(p[truth] > p[k] for k in ANSWERS if k != truth)


def _last(calls: list[dict]) -> dict:
    """The attempt of each role that counts."""
    return {c["role"]: c for c in sorted(calls, key=lambda c: c["attempt"]) if c["outcome"] != "not_started"}


def over_token_limit(calls: list[dict]) -> bool:
    return sum(c.get("tokens", 0) for c in _last(calls).values()) > TOKEN_LIMIT


def outcome_of_run(calls: list[dict], arm: str) -> dict:
    """(first draft, final answer, failed) of one run from its calls; the last attempt of each role counts."""
    if over_token_limit(calls):
        return dict(draft=None, final=None, failed=True)
    last = _last(calls)
    ok = lambda role: last.get(role, {}).get("outcome") == "ok"  # noqa: E731
    draft = check(last["writer"]["answer"]) if ok("writer") else None
    if arm == "a":
        return dict(draft=draft, final=draft, failed=draft is None)
    revised = check(last["revision"]["answer"]) if draft and ok("critic") and ok("revision") else None
    return dict(draft=draft, final=revised or draft, failed=draft is None or revised is None)


def _paired(diff: dict) -> dict:
    """Mean and standard deviation of the differences, each with a percentile bootstrap interval over tasks."""
    d = np.array(list(diff.values()), float)
    out = dict(n=len(d), differences=diff, mean=None, mean_95=None, sd=None, sd_95=None)
    if len(d) >= 2:
        s = d[np.random.default_rng(71011).integers(len(d), size=(BOOT, len(d)))]
        out.update(mean=float(d.mean()), mean_95=np.percentile(s.mean(1), [2.5, 97.5]).tolist(),
                   sd=float(d.std(ddof=1)), sd_95=np.percentile(s.std(1, ddof=1), [2.5, 97.5]).tolist())
    return out


def _arm(results: dict, truth: dict) -> dict:
    scores = {t: brier(r["final"], truth[t]["answer"]) if r["final"] else 2.0 for t, r in sorted(results.items())}
    return dict(n=len(scores), right=sum(bool(r["final"]) and right(r["final"], truth[t]["answer"]) for t, r in results.items()),
                brier=float(np.mean(list(scores.values()))) if scores else None, failed=sum(r["failed"] for r in results.values()),
                scores=scores)


def digest(pilot: dict, arm: str) -> str:
    """SHA-256 of the recorded calls of one arm: ties a report to the runs directory it was made from."""
    calls = [c for c in pilot["calls"] if c["arm"] == arm]
    return hashlib.sha256(json.dumps(calls, sort_keys=True).encode()).hexdigest()


def _minutes(calls: list[dict]) -> float | None:
    seconds = [c.get("seconds") for c in calls]
    return None if None in seconds else round(sum(seconds) / 60, 2)


def _run(arm: str, task: str, calls: list[dict], finished: bool) -> dict:
    """Cost and failures of one run, over all its calls, repeats among them."""
    return dict(arm=arm, task=task, finished=finished, calls=len(calls),
                **{k: sum(c.get(k, 0) for c in calls) for k in ("tokens", "cache_read", "charged", "circuit_s")},
                over_token_limit=over_token_limit(calls), minutes=_minutes(calls),
                usage_complete=all(c.get("usage_complete") is not False for c in calls),
                repeats=sum(c["attempt"] > 1 for c in calls), failures=sum(c["outcome"] != "ok" for c in calls))


def report(truth: dict, pilot: dict, arm_d: dict | None = None) -> dict:
    """``truth``: the tasks of the key. ``pilot``: pilot.json of the launcher. Only finished runs are scored."""
    calls = [c for c in pilot["calls"] if "outcome" in c]
    unknown = [c for c in pilot["calls"] if "outcome" not in c]
    done = set(pilot["runs"]) - {f"{c['arm']}/{c['task']}" for c in unknown}
    results = {arm: {t: outcome_of_run([c for c in calls if (c["arm"], c["task"]) == (arm, t)], arm)
                     for t in truth if f"{arm}/{t}" in done} for arm in "ab"}
    arms = {arm: _arm(r, truth) for arm, r in results.items()}
    if arm_d is not None:
        arms["d"] = _arm({t: dict(final=check_probabilities(arm_d[t]), failed=False) for t in truth}, truth)
    both = sorted(set(results["a"]) & set(results["b"]))
    diff = {t: arms["b"]["scores"][t] - arms["a"]["scores"][t] for t in both}
    clean = {t: v for t, v in diff.items() if not (results["a"][t]["failed"] or results["b"][t]["failed"])}
    revised = {t: r for t, r in sorted(results["b"].items()) if not r["failed"]}
    draft, final = _arm({t: dict(r, final=r["draft"]) for t, r in revised.items()}, truth), _arm(revised, truth)
    changes = {t: final["scores"][t] - draft["scores"][t] for t in revised}
    real = [c for c in calls if c["outcome"] != "not_started"]
    of_run = {(arm, t): [c for c in real if (c["arm"], c["task"]) == (arm, t)] for arm in "ab" for t in truth}
    incomplete = [f"{arm}/{t}" for arm in "ab" for t in truth if f"{arm}/{t}" not in done]
    return dict(
        status="incomplete" if incomplete or unknown else "complete",
        calls_without_outcome=[{k: c.get(k) for k in ("arm", "task", "role", "attempt", "status")} for c in unknown],
        arm_a_sha256=digest(pilot, "a"),
        runs=[_run(arm, t, cs, f"{arm}/{t}" in done) for (arm, t), cs in of_run.items() if cs],
        constant_brier=6 / 7, arms=arms, b_minus_a=dict(all=_paired(diff), without_failed=_paired(clean)),
        draft_vs_final=dict(draft=draft, final=final, changes=changes, left_out=sorted(set(results["b"]) - set(revised))),
        incomplete=incomplete,
        calls=[{k: c.get(k) for k in ("arm", "task", "role", "attempt", "outcome", "tokens", "cache_read", "charged", "circuit_s",
                                     "killed", "usage_complete", "wrote_answer")} | dict(minutes=_minutes([c])) for c in real],
        totals=dict(tokens=sum(c.get("tokens", 0) for c in real), charged=sum(c.get("charged", 0) for c in real),
                    cache_read=sum(c.get("cache_read", 0) for c in real), repeats=sum(c["attempt"] > 1 for c in real),
                    failures=sum(c["outcome"] != "ok" for c in real),
                    usage_incomplete=sum(c.get("usage_complete") is False for c in real)))


def check_probabilities(answer) -> dict | None:
    """Arm d gives probabilities only."""
    p = answer.get("probabilities") if isinstance(answer, dict) else None
    return check(dict(probabilities=p, intervals={m: [1, 1] for m in ANSWERS[1:]}, evidence=""))


def arm_d(data, packages) -> dict:
    """The solver of the second G2 run, trained as there with the penalty that its cross-validation chose."""
    from features import pair_features
    from g2_run import REST
    from g2b_solve import K, fit, predict
    from g2_solve import check_complete, load

    names, X, y, lf, base = load(data, "train")
    check_complete("train", y, lf, base)
    keep = y < K
    alpha = json.loads((Path(__file__).parent.parent / "results" / "g2b_result.json").read_text())["alpha"]
    model = fit(alpha, X[keep], y[keep], lf[keep])
    out = {}
    for folder in sorted(Path(packages).glob("task_*")):
        got, v = pair_features(np.load(folder / "state_A.npy"), np.load(folder / "state_B.npy"), REST)
        if list(got) != list(names):
            raise SystemExit("the features of the package do not match the training data")
        out[folder.name] = dict(probabilities=dict(zip(ANSWERS, predict(model, v[None])[0].tolist())))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("score")
    s.add_argument("key", type=Path)
    s.add_argument("runs", type=Path)
    s.add_argument("--arm-d", type=Path)
    s.add_argument("--out", type=Path)
    d = sub.add_parser("arm-d")
    for name in ("data", "packages", "out"):
        d.add_argument(name, type=Path)
    a = ap.parse_args()
    if a.what == "arm-d":
        a.out.write_text(json.dumps(arm_d(a.data, a.packages), indent=1) + "\n")
        return
    key = a.key.read_bytes()
    res = dict(key_sha256=hashlib.sha256(key).hexdigest(), **report(
        json.loads(key)["tasks"], json.loads((a.runs / "pilot.json").read_text()),
        json.loads(a.arm_d.read_text()) if a.arm_d else None))
    text = json.dumps(res, indent=1) + "\n"
    if a.out:
        a.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
