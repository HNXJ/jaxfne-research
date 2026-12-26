"""OM-SPK-2: the mixed control differs only in the order of learning, and the claims need every part. No seed is run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_omission_spk2 as runner  # noqa: E402
from jomission.omission import mixed_control as mc  # noqa: E402
from jomission.omission import spiking_v1 as m  # noqa: E402
from jomission.paradigm import omission_protocol as op  # noqa: E402

P, C = op.OmissionProtocol(), m.SpikingConfig()


@pytest.mark.parametrize("seed", op.OM_SPK_2_SEEDS)
def test_only_the_order_of_learning_differs(seed: int) -> None:
    orders, rate, phase = mc.schedules(P, seed)
    b, x = orders["blocks"], orders["mixed"]
    n = phase.count("train")
    assert len(b) == len(x) == len(rate) == 1480 and n == 1280 and b[n:] == x[n:]
    assert (rate[0], rate[79], rate[80], rate[n - 1], max(rate[n:])) == (0.5, 0.5, 0.25, 0.5 / 16, 0.0)
    assert [i for i, t in enumerate(b) if t[0][3] == "O"] == [i for i, t in enumerate(x) if t[0][3] == "O"]
    for o in (b, x):
        assert [sum(t[0] == s for t in o[:n]) for s in ("AAAA", "AAAB", "AAAO")] == [544, 544, 192]
    b_fourth = np.array([t[0][3] == "B" for t in x[:n] if t[0][3] != "O"], float)
    assert abs(np.corrcoef(b_fourth[:-1], b_fourth[1:])[0, 1]) < 0.12  # the last event does not announce the next


def test_run_equals_the_om_spk_1_circuit() -> None:
    trials = [("AAAB", "AAAB"), ("AAAO", "AAAB")]
    want = m.run_trials(P, C, trials, [True, False], wiring_seed=0, arms=["force_only"])[1]
    other = [("AAAA", "AAAA"), ("AAAO", "AAAB")]
    got = mc.run(P, C, {"blocks": trials, "mixed": other}, [C.eta, 0.0], wiring_seed=0, conditions=["blocks/force_only", "mixed/force_only"])[1]
    # Single-precision rounding depends on the batch size and moves a few spikes.
    for k in ("E", "P", "W_norm", "rate_e_hz"):
        assert got[k][0] == pytest.approx(want[k][0], abs=5e-3, rel=5e-3), k
    assert abs(got["E"][1, 0] - got["E"][0, 0]).max() > 0.05  # each condition runs its own trials


def fake_seed(rng: np.random.Generator, **mean: float) -> dict:
    base = dict.fromkeys(("s_A", "s_B", "c_A", "c_B", "d_A", "d_B"), 0.0)
    return {k: {q: (mean.get(q, 0.0) if k.startswith("blocks/") and k != "blocks/no_memory" else v) + rng.normal(0, 0.01)
                for q, v in base.items()} | {"stop": []} for k in mc.CONDITIONS}


def test_claims_need_every_part() -> None:
    def verdict(edit=None, **mean: float) -> list[bool]:
        rng = np.random.default_rng(0)
        s = [fake_seed(rng, **mean) for _ in range(8)]
        for x in s:
            if edit:
                edit(x)
        full = mc.claims(s, ["AAAB", "AAAA"] * 4)
        assert set(full["blocks_minus_mixed"]) == {"force_only", "cue_and_force"}
        r = full["claims"]
        return [r["learned_context_effect"]["supported"], r["right_direction"]["supported"]]

    full = {"s_A": 0.2, "s_B": 0.2, "c_A": 0.2, "c_B": 0.2}
    assert verdict(**full) == [True, True]
    assert verdict() == [False, False]
    assert verdict(**full | {"c_A": -0.2}) == [True, False]  # the pilot's fault: B expected after AAAA
    assert verdict(**full | {"s_B": -0.2}) == [False, False]
    assert verdict(lambda x: x["mixed/force_only"].update(s_A=0.2 + x["mixed/force_only"]["s_A"]), **full) == [False, False]
    assert verdict(lambda x: x["mixed/force_only"].update(stop=["S5 push not learned"]), **full) == [False, False]
    assert verdict(lambda x: x["blocks/no_memory"].update(s_A=0.1), **full) == [False, False]


def test_sign_flip_smallest_p() -> None:
    r = mc.sign_flip(np.array([1.0, 1.1, 0.9, 1.2, 0.8, 1.0, 1.1, 0.9]))
    assert r["p"] == 2 / 256 and r["ci95"][0] > 0
    assert mc.sign_flip(np.array([1.0, -1.0] * 4))["p"] == 1.0


def test_summary_reports_direction_and_its_stop_rules() -> None:
    orders, _, phase = mc.schedules(P, 8019)
    names, n = list(mc.CONDITIONS), 1480
    out = {k: np.full((len(names), n), v) for k, v in (
        ("sat_slot4", 0.0), ("rate_e_hz", 8.0), ("rate_pv_hz", 30.0), ("err2", 0.1), ("force2", 1.0), ("err2_slot4", 0.2),
        ("force2_slot4", 0.25), ("peak_e_hz", 20.0), ("peak_pv_hz", 60.0), ("ctx_slot4", 0.0), ("max_abs_x", 0.2), ("W_norm", 1.0))}
    out["E"] = np.random.default_rng(0).normal(0, 0.01, (len(names), n, 2))
    out["P"] = np.broadcast_to([0.3, 0.5], (len(names), n, 2))
    r = mc.summarise(P, C, 8019, orders, phase, names, out)
    assert r["blocks/force_only"]["c_A"] == pytest.approx(-0.2) and r["blocks/force_only"]["c_B"] == pytest.approx(0.2)
    assert r["blocks/force_only"]["stop"] == ["S5 push not learned"]  # slot 4 error 0.8
    assert r["blocks/force_only"]["intact_residual_by_block"] == pytest.approx([0.1] * 36)
    assert r["mixed/force_only"]["stop"] == [] and r["blocks/no_memory"]["stop"] == []


@pytest.fixture
def armed(monkeypatch, tmp_path):
    """Every guard open and the circuit stubbed: no test may ever start a seed."""
    import jax
    import jaxfne

    def never(*a, **k):
        raise AssertionError("a test reached the circuit through the runner")

    monkeypatch.setattr(runner.mc, "run", never)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(runner.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(jaxfne, "__version__", "0.5.19")
    monkeypatch.setattr(runner, "git", lambda *a: "")
    monkeypatch.setattr(runner, "OUT", tmp_path / "out")
    monkeypatch.setattr(runner, "HOST", tmp_path / "host")
    monkeypatch.setattr(runner, "VIZ", tmp_path / "viz")
    monkeypatch.setattr(runner.m, "run_trials", lambda *a, **k: (None, {"spikes": np.eye(1000, 500, dtype=bool)[None, None].repeat(5, 0)}))
    runner.write_new(tmp_path / "out" / "check.json", {"passed": True, "seal_commit": ""})
    monkeypatch.setenv("OM_SPK2_GO", "abc")
    return monkeypatch, tmp_path


def test_run_guards_each_refuse(armed) -> None:
    import jax

    mp, tmp = armed
    with pytest.raises(AssertionError, match="reached the circuit"):  # positive control: all guards open
        runner.run("abc")
    assert not (tmp / "host").exists()  # the preflight comes before any start record
    passed = (tmp / "out" / "check.json").read_text()
    for bad in ({"passed": False, "seal_commit": ""}, {"passed": True, "seal_commit": "other"}):
        (tmp / "out" / "check.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="no passed check"):
            runner.run("abc")
    (tmp / "out" / "check.json").write_text(passed)
    with pytest.raises(SystemExit, match="OM_SPK2_GO"):
        runner.run("other")
    for d in ("out", "host"):
        runner.write_new(tmp / d / "seed8020_start.json", {})
        with pytest.raises(SystemExit, match="8020.*S7"):
            runner.run("abc")
        (tmp / d / "seed8020_start.json").unlink()
    with mp.context() as c:
        c.setattr(runner, "git", lambda *a: "jomission/x.py")
        with pytest.raises(SystemExit, match="sealed files differ"):
            runner.run("abc")
    for where, name, value in ((jax, "default_backend", "gpu"), (runner.platform, "system", "Linux")):
        with mp.context() as c:
            c.setattr(where, name, lambda value=value: value)
            with pytest.raises(SystemExit, match="HN's Mac"):
                runner.run("abc")
    mp.delenv("OM_SPK2_GO")
    with pytest.raises(SystemExit, match="OM_SPK2_GO"):
        runner.run("abc")


def test_seeds_run_once_and_the_analysis_waits_for_all(armed) -> None:
    mp, tmp = armed
    seen = []

    def fake(p, c, orders, rate, *, wiring_seed, conditions):
        seen.append(wiring_seed)
        return {"W": np.zeros((5, 2, 401))}, {k: np.zeros((len(conditions), len(rate))) for k in runner.KEPT}

    rng = np.random.default_rng(0)
    mp.setattr(runner.mc, "run", fake)
    mp.setattr(runner.mc, "summarise", lambda *a: {k: v | {"finite": True} for k, v in fake_seed(rng).items()})
    runner.run("abc")
    assert seen == [0, *op.OM_SPK_2_SEEDS] and (tmp / "viz" / "raster_final.png").exists()
    runner.run("abc")
    assert seen[9:] == [0]  # nothing runs twice
    last = tmp / "out" / "seed8026.json"
    kept, starts = last.read_text(), [tmp / d / "seed8026_start.json" for d in ("out", "host")]
    last.unlink()
    [f.rename(f.with_suffix(".x")) for f in starts]
    with pytest.raises(SystemExit, match="7 of 8 seeds"):
        runner.analyse()
    [f.with_suffix(".x").rename(f) for f in starts]
    slow = json.loads(kept) | {"S7_runtime_exceeded": True}
    for text, why in ((None, "no result"), (json.dumps(slow), "S7")):  # a killed and a slow last seed: no claim
        if text:
            last.write_text(text)
        if text is None:  # the seed may still be running
            with pytest.raises(SystemExit, match="8026.*--ended"):
                runner.analyse()
            assert not (tmp / "out" / "analysis.json").exists()
        r = runner.analyse(job_gone=text is None)
        assert r["claims"] is None and why in r["run_ended_by"][0]
        (tmp / "out" / "analysis.json").unlink()
    last.write_text(json.dumps(json.loads(kept) | {"head": "moved"}))  # a commit between two seeds is allowed
    r = runner.analyse()
    assert set(r["claims"]) == {"learned_context_effect", "right_direction"} and r["seeds"] == op.OM_SPK_2_SEEDS
    assert set(r["described"]["blocks/force_only"]["c_A"]["mean_by_first_context"]) == {"AAAA", "AAAB"}


def test_a_stop_rule_in_a_tested_condition_ends_the_run(armed) -> None:
    mp, tmp = armed
    bad = {k: v | {"finite": True} for k, v in fake_seed(np.random.default_rng(0)).items()}
    bad["mixed/force_only"]["stop"] = ["S5 push not learned"]
    mp.setattr(runner.mc, "run", lambda p, c, o, rate, *, wiring_seed, conditions: (
        {"W": np.zeros((5, 2, 401))}, {k: np.zeros((5, len(rate))) for k in runner.KEPT}))
    mp.setattr(runner.mc, "summarise", lambda *a: bad)
    with pytest.raises(SystemExit, match="seed 8019"):
        runner.run("abc")
    assert (tmp / "out" / "seed8019.json").exists() and not (tmp / "host" / "seed8020_start.json").exists()
    with pytest.raises(SystemExit, match="the run has ended"):  # a second call does not go on
        runner.run("abc")
    assert (tmp / "viz" / "raster_final.png").exists()
    r = runner.analyse()
    assert r["claims"] is None and r["seeds"] == [8019] and r["run_ended_by"] == ["seed 8019: mixed/force_only: S5 push not learned"]


def test_check_uses_intact_trials_and_runs_once(armed) -> None:
    mp, tmp = armed
    (tmp / "out" / "check.json").unlink()
    seen = []

    def fake(p, c, orders, rate, *, wiring_seed, conditions):
        if len(rate) == 2:
            assert not (tmp / "out" / "check_start.json").exists()  # an environment fault does not use up the check
            return None, None
        assert all(t[0][3] != "O" for o in orders.values() for t in o) and len(rate) == len(orders["blocks"]) == 1440
        seen.append((wiring_seed, orders["blocks"][0][1]))
        val = {"err2": 0.1, "force2": 1.0, "err2_slot4": 0.1 + 0.03 * wiring_seed, "force2_slot4": 0.25, "sat_slot4": 0.0, "rate_e_hz": 8.0, "rate_pv_hz": 30.0}
        return None, {k: np.full((len(conditions), len(rate)), v) for k, v in val.items()}

    mp.setattr(runner.mc, "run", fake)
    r = runner.check("abc")
    assert seen == [(0, "AAAA"), (1, "AAAB")]  # both block orders, build seeds only
    assert r["builds"]["build0"]["blocks/force_only"]["missed"] == [] and r["builds"]["build1"]["blocks/force_only"]["missed"] == ["S5"]
    assert r["builds"]["build1"]["mixed/force_only"]["missed"] == [] and not r["passed"]
    with pytest.raises(SystemExit, match="runs once"):
        runner.check("abc")
    with pytest.raises(SystemExit, match="no passed check"):
        runner.run("abc")
