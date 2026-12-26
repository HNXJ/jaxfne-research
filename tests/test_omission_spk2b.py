"""OM-SPK-2B: a seed starts again only after a restart of the machine, and records are whole. No seed is run."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_omission_spk2 as old  # noqa: E402
import run_omission_spk2b as runner  # noqa: E402
from jomission.omission import mixed_control as mc  # noqa: E402
from jomission.paradigm import omission_protocol as op  # noqa: E402

T0 = 1_800_000_000  # start of the first seed
V = {"python": "3", "jax": "0.11.2", "jaxfne": "0.5.19", "seal_commit": "abc"}


@pytest.fixture
def desk(monkeypatch, tmp_path):
    """Folders of its own, a machine that started before the seed, and no way to reach the circuit."""
    def never(*a, **k):
        raise AssertionError("a test reached the circuit through the runner")

    monkeypatch.setattr(runner.base, "OUT", tmp_path / "out")
    monkeypatch.setattr(runner.base, "HOST", tmp_path / "host")
    monkeypatch.setattr(runner.base, "VIZ", tmp_path / "viz")
    monkeypatch.setattr(runner.base.mc, "run", never)
    monkeypatch.setattr(runner, "boot_time", lambda: T0 - 1000)
    monkeypatch.setattr(runner, "_guard", lambda seal: {"host": "a name", **V})
    monkeypatch.setattr(runner.platform, "python_version", lambda: V["python"])
    for i in (1, 2):
        runner.write_new(tmp_path / "out" / f"repeat{i}.json", V | {"sha256": "x"})
    return monkeypatch, tmp_path


def start(tmp: Path, seed: int, at: int, **other) -> None:
    rec = V | {"seed": seed, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))} | other
    for d in ("host", "out"):
        runner.write_new(tmp / d / f"seed{seed}_start.json", rec)


def test_only_seeds_folders_and_records_differ() -> None:
    assert runner.SEEDS == list(range(8035, 8043)) and not set(runner.SEEDS) & set(op.OM_SPK_2_SEEDS)
    assert sorted(s % 2 for s in runner.SEEDS) == [0] * 4 + [1] * 4  # four seeds begin with each context
    for s in runner.SEEDS:
        op.validate_omission_seed(s)
    assert old.SEEDS == op.OM_SPK_2_SEEDS and old.OUT.name == "om_spk2" and old.write_new is not runner.write_new
    assert runner.base.OUT.name == runner.base.HOST.name == "om_spk2b" and runner.base.VIZ.name == "OM-SPK-2B"
    assert set(old.SEALED) < set(runner.base.SEALED)
    assert (runner.base.MAX_SEED_S, runner.base.KEPT) == (old.MAX_SEED_S, old.KEPT)


def test_a_restart_lets_the_seed_start_again_at_most_twice(desk) -> None:
    mp, tmp = desk
    assert runner.started_only() == []
    start(tmp, 8036, T0)
    assert runner.started_only() == [8036] and "did not restart" in runner.why_lost(8036)
    for k in (1, 2):
        mp.setattr(runner, "boot_time", lambda k=k: T0 + 1000 * k)
        assert runner.started_only() == []
        start(tmp, 8036, T0 + 1000 * k + 60)
        assert runner.started_only() == [8036]
    assert len(runner.starts(8036, tmp / "out")) == 3
    mp.setattr(runner, "boot_time", lambda: T0 + 9000)
    assert runner.why_lost(8036) == "a third restart"


@pytest.mark.parametrize("rc, before_boot, lost", [(1, 10, True), (0, 10, True), (143, 10, False), (143, 4000, True), (124, 10, True)])
def test_a_job_that_ended_by_itself_is_lost_even_after_a_restart(desk, rc: int, before_boot: int, lost: bool) -> None:
    mp, tmp = desk
    start(tmp, 8035, T0)
    boot = T0 + 5000
    mp.setattr(runner, "boot_time", lambda: boot)
    (tmp / "host" / "job_ended").write_text(f"0 {T0 - 50}\n{rc} {boot - before_boot}\n1 {boot + 20}\n")
    assert (runner.why_lost(8035) == "the job had ended before the machine restarted") is lost


def test_different_numbers_or_versions_forbid_a_second_start(desk) -> None:
    mp, tmp = desk
    start(tmp, 8035, T0)
    mp.setattr(runner, "boot_time", lambda: T0 + 1000)
    assert runner.why_lost(8035) is None
    start(tmp, 8037, T0)
    mp.setitem(V, "jax", "0.12")
    with pytest.raises(SystemExit, match="8035 started with other versions"):
        runner.run("abc")
    f = tmp / "out" / "repeat2.json"
    f.write_text(f.read_text().replace('"x"', '"y"'))
    assert "identical" in runner.why_lost(8035)
    with pytest.raises(SystemExit, match="S7"):
        runner.run("abc")
    f.unlink()
    with pytest.raises(SystemExit, match="repeat step"):
        runner.run("abc")


def test_records_are_whole_never_replaced_and_carry_no_machine_name(desk) -> None:
    _, tmp = desk
    f = tmp / "out" / "seed8035.json"
    f.with_name("seed8035.json.part").write_text('{"half')  # left by a restart during writing
    assert runner.base.load(8035) is None
    runner.write_new(f, {"a": 1})
    with pytest.raises(FileExistsError):
        runner.write_new(f, {"a": 2})
    assert json.loads(f.read_text()) == {"a": 1} and not list(tmp.glob("out/*.part"))
    g = runner.guard("abc")
    assert "host" not in g and "a name" not in json.dumps(g) and set(runner.VERSIONS) <= set(g)


def test_boot_time_is_read_from_the_system() -> None:
    if sys.platform != "darwin":
        pytest.skip("macOS only")
    assert 1_600_000_000 < runner.boot_time() < time.time()


def test_the_whole_run_resumes_and_is_analysed(desk) -> None:
    mp, tmp = desk
    rng, seen = np.random.default_rng(0), []

    def fake(p, c, orders, rate, *, wiring_seed, conditions):
        seen.append(wiring_seed)
        if wiring_seed == 8038 and seen.count(8038) == 1:
            raise KeyboardInterrupt  # the machine goes down
        return {"W": np.zeros((5, 2, 401))}, {k: np.zeros((len(conditions), len(rate))) for k in runner.base.KEPT}

    summary = {k: {q: 0.0 for q in ("s_A", "s_B", "c_A", "c_B", "d_A", "d_B")} | {"stop": [], "finite": True} for k in mc.CONDITIONS}
    mp.setattr(runner.base.mc, "run", fake)
    mp.setattr(runner.base.mc, "summarise", lambda *a: {k: {q: x if isinstance(x, (list, bool)) else rng.normal(0.2, 0.01) for q, x in v.items()} for k, v in summary.items()})
    mp.setattr(runner.base.m, "run_trials", lambda *a, **k: (None, {"spikes": np.eye(1000, 500, dtype=bool)[None, None].repeat(5, 0)}))
    runner.write_new(tmp / "out" / "check.json", {"passed": True, "seal_commit": "abc"})
    mp.setattr(runner, "boot_time", lambda: int(time.time()) - 5000)
    with pytest.raises(KeyboardInterrupt):
        runner.run("abc")
    with pytest.raises(SystemExit, match="8038: S7"):  # no restart: the run has ended
        runner.run("abc")
    mp.setattr(runner, "boot_time", lambda: int(time.time()) + 5)
    with pytest.raises(SystemExit, match="3 of 8 seeds"):  # nothing is shown before the end
        runner.base.analyse()
    runner.run("abc")
    assert [s for s in seen if s] == [8035, 8036, 8037, 8038, *range(8038, 8043)]
    assert [len(runner.starts(s, tmp / "host")) for s in runner.SEEDS] == [1, 1, 1, 2, 1, 1, 1, 1]
    r = runner.base.analyse()
    assert r["seeds"] == runner.SEEDS and r["run_ended_by"] == [] and set(r["claims"]) == {"learned_context_effect", "right_direction"}
