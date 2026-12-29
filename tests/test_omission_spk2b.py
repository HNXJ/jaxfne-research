"""OM-SPK-2B: a seed starts again only after a restart of the machine, and records are whole. No seed is run."""
from __future__ import annotations

import json
import os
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
    monkeypatch.setattr(runner, "_alive", [])
    monkeypatch.setattr(runner, "_guard", lambda seal: {"host": "a name", **V})
    monkeypatch.setattr(runner.platform, "python_version", lambda: V["python"])
    for i in (1, 2):
        runner.write_new(tmp_path / "out" / f"repeat{i}.json", V | {"sha256": "x"})
    return monkeypatch, tmp_path


def start(tmp: Path, seed: int, at: int, last_beat: int = 0, folders=("host", "out"), **other) -> None:
    rec = V | {"seed": seed, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))} | other
    for d in folders:
        runner.write_new(tmp / d / f"seed{seed}_start.json", rec)
    for f in runner._alive:
        os.utime(f, (last_beat or at, last_beat or at))


def test_only_seeds_folders_and_records_differ() -> None:
    assert runner.SEEDS == list(range(8035, 8043)) and not set(runner.SEEDS) & set(op.OM_SPK_2_SEEDS)
    assert sorted(s % 2 for s in runner.SEEDS) == [0] * 4 + [1] * 4  # four seeds begin with each context
    for s in runner.SEEDS:
        op.validate_omission_seed(s)
    assert old.SEEDS == op.OM_SPK_2_SEEDS and old.OUT.name == "om_spk2" and old.write_new is not runner.write_new
    assert runner.base.OUT.name == runner.base.HOST.name == "om_spk2b" and runner.base.VIZ.name == "OM-SPK-2B"
    assert set(runner.base.SEALED) - set(old.SEALED) == {
        "scripts/run_omission_spk2b.py", "scripts/run_omission_spk2b.sh", "docs/subprojects/omission/PLAN_OM_SPK_2B.md"}
    assert all((runner.ROOT / f).exists() for f in runner.base.SEALED)
    assert set(runner.VERSIONS) == {"python", "jax", "jaxfne", "seal_commit"}
    assert (runner.base.MAX_SEED_S, runner.base.KEPT) == (old.MAX_SEED_S, old.KEPT)


def test_a_restart_lets_the_seed_start_again_at_most_twice(desk) -> None:
    mp, tmp = desk
    assert runner.started_only() == []
    start(tmp, 8036, T0)
    assert runner.started_only() == [8036] and "did not restart" in runner.why_lost(8036)
    for k in (1, 2):
        mp.setattr(runner, "boot_time", lambda k=k: T0 + 500 * k)
        assert runner.started_only() == []
        start(tmp, 8036, T0 + 500 * k + 60)
        assert runner.started_only() == [8036]
    assert len(runner.starts(8036, tmp / "out")) == 3
    mp.setattr(runner, "boot_time", lambda: T0 + 1500)
    assert runner.why_lost(8036) == "a third restart"


@pytest.mark.parametrize("silence, lost", [(20, False), (899, False), (901, True), (4000, True)])
def test_a_job_that_was_gone_before_the_restart_is_lost(desk, silence: int, lost: bool) -> None:
    """However it was killed: the alive file stops with the process."""
    mp, tmp = desk
    start(tmp, 8035, T0, last_beat=T0 + 5000 - silence)
    mp.setattr(runner, "boot_time", lambda: T0 + 5000)
    assert (runner.why_lost(8035) == "the job had ended before the machine restarted") is lost
    (tmp / "host" / "seed8035_alive1").unlink()
    assert "had ended" in runner.why_lost(8035)


@pytest.mark.parametrize("ran, lost", [(7190, False), (7210, True), (18000, True)])
def test_a_seed_over_two_hours_is_lost_even_if_a_restart_ended_it(desk, ran: int, lost: bool) -> None:
    mp, tmp = desk
    start(tmp, 8035, T0, last_beat=T0 + ran)
    mp.setattr(runner, "boot_time", lambda: T0 + ran + 60)
    assert (runner.why_lost(8035) == "the seed ran for more than 2 hours") is lost


def test_a_program_that_failed_is_lost_and_a_refused_launch_changes_nothing(desk) -> None:
    mp, tmp = desk
    start(tmp, 8035, T0)
    mp.setattr(runner, "boot_time", lambda: T0 + 100)
    before = sorted(p.name for p in tmp.rglob("*"))
    with mp.context() as c:
        c.setattr(runner, "_guard", lambda seal: (_ for _ in ()).throw(SystemExit("sealed files differ")))
        with pytest.raises(SystemExit, match="sealed files"):
            runner.run("abc")
    assert sorted(p.name for p in tmp.rglob("*")) == before and runner.why_lost(8035) is None

    def crash(seal):
        runner.base.write_new(tmp / "host" / "seed8035_start.json", V | {"started_utc": "2027-01-15T08:00:00Z"})
        raise RuntimeError

    mp.setattr(runner.base, "run", crash)
    with pytest.raises(RuntimeError):
        runner.run("abc")
    mp.setattr(runner, "boot_time", lambda: int(time.time()) + 10**9)
    assert runner.why_lost(8035) == "the program failed"


def test_one_job_at_a_time(desk) -> None:
    for step in (["run", "abc"], ["repeat", "abc"], ["check", "abc"], ["analyse"], ["analyse", "--ended"]):
        with runner.alone(), pytest.raises(SystemExit, match="another OM-SPK-2B job"):
            runner.main(step)
    with runner.alone():
        pass


def test_no_seed_starts_after_the_values_were_shown(desk) -> None:
    _, tmp = desk
    runner.write_new(tmp / "out" / "analysis.json", {"schema": "om_spk2_analysis_v1", "seeds": []})
    assert json.loads((tmp / "out" / "analysis.json").read_text())["schema"] == "om_spk2b_analysis_v1"
    out, shown = tmp / "out" / "analysis.json", tmp / "host" / "analysis_shown.json"
    text = out.read_text()
    out.unlink()
    with pytest.raises(SystemExit, match="have been shown"):  # the marker alone
        runner.run("abc")
    runner.write_new(out, json.loads(text))  # a restart between the two files does not block the analysis
    shown.unlink()
    with pytest.raises(SystemExit, match="have been shown"):  # the analysis alone
        runner.run("abc")
    out.unlink()
    with pytest.raises(SystemExit, match="passed check"):  # positive control: the next guard answers
        runner.run("abc")


@pytest.mark.parametrize("folders", [("host",), ("out",)])
def test_a_start_record_in_either_folder_counts(desk, folders) -> None:
    _, tmp = desk
    start(tmp, 8035, T0, folders=folders)
    assert runner.started_only() == [8035]


@pytest.mark.parametrize("key", ["python", "jax", "jaxfne", "seal_commit"])
def test_different_numbers_or_versions_forbid_a_second_start(desk, key: str) -> None:
    mp, tmp = desk
    start(tmp, 8035, T0)
    mp.setattr(runner, "boot_time", lambda: T0 + 500)
    assert runner.why_lost(8035) is None
    with mp.context() as c:
        c.setitem(V, key, "other")
        c.setattr(runner.platform, "python_version", lambda: V["python"])
        with pytest.raises(SystemExit, match="8035 started with other versions"):
            runner.run("abc")
        start(tmp, 8036, T0)
        assert "with these versions" in runner.why_lost(8036)  # the comparison was made with the first versions
    start(tmp, 8037, T0)
    start(tmp, 8037, T0 + 10, **{key: "other"})
    assert runner.why_lost(8037) == "the starts used different versions"
    f = tmp / "out" / "repeat2.json"
    f.write_text(f.read_text().replace('"x"', '"y"'))
    assert "identical" in runner.why_lost(8035)
    f.unlink()
    with pytest.raises(SystemExit, match="repeat step"):
        runner.run("abc")


def test_the_alive_file_follows_the_running_seed(desk) -> None:
    mp, tmp = desk
    mp.setattr(runner, "BEAT_S", 0.02)

    def slow(seal):
        runner.base.write_new(tmp / "host" / "seed8035_start.json", V)
        f = tmp / "host" / "seed8035_alive1"
        os.utime(f, (1, 1))
        time.sleep(0.5)
        assert f.stat().st_mtime > 1

    mp.setattr(runner.base, "run", slow)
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
    titles = []
    mp.setattr(runner, "_raster", lambda path, spikes, names, title: titles.append(title))
    with pytest.raises(SystemExit, match="3 of 8 seeds"):  # nothing is shown before the end
        runner.base.analyse()
    runner.run("abc")
    assert [s for s in seen if s] == [8035, 8036, 8037, 8038, *range(8038, 8043)]
    assert [len(runner.starts(s, tmp / "host")) for s in runner.SEEDS] == [1, 1, 1, 2, 1, 1, 1, 1]
    assert titles[-1] == "OM-SPK-2B raster after training, seed 8042"
    assert json.loads((tmp / "out" / "seed8042.json").read_text())["schema"] == "om_spk2b_seed_v1"
    r = runner.base.analyse()
    assert r["seeds"] == runner.SEEDS and r["run_ended_by"] == [] and set(r["claims"]) == {"learned_context_effect", "right_direction"}
