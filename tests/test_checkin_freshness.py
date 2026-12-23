"""Checkout freshness and task authority (jomission/harness/freshness.py).

Each case builds a throwaway bare origin and clones in tmp_path. No network, no writes outside tmp_path.
A FAIL row must name the stale fact; an accepted state must print no FAIL row.
"""

import json
import subprocess

import pytest

from jomission.harness import freshness

OLD, NEW = "SCI-OLD", "SCI-NEW"
PRUNE_HINT = "; a new branch reusing a deleted name: git fetch --prune origin"


def git(cwd, *args):
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(cwd), *args],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def upstream_config(repo, branch):
    """branch.<name>.merge as git stores it; '' when unset."""
    r = subprocess.run(["git", "-C", str(repo), "config", "--get", f"branch.{branch}.merge"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def ref_exists(repo, ref):
    return subprocess.run(["git", "-C", str(repo), "show-ref", "--verify", "--quiet", ref]).returncode == 0


def local_commit(repo, sha):
    return subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"]).returncode == 0


def write_authority(path, task):
    (path / "manifests").mkdir(exist_ok=True)
    state = {"next_authorized_task": task, "current_gate": {"id": "GATE_X", "status": "FAIL"},
             "jaxfne_version": "0.5.8"}
    todo = {"items": [{"id": OLD, "status": "OPEN"}, {"id": NEW, "status": "OPEN"}]}
    (path / "manifests" / "current_state.json").write_text(json.dumps(state), encoding="utf-8")
    (path / "manifests" / "todo.json").write_text(json.dumps(todo), encoding="utf-8")


def commit(path, msg, task=None):
    if task is not None:
        write_authority(path, task)
    (path / "log.txt").write_text(msg + "\n", encoding="utf-8")
    git(path, "add", "--", "log.txt", "manifests")
    git(path, "commit", "-q", "-m", msg)


class World:
    def __init__(self, base):
        self.origin, self.repo, self.other = base / "origin.git", base / "repo", base / "other"
        git(base, "init", "-q", "--bare", "-b", "dev", str(self.origin))
        git(base, "init", "-q", "-b", "dev", str(self.repo))
        git(self.repo, "remote", "add", "origin", str(self.origin))
        write_authority(self.repo, OLD)
        commit(self.repo, "seed")
        git(self.repo, "push", "-q", "origin", "dev", "dev:main")
        git(base, "clone", "-q", str(self.origin), str(self.other))


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def upstream(world, msg, task=None):
    """Another clone moves origin dev."""
    git(world.other, "pull", "-q", "--ff-only", "origin", "dev")
    commit(world.other, msg, task)
    git(world.other, "push", "-q", "origin", "dev")


def merge_and_delete_elsewhere(world, branch):
    """Another clone merges `branch` into dev, pushes dev and deletes `branch` on origin (the real incident)."""
    git(world.other, "fetch", "-q", "origin")
    git(world.other, "merge", "-q", "--ff-only", f"origin/{branch}")
    git(world.other, "push", "-q", "origin", "dev")
    git(world.other, "push", "-q", "origin", "--delete", branch)


def remote_heads(world):
    out = git(world.repo, "ls-remote", "--heads", "origin")
    return {line.split("\t")[1].removeprefix("refs/heads/"): line.split("\t")[0] for line in out.splitlines()}


def rows(world, *, offline=False, ci=False, remote="live", fetch=True):
    if fetch:  # a check-in fetches before it reads origin; the object must be local for the counts
        git(world.repo, "fetch", "-q", "origin")
    head = git(world.repo, "rev-parse", "HEAD")
    branch = git(world.repo, "rev-parse", "--abbrev-ref", "HEAD")
    branch = None if branch == "HEAD" else branch
    heads = remote_heads(world) if remote == "live" else remote
    return freshness.freshness_findings(world.repo, head, branch, heads, offline=offline, ci=ci)


def status_of(found, check):
    hits = [(s, d) for c, s, d in found if c == check]
    assert hits, f"no {check!r} row in {found}"
    return hits[0]


def no_fail(found):
    return [r for r in found if r[1] == "FAIL"] == []


# --- must FAIL -------------------------------------------------------------------------------------

def test_merged_and_deleted_branch_with_moved_upstream_authority_fails(world):
    git(world.repo, "switch", "-q", "-c", "_temp_feature")
    commit(world.repo, "feature")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_feature")
    git(world.repo, "switch", "-q", "dev")
    git(world.repo, "merge", "-q", "--ff-only", "_temp_feature")
    git(world.repo, "push", "-q", "origin", "dev")
    upstream(world, "moves authority", task=NEW)
    git(world.repo, "switch", "-q", "_temp_feature")
    git(world.other, "push", "-q", "origin", "--delete", "_temp_feature")  # ANOTHER clone, as in the incident
    found = rows(world)
    state, detail = status_of(found, "branch standing")
    assert state == "FAIL" and "retired branch" in detail
    assert "git switch dev, git merge --ff-only origin/dev, then git branch -d _temp_feature" in detail
    assert detail.endswith(PRUNE_HINT)
    state, detail = status_of(found, "task authority")
    assert state == "FAIL" and OLD in detail and NEW in detail


def test_dev_behind_remote_dev_fails_and_unchanged_authority_passes(world):
    upstream(world, "unrelated upstream")
    found = rows(world)
    state, detail = status_of(found, "integration freshness")
    assert state == "FAIL" and "behind origin dev 1" in detail and "git merge --ff-only origin/dev" in detail
    assert status_of(found, "task authority")[0] == "ok"


def test_temp_branch_whose_base_authority_was_superseded_fails(world):
    git(world.repo, "switch", "-q", "-c", "_temp_x")
    commit(world.repo, "x work")
    git(world.repo, "push", "-q", "origin", "_temp_x")
    upstream(world, "pointer moves", task=NEW)
    found = rows(world)
    assert status_of(found, "branch standing")[0] == "ok"
    assert status_of(found, "integration freshness")[0] == "info"
    state, detail = status_of(found, "task authority")
    assert state == "FAIL" and OLD in detail and NEW in detail


def test_remote_dev_object_missing_fails_outside_ci_and_informs_under_ci(world):
    remote = {"dev": "0" * 40, "main": git(world.repo, "rev-parse", "HEAD")}
    found = rows(world, remote=remote)
    state, detail = status_of(found, "integration object")
    assert state == "FAIL" and "git fetch origin dev" in detail
    found = rows(world, ci=True, remote=remote)
    assert status_of(found, "integration object")[0] == "info"
    assert status_of(found, "integration freshness")[0] == "unknown"
    assert status_of(found, "task authority")[0] == "unknown"
    assert no_fail(found)


def test_upstream_not_fetched_fails_with_the_fetch_command(world):
    upstream(world, "unfetched upstream")
    found = rows(world, fetch=False)
    state, detail = status_of(found, "integration object")
    assert state == "FAIL" and "git fetch origin dev" in detail


@pytest.mark.parametrize("ci", [False, True], ids=["outside-ci", "ci"])
def test_unreachable_origin_fails_integration_object(world, ci):
    found = rows(world, ci=ci, remote=None)
    assert status_of(found, "integration object")[0] == "FAIL"
    assert status_of(found, "task authority")[0] == "unknown"


def test_unreadable_upstream_authority_fails(world):
    git(world.other, "pull", "-q", "--ff-only", "origin", "dev")
    git(world.other, "rm", "-q", "manifests/current_state.json")
    git(world.other, "commit", "-q", "-m", "drop state")
    git(world.other, "push", "-q", "origin", "dev")
    state, detail = status_of(rows(world), "task authority")
    assert state == "FAIL" and "cannot read" in detail


def test_published_branch_deleted_elsewhere_fails_on_upstream_config_after_prune(world):
    git(world.repo, "switch", "-q", "-c", "_temp_pub")
    commit(world.repo, "work")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_pub")
    merge_and_delete_elsewhere(world, "_temp_pub")
    git(world.repo, "remote", "prune", "origin")
    assert not ref_exists(world.repo, "refs/remotes/origin/_temp_pub")  # only the config is left
    assert upstream_config(world.repo, "_temp_pub") == "refs/heads/_temp_pub"
    state, detail = status_of(rows(world), "branch standing")
    assert state == "FAIL" and "retired branch" in detail


def test_published_ref_alone_still_fails_after_elsewhere_delete(world):
    git(world.repo, "switch", "-q", "-c", "_temp_ref")
    commit(world.repo, "work")
    git(world.repo, "push", "-q", "origin", "_temp_ref")  # no -u: no upstream config
    merge_and_delete_elsewhere(world, "_temp_ref")
    assert upstream_config(world.repo, "_temp_ref") == ""  # only the remote-tracking ref is left
    assert ref_exists(world.repo, "refs/remotes/origin/_temp_ref")
    state, detail = status_of(rows(world), "branch standing")
    assert state == "FAIL" and "retired branch" in detail


def test_dev_diverged_from_origin_dev_names_rebase_never_ff_only(world):
    commit(world.repo, "local unpushed on dev")
    upstream(world, "upstream on dev")
    found = rows(world)
    state, detail = status_of(found, "integration freshness")
    assert state == "FAIL" and "behind origin dev 1, ahead 1" in detail
    assert "diverged: rebase on origin/dev" in detail and "--ff-only" not in detail


def test_no_merge_base_fails_outside_ci_and_informs_under_ci(world):
    git(world.repo, "checkout", "-q", "--orphan", "_temp_orphan")
    commit(world.repo, "orphan root")
    state, detail = status_of(rows(world), "task authority")
    assert state == "FAIL" and "cannot establish authority freshness" in detail
    assert "git fetch origin dev" in detail
    found = rows(world, ci=True)
    state, detail = status_of(found, "task authority")
    assert state == "info" and "(CI: information)" in detail
    assert no_fail(found)


def test_ci_run_on_stale_main_reports_information_not_failure(world):
    git(world.repo, "branch", "main", "dev")
    git(world.repo, "switch", "-q", "main")
    upstream(world, "pointer moves", task=NEW)
    assert status_of(rows(world), "task authority")[0] == "FAIL"
    found = rows(world, ci=True)
    assert no_fail(found)
    assert status_of(found, "task authority")[0] == "info"


def test_new_branch_reusing_deleted_name_reads_retired_until_prune(world):
    git(world.other, "switch", "-q", "-c", "_temp_reuse")
    commit(world.other, "old work")
    git(world.other, "push", "-q", "origin", "_temp_reuse")
    git(world.repo, "fetch", "-q", "origin")  # the stale remote-tracking ref is made here
    git(world.other, "switch", "-q", "dev")
    git(world.other, "merge", "-q", "--ff-only", "_temp_reuse")
    git(world.other, "push", "-q", "origin", "dev")
    git(world.other, "push", "-q", "origin", "--delete", "_temp_reuse")
    git(world.repo, "fetch", "-q", "origin")
    git(world.repo, "switch", "-q", "-c", "_temp_reuse", "origin/dev")  # the deleted name, reused
    assert ref_exists(world.repo, "refs/remotes/origin/_temp_reuse")
    state, detail = status_of(rows(world), "branch standing")
    assert state == "FAIL" and "retired branch _temp_reuse" in detail and detail.endswith(PRUNE_HINT)
    git(world.repo, "fetch", "--prune", "origin")
    assert not ref_exists(world.repo, "refs/remotes/origin/_temp_reuse")
    state, detail = status_of(rows(world), "branch standing")
    assert state == "ok" and "unpublished" in detail


def test_retired_branch_integrated_only_in_main_fails_with_report_text(world):
    git(world.repo, "switch", "-q", "-c", "_temp_mo")
    commit(world.repo, "mo work")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_mo")
    git(world.other, "fetch", "-q", "origin")
    git(world.other, "push", "-q", "origin", "origin/_temp_mo:refs/heads/main")  # main takes it; dev does not
    git(world.other, "push", "-q", "origin", "--delete", "_temp_mo")
    state, detail = status_of(rows(world), "branch standing")
    assert state == "FAIL"
    assert detail == ("retired branch _temp_mo: published, deleted on origin, HEAD in origin main only "
                      "(origin dev does not contain it): report this; switch to dev before further work"
                      + PRUNE_HINT)


def test_authority_differing_only_in_blocked_by_fails_and_shows_both_sides(world):
    git(world.other, "pull", "-q", "--ff-only", "origin", "dev")
    todo = {"items": [{"id": OLD, "status": "OPEN", "blocked_by": ["DATA-1"]}, {"id": NEW, "status": "OPEN"}]}
    (world.other / "manifests" / "todo.json").write_text(json.dumps(todo), encoding="utf-8")
    git(world.other, "add", "--", "manifests/todo.json")
    git(world.other, "commit", "-q", "-m", "block the task")
    git(world.other, "push", "-q", "origin", "dev")
    state, detail = status_of(rows(world), "task authority")
    assert state == "FAIL"
    assert (f"this checkout authorizes {OLD} OPEN (gate GATE_X FAIL, jaxfne 0.5.8); origin dev authorizes "
            f"{OLD} OPEN (gate GATE_X FAIL, jaxfne 0.5.8, blocked_by ['DATA-1']);") in detail


# --- must pass (no FAIL row) -----------------------------------------------------------------------

@pytest.mark.parametrize("flags", [[], ["--no-track"]], ids=["track", "no-track"])
def test_fresh_branch_cut_from_origin_dev_reads_unpublished(world, flags):
    git(world.repo, "switch", "-q", *flags, "-c", "_temp_fresh", "origin/dev")
    assert upstream_config(world.repo, "_temp_fresh") == ("" if flags else "refs/heads/dev")
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "branch standing")
    assert state == "ok" and "unpublished" in detail


@pytest.mark.parametrize("flags", [[], ["--no-track"]], ids=["track", "no-track"])
def test_fresh_branch_after_origin_dev_advances_reads_unpublished(world, flags):
    git(world.repo, "switch", "-q", *flags, "-c", "_temp_fresh", "origin/dev")
    upstream(world, "dev advances by one")
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "branch standing")
    assert state == "ok" and "unpublished" in detail
    assert status_of(found, "task authority")[0] == "ok"


def test_neither_signal_present_reads_unpublished_even_when_merged(world):
    git(world.repo, "switch", "-q", "-c", "_temp_local")
    commit(world.repo, "local work")
    git(world.repo, "switch", "-q", "dev")
    git(world.repo, "merge", "-q", "--ff-only", "_temp_local")
    git(world.repo, "push", "-q", "origin", "dev")
    git(world.repo, "switch", "-q", "_temp_local")
    assert upstream_config(world.repo, "_temp_local") == ""
    assert not ref_exists(world.repo, "refs/remotes/origin/_temp_local")
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "branch standing")
    assert state == "ok" and "unpublished" in detail


def test_published_branch_deleted_unmerged_warns_not_fails(world):
    git(world.repo, "switch", "-q", "-c", "_temp_lost")
    commit(world.repo, "work on no remote after delete")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_lost")
    git(world.other, "push", "-q", "origin", "--delete", "_temp_lost")
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "branch standing")
    assert state == "warn" and ("origin deleted _temp_lost; HEAD is in neither origin dev nor origin main "
                                "(unmerged, or squash-merged)") in detail


def test_squash_merged_and_deleted_branch_warns_not_fails(world):
    git(world.repo, "switch", "-q", "-c", "_temp_sq")
    commit(world.repo, "sq work")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_sq")
    git(world.other, "fetch", "-q", "origin")
    git(world.other, "merge", "-q", "--squash", "origin/_temp_sq")
    git(world.other, "commit", "-q", "-m", "squash sq work")
    git(world.other, "push", "-q", "origin", "dev")
    git(world.other, "push", "-q", "origin", "--delete", "_temp_sq")
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "branch standing")
    assert state == "warn" and ("origin deleted _temp_sq; HEAD is in neither origin dev nor origin main "
                                "(unmerged, or squash-merged)") in detail


def test_unpublished_temp_branch_with_local_commits_passes(world):
    git(world.repo, "switch", "-q", "-c", "_temp_y")
    commit(world.repo, "y local")
    found = rows(world)
    assert no_fail(found)
    assert "unpublished" in status_of(found, "branch standing")[1]
    assert status_of(found, "integration freshness")[0] == "info"


def test_temp_branch_thirty_behind_with_authority_unchanged_passes(world):
    git(world.repo, "switch", "-q", "-c", "_temp_z")
    commit(world.repo, "z")
    git(world.repo, "push", "-q", "origin", "_temp_z")
    git(world.other, "pull", "-q", "--ff-only", "origin", "dev")
    for i in range(30):
        git(world.other, "commit", "-q", "--allow-empty", "-m", f"upstream {i}")
    git(world.other, "push", "-q", "origin", "dev")
    found = rows(world)
    assert no_fail(found)
    assert "behind origin dev 30" in status_of(found, "integration freshness")[1]
    assert status_of(found, "task authority")[0] == "ok"


def test_temp_branch_changing_pointer_passes_with_note(world):
    git(world.repo, "switch", "-q", "-c", "_temp_p")
    commit(world.repo, "p pointer", task=NEW)
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "task authority")
    assert state == "ok" and "changed on this branch, unmerged" in detail


def test_uncommitted_pointer_edit_is_read_from_disk(world):
    path = world.repo / "manifests" / "current_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["next_authorized_task"] = NEW
    path.write_text(json.dumps(state), encoding="utf-8")  # uncommitted; HEAD == origin dev
    found = rows(world)
    assert no_fail(found)
    state, detail = status_of(found, "task authority")
    assert state == "ok" and NEW in detail and detail.endswith("; changed in the working tree, uncommitted")


def test_detached_head_at_remote_dev_passes(world):
    git(world.repo, "checkout", "-q", "--detach", "dev")
    found = rows(world)
    assert no_fail(found)
    assert "detached" in status_of(found, "branch standing")[1]


def test_dev_at_remote_head_passes(world):
    found = rows(world)
    assert no_fail(found)
    assert status_of(found, "integration freshness")[0] == "ok"
    assert status_of(found, "task authority")[0] == "ok"


# --- branch standing when origin dev or main is unread (k), and the CI pin (e) ----------------------

def test_k1_origin_dev_unread_head_in_origin_main_reads_unknown(world):
    git(world.repo, "switch", "-q", "-c", "_temp_k1")
    commit(world.repo, "k1 work")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_k1")
    git(world.other, "fetch", "-q", "origin")
    git(world.other, "push", "-q", "origin", "origin/_temp_k1:refs/heads/main")  # main takes it; dev does not
    git(world.other, "push", "-q", "origin", "--delete", "_temp_k1")
    upstream(world, "dev moves on, not fetched here")
    head = git(world.repo, "rev-parse", "HEAD")
    assert not local_commit(world.repo, remote_heads(world)["dev"])  # precondition: origin dev is unread
    assert subprocess.run(["git", "-C", str(world.origin), "merge-base", "--is-ancestor", head, "main"]).returncode == 0
    found = rows(world, fetch=False)
    assert status_of(found, "branch standing") == (
        "unknown", "origin deleted _temp_k1; origin dev or main is not a local commit, so integration is unknown: "
                   "git fetch origin")
    assert status_of(found, "integration freshness")[0] == "unknown"
    assert status_of(found, "task authority")[0] == "unknown"


def test_k2_origin_main_unread_origin_dev_local_reads_unknown_not_warn(world):
    git(world.repo, "switch", "-q", "-c", "_temp_k2")
    commit(world.repo, "k2 work")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_k2")
    commit(world.other, "main takes a commit not fetched here")
    git(world.other, "push", "-q", "origin", "dev:main")
    git(world.other, "push", "-q", "origin", "--delete", "_temp_k2")
    head = git(world.repo, "rev-parse", "HEAD")
    heads = remote_heads(world)
    assert "main" in heads and not local_commit(world.repo, heads["main"])  # precondition: origin main unread
    assert local_commit(world.repo, heads["dev"])  # precondition: origin dev is a local commit
    assert subprocess.run(["git", "-C", str(world.repo), "merge-base", "--is-ancestor", head, heads["dev"]]
                          ).returncode == 1  # precondition: HEAD is not in origin dev
    found = rows(world, fetch=False)
    state, detail = status_of(found, "branch standing")
    assert state == "unknown" and "not a local commit" in detail
    assert state not in ("ok", "warn")
    state, detail = status_of(found, "integration freshness")
    assert state != "unknown" and "behind origin dev 0, ahead 1" in detail
    assert status_of(found, "task authority")[0] == "ok"


def test_ci_retired_branch_with_head_in_origin_dev_still_fails(world):
    git(world.repo, "switch", "-q", "-c", "_temp_e1")
    commit(world.repo, "e1 work")
    git(world.repo, "push", "-q", "-u", "origin", "_temp_e1")
    merge_and_delete_elsewhere(world, "_temp_e1")
    state, detail = status_of(rows(world, ci=True), "branch standing")
    assert state == "FAIL" and "retired branch _temp_e1" in detail


# --- null: offline is unknown, never ok -------------------------------------------------------------

def test_offline_reports_every_check_unknown_and_states_the_limit(world):
    found = rows(world, offline=True)
    assert no_fail(found)
    assert [c for c, _, _ in found] == list(freshness.CHECKS)  # four rows; no separate authority row
    assert all(s == "unknown" for _, s, _ in found)
    assert status_of(found, "task authority")[1] == (
        "offline: task authority freshness is UNKNOWN; this run cannot authorize scientific work")
