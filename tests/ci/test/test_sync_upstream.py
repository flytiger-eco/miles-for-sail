"""Exercise the manual sync against local Git history and a stub GitHub API."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="stage-a-cpu", labels=[])

WORKFLOW = Path(__file__).parents[3] / ".github/workflows/daily-upstream-main.yml"
CONFIG = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
PUBLISH = CONFIG["jobs"]["publish"]
STEPS = {step["id"]: step for job in CONFIG["jobs"].values() for step in job["steps"] if "id" in step}


def test_only_manual_main_sync_can_publish():
    assert set(CONFIG["on"]) == {"workflow_dispatch"}
    inputs = CONFIG["on"]["workflow_dispatch"]["inputs"]
    assert inputs["publish"]["default"] == inputs["merge"]["default"] == "false"
    assert "github.ref == 'refs/heads/main'" in PUBLISH["if"]
    assert "inputs.publish" in PUBLISH["if"]
    assert "needs.merge.outputs.changed == 'true'" in PUBLISH["if"]
    assert PUBLISH["environment"] == "upstream-sync"
    assert "environment" not in CONFIG["jobs"]["merge"]
    assert STEPS["app"]["with"]["private-key"] == "${{ secrets.SYNC_APP_PRIVATE_KEY }}"
    for step in ("publish", "merge-pr"):
        assert STEPS[step]["env"]["GH_TOKEN"] == "${{ steps.app.outputs.token }}"
    assert STEPS["merge-pr"]["if"] == "inputs.merge && needs.merge.outputs.has_conflicts == 'false'"


@pytest.mark.parametrize("scenario", ["current", "clean", "workflow conflict", "source conflict"])
def test_prepare_sync(tmp_path, scenario):
    repo = tmp_path / "repo"
    repo.mkdir()
    output = tmp_path / "output"
    env = {
        **CONFIG["env"],
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_ALLOW_PROTOCOL": "file",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, env=env, text=True).strip()

    git("init", "-b", "main")
    git("config", "user.name", "Contributor")
    git("config", "user.email", "contributor@example.org")
    workflows = repo / ".github/workflows"
    workflows.mkdir(parents=True)
    (workflows / "keep.yml").write_text("original")
    (workflows / "removed.yml").write_text("keep downstream")
    (repo / "source").write_text("original")
    git("add", ".")
    git("commit", "-m", "common base")
    git("branch", "downstream")
    if scenario != "current":
        (workflows / "keep.yml").write_text("upstream")
        (workflows / "removed.yml").unlink()
        (workflows / "new.yml").write_text("upstream")
        (repo / "source").write_text("upstream")
        git("add", ".")
        git("commit", "-m", "upstream change")
    upstream = tmp_path / "upstream.git"
    git("clone", "--bare", ".", str(upstream))
    git("switch", "downstream")
    git("branch", "-M", "main")
    git("remote", "add", "origin", ".")
    git("config", f"url.{upstream.as_uri()}.insteadOf", "https://github.com/radixark/miles.git")
    if scenario == "workflow conflict":
        (workflows / "keep.yml").write_text("downstream")
    if scenario == "source conflict":
        (repo / "source").write_text("downstream")
    git("commit", "-am", "local change", "--allow-empty")

    subprocess.run(["bash", "-c", STEPS["merge"]["run"]], cwd=repo, env=env, check=True)
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if scenario == "current":
        assert outputs["changed"] == "false"
        return
    assert outputs["changed"] == "true"
    env.update(
        BASE_SHA=outputs["base_sha"], UPSTREAM_SHA=outputs["upstream_sha"], HAS_CONFLICTS=outputs["has_conflicts"]
    )
    validate = ["bash", "-c", STEPS["validate"]["run"]]
    if scenario == "source conflict":
        assert outputs["has_conflicts"] == "true"
        assert subprocess.run(validate, cwd=repo, env=env).returncode != 0
        assert not (tmp_path / "sync-candidate").exists()
        item = {"path": "source", "content": "resolved", "reason": "combine changes"}
        response = {"resolutions": [item], "summary": "Resolved source"}
        (tmp_path / "copilot-response.json").write_text(json.dumps(response))
    else:
        assert outputs["has_conflicts"] == "false"
    subprocess.run(validate, cwd=repo, env=env, check=True)
    assert git("rev-parse", "HEAD^1") == outputs["base_sha"]
    assert git("rev-parse", "HEAD^2") == outputs["upstream_sha"]
    assert git("log", "-1", "--format=%ae") == CONFIG["env"]["BOT_EMAIL"]
    assert git("diff", "--name-only", "HEAD^1", "HEAD") == "source"
    assert git("show", "HEAD:source") == ("resolved" if scenario == "source conflict" else "upstream")
    assert (tmp_path / "sync-candidate/candidate.bundle").is_file()
    metadata = json.loads((tmp_path / "sync-candidate/metadata.json").read_text())
    assert metadata["has_conflicts"] == (scenario == "source conflict")


@pytest.mark.parametrize("base,head", [("original", "prepared"), ("moved", "prepared"), ("original", "replaced")])
def test_merge_requires_expected_commits(tmp_path, base, head):
    repo = "flytiger-eco/miles-for-sail"
    pr = {
        "state": "open",
        "draft": True,
        "node_id": "test-node",
        "mergeable": True,
        "base": {"ref": "main", "sha": base},
        "head": {"ref": "sync", "repo": {"full_name": repo}, "sha": head},
    }
    stub = """
    gh() {
      if [[ "$*" == "api repos/$GITHUB_REPOSITORY/pulls/$PR" ]]; then
        if [[ -f ready ]]; then jq '.draft=false' <<< "$RESPONSE"; else echo "$RESPONSE"; fi
      elif [[ "$*" == "api graphql -f id=test-node "* ]]; then
        touch ready
        echo '{"data":{"markPullRequestReadyForReview":{"pullRequest":{"isDraft":false}}}}'
      elif [[ "$*" == "api repos/$GITHUB_REPOSITORY/branches/main --jq .commit.sha" ]]; then
        echo "$BASE_SHA"
      else
        echo "$*" > request
        echo '{"merged":true,"sha":"merged"}'
      fi
    }
    """
    env = dict(PATH=os.environ["PATH"], RESPONSE=json.dumps(pr), GITHUB_REPOSITORY=repo, BRANCH="sync", PR="1")
    env.update(BASE_SHA="original", HEAD_SHA="prepared", GITHUB_STEP_SUMMARY=str(tmp_path / "summary"))
    result = subprocess.run(["bash", "-c", stub + STEPS["merge-pr"]["run"]], cwd=tmp_path, env=env)
    request = tmp_path / "request"
    if base == "original" and head == "prepared":
        assert result.returncode == 0
        expected = f"api --method PUT repos/{repo}/pulls/1/merge -f merge_method=merge -f sha=prepared"
        assert request.read_text().strip() == expected
    else:
        assert result.returncode != 0
        assert not (tmp_path / "ready").exists()
        assert not request.exists()
