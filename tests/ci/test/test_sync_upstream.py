"""Exercise the manual sync against local Git history and a stub GitHub API."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="stage-a-cpu", labels=[])

WORKFLOW = Path(__file__).parents[3] / ".github/workflows/sync-upstream.yml"
CONFIG = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
JOB = CONFIG["jobs"]["sync"]
STEPS = {step["id"]: step for step in JOB["steps"] if "id" in step}


def test_only_manual_main_sync_can_publish():
    assert set(CONFIG["on"]) == {"workflow_dispatch"}
    assert "github.ref == 'refs/heads/main'" in JOB["if"]
    assert JOB["environment"] == "upstream-sync"
    assert JOB["env"]["GH_REPO"] == "${{ github.repository }}"
    assert "github.run_attempt" in JOB["env"]["BRANCH"]
    for step in ("app", "publish"):
        assert STEPS[step]["if"] == "steps.prepare.outputs.head != ''"


@pytest.mark.parametrize("scenario", ["current", "clean", "workflow conflict", "source conflict"])
def test_prepare_sync(tmp_path, scenario):
    repo = tmp_path / "repo"
    repo.mkdir()
    output = tmp_path / "output"
    env = {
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
    git("config", f"url.{repo.as_uri()}.insteadOf", "https://github.com/radixark/miles.git")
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
    git("switch", "downstream")
    if scenario == "workflow conflict":
        (workflows / "keep.yml").write_text("downstream")
    if scenario == "source conflict":
        (repo / "source").write_text("downstream")
    git("commit", "-am", "local change", "--allow-empty")

    result = subprocess.run(["bash", "-c", STEPS["prepare"]["run"]], cwd=repo, env=env, capture_output=True, text=True)
    assert git("status", "--porcelain") == ""
    if scenario == "source conflict":
        assert result.returncode != 0 and "Conflicting path source" in result.stdout
        assert not output.exists()
        return
    assert result.returncode == 0, result.stderr
    if scenario == "current":
        assert not output.exists()
        return
    head = dict(line.split("=", 1) for line in output.read_text().splitlines())["head"]
    assert git("rev-parse", f"{head}^1") == git("rev-parse", "downstream")
    assert git("rev-parse", f"{head}^2") == git("rev-parse", "main")
    assert git("diff", "--name-only", "downstream", head) == "source"
    assert git("show", f"{head}:source") == "upstream"


@pytest.mark.parametrize("base,head", [("original", "prepared"), ("moved", "prepared"), ("original", "replaced")])
def test_merge_requires_expected_commits(tmp_path, base, head):
    repo = "flytiger-eco/miles-for-sail"
    pr = {
        "state": "open",
        "mergeable": True,
        "base": {"ref": "main", "sha": base},
        "head": {"ref": "sync", "repo": {"full_name": repo}, "sha": head},
    }
    stub = """
    gh() {
      if [[ "$*" == "api repos/$GH_REPO/pulls/$PR" ]]; then
        echo "$RESPONSE"
      else
        echo "$*" > request
        echo '{"merged":true}'
      fi
    }
    git() { return 0; }
    """
    env = dict(PATH=os.environ["PATH"], RESPONSE=json.dumps(pr), GH_REPO=repo, BRANCH="sync", PR="1")
    env.update(BASE="original", HEAD_SHA="prepared")
    result = subprocess.run(["bash", "-c", stub + STEPS["merge"]["run"]], cwd=tmp_path, env=env)
    request = tmp_path / "request"
    if base == "original" and head == "prepared":
        assert result.returncode == 0
        expected = f"api --method PUT repos/{repo}/pulls/1/merge -f merge_method=merge -f sha=prepared"
        assert request.read_text().strip() == expected
    else:
        assert result.returncode != 0
        assert not request.exists()
