"""Exercise the downstream GHCR inventory with paginated local responses."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.mark.parametrize(
    "tags, expected",
    [
        ([], "absent"),
        (["pr-123-sail", "dev-sail"], "absent"),
        (["pr-12-sail"], "sole tag on sha256:abc"),
        (["pr-12-sail", "dev-sail", "pr-13-sail", "0.1.2-rc.1-sail"], "shares sha256:abc with 3 other tag(s)"),
        (None, None),
    ],
)
def test_sail_tag_inventory(tmp_path, tags, expected):
    path = Path(__file__).resolve().parents[3] / ".github/workflows/docker-pr-tag-cleanup.yml"
    job = yaml.safe_load(path.read_text())["jobs"]["inspect-sail-tag"]
    assert job["permissions"] == {"packages": "read"}
    assert "github.event.pull_request.head.repo.full_name == github.repository" in job["if"]
    assert "github.event_name == 'pull_request'" in job["if"]
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        '[[ "$*" == "api --paginate /orgs/org/packages/container/repo/versions?per_page=100" ]] || exit 2\n'
        "cat pages\n"
    )
    gh.chmod(0o755)
    if tags is not None:
        second = [{"name": "sha256:abc", "metadata": {"container": {"tags": tags}}}]
        (tmp_path / "pages").write_text("[]\n" + json.dumps(second))
    summary = tmp_path / "summary"
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", job["steps"][0]["run"]],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "org/repo",
            "PR_NUMBER": "12",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
    )
    if expected is None:
        assert result.returncode != 0 and not summary.exists()
    else:
        assert result.returncode == 0 and expected in summary.read_text()
