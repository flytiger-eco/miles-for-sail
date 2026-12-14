"""CPU checks for dependency refs selected from the source snapshot."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu")

ROOT = Path(__file__).resolve().parents[3]
ACTION = ROOT / ".github/actions/resolve-dependency-refs/action.yml"


@pytest.mark.parametrize(
    ("dispatch", "body", "lock", "expected"),
    [
        (("", ""), "", None, ("sglang-miles", "miles-main")),
        (("", ""), "", ("a" * 40, "b" * 40), ("a" * 40, "b" * 40)),
        (
            ("", "test-branch"),
            "ci-sglang-pr: #41\nci-megatron-pr: #42",
            ("a" * 40, "b" * 40),
            ("refs/pull/41/head", "test-branch"),
        ),
        (("#43", ""), "ci-sglang-pr: ignored", ("a" * 40, "b" * 40), ("refs/pull/43/head", "b" * 40)),
    ],
)
def test_shared_resolver_reads_the_selected_snapshot(tmp_path, dispatch, body, lock, expected):
    source = tmp_path / "tested-source"
    source.mkdir()
    if lock:
        (source / "release-lock.json").write_text(
            json.dumps(dict(zip(("sglang_commit", "megatron_commit"), lock, strict=True)))
        )
    output = tmp_path / "github-output"
    action = yaml.safe_load(ACTION.read_text())["runs"]["steps"][0]["run"]
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", action],
        cwd=source,
        env={
            "PATH": os.defpath,
            "INPUT_SGLANG_PR": dispatch[0],
            "INPUT_MEGATRON_PR": dispatch[1],
            "PR_BODY": body,
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == {
        "ci_sglang_pr": expected[0],
        "ci_megatron_pr": expected[1],
    }
