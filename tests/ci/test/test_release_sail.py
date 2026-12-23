"""Exercise the manual GHCR promotion step against a local Docker CLI stub."""

import hashlib
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/release-sail.yml").read_text())
PROMOTE = next(step["run"] for step in WORKFLOW["jobs"]["promote"]["steps"] if "run" in step)
REPO = "ghcr.io/flytiger-eco/miles-for-sail"
VERSION = "0.1.2+v0.1.0-rc.1"
TARGET = f"{REPO}:0.1.2-v0.1.0-rc.1-sail"
MANIFEST = b'{"schemaVersion":2,"manifests":[]}'
DIGEST = "sha256:" + hashlib.sha256(MANIFEST).hexdigest()


@pytest.fixture
def promote(tmp_path):
    (tmp_path / "source").write_bytes(MANIFEST)
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/bash
set -eu
echo "$*" >> calls
[[ $1 == buildx && $2 == imagetools ]]
case "$3" in
    inspect)
        [[ $5 == --raw ]]
        if [[ "$4" == "$REPO:$SOURCE_TAG" ]]; then
            cat source
        elif [[ "$4" != "$TARGET" ]]; then
            exit 2
        elif [[ -f target ]]; then
            cat target
        else
            echo "ERROR: $4: ${LOOKUP_ERROR:-not found}" >&2
            exit 1
        fi
        ;;
    create)
        [[ $4 == --prefer-index=false && $5 == --tag && $6 == "$TARGET" && $7 == "$REPO@$DIGEST" ]]
        cp "${PUBLISH_FROM:-source}" target
        ;;
    *) exit 2 ;;
esac
"""
    )
    docker.chmod(0o755)

    def run(**overrides):
        return subprocess.run(
            ["bash", "-eo", "pipefail", "-c", PROMOTE],
            cwd=tmp_path,
            env={
                "PATH": f"{tmp_path}:{os.environ['PATH']}",
                "GITHUB_REPOSITORY": "FlyTiger-Eco/Miles-For-Sail",
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
                "REPO": REPO,
                "TARGET": TARGET,
                "DIGEST": DIGEST,
                "SOURCE_TAG": "dev-sail",
                "VERSION": VERSION,
                "DRY_RUN": "false",
                **overrides,
            },
            capture_output=True,
            text=True,
        )

    return run


@pytest.mark.parametrize("source_tag", ["dev-sail", "dev-sail-202612140656"])
def test_promotes_by_digest_and_reuses_the_same_tag_on_retry(promote, tmp_path, source_tag):
    for _ in range(2):
        result = promote(SOURCE_TAG=source_tag)
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "target").read_bytes() == MANIFEST
    assert (tmp_path / "calls").read_text().count("imagetools create") == 1
    assert (tmp_path / "summary").read_text().count(f"docker pull {REPO}@{DIGEST}") == 2


def test_unavailable_source_stops_before_tag_creation(promote, tmp_path):
    (tmp_path / "source").unlink()
    assert promote().returncode != 0
    assert "imagetools create" not in (tmp_path / "calls").read_text()
    assert not (tmp_path / "summary").exists()


def test_conflicting_version_is_never_overwritten(promote, tmp_path):
    (tmp_path / "target").write_bytes(b"other manifest")
    result = promote()
    assert result.returncode != 0
    assert "already points to" in result.stdout
    assert "imagetools create" not in (tmp_path / "calls").read_text()
    assert not (tmp_path / "summary").exists()


@pytest.mark.parametrize("error", ["unauthorized", "503 Service Unavailable", "connection timed out"])
def test_registry_error_does_not_trigger_publication(promote, tmp_path, error):
    result = promote(LOOKUP_ERROR=error)
    assert result.returncode != 0
    assert error in result.stderr
    assert "imagetools create" not in (tmp_path / "calls").read_text()
    assert not (tmp_path / "summary").exists()


def test_verify_after_publication_and_reject_conflicting_retry(promote, tmp_path):
    (tmp_path / "wrong").write_bytes(b"unexpected digest")
    result = promote(PUBLISH_FROM="wrong")
    assert result.returncode != 0
    assert f"Expected {DIGEST}" in result.stdout
    retry = promote()
    assert retry.returncode != 0
    assert "already points to" in retry.stdout
    assert (tmp_path / "calls").read_text().count("imagetools create") == 1
    assert not (tmp_path / "summary").exists()


@pytest.mark.parametrize("inputs", [{"SOURCE_TAG": "latest-sail"}, {"VERSION": "0.1.2+v0.1.0"}])
def test_invalid_input_stops_before_registry_access(promote, tmp_path, inputs):
    assert promote(**inputs).returncode != 0
    assert not (tmp_path / "calls").exists()


def test_previews_cannot_replace_pending_promotions_of_the_same_version():
    # A source tag must never split real promotions targeting the same version.
    assert WORKFLOW["concurrency"] == {
        "group": "${{ inputs.dry_run && 'sail-preview' || 'sail-prerelease' }}-${{ inputs.prerelease_version }}",
        "cancel-in-progress": False,
    }


@pytest.mark.parametrize("existing", [False, True])
def test_preview_uses_read_access_and_never_publishes(promote, tmp_path, existing):
    jobs = WORKFLOW["jobs"]
    assert jobs["preview"]["permissions"] == {"packages": "read"}
    assert jobs["preview"]["steps"] == jobs["promote"]["steps"]
    assert jobs["promote"]["if"].endswith("&& !inputs.dry_run")
    assert jobs["preview"]["if"].endswith("&& inputs.dry_run")
    if existing:
        (tmp_path / "target").write_bytes(MANIFEST)
    result = promote(DRY_RUN="true")
    assert result.returncode == 0, result.stderr
    assert "imagetools create" not in (tmp_path / "calls").read_text()
    assert (tmp_path / "target").exists() == existing
    summary = (tmp_path / "summary").read_text()
    assert TARGET in summary and DIGEST in summary
    assert ("unchanged" if existing else "create") in summary


def test_preview_rejects_conflicting_target(promote, tmp_path):
    (tmp_path / "target").write_bytes(b"original")
    assert promote(DRY_RUN="true").returncode != 0
    assert (tmp_path / "target").read_bytes() == b"original"
    assert "imagetools create" not in (tmp_path / "calls").read_text()
