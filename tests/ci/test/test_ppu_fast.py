"""Guard the mapping from PR Test policy to fast PPU jobs."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.ci import ci_policy, ppu_fast
from tests.ci.ci_register import CIRegistry, HWBackend, register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


def _test(path, labels, *, devices=1, **kwargs):
    return CIRegistry(
        backend=HWBackend.CUDA,
        filename=path,
        est_time=10,
        suite="stage-b-2-gpu-h200",
        hardware=["hopper", "blackwell"],
        labels=labels,
        num_gpus=devices,
        **kwargs,
    )


def test_same_pr_policy_selects_fast_files_once_and_preserves_device_count():
    fast = _test("tests/fast-gpu/test_one.py", ["precision", "fsdp"])
    pair = _test("tests/fast-gpu/test_two.py", ["fsdp"], devices=2)
    nightly = _test("tests/fast-gpu/test_night.py", ["precision"], nightly=True)
    registrations = [
        fast,
        pair,
        nightly,
        _test("tests/fast-gpu/test_disabled.py", ["precision"], disabled="not supported"),
        _test("tests/e2e/test_other.py", ["precision"]),
    ]
    select = ppu_fast.select_files
    assert select(registrations, "regular", [], []) == {}
    assert select(registrations, "regular", ["run-ci-precision"], []) == {1: [fast]}
    assert select(registrations, "regular", ["run-ci-precision"], [fast.suite]) == {}
    for labels in (["run-ci-fsdp", "run-ci-precision"], ["run-ci-image"], ["run-ci-all"]):
        assert select(registrations, "regular", labels, []) == {1: [fast], 2: [pair]}
    assert select(registrations, "nightly", ["nightly"], []) == {1: [fast, nightly], 2: [pair]}


@pytest.mark.parametrize("cron", ci_policy.SCHEDULE_POLICIES)
def test_ppu_schedule_honors_cadence_and_stage_exclusions(cron):
    regular = _test("tests/fast-gpu/test_regular.py", ["precision"])
    nightly = _test("tests/fast-gpu/test_nightly.py", ["precision"], nightly=True)
    e2e = _test("tests/e2e/test_training.py", ["precision"])
    policy = ci_policy.resolve_workflow_inputs("schedule", cron, "[]")
    groups = ppu_fast.select_files([regular, nightly, e2e], policy.cadence, policy.raw_labels, policy.skipped_stages)
    # Sunday gives dual-backend suites a second pass. The fast suite only runs on Ray.
    assert groups == ({} if cron == "0 15 * * 0" else {1: [regular, nightly]})


def test_ppu_planner_reports_skipped_files_without_reserving_devices(tmp_path, monkeypatch, capsys):
    titan = _test("tests/fast-gpu/test_torchtitan_host_adamw.py", ["torchtitan"])
    nvfp4 = _test("tests/fast-gpu/test_nvfp4_quantizer.py", ["precision"], devices=2)
    shared = _test("tests/fast-gpu/test_torch_native_offload.py", ["torchtitan", "fsdp"], devices=2)
    known_issues = [
        _test("tests/fast-gpu/test_kimi_k31_dsa_cp.py", ["precision"], devices=2),
        _test("tests/fast-gpu/test_qwen3_8_next_ops.py", ["miles-plugin"]),
        _test("tests/fast-gpu/test_lora_native_gdn.py", ["lora"], devices=2),
    ]
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("CI_CADENCE", "regular")
    monkeypatch.setenv("CI_LABELS", "run-ci-all")
    monkeypatch.delenv("CI_SKIPPED", raising=False)
    monkeypatch.setattr(sys, "argv", ["ppu_fast"])
    monkeypatch.setattr(ppu_fast, "discover_ci_files", lambda: [])
    monkeypatch.setattr(ppu_fast, "collect_tests", lambda files: [titan, nvfp4, shared, *known_issues])

    ppu_fast.main()
    lines = capsys.readouterr().out.splitlines()
    skips = [json.loads(line.removeprefix("PPU_RESULT ")) for line in lines if line.startswith("PPU_RESULT ")]
    reasons = {row["file"]: row["reason"] for row in skips}
    assert set(reasons) == {test.filename for test in [titan, nvfp4, *known_issues]}
    assert all(row["status"] == "skipped" and row["reason"] for row in skips)
    assert all("#81" in reasons[test.filename] for test in known_issues)
    assert [line for line in lines if line.startswith("tests/")] == [shared.filename]
    assert output.read_text().strip() == "devices=[2]"


@pytest.mark.parametrize(
    "xml,code,status",
    [
        ("<testcase/>", 0, "passed"),
        ("<testcase><skipped/></testcase>", 0, "skipped"),
        ("<testcase/><testcase><skipped/></testcase>", 0, "passed"),
        ("<testcase><failure/></testcase>", 1, "failed"),
        ("<testcase/>", 124, "failed"),
        ("", 0, "failed"),
        ("<testcase>", 1, "failed"),
    ],
)
def test_file_result_requires_a_real_pass(tmp_path, monkeypatch, capsys, xml, code, status):
    path = tmp_path / "test_example.py"
    path.write_text("def test_works(): pass")
    report = tmp_path / "report.xml"
    report.write_text(f"<testsuite>{xml}</testsuite>")

    def run(cmd, *, cwd):
        assert cwd is None
        assert cmd[4:6] == ["-m", "pytest"] and cmd[-1] == str(path)
        return ppu_fast.subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(ppu_fast.subprocess, "run", run)
    assert ppu_fast.run_file(_test(str(path), ["precision"]), report) == (status == "passed")
    assert json.loads(capsys.readouterr().out.split("PPU_RESULT ")[1])["status"] == status


def test_torchrun_bootstrap_executes_as_a_script(tmp_path, monkeypatch):
    path = tmp_path / "test_dist.py"
    path.write_text("if __name__ == '__main__':\n    os.execvp('torchrun', ['torchrun', __file__])")

    def run(cmd, *, cwd):
        assert cwd is None
        assert cmd[3:] == [sys.executable, str(path)]
        return ppu_fast.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ppu_fast.subprocess, "run", run)
    assert ppu_fast.run_file(_test(str(path), ["precision"]), tmp_path / "unused.xml")


@pytest.mark.parametrize(
    "filename,code",
    [
        ("test_dsv41_thd_packing.py", 124),
        ("test_fsdp_gated_deltanet_packing.py", 0),
        ("test_lora_native_gdn.py", 0),
    ],
)
def test_split_k_is_scoped_to_packing_subprocesses(tmp_path, monkeypatch, filename, code):
    path = Path("tests/fast-gpu") / filename
    source = path.read_text()
    monkeypatch.chdir(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(source)
    config = Path("acompute.cfg")
    config.write_text("original\n")
    report = Path("report.xml")
    isolated = []

    def run(cmd, *, cwd):
        if filename == "test_lora_native_gdn.py":
            assert cwd is None and cmd[-1] == str(path)
        else:
            isolated.append(Path(cwd))
            assert (Path(cwd) / "acompute.cfg").read_text() == "IGEMM_SPLITK_SLICE=1\n"
            assert cmd[-1] == str(path.resolve())
        if "-m" in cmd:
            assert f"--junitxml={report.resolve()}" in cmd
            report.write_text("<testsuite><testcase/></testsuite>")
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(ppu_fast.subprocess, "run", run)
    assert ppu_fast.run_file(_test(str(path), []), report) == (code == 0)
    assert config.read_text() == "original\n"
    assert all(not directory.exists() for directory in isolated)


@pytest.mark.parametrize(
    "pr_number,base_hash,tag",
    [("42", "current", "dev-sail"), ("42", "base", "pr-42-sail"), ("", "base", "dev-sail")],
)
def test_pins_matching_sail_image(tmp_path, pr_number, base_hash, tag):
    root = Path(__file__).resolve().parents[3]
    plan = yaml.safe_load((root / ".github/workflows/_run-ppu-fast.yml").read_text())["jobs"]["plan"]
    step = next(step for step in plan["steps"] if step.get("id") == "image")
    output = tmp_path / "output"
    # The first PR digest has stale inputs. Only a later publication can satisfy the planner.
    stub = """
    python3() {
        case "$*" in
            *" --rev HEAD^1") [[ -n "$PR_NUMBER" ]] || return 1; echo "$BASE_HASH" ;;
            *" --rev HEAD") echo current ;;
            *) command python3 "$@" ;;
        esac
    }
    sleep() { touch "$GITHUB_OUTPUT.retried"; }
    docker() {
        if [[ "$5" == --raw ]]; then
            [[ "$4" == "ghcr.io/example/miles:$EXPECTED_TAG" ]] || exit 1
            if [[ "$EXPECTED_TAG" == dev-sail || -e "$GITHUB_OUTPUT.retried" ]]; then printf fresh; else printf old; fi
        else
            [[ "$4" == ghcr.io/example/miles@sha256:* ]] || exit 1
            hash=stale
            if [[ -e "$GITHUB_OUTPUT.retried" ]]; then hash=current; fi
            printf '{"config":{"Labels":{"miles.image-inputs":"%s"}}}' "$hash"
        fi
    }
    """
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", stub + step["run"]],
        check=True,
        timeout=10,
        cwd=root,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "example/miles",
            "PR_NUMBER": pr_number,
            "BASE_HASH": base_hash,
            "EXPECTED_TAG": tag,
        },
    )
    assert output.read_text().strip() == "ref=ghcr.io/example/miles@sha256:" + hashlib.sha256(b"fresh").hexdigest()
    assert (tmp_path / "output.retried").exists() == (tag != "dev-sail")


def test_ppu_gates_same_repository_prs_and_default_branch_schedules():
    workflows = Path(__file__).resolve().parents[3] / ".github/workflows"
    caller = yaml.safe_load((workflows / "pr-test.yml").read_text())["jobs"]["ppu-fast"]
    jobs = yaml.safe_load((workflows / "_run-ppu-fast.yml").read_text())["jobs"]
    for gate in (caller["if"], jobs["plan"]["if"]):
        assert "github.repository == 'flytiger-eco/miles-for-sail'" in gate
        assert (
            "github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository"
            in gate
        )
        assert (
            "github.event_name == 'schedule' && github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
            in gate
        )
        assert "workflow_dispatch" not in gate
    assert "!inputs.ref" in caller["if"]
    assert "needs.stage-a-cpu.result == 'success'" in caller["if"]
    assert "needs.resolve-ci-policy.outputs.bypass_fastfail" in caller["if"]
    for key in ("raw_labels", "cadence", "skipped_stages"):
        assert f"needs.resolve-ci-policy.outputs.{key}" in caller["with"][key]
    assert "github.actor != 'dependabot[bot]'" in jobs["plan"]["if"]
    assert jobs["run"]["if"] == "needs.plan.outputs.devices != '[]'"
    assert jobs["run"]["strategy"]["fail-fast"] is False
    assert jobs["run"]["steps"][-1]["with"]["nproc_per_node"] == "${{ matrix.devices }}"
