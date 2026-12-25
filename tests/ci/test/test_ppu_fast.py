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
    selected_by_device = ppu_fast.select_files(
        [regular, nightly, e2e], policy.cadence, policy.raw_labels, policy.skipped_stages
    )
    # Sunday gives dual-backend suites a second pass. The fast suite only runs on Ray.
    assert selected_by_device == ({} if cron == "0 15 * * 0" else {1: [regular, nightly]})


@pytest.mark.parametrize(
    "labels, selected",
    [
        ([], False),
        (["run-ci"], False),
        (["run-ci-ckpt"], False),
        (["run-ci-short"], True),
        (["run-ci-mooncake"], True),
        (["run-ci-image"], True),
        (["run-ci-all"], True),
    ],
)
def test_gsm8k_follows_registered_labels_outside_fast_matrix(labels, selected, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    regs = ppu_fast.collect_tests([ppu_fast._GSM8K])
    assert ppu_fast.select_gsm8k(regs, "regular", labels, []) == ([ppu_fast._GSM8K] if selected else [])
    assert ppu_fast.select_files(regs, "regular", labels, []) == {}


@pytest.mark.parametrize("cron", ci_policy.SCHEDULE_POLICIES)
def test_gsm8k_follows_scheduled_stage_filter(cron, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    regs = ppu_fast.collect_tests([ppu_fast._GSM8K])
    policy = ci_policy.resolve_workflow_inputs("schedule", cron, "[]")
    selected = ppu_fast.select_gsm8k(regs, policy.cadence, policy.raw_labels, policy.skipped_stages)
    assert selected == ([] if cron == "0 15 * * 0" else [ppu_fast._GSM8K])


def test_gsm8k_path_ownership_preserves_other_registered_recipes(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    regs = ppu_fast.collect_tests(sorted(ppu_fast._GSM8K_FILES))
    labels = ["run-ci-short", "run-ci-mooncake"]
    selected = ppu_fast.select_gsm8k(regs, "regular", labels, [])
    assert sorted(selected) == sorted(ppu_fast._GSM8K_FILES)
    by_label = ppu_fast.select_gsm8k(regs, "regular", labels, [], path_owned=True)
    assert sorted(by_label) == sorted(ppu_fast._GSM8K_FILES - {ppu_fast._GSM8K})
    assert ppu_fast.training_recipe("").filename == ppu_fast._GSM8K
    assert sorted(ppu_fast.training_recipe(file).required_gpus for file in selected) == [2, 2, 4, 8]
    with pytest.raises(ValueError, match="Unsupported"):
        ppu_fast.training_recipe("tests/e2e/short/test_other.py")


@pytest.mark.parametrize("cron", ci_policy.SCHEDULE_POLICIES)
def test_all_gsm8k_files_follow_stage_exclusions(cron, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    files = sorted(ppu_fast._GSM8K_FILES)
    regs = ppu_fast.collect_tests(files)
    policy = ci_policy.resolve_workflow_inputs("schedule", cron, "[]")
    selected = ppu_fast.select_gsm8k(regs, policy.cadence, policy.raw_labels, policy.skipped_stages)
    assert sorted(selected) == ([] if cron == "0 15 * * 0" else files)


def test_legacy_gsm8k_uses_eight_devices_and_its_registered_labels(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    file = "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short_legacy_api.py"
    recipe = ppu_fast.training_recipe(file)
    assert recipe.required_gpus == 8
    for label in ["run-ci-short", "run-ci-mooncake"]:
        assert ppu_fast.select_gsm8k([recipe], "regular", [label], []) == [file]
        assert not ppu_fast.select_gsm8k([recipe], "regular", [label], [recipe.suite])
    assert not ppu_fast.select_gsm8k([recipe], "regular", ["run-ci-eval"], [])


def test_gsm8k_eval_uses_its_own_labels_and_stage(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    regs = ppu_fast.collect_tests(sorted(ppu_fast._GSM8K_FILES))
    filename = "tests/e2e/short/test_qwen2.5_0.5B_fully_async_eval.py"
    recipe = ppu_fast.training_recipe(filename)
    assert recipe.required_gpus == 4
    for label in ["run-ci-fully-async", "run-ci-eval"]:
        assert ppu_fast.select_gsm8k(regs, "regular", [label], []) == [filename]
        assert not ppu_fast.select_gsm8k(regs, "regular", [label], [recipe.suite])
    assert filename not in ppu_fast.select_gsm8k(regs, "regular", ["run-ci-mooncake"], [])


def test_gsm8k_requires_an_enabled_registration(monkeypatch):
    other = _test("tests/e2e/short/test_other.py", ["short"], devices=2)
    disabled = _test(ppu_fast._GSM8K, ["short"], devices=2, disabled="paused")
    assert not ppu_fast.select_gsm8k([other, disabled], "regular", ["run-ci-all"], [])
    monkeypatch.setattr(ppu_fast, "collect_tests", lambda files: [disabled])
    with pytest.raises(ValueError, match="one enabled"):
        ppu_fast.training_recipe(ppu_fast._GSM8K)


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
    assert output.read_text().splitlines() == ["devices=[2]", "gsm8k=[]"]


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
    "workflow,job,step_id",
    [
        ("_run-ppu-fast.yml", "plan", "image"),
        ("ppu-m890-smoke.yml", "image", "resolve"),
        ("_run-ppu-training.yml", "image", "resolve"),
        ("run-ci-file.yml", "resolve-file-run", "ppu-image"),
    ],
)
def test_ppu_baseline_precedes_all_tags(tmp_path, workflow, job, step_id):
    root = Path(__file__).resolve().parents[3]
    steps = yaml.safe_load((root / ".github/workflows" / workflow).read_text())["jobs"][job]["steps"]
    step = next(s for s in steps if s.get("id") == step_id)
    directory = Path(".github/actions/resolve-dependency-refs")
    (tmp_path / directory).mkdir(parents=True)
    script = directory / "resolve-ppu-image.sh"
    (tmp_path / script).write_bytes((root / script).read_bytes())
    digest = "sha256:" + "a" * 64
    (tmp_path / directory / "sail-ci.json").write_text(json.dumps({"ppu_digest": digest}))
    repo = "flytiger-eco/miles-for-sail"
    output = tmp_path / "output"
    stub = """
    docker() {
        [[ "$*" == "buildx imagetools inspect $EXPECTED --raw" ]] || exit 2
        return "$INSPECT_STATUS"
    }
    export -f docker
    """
    for status in (1, 0):
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", stub + step["run"]],
            cwd=tmp_path,
            timeout=5,
            env={
                **os.environ,
                "GITHUB_EVENT_NAME": "pull_request",
                "GITHUB_REF": "refs/pull/42/merge",
                "GITHUB_REPOSITORY": repo,
                "GITHUB_OUTPUT": str(output),
                "TAG": "pr-42-ppu",
                "IMAGE": f"ghcr.io/{repo}:dev-ppu",
                "PR_NUMBER": "42",
                "EXPECTED": f"ghcr.io/{repo}@{digest}",
                "INSPECT_STATUS": str(status),
            },
        )
        assert result.returncode == status
        if status:
            assert not output.exists()
    assert output.read_text().strip() == f"ref=ghcr.io/{repo}@{digest}"


def test_cpu_baseline_is_downstream_only_and_respects_overrides(tmp_path):
    path = Path(__file__).resolve().parents[3] / ".github/actions/resolve-dependency-refs/action.yml"
    resolver = yaml.safe_load(path.read_text())["runs"]["steps"][0]["run"]
    baseline = {"sglang_commit": "a" * 40, "megatron_commit": "b" * 40}
    (tmp_path / "sail-ci.json").write_text(json.dumps(baseline))
    output = tmp_path / "output"

    def resolve(repo="flytiger-eco/miles-for-sail", megatron=""):
        output.write_text("")
        subprocess.run(
            ["bash", "-euo", "pipefail", "-c", resolver],
            cwd=tmp_path,
            env={
                **os.environ,
                "GITHUB_REPOSITORY": repo,
                "GITHUB_ACTION_PATH": str(tmp_path),
                "GITHUB_OUTPUT": str(output),
                "INPUT_MEGATRON_PR": megatron,
                "INPUT_SGLANG_PR": "",
                "PR_BODY": "",
            },
            check=True,
        )
        return dict(line.split("=", 1) for line in output.read_text().splitlines())

    assert resolve() == {"ci_sglang_pr": "a" * 40, "ci_megatron_pr": "b" * 40}
    assert resolve(megatron="#123") == {"ci_sglang_pr": "a" * 40, "ci_megatron_pr": "refs/pull/123/head"}
    assert resolve("radixark/miles") == {"ci_sglang_pr": "sglang-miles", "ci_megatron_pr": "miles-main"}
    (tmp_path / "release-lock.json").write_text(
        json.dumps({"sglang_commit": "release-s", "megatron_commit": "release-m"})
    )
    assert resolve() == {"ci_sglang_pr": "release-s", "ci_megatron_pr": "release-m"}


@pytest.mark.parametrize("tag", ["dev-ppu", "dev-ppu-202612140656", "pr-42-ppu", "dev-sail", "pr-42-sail"])
def test_explicit_image_tag_without_baseline(tmp_path, tag):
    script = Path(__file__).resolve().parents[3] / ".github/actions/resolve-dependency-refs/resolve-ppu-image.sh"
    output = tmp_path / "output"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'docker() { echo "$4" > inspected; printf image; }; export -f docker; bash "$1" "$2"',
            "test",
            str(script),
            tag,
        ],
        cwd=tmp_path,
        env={**os.environ, "GITHUB_REPOSITORY": "example/miles", "GITHUB_OUTPUT": str(output)},
        timeout=5,
    )
    inspected = tmp_path / "inspected"
    if tag.endswith("-sail"):
        assert result.returncode != 0
        assert not inspected.exists()
        assert not output.exists()
    else:
        assert result.returncode == 0
        assert inspected.read_text().strip() == f"ghcr.io/example/miles:{tag}"
        assert output.read_text().strip() == "ref=ghcr.io/example/miles@sha256:" + hashlib.sha256(b"image").hexdigest()


@pytest.mark.parametrize(
    "pr_number,base_hash,tag",
    [("42", "current", "dev-ppu"), ("42", "base", "pr-42-ppu"), ("", "base", "dev-ppu")],
)
def test_pins_matching_ppu_image(tmp_path, pr_number, base_hash, tag):
    root = Path(__file__).resolve().parents[3]
    plan = yaml.safe_load((root / ".github/workflows/_run-ppu-fast.yml").read_text())["jobs"]["plan"]
    step = next(step for step in plan["steps"] if step.get("id") == "image")
    output = tmp_path / "output"
    build = yaml.safe_load((root / ".github/workflows/ppu-docker-build.yml").read_text())["jobs"]["build"]
    assert plan["timeout-minutes"] > build["timeout-minutes"]
    # Both tags can be stale. Retry tag and metadata errors before trusting any digest.
    stub = """
    python3() {
        case "$*" in
            *" --rev HEAD^1") [[ -n "$PR_NUMBER" ]] || return 1; echo "$BASE_HASH" ;;
            *" --rev HEAD") echo current ;;
            *) command python3 "$@" ;;
        esac
    }
    sleep() { echo retry >> "$GITHUB_OUTPUT.retried"; }
    docker() {
        attempt=$(grep -c retry "$GITHUB_OUTPUT.retried" 2>/dev/null || true)
        if [[ "$5" == --raw ]]; then
            [[ "$4" == "ghcr.io/example/miles:$EXPECTED_TAG" ]] || exit 1
            [[ -n "$attempt" ]] || return 1
            if [[ "$attempt" == 3 ]]; then printf fresh; else printf old; fi
        else
            [[ "$4" == ghcr.io/example/miles@sha256:* ]] || exit 1
            hash=stale
            if [[ "$attempt" == 2 ]]; then return 1; fi
            if [[ "$attempt" == 3 ]]; then hash=current; fi
            printf '{"config":{"Labels":{"miles.image-inputs":"%s"}}}' "$hash"
        fi
    }
    export -f docker python3 sleep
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
            "GITHUB_BASE_REF": "main",
            "BASE_HASH": base_hash,
            "EXPECTED_TAG": tag,
        },
    )
    assert output.read_text().strip() == "ref=ghcr.io/example/miles@sha256:" + hashlib.sha256(b"fresh").hexdigest()
    assert (tmp_path / "output.retried").read_text().splitlines() == ["retry"] * 3


def test_changed_image_inputs_on_stacked_pr_fail_before_polling(tmp_path):
    root = Path(__file__).resolve().parents[3]
    script = root / ".github/actions/resolve-dependency-refs/resolve-ppu-image.sh"
    stub = """
    python3() { echo "$*"; }
    docker() { touch polled; return 1; }
    export -f python3 docker
    """
    result = subprocess.run(
        ["bash", "-c", stub + f'bash "{script}"'],
        cwd=tmp_path,
        env={**os.environ, "GITHUB_REPOSITORY": "example/miles", "GITHUB_BASE_REF": "parent", "PR_NUMBER": "42"},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 1
    assert "Only PRs targeting main" in result.stdout
    assert not (tmp_path / "polled").exists()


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


def test_gsm8k_has_one_owner_on_main_prs():
    workflows = Path(__file__).resolve().parents[3] / ".github/workflows"
    jobs = yaml.safe_load((workflows / "_run-ppu-fast.yml").read_text())["jobs"]
    workflow = yaml.safe_load((workflows / "ppu-docker-build.yml").read_text())
    docker = workflow["jobs"]
    # PyYAML parses the unquoted workflow key "on" as True.
    trigger = workflow[True]["pull_request"]
    assert trigger["branches"] == ["main"]
    assert set(trigger["types"]) == {"opened", "synchronize", "reopened", "edited"}
    assert docker["changes"]["if"] == "github.event.action != 'edited' || github.event.changes.base.ref.from != ''"
    paths = next(step for step in jobs["plan"]["steps"] if step.get("id") == "paths")
    inputs = next(step for step in docker["changes"]["steps"] if step.get("id") == "inputs")
    assert paths["if"] == "github.event_name == 'pull_request' && github.base_ref == 'main'"
    assert paths["run"] in inputs["run"]
    assert "needs.changes.outputs.train == 'true'" in docker["training"]["if"]
    plan = next(step for step in jobs["plan"]["steps"] if step.get("id") == "plan")
    assert plan["env"]["GSM8K_BY_PATH"] == "${{ steps.paths.outputs.train }}"
    assert jobs["gsm8k"]["if"] == "needs.plan.outputs.gsm8k != '[]'"
    assert jobs["gsm8k"]["with"]["test_file"] == "${{ matrix.file }}"
    assert jobs["gsm8k"]["strategy"]["matrix"]["file"] == "${{ fromJSON(needs.plan.outputs.gsm8k) }}"
    assert jobs["gsm8k"]["uses"] == docker["training"]["uses"] == "./.github/workflows/_run-ppu-training.yml"
    assert jobs["gsm8k"]["with"]["image_tag"] == "dev-ppu"
    assert "pr-{0}-ppu" in docker["training"]["with"]["image_tag"]
    assert "--variant ppu" in docker["build"]["steps"][-1]["run"]
    secret = {"PPU_UT_ROOT_AISW": "${{ secrets.PPU_UT_ROOT_AISW }}"}
    pr = yaml.safe_load((workflows / "pr-test.yml").read_text())["jobs"]["ppu-fast"]
    assert pr["secrets"] == jobs["gsm8k"]["secrets"] == docker["training"]["secrets"] == secret
    assert "PPU_UT_ROOT" not in str(jobs["run"])
    gate = yaml.safe_load((workflows / "_run-ppu-training.yml").read_text())["jobs"]["image"]["if"]
    assert (
        "github.event_name == 'schedule' && github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
        in gate
    )


def test_manual_ppu_build_uses_release_lock(tmp_path):
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ppu-training.yml").read_text())
    assert set(workflow[True]) == {"workflow_dispatch"}
    build = workflow["jobs"]["build"]
    assert build["if"] == (
        "github.repository == 'flytiger-eco/miles-for-sail' && (github.ref == 'refs/heads/v0.2.1' ||\n"
        " (github.ref == 'refs/heads/ci/v021-manual-ppu-build-train' && github.actor == 'kkodoo' "
        "&& github.triggering_actor == 'kkodoo'))"
    )
    steps = {s["id"]: s for s in build["steps"] if "id" in s}
    publish = steps["publish"]["with"]
    assert publish["file"] == "docker/Dockerfile.ppu" and publish["push"] is True
    assert "${{ github.run_id }}-${{ github.run_attempt }}-ppu" in publish["tags"]
    assert publish["build-args"].splitlines() == [
        "SGLANG_COMMIT=${{ steps.lock.outputs.sglang }}",
        "MEGATRON_COMMIT=${{ steps.lock.outputs.megatron }}",
    ]
    lock = Path(".github/scripts/ppu/release-lock.json")
    (tmp_path / lock).parent.mkdir(parents=True)
    pins = json.loads((root / lock).read_text())
    output = tmp_path / "output"
    for overrides in ({"release_branch": "release/v0.2.0"}, {"sglang_commit": ""}, {"megatron_commit": "main"}, {}):
        (tmp_path / lock).write_text(json.dumps({**pins, **overrides}))
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", steps["lock"]["run"]],
            cwd=tmp_path,
            env={**os.environ, "GITHUB_REF_NAME": "v0.2.1", "GITHUB_OUTPUT": str(output)},
            timeout=5,
        )
        if overrides:
            assert result.returncode and not output.read_text()
        else:
            assert result.returncode == 0
            assert output.read_text().splitlines() == [
                f"sglang={pins['sglang_commit']}",
                f"megatron={pins['megatron_commit']}",
            ]


@pytest.mark.parametrize("ref", ["refs/heads/v0.2.1", "refs/heads/ci/v021-manual-ppu-build-train"])
def test_manual_ppu_training_requires_the_published_digest(tmp_path, ref):
    workflows = Path(__file__).resolve().parents[3] / ".github/workflows"
    manual = yaml.safe_load((workflows / "ppu-training.yml").read_text())["jobs"]
    assert manual["build"]["outputs"]["digest"] == "${{ steps.publish.outputs.digest }}"
    train = manual["train"]
    assert train["needs"] == "build" and "if" not in train
    assert train["with"] == {"release_digest": "${{ needs.build.outputs.digest }}"}
    assert train["uses"] == "./.github/workflows/_run-ppu-training.yml"
    jobs = yaml.safe_load((workflows / "_run-ppu-training.yml").read_text())["jobs"]
    resolve = next(s for s in jobs["image"]["steps"] if s.get("id") == "resolve")
    assert resolve["env"]["DIGEST"] == "${{ inputs.release_digest }}"
    assert jobs["train"]["needs"] == "image"
    assert jobs["train"]["steps"][-1]["with"]["image"] == "${{ needs.image.outputs.ref }}"

    # A fallback to the ordinary resolver would silently succeed with a different image.
    fallback = tmp_path / ".github/actions/resolve-dependency-refs/resolve-ppu-image.sh"
    fallback.parent.mkdir(parents=True)
    fallback.write_text('echo "ref=baseline" >> "$GITHUB_OUTPUT"')
    repo = "flytiger-eco/miles-for-sail"
    digest = "sha256:" + "b" * 64
    output = tmp_path / "output"
    stub = 'docker() { [[ "$*" == "buildx imagetools inspect $EXPECTED --raw" ]] || exit 2; return "$STATUS"; }\n'
    for value, status in (("", 0), ("dev-ppu", 0), (digest, 1), (digest, 0)):
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", stub + resolve["run"]],
            cwd=tmp_path,
            timeout=5,
            env={
                **os.environ,
                "GITHUB_REPOSITORY": repo,
                "GITHUB_REF": ref,
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
                "DIGEST": value,
                "EXPECTED": f"ghcr.io/{repo}@{digest}",
                "STATUS": str(status),
            },
        )
        if value != digest or status:
            assert result.returncode and not output.exists()
        else:
            assert result.returncode == 0
            assert output.read_text().strip() == f"ref=ghcr.io/{repo}@{digest}"
