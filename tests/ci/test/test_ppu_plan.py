"""Compare PPU routing with the native CUDA file and cluster backend selection."""

import json
import sys
from pathlib import Path

import pytest

from tests.ci import ci_policy, ppu_fast, run_suite
from tests.ci.ci_register import HWBackend, collect_tests, discover_ci_files, register_cpu_ci
from tests.ci.ppu_session_inputs import SESSION_INPUTS

register_cpu_ci(est_time=2, suite="stage-a-cpu", labels=[])


@pytest.fixture(scope="module")
def registrations():
    # Parse the checkout once without importing any GPU test or its dependencies.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(Path(__file__).resolve().parents[3])
        return collect_tests(discover_ci_files())


def _native_selection(registrations, inputs):
    policy = ci_policy.resolve_policy(inputs.cadence, set(inputs.raw_labels))
    hw = HWBackend.CUDA
    expected = {}
    for suite in run_suite.CI_SUITES[hw]:
        if suite in inputs.skipped_stages:
            continue
        selected, _ = run_suite.filter_tests(
            registrations,
            hw,
            suite,
            policy.admit_nightly_tests,
            set(policy.include_labels),
            policy.dispatch_arches,
            policy.absorb,
        )
        for backend, tests in run_suite.cluster_backend_groups(selected, hw, suite, policy.cluster_backends).items():
            for test in tests:
                expected[test.filename, backend] = test
    return expected


@pytest.mark.parametrize(
    "trigger",
    [
        "",
        "run-ci-image",
        "run-ci-all run-on-blackwell run-on-hopper",
        "run-ci-all",
        "run-ci-all run-on-kubernetes run-on-ray",
        "run-ci-precision run-ci-fsdp",
        "run-ci-sglang",
        "run-ci-ckpt",
        "run-ci-fsdp run-ci-weight-update",
        "run-ci-megatron",
        "run-ci-long",
        "run-ci-short run-ci-mooncake",
        "nightly",
        "nightly run-on-ray run-ci-long",
        *ci_policy.SCHEDULE_POLICIES,
    ],
)
def test_plan_matches_native_selection_by_file_and_backend(registrations, trigger):
    if trigger in ci_policy.SCHEDULE_POLICIES:
        inputs = ci_policy.resolve_workflow_inputs("schedule", trigger, "[]")
    else:
        inputs = ci_policy.resolve_workflow_inputs("pull_request", "", json.dumps(trigger.split()))
    expected = _native_selection(registrations, inputs)
    cases = ppu_fast.plan_cases(registrations, inputs.cadence, inputs.raw_labels, inputs.skipped_stages)
    assert len(cases) == len(expected)
    assert {(case.test.filename, case.backend): case.test for case in cases} == expected
    if trigger in ("run-ci-all", "nightly"):
        assert any(case.test.nightly and case.route == "fast" for case in cases) == (trigger == "nightly")
    for case in cases:
        filename = case.test.filename
        if filename in ppu_fast._PPU_SKIPS:
            assert case.route == "skipped" and case.reason == ppu_fast._PPU_SKIPS[filename]
        elif case.backend != "ray":
            assert case.route == "pending" and case.reason.strip(), filename
        elif filename.startswith("tests/fast-gpu/"):
            assert case.route == "fast", filename
        elif filename in ppu_fast._DISTRIBUTED_E2E:
            assert case.route == "distributed", filename
        elif filename in ppu_fast.STAGED_INPUTS:
            assert case.route == "training", filename
        else:
            assert case.route == "pending" and case.reason.strip(), filename


def test_path_owner_only_redirects_the_synchronous_recipe(registrations):
    saturday = ci_policy.resolve_workflow_inputs("schedule", "0 15 * * 6", "[]")
    args = registrations, saturday.cadence, saturday.raw_labels, saturday.skipped_stages
    selected = ppu_fast.plan_cases(*args)
    owned = ppu_fast.plan_cases(*args, path_owned=True)
    assert {case.test.filename for case in selected if case.route == "training"} == set(ppu_fast.STAGED_INPUTS)
    assert len(owned) == len(selected)
    assert {(case.test.filename, case.backend): case.route for case in owned} == {
        (case.test.filename, case.backend): "path" if case.test.filename == ppu_fast._GSM8K else case.route
        for case in selected
    }


def test_unvalidated_e2e_does_not_request_a_job(registrations, monkeypatch, tmp_path, capsys):
    test = next(
        r
        for r in registrations
        if r.backend == HWBackend.CUDA
        and r.filename.startswith("tests/e2e/")
        and r.filename not in ppu_fast.STAGED_INPUTS
        and r.filename not in ppu_fast._DISTRIBUTED_E2E
        and not r.disabled
        and not r.nightly
    )
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("CI_CADENCE", "regular")
    monkeypatch.setenv("CI_LABELS", "run-ci-all")
    monkeypatch.setenv("CI_SKIPPED", "")
    monkeypatch.setattr("sys.argv", ["ppu_fast"])
    monkeypatch.setattr(ppu_fast, "discover_ci_files", lambda: [test.filename])
    monkeypatch.setattr(ppu_fast, "collect_tests", lambda files: [test])
    ppu_fast.main()
    assert output.read_text().splitlines() == ["devices=[]", "gsm8k=[]"]
    log = capsys.readouterr().out
    assert "PPU_RESULT" not in log
    assert log.startswith("PPU_PENDING ")
    entry = json.loads(log.removeprefix("PPU_PENDING "))
    assert entry["file"] == test.filename and entry["devices"] == test.required_gpus
    assert entry["backend"] and entry["reason"]


@pytest.mark.parametrize(
    "label,devices,expected",
    [
        ("lora", 2, {"test_shared_outer_slots.py", "test_slot_checkpoint_resume.py"}),
        ("multi-lora", 2, {"test_shared_outer_slots.py"}),
        ("precision", 4, {"test_hf_attention_cp_relayout.py", "test_qwen3_5_cp_correctness.py"}),
    ],
)
def test_distributed_e2e_uses_native_script_and_device_count(
    registrations, monkeypatch, tmp_path, label, devices, expected
):
    regs = [r for r in registrations if r.filename in ppu_fast._DISTRIBUTED_E2E]
    cases = ppu_fast.plan_cases(regs, "regular", [f"run-ci-{label}"], [])
    assert not ppu_fast.select_staged_e2e(cases)
    groups = ppu_fast.select_files(cases)
    assert set(groups) == {devices}
    assert {Path(r.filename).name for r in groups[devices]} == expected

    calls = []

    def run(cmd, *, cwd):
        assert cwd is None
        calls.append(cmd[3:])
        return ppu_fast.subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(ppu_fast.subprocess, "run", run)
    for test in groups[devices]:
        assert ppu_fast.run_file(test, tmp_path / "unused.xml")
    assert calls == [[sys.executable, r.filename] for r in groups[devices]]


def test_sglang_uses_qwen3_and_stages_gsm8k_only_for_routing(registrations, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    chat = "tests/e2e/sglang/test_chat_input_ids_equivalence.py"
    routing = "tests/e2e/sglang/test_dp_aware_routing.py"
    cases = ppu_fast.plan_cases(registrations, "regular", ["run-ci-sglang"], [], path_owned=True)
    sessions = {filename for filename in SESSION_INPUTS if filename.startswith("tests/e2e/sglang/")}
    assert sorted(ppu_fast.select_staged_e2e(cases)) == sorted({chat, routing, *sessions})
    assert not ppu_fast.select_files(cases)
    assert ppu_fast.STAGED_INPUTS[chat] == ("Qwen3-0.6B",)
    assert ppu_fast.STAGED_INPUTS[routing] == ("Qwen3-0.6B", "gsm8k")
    assert ppu_fast.STAGED_INPUTS[ppu_fast.training_recipe("").filename] == ("Qwen2.5-0.5B-Instruct", "gsm8k")
    for filename in (chat, routing):
        recipe = ppu_fast.training_recipe(filename)
        assert recipe.required_gpus == 2
        assert not ppu_fast.plan_cases([recipe], "regular", ["run-ci-sglang"], [recipe.suite])
        assert not ppu_fast.plan_cases([recipe], "regular", ["run-ci-ckpt"], [])


def test_qwen3_lora_and_sft_use_staged_gsm8k(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    lora = "tests/e2e/megatron/model_scripts/test_qwen3_0_6b_lora_native_ci.py"
    sft = "tests/e2e/short/test_qwen3_0.6B_sft_snapshot_eval.py"
    recipes = [ppu_fast.training_recipe(filename) for filename in (lora, sft)]
    assert [ppu_fast.staged_timeout_minutes(recipe) for recipe in recipes] == [62, 60]
    for recipe in recipes:
        assert recipe.required_gpus == 2
        assert ppu_fast.STAGED_INPUTS[recipe.filename] == ("Qwen3-0.6B", "gsm8k")
    for label, expected in {
        "lora": {lora},
        "model-scripts": {lora},
        "eval": {sft},
        "short": {sft},
        "megatron": {lora, sft},
    }.items():
        cases = ppu_fast.plan_cases(recipes, "regular", [f"run-ci-{label}"], [])
        assert set(ppu_fast.select_staged_e2e(cases)) == expected


def test_checkpoint_scripts_use_isolated_two_device_jobs(registrations, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    expected = {
        "tests/e2e/ckpt/test_qwen3_0.6B_checkpoint_service.py",
        "tests/e2e/ckpt/test_qwen3_0.6B_ckpt.py",
    }
    cases = ppu_fast.plan_cases(registrations, "regular", ["run-ci-ckpt"], [])
    # Other checkpoint families also run under this label.
    selected = ppu_fast.select_staged_e2e(cases)
    assert all(selected.count(filename) == 1 for filename in expected)
    for filename in expected:
        recipe = ppu_fast.training_recipe(filename)
        assert recipe.required_gpus == 2
        assert ppu_fast.STAGED_INPUTS[filename] == ("Qwen3-0.6B", "dapo-math-17k")
        assert not ppu_fast.plan_cases([recipe], "regular", ["run-ci-ckpt"], [recipe.suite])


@pytest.mark.parametrize(
    "label,filename,devices,dataset",
    [
        ("fsdp", "test_qwen3_0.6B_megatron_fsdp_align.py", 2, "dapo-math-17k"),
        ("weight-update", "test_qwen3_0.6B_fsdp_disk_delta.py", 4, "gsm8k"),
    ],
)
def test_fsdp_staged_inputs_and_device_counts(registrations, monkeypatch, label, filename, devices, dataset):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    path = f"tests/e2e/fsdp/{filename}"
    labels = [f"run-ci-{label}"]
    cases = ppu_fast.plan_cases(registrations, "regular", labels, [])
    assert ppu_fast.select_staged_e2e(cases).count(path) == 1
    recipe = ppu_fast.training_recipe(path)
    assert recipe.required_gpus == devices
    assert ppu_fast.STAGED_INPUTS[path] == ("Qwen3-0.6B", dataset)
    assert not ppu_fast.plan_cases([recipe], "regular", labels, [recipe.suite])
