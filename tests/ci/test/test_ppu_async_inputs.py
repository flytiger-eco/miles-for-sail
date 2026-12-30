"""Check Ray training selection with the upstream registrations and PPU inputs."""

from pathlib import Path

import pytest

from tests.ci import ci_policy, ppu_fast
from tests.ci.ci_register import collect_tests, register_cpu_ci
from tests.ci.ppu_async_inputs import ASYNC_INPUTS

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.mark.parametrize(
    "filename,label,devices,minutes",
    [
        ("long/test_multi_policy_solver_verifier_gsm8k.py", "long", 4, 114),
        ("short/test_multi_policy_solver_verifier_gsm8k.py", "multi-policy", 4, 197),
        ("ckpt/test_fully_async_ckpt.py", "ckpt", 8, 60),
        ("ckpt/test_fully_async_ckpt_missing_step.py", "fully-async", 8, 60),
        ("megatron/test_qwen3_4b_fully_async_eval.py", "eval", 8, 80),
        ("megatron/test_qwen3_4B_muon_offload_disk.py", "miles-plugin", 4, 60),
        ("megatron/test_qwen3_4B_offload_disk.py", "megatron", 4, 60),
        ("megatron/test_qwen3_4B_offload_disk_stream.py", "miles-plugin", 4, 60),
        ("megatron/test_qwen3_4B_offload_disaggregated.py", "weight-update", 8, 60),
        ("megatron/test_qwen3_4B_ppo.py", "megatron", 4, 62),
        ("megatron/test_qwen3_4B_variable_gbs.py", "megatron", 4, 60),
    ],
)
def test_async_training_uses_native_registration(monkeypatch, filename, label, devices, minutes):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    path = f"tests/e2e/{filename}"
    # Validate the original budgets separately from the temporary PPU skips.
    monkeypatch.delitem(ppu_fast._PPU_SKIPS, path, raising=False)
    recipe = ppu_fast.training_recipe(path)
    assert recipe.required_gpus == devices
    assert ppu_fast.staged_timeout_minutes(recipe) == minutes
    labels = [f"run-ci-{label}"]
    (case,) = ppu_fast.plan_cases([recipe], "regular", labels, [], path_owned=True)
    assert (case.test.filename, case.backend, case.route) == (path, "ray", "training")
    assert not ppu_fast.plan_cases([recipe], "regular", [], [])
    assert not ppu_fast.plan_cases([recipe], "regular", labels, [recipe.suite])


def test_async_training_cadence_and_combined_labels(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    registrations = collect_tests(sorted(ASYNC_INPUTS))
    long = "tests/e2e/long/test_multi_policy_solver_verifier_gsm8k.py"
    short = "tests/e2e/short/test_multi_policy_solver_verifier_gsm8k.py"
    assert ASYNC_INPUTS[long] == ASYNC_INPUTS[short] == ("Qwen2.5-0.5B-Instruct", "Qwen3-0.6B", "gsm8k")
    assert ASYNC_INPUTS["tests/e2e/megatron/test_qwen3_4B_ppo.py"] == ("Qwen3-4B", "dapo-math-17k", "aime-2024")

    def selected(cadence, labels, skipped=()):
        cases = ppu_fast.plan_cases(registrations, cadence, labels, skipped)
        selected_files = {case.test.filename for case in cases}
        skipped_files = selected_files & {long, short}
        assert {case.test.filename for case in cases if case.route == "skipped"} == skipped_files
        assert sorted(ppu_fast.select_staged_e2e(cases)) == sorted(selected_files - skipped_files)
        for case in cases:
            if case.test.filename in skipped_files:
                assert "#81" in case.reason
                with pytest.raises(ValueError, match="#81"):
                    ppu_fast.training_recipe(case.test.filename)
        return sorted(selected_files)

    labels = ["run-ci-long", "run-ci-ckpt", "run-ci-megatron", "run-ci-miles-plugin"]
    assert selected("regular", labels) == sorted(ASYNC_INPUTS)
    assert selected("regular", ["run-ci-long"]) == [long, short]
    assert selected("regular", ["run-ci-image"]) == sorted(set(ASYNC_INPUTS) - {long})
    assert selected("nightly", ["nightly"]) == sorted(set(ASYNC_INPUTS) - {long})
    for day, expected in ((6, sorted(ASYNC_INPUTS)), (0, [])):
        policy = ci_policy.resolve_workflow_inputs("schedule", f"0 15 * * {day}", "[]")
        assert selected(policy.cadence, policy.raw_labels, policy.skipped_stages) == expected
