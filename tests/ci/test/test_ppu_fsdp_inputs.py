"""Check Qwen input staging against the native Ray file registrations."""

import json
from pathlib import Path

import pytest

from tests.ci import ci_policy, ppu_fast
from tests.ci.ci_register import collect_tests, register_cpu_ci
from tests.ci.ppu_fsdp_inputs import DETERMINISTIC_FILES, FSDP_INPUTS

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.mark.parametrize(
    "trigger,devices",
    [
        ("", []),
        ("run-ci-fsdp", [2, 2, 2, 2, 4, 8]),
        ("run-ci-replay", [2, 2, 2]),
        ("run-ci-sglang", [2, 2, 2]),
        ("run-ci-ckpt", [2, 4]),
        ("run-ci-weight-update", [4, 4]),
        ("run-ci-megatron", [4]),
        ("run-ci-long", [2, 4]),
        ("run-ci-image", [2, 2, 2, 2, 2, 4, 4, 4, 8]),
        ("nightly", [2, 2, 2, 2, 2, 4, 4, 4, 8]),
        ("run-ci-fsdp run-ci-ckpt run-ci-weight-update run-ci-long", [2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 8]),
    ],
)
def test_qwen_training_selection(monkeypatch, trigger, devices):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    registrations = collect_tests(list(FSDP_INPUTS))
    inputs = ci_policy.resolve_workflow_inputs("pull_request", "", json.dumps(trigger.split()))
    cases = ppu_fast.plan_cases(registrations, inputs.cadence, inputs.raw_labels, inputs.skipped_stages)
    assert sorted(case.test.required_gpus for case in cases) == devices
    for case in cases:
        assert (case.route, case.backend) == ("training", "ray")
        assert ppu_fast.training_recipe(case.test.filename) == case.test


def test_qwen_auxiliary_dataset_and_deterministic_inference_scope():
    assert {path: assets for path, assets in FSDP_INPUTS.items() if "aime-2024" in assets} == {
        "tests/e2e/ckpt/test_qwen3_5_0.8B_ckpt.py": ("Qwen3.5-0.8B", "dapo-math-17k", "aime-2024"),
        "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy.py": ("Qwen3-4B", "dapo-math-17k", "aime-2024"),
    }
    assert DETERMINISTIC_FILES == {path for path in FSDP_INPUTS if "true_on_policy" in path}
