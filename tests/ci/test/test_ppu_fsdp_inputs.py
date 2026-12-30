"""Check Qwen input staging against the native Ray file registrations."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.ci import ci_policy, ppu_fast, ppu_staging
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
    selected = {case.test.filename for case in cases}
    skipped = {case.test.filename for case in cases if case.route == "skipped"}
    assert skipped == selected & DETERMINISTIC_FILES
    assert sorted(ppu_fast.select_staged_e2e(cases)) == sorted(selected - skipped)
    for case in cases:
        if case.test.filename in skipped:
            assert case.backend == "ray" and "#81" in case.reason
            with pytest.raises(ValueError, match="#81"):
                ppu_fast.training_recipe(case.test.filename)
            continue
        assert (case.route, case.backend) == ("training", "ray")
        assert ppu_fast.training_recipe(case.test.filename) == case.test


def test_qwen_auxiliary_dataset_and_deterministic_inference_scope():
    assert {path: assets for path, assets in FSDP_INPUTS.items() if "aime-2024" in assets} == {
        "tests/e2e/ckpt/test_qwen3_5_0.8B_ckpt.py": ("Qwen3.5-0.8B", "dapo-math-17k", "aime-2024"),
        "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy.py": ("Qwen3-4B", "dapo-math-17k", "aime-2024"),
    }
    assert DETERMINISTIC_FILES == {path for path in FSDP_INPUTS if "true_on_policy" in path}


@pytest.mark.parametrize("filename", sorted(ppu_fast.STAGED_INPUTS))
def test_only_true_on_policy_forwards_deterministic_flags(monkeypatch, filename):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    # Exercise the original worker environment even while this file is quarantined.
    monkeypatch.delitem(ppu_fast._PPU_SKIPS, filename, raising=False)
    recipe = ppu_fast.training_recipe(filename)
    stage, check, launch = Mock(), Mock(), Mock()
    env = {"PPU_UT_ROOT": "/nas_aisw/test"}
    monkeypatch.setattr(ppu_staging.os, "environ", env)
    monkeypatch.setattr(Path, "resolve", lambda path, **kwargs: path)
    monkeypatch.setattr(ppu_staging, "stage", stage)
    monkeypatch.setattr(ppu_staging, "check_devices", check)
    monkeypatch.setattr(ppu_staging.os, "execv", launch)
    ppu_staging.main(filename)
    stage.assert_called_once_with(ppu_fast.STAGED_INPUTS[filename], Path("/nas_aisw/test"), Path("/root"))
    check.assert_called_once_with(recipe.required_gpus)
    launch.assert_called_once()
    assert launch.call_args.args[1][-1] == filename
    assert "PPU_UT_ROOT" not in env
    worker_env = json.loads(env["MILES_SCRIPT_EXTRA_ENV_VARS"])
    for key in ("SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS", "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"):
        if filename in DETERMINISTIC_FILES:
            assert env[key] == worker_env[key] == "0"
        else:
            assert key not in worker_env
            # A standalone SGLang server may use driver-only overrides.
            if "SGLANG_E2E_MODEL_PATH" not in env:
                assert key not in env
