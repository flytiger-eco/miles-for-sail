"""Exercise Qwen3 MoE selection against the upstream CUDA declarations."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.ci import ppu_fast, ppu_staging
from tests.ci.ci_register import collect_tests, register_cpu_ci
from tests.ci.ppu_qwen30b_inputs import OUTPUT_STORE_R3, QWEN30B_INPUTS

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


def test_qwen30b_rollout_checkpoints_and_datasets():
    base = "tests/e2e/megatron/test_qwen3_30B_A3B"
    inputs = ppu_fast.STAGED_INPUTS
    dapo = ("Qwen3-30B-A3B", "dapo-math-17k", "aime-2024")
    for name in ("test_deepep_fp8.py", "test_deepep_fp8_bridge.py"):
        assert inputs[f"{base}/{name}"] == (*dapo, "Qwen3-30B-A3B-FP8")
    assert inputs[f"{base}/test_int4_rollout.py"] == dapo
    assert OUTPUT_STORE_R3 == {
        f"{base}_session_output_store_r3.py",
        f"{base}_5layer_output_store_r3.py",
        f"{base}_5layer_output_store_r3_pp2.py",
    }
    assert inputs[f"{base}_session_output_store_r3.py"] == ("Qwen3-30B-A3B",)
    for suffix in ("", "_pp2"):
        assert inputs[f"{base}_5layer_output_store_r3{suffix}.py"] == ("Qwen3-30B-A3B-5layer", "gsm8k")
    assert inputs["tests/e2e/short/test_dumper.py"] == ("Qwen3-30B-A3B", "gsm8k")
    assert inputs["tests/e2e/short/test_run_megatron.py"] == ("Qwen3-30B-A3B-5layer",)


def test_qwen30b_selection_preserves_cadence_and_cluster_backend(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    registrations = collect_tests(sorted(QWEN30B_INPUTS))
    labels = ["run-ci-megatron", "run-ci-replay", "run-ci-short", "run-on-ray"]
    all_files = set(QWEN30B_INPUTS)
    nightly_only = {"tests/e2e/megatron/test_qwen3_30B_A3B/test_dp_attention.py", "tests/e2e/short/test_dumper.py"}
    assert not ppu_fast.plan_cases(registrations, "regular", [], [])
    regular = ppu_fast.plan_cases(registrations, "regular", labels, [])
    assert sorted(ppu_fast.select_staged_e2e(regular)) == sorted(all_files - nightly_only)
    for cadence in ("nightly", "weekly"):
        cases = ppu_fast.plan_cases(registrations, cadence, ["run-on-ray"], [])
        assert sorted(ppu_fast.select_staged_e2e(cases)) == sorted(all_files)
        assert sorted(case.test.required_gpus for case in cases) == [4] * 9 + [8] * 4

    cases = ppu_fast.plan_cases(registrations, "regular", ["run-ci-mooncake", "run-on-kubernetes"], [])
    assert sorted((case.backend, case.route) for case in cases) == [
        ("kubernetes", "pending"),
        ("kubernetes", "pending"),
        ("ray", "training"),
    ]


@pytest.mark.parametrize("filename", sorted(QWEN30B_INPUTS))
def test_only_output_store_runs_use_deterministic_kernels_on_driver_and_ray(monkeypatch, filename):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    env = {"PPU_UT_ROOT": "/nas_aisw/test"}
    launch = Mock()
    monkeypatch.setattr(ppu_staging.os, "environ", env)
    monkeypatch.setattr(Path, "resolve", lambda path, **kwargs: path)
    monkeypatch.setattr(ppu_staging, "stage", Mock())
    monkeypatch.setattr(ppu_staging, "check_devices", Mock())
    monkeypatch.setattr(ppu_staging.os, "execv", launch)

    ppu_staging.main(filename)
    launch.assert_called_once()
    assert launch.call_args.args[1][-1] == filename
    for scope in (env, json.loads(env["MILES_SCRIPT_EXTRA_ENV_VARS"])):
        assert scope["HF_HUB_OFFLINE"] == "1"
        assert scope["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "false"
        for key in (
            "SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
        ):
            assert scope.get(key) == ("0" if filename in OUTPUT_STORE_R3 else None)
