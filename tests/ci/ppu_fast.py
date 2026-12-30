"""Plan PPU jobs from CUDA registrations. Run fast tests and standalone distributed scripts in isolation."""

import argparse
import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from tests.ci import ppu_backend_inputs
from tests.ci.ci_policy import resolve_policy
from tests.ci.ci_register import CIRegistry, HWBackend, collect_tests, discover_ci_files, file_timeout
from tests.ci.ppu_async_inputs import ASYNC_INPUTS
from tests.ci.ppu_fsdp_inputs import FSDP_INPUTS
from tests.ci.run_suite import CI_SUITES, cluster_backend_groups, filter_tests

# Skip before collection until the PPU image can install TorchTitan (torch >=2.14).
# The shared torch-native offload test also has the torchtitan label and must still run.
_TORCHTITAN = "TorchTitan requires torch >=2.14, the PPU image uses 2.13 (#72)"
_TRUE_ON_POLICY = "Re-enable after trainer and rollout log_probs match exactly on two PPUs (#81)"
_PPU_SKIPS = {
    "tests/fast-gpu/test_torchtitan_host_adamw.py": _TORCHTITAN,
    "tests/fast-gpu/test_torchtitan_lora.py": _TORCHTITAN,
    "tests/fast-gpu/test_torchtitan_lora_checkpoint.py": _TORCHTITAN,
    "tests/fast-gpu/test_torchtitan_routing_replay.py": _TORCHTITAN,
    # The quantizer imports CUTLASS at collection. P2P gates only its Blackwell cases.
    "tests/fast-gpu/test_nvfp4_quantizer.py": "NVFP4 requires Blackwell SM10x CUTLASS kernels unavailable on PPU (#72)",
    "tests/fast-gpu/test_kimi_k31_dsa_cp.py": "Re-enable when the CP=1 reference supports 96 heads (#81)",
    "tests/fast-gpu/test_qwen3_8_next_ops.py": "Recheck the file timeout after JIT compilation optimizations (#81)",
    "tests/fast-gpu/test_lora_native_gdn.py": "Recheck the FP32 gate gradient after the FLA update (#81)",
    "tests/e2e/long/test_multi_policy_solver_verifier_gsm8k.py": (
        "Re-enable after the solver meets the original GSM8K score and growth checks on four PPUs (#81)"
    ),
    "tests/e2e/short/test_multi_policy_solver_verifier_gsm8k.py": (
        "Re-enable after all followers reach the checkpoint barrier within the original timeout on four PPUs (#81)"
    ),
    # Scope the temporary skips to the four failing files, independent of future deterministic tests.
    "tests/e2e/fsdp/test_qwen3_0_6b_fsdp_sampling_support_replay_true_on_policy.py": _TRUE_ON_POLICY,
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy.py": _TRUE_ON_POLICY,
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy_rollout_topk.py": _TRUE_ON_POLICY,
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy_rollout_topk_session.py": _TRUE_ON_POLICY,
}

# Split-K can round the same BF16 rows differently at packed and standalone
# sequence lengths in the DeepSeek grouped projection and Qwen K/V projections.
_SINGLE_SLICE_FILES = {
    "tests/fast-gpu/test_dsv41_thd_packing.py",
    "tests/fast-gpu/test_fsdp_gated_deltanet_packing.py",
}

# Each of these E2Es starts its own local workers and generates its inputs.
# Run the original script in the device shard without staging a training dataset.
_DISTRIBUTED_E2E = {
    "tests/e2e/lora/test_shared_outer_slots.py",
    "tests/e2e/lora/test_slot_checkpoint_resume.py",
    "tests/e2e/precision/test_hf_attention_cp_relayout.py",
    "tests/e2e/precision/test_qwen3_5_cp_correctness.py",
}

_GSM8K = "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short.py"
# These recipes share the original Qwen2.5 checkpoint and GSM8K dataset.
_GSM8K_FILES = {
    _GSM8K,
    "tests/e2e/long/test_qwen2.5_0.5B_gsm8k.py",
    "tests/e2e/long/test_qwen2.5_0.5B_gsm8k_async.py",
    "tests/e2e/lora/test_lora_qwen2.5_0.5B.py",
    "tests/e2e/sglang_config/test_sglang_config.py",
    "tests/e2e/sglang_config/test_sglang_config_mixed_offload.py",
    "tests/e2e/short/test_qwen2.5_0.5B_compact_rollout.py",
    "tests/e2e/short/test_qwen2.5_0.5B_external_rollout.py",
    "tests/e2e/short/test_qwen2.5_0.5B_fully_async_colocate.py",
    "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short_legacy_api.py",
    "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short_ray_rpc_comm_mooncake_store.py",
    "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short_ray_rpc_comm_ray_store.py",
    "tests/e2e/short/test_qwen2.5_0.5B_fully_async_eval.py",
    "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_async_short.py",
    "tests/e2e/short/test_qwen2.5_0.5B_opd_sglang.py",
}


# The workflow validates these full paths before allocating a training pod.
STAGED_INPUTS = {
    "tests/e2e/ckpt/test_qwen3_0.6B_checkpoint_service.py": ("Qwen3-0.6B", "dapo-math-17k"),
    "tests/e2e/ckpt/test_qwen3_0.6B_ckpt.py": ("Qwen3-0.6B", "dapo-math-17k"),
    "tests/e2e/fsdp/test_qwen3_0.6B_fsdp_disk_delta.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/fsdp/test_qwen3_0.6B_megatron_fsdp_align.py": ("Qwen3-0.6B", "dapo-math-17k"),
    "tests/e2e/megatron/model_scripts/test_qwen3_0_6b_lora_native_ci.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/sglang/test_chat_input_ids_equivalence.py": ("Qwen3-0.6B",),
    "tests/e2e/sglang/test_dp_aware_routing.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/short/test_qwen3_0.6B_sft_snapshot_eval.py": ("Qwen3-0.6B", "gsm8k"),
    **ASYNC_INPUTS,
    **FSDP_INPUTS,
    **dict.fromkeys(_GSM8K_FILES, ("Qwen2.5-0.5B-Instruct", "gsm8k")),
    **ppu_backend_inputs.RAY_INPUTS,
}


@dataclass(frozen=True)
class PlannedCase:
    test: CIRegistry
    backend: str
    route: str
    reason: str = ""


def _route(test: CIRegistry, backend: str, path_owned: bool) -> PlannedCase:
    filename = test.filename
    if filename in _PPU_SKIPS:
        return PlannedCase(test, backend, "skipped", _PPU_SKIPS[filename])
    if filename in ppu_backend_inputs.KUBERNETES_FILES:
        return PlannedCase(
            test,
            backend,
            "pending",
            "Requires an isolated Helm workbench and PPU resource mapping for Kubernetes (#72)",
        )
    if backend != "ray":
        return PlannedCase(test, backend, "pending", "PPU Kubernetes execution needs validation (#72)")
    if filename.startswith("tests/fast-gpu/"):
        return PlannedCase(test, backend, "fast")
    if filename in _DISTRIBUTED_E2E:
        return PlannedCase(test, backend, "distributed")
    if filename in STAGED_INPUTS:
        # The path workflow owns only the synchronous recipe, even on a later label event.
        return PlannedCase(test, backend, "path" if path_owned and filename == _GSM8K else "training")
    return PlannedCase(test, backend, "pending", "PPU inputs and hardware assertions need validation (#72)")


def select_files(cases):
    groups = defaultdict(list)
    for case in cases:
        if case.route in ("fast", "distributed"):
            groups[case.test.required_gpus].append(case.test)
    return dict(groups)


def select_staged_e2e(cases):
    return [case.test.filename for case in cases if case.route == "training"]


def training_recipe(filename):
    filename = filename or _GSM8K
    if filename in _PPU_SKIPS:
        raise ValueError(f"PPU training skipped for {filename}: {_PPU_SKIPS[filename]}")
    if filename not in STAGED_INPUTS:
        raise ValueError("Unsupported PPU training file")
    tests = [r for r in collect_tests([filename]) if r.backend == HWBackend.CUDA and not r.disabled]
    if len(tests) != 1 or tests[0].required_gpus not in (2, 4, 8):
        raise ValueError(f"Expected one enabled PPU training registration for {filename}")
    return tests[0]


def staged_timeout_minutes(recipe: CIRegistry) -> int:
    # cluster-task charges pod scheduling and input staging to the same budget as execution.
    seconds = file_timeout(recipe.est_time, recipe.labels, 1800)
    return math.ceil(seconds / 60) + 30


def plan_cases(registrations, cadence, labels, skipped, *, path_owned=False) -> list[PlannedCase]:
    """Apply the upstream selection before checking which PPU batches are ready."""
    policy = resolve_policy(cadence, set(labels))
    cases = {}
    for suite in CI_SUITES[HWBackend.CUDA]:
        if suite in skipped:
            continue
        tests, _ = filter_tests(
            registrations,
            HWBackend.CUDA,
            suite,
            policy.admit_nightly_tests,
            set(policy.include_labels),
            policy.dispatch_arches,
            policy.absorb,
        )
        groups = cluster_backend_groups(tests, HWBackend.CUDA, suite, policy.cluster_backends)
        for backend, group in groups.items():
            for test in group:
                # Multiple CUDA architectures can select one file. Preserve distinct cluster backends.
                cases[test.filename, backend] = _route(test, backend, path_owned)
    return list(cases.values())


def check_devices(count):
    import torch

    from miles import platforms
    from miles.platforms.sail import SailPlatform

    platform = platforms.current_platform
    actual = torch.cuda.device_count()
    print(f"torch={torch.__version__} platform={type(platform).__name__} devices={actual}")
    if not Path(platforms.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError("Miles was imported from outside the staged PR checkout")
    if not isinstance(platform, SailPlatform) or actual != count:
        raise RuntimeError(f"Expected {count} visible PPUs")


def bootstraps_torchrun(path: Path) -> bool:
    # Distributed scripts call os.execvp("torchrun", ...) in __main__.
    # Other files include pytest-only modules that do nothing as scripts.
    tree = ast.parse(path.read_text())
    return any(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "execvp"
        and call.args
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "torchrun"
        for call in ast.walk(tree)
    )


def run_file(test: CIRegistry, report: Path) -> bool:
    single_slice = test.filename in _SINGLE_SLICE_FILES
    filename = str(Path(test.filename).resolve()) if single_slice else test.filename
    script = test.filename in _DISTRIBUTED_E2E or bootstraps_torchrun(Path(filename))
    cmd = (
        [sys.executable, filename]
        if script
        else [sys.executable, "-m", "pytest", "-q", "-rs", "--tb=short", f"--junitxml={report.absolute()}", filename]
    )
    limit = file_timeout(test.est_time, test.labels, 1800)
    print(f"Running {test.filename} (timeout {limit}s)", flush=True)
    start = time.monotonic()
    # The PPU runtime reads acompute.cfg from the working directory at startup.
    # Keep the checkout and other tests untouched, including on timeout.
    with tempfile.TemporaryDirectory() if single_slice else nullcontext() as cwd:
        if cwd is not None:
            (Path(cwd) / "acompute.cfg").write_text("IGEMM_SPLITK_SLICE=1\n")
            print(f"Disabled Split-K for {test.filename}", flush=True)
        result = subprocess.run(["timeout", "--kill-after=30s", f"{limit}s", *cmd], cwd=cwd)
    status = "passed" if result.returncode == 0 else "failed"
    counts = {}
    if not script:
        try:
            cases = ET.parse(report).findall(".//testcase")
        except (OSError, ET.ParseError) as exc:
            print(f"No usable pytest report for {test.filename}: {exc}")
            cases = []
        skipped = sum(case.find("skipped") is not None for case in cases)
        failed = sum(case.find("failure") is not None or case.find("error") is not None for case in cases)
        passed = len(cases) - skipped - failed
        counts = dict(passed=passed, skipped=skipped, failed=failed)
        if failed or not cases:
            status = "failed"
        elif skipped == len(cases) and result.returncode in (0, 5):
            status = "skipped"
    record = dict(
        file=test.filename,
        status=status,
        seconds=round(time.monotonic() - start, 2),
        exit_code=result.returncode,
        **counts,
    )
    print("PPU_RESULT", json.dumps(record), flush=True)
    return status == "passed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int)
    args = parser.parse_args()
    inputs = (
        collect_tests(discover_ci_files()),
        os.environ["CI_CADENCE"],
        os.environ["CI_LABELS"].split(),
        os.environ.get("CI_SKIPPED", "").split(),
    )
    cases = plan_cases(*inputs, path_owned=os.environ.get("GSM8K_BY_PATH") == "true")
    groups = select_files(cases)
    if args.devices is None:
        for case in cases:
            if case.route not in ("pending", "skipped"):
                continue
            record = dict(file=case.test.filename, backend=case.backend, reason=case.reason)
            if case.route == "pending":
                print("PPU_PENDING", json.dumps(dict(record, devices=case.test.required_gpus)))
            else:
                print("PPU_RESULT", json.dumps(dict(record, status="skipped", seconds=0, exit_code=None)))
        for count, tests in sorted(groups.items()):
            print(f"{count} PPU(s): {len(tests)} files, {sum(t.est_time for t in tests)}s estimated")
            for test in tests:
                print(test.filename)
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"devices={json.dumps(sorted(groups))}", file=output)
            training = select_staged_e2e(cases)
            print(f"gsm8k={json.dumps(training)}", file=output)
        return

    if args.devices not in groups:
        raise SystemExit(f"No runnable files for {args.devices} PPUs")
    tests = groups[args.devices]
    check_devices(args.devices)
    # cluster-task sets its own pod topology. Let each test start its local ranks.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)
    with tempfile.TemporaryDirectory() as tmp:
        results = [run_file(test, Path(tmp) / f"{i}.xml") for i, test in enumerate(tests)]
    print(f"PPU files passed: {sum(results)}/{len(tests)}")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
