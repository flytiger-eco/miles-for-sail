"""Select PPU fast tests and GSM8K training. Run each fast file in isolation."""

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

from tests.ci.ci_policy import resolve_policy
from tests.ci.ci_register import CIRegistry, HWBackend, collect_tests, discover_ci_files, file_timeout
from tests.ci.run_suite import CI_SUITES, filter_tests

# Skip before collection until the PPU image can install TorchTitan (torch >=2.14).
# The shared torch-native offload test also has the torchtitan label and must still run.
_TORCHTITAN = "TorchTitan requires torch >=2.14, the PPU image uses 2.13 (#72)"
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
}

# Split-K can round the same BF16 rows differently at packed and standalone
# sequence lengths in the DeepSeek grouped projection and Qwen K/V projections.
_SINGLE_SLICE_FILES = {
    "tests/fast-gpu/test_dsv41_thd_packing.py",
    "tests/fast-gpu/test_fsdp_gated_deltanet_packing.py",
}

_GSM8K = "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short.py"
# Only these training scripts use the staged Qwen and GSM8K inputs.
_GSM8K_FILES = {
    _GSM8K,
    "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short_legacy_api.py",
    "tests/e2e/short/test_qwen2.5_0.5B_fully_async_eval.py",
    "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_async_short.py",
}


def select_files(registrations, cadence, labels, skipped):
    fast = [r for r in registrations if r.filename.startswith("tests/fast-gpu/")]
    return _select_cuda(fast, cadence, labels, skipped)


def select_gsm8k(registrations, cadence, labels, skipped, *, path_owned=False):
    # Path ownership applies only to the original synchronous test. A label
    # can still select other training scripts in the same PR.
    files = _GSM8K_FILES - {_GSM8K} if path_owned else _GSM8K_FILES
    training = [r for r in registrations if r.filename in files]
    selected = _select_cuda(training, cadence, labels, skipped)
    return [test.filename for tests in selected.values() for test in tests]


def training_recipe(filename):
    filename = filename or _GSM8K
    if filename not in _GSM8K_FILES:
        raise ValueError("Unsupported PPU training file")
    tests = [r for r in collect_tests([filename]) if r.backend == HWBackend.CUDA and not r.disabled]
    if len(tests) != 1 or tests[0].required_gpus not in (2, 4, 8):
        raise ValueError(f"Expected one enabled PPU training registration for {filename}")
    return tests[0]


def _select_cuda(candidates, cadence, labels, skipped):
    policy = resolve_policy(cadence, set(labels))
    groups = defaultdict(dict)
    for suite in CI_SUITES[HWBackend.CUDA]:
        if suite in skipped:
            continue
        tests, _ = filter_tests(
            candidates,
            HWBackend.CUDA,
            suite,
            policy.admit_nightly_tests,
            set(policy.include_labels),
            policy.dispatch_arches,
            policy.absorb,
        )
        for test in tests:
            # Several CUDA architectures can select the same file. PPU runs it once.
            groups[test.required_gpus][test.filename] = test
    return {count: list(files.values()) for count, files in groups.items()}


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
    script = bootstraps_torchrun(Path(filename))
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
    groups = defaultdict(list)
    for count, tests in select_files(*inputs).items():
        for test in tests:
            reason = _PPU_SKIPS.get(test.filename)
            if reason is None:
                groups[count].append(test)
            elif args.devices is None:
                record = dict(file=test.filename, status="skipped", reason=reason, seconds=0, exit_code=None)
                print("PPU_RESULT", json.dumps(record))

    if args.devices is None:
        for count, tests in sorted(groups.items()):
            print(f"{count} PPU(s): {len(tests)} files, {sum(t.est_time for t in tests)}s estimated")
            for test in tests:
                print(test.filename)
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"devices={json.dumps(sorted(groups))}", file=output)
            training = select_gsm8k(*inputs, path_owned=os.environ.get("GSM8K_BY_PATH") == "true")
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
