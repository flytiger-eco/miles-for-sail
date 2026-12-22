"""Check the cluster-task mounts and run one existing fast GPU test on Zhenwu-M890."""

import gzip
import sys
from pathlib import Path

import pytest
import torch

from miles import platforms
from miles.platforms.sail import SailPlatform

TEST = "tests/fast-gpu/test_quantizer_ci.py::test_mxfp4_quantize_inverts_the_checkpoint_dequantizer"


def check_nas(run: str) -> None:
    nas = Path("/mnt/wl_nas")
    if not nas.is_mount() or not nas.samefile("/wl_nas"):
        raise RuntimeError("Expected /wl_nas mounted at /mnt/wl_nas")
    # Read only this run's staged checkout, without listing shared models or datasets.
    (archive,) = (nas / "devops" / run).glob("*/source.tar.gz")
    with gzip.open(archive) as source:
        if not source.read(1):
            raise RuntimeError("Empty checkout on NAS")
    print(f"/wl_nas -> {nas} verified, staged checkout readable")


def check_device() -> None:
    if not Path(platforms.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError(f"Expected the checked-out Miles, loaded {platforms.__file__}")
    platform = platforms.current_platform
    count = torch.cuda.device_count()
    name = platform.device_name()
    print(f"torch={torch.__version__} platform={type(platform).__name__} devices={count} name={name}")
    if not isinstance(platform, SailPlatform) or count != 1 or "M890" not in (name or ""):
        raise RuntimeError("Expected exactly one Zhenwu-M890 detected by Miles")


class SmokeResult:
    def __init__(self):
        self._reports: list[pytest.TestReport] = []

    def pytest_runtest_logreport(self, report):
        if report.nodeid == TEST:
            self._reports.append(report)

    @property
    def passed(self) -> bool:
        # A teardown skip or xfail can leave pytest's exit code at zero even after a passing call.
        return any(report.when == "call" for report in self._reports) and all(
            report.passed and not hasattr(report, "wasxfail") for report in self._reports
        )


if __name__ == "__main__":
    check_nas(sys.argv[1])
    check_device()
    result = SmokeResult()
    status = pytest.main(["-v", TEST], plugins=[result])
    if status or not result.passed:
        raise SystemExit(f"Expected a pass for {TEST} (pytest exit code {status})")
    torch.cuda.synchronize()
