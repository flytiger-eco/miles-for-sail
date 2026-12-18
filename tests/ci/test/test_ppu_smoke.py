"""Check how the one-PPU smoke job handles pytest's separate phase reports."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

SMOKE = runpy.run_path(str(Path(__file__).resolve().parents[3] / ".github/scripts/ppu/smoke_m890.py"))
TARGET = SMOKE["TEST"]


def test_only_the_selected_test_can_pass_the_smoke_check():
    result = SMOKE["SmokeResult"]()
    result.pytest_runtest_logreport(SimpleNamespace(nodeid=TARGET, when="setup", passed=True))
    result.pytest_runtest_logreport(SimpleNamespace(nodeid="other", when="call", passed=True))
    assert not result.passed
    for phase in ("call", "teardown"):
        result.pytest_runtest_logreport(SimpleNamespace(nodeid=TARGET, when=phase, passed=True))
    assert result.passed


@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param({"passed": False}, id="skip-or-failure"),
        pytest.param({"passed": False, "wasxfail": "expected"}, id="xfail"),
        pytest.param({"passed": True, "wasxfail": "expected"}, id="xpass"),
    ],
)
def test_smoke_rejects_an_unsuccessful_or_xfailed_phase(phase, outcome):
    result = SMOKE["SmokeResult"]()
    for when in ("setup", "call", "teardown"):
        fields = outcome if when == phase else {"passed": True}
        result.pytest_runtest_logreport(SimpleNamespace(nodeid=TARGET, when=when, **fields))
    assert not result.passed
