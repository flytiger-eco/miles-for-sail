"""Check the actual backend parity and deployment registrations without importing the launchers."""

import json
from pathlib import Path

import pytest

from tests.ci import ci_policy, ppu_fast
from tests.ci.ci_register import collect_tests, register_cpu_ci
from tests.ci.ppu_backend_inputs import BACKEND_INPUTS, KUBERNETES_FILES

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

_RAY = "tests/e2e/short/test_backend_parity.py"
_K8S = "tests/e2e/short/test_backend_parity_k8s.py"
_MULTI = "tests/e2e/deploy/test_split_multi_policy.py"
_SPLIT = "tests/e2e/deploy/test_split_deterministic.py"
_DEPLOYMENTS = {
    _MULTI,
    _SPLIT,
    "tests/e2e/deploy/test_hot_restart_checkpointed.py",
    "tests/e2e/deploy/test_hot_restart_no_checkpoint.py",
}


@pytest.mark.parametrize(
    "trigger,expected",
    [
        ("", set()),
        ("run-ci-short", {_RAY, _K8S}),
        ("run-ci-model-scripts", {_RAY, _K8S}),
        ("run-ci-deploy run-on-ray", {_MULTI, _SPLIT}),
        ("run-ci-multi-policy", {_MULTI}),
        ("run-ci-fully-async", {_MULTI}),
        ("run-ci-all", {_RAY, _K8S, _MULTI, _SPLIT}),
        ("run-ci-image", {_RAY, _K8S, _MULTI, _SPLIT}),
        ("nightly", {_RAY, _K8S, *_DEPLOYMENTS}),
        ("0 15 * * 1,3,5", {_RAY, _K8S, *_DEPLOYMENTS}),
        ("0 15 * * 2,4", {_RAY, _K8S, *_DEPLOYMENTS}),
        ("0 15 * * 6", {_RAY, _K8S, *_DEPLOYMENTS}),
        ("0 15 * * 0", {_K8S, *_DEPLOYMENTS}),
    ],
)
def test_backend_selection(monkeypatch, trigger, expected):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    registrations = collect_tests(list(BACKEND_INPUTS))
    if trigger in ci_policy.SCHEDULE_POLICIES:
        inputs = ci_policy.resolve_workflow_inputs("schedule", trigger, "[]")
    else:
        inputs = ci_policy.resolve_workflow_inputs("pull_request", "", json.dumps(trigger.split()))
    cases = ppu_fast.plan_cases(registrations, inputs.cadence, inputs.raw_labels, inputs.skipped_stages)
    assert {case.test.filename for case in cases} == expected
    assert len(cases) == len(expected)
    for case in cases:
        filename = case.test.filename
        if filename == _RAY:
            assert filename not in KUBERNETES_FILES and case.backend == "ray"
            assert case.route == "training"
        else:
            assert filename in KUBERNETES_FILES and case.backend == "kubernetes"
            assert case.route == "pending" and "Helm workbench" in case.reason
        assert case.test.required_gpus == {_RAY: 2, _MULTI: 4}.get(filename, 8)
