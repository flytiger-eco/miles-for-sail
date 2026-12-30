"""Check native registration selection and offline model lookup for session E2Es."""

from collections import Counter
from pathlib import Path

import pytest

from tests.ci import ci_policy, ppu_fast
from tests.ci.ci_register import collect_tests, register_cpu_ci
from tests.ci.ppu_session_inputs import SESSION_INPUTS, SESSION_MODEL_ENV, session_environment

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


def test_session_selection_uses_native_labels_and_device_counts(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    registrations = collect_tests(sorted(SESSION_INPUTS))

    def selected(cadence, labels, skipped=()):
        cases = ppu_fast.plan_cases(registrations, cadence, labels, skipped)
        return sorted(ppu_fast.select_staged_e2e(cases))

    assert selected("regular", []) == []
    assert len(selected("regular", ["run-ci-short"])) == 1
    assert len(selected("regular", ["run-ci-multi-lora"])) == 3
    assert len(selected("regular", ["run-ci-replay"])) == 2
    assert len(selected("regular", ["run-ci-sglang"])) == 10
    labels = ["run-ci-short", "run-ci-multi-lora", "run-ci-sglang", "run-ci-replay"]
    assert selected("regular", labels) == sorted(SESSION_INPUTS)
    assert Counter(ppu_fast.training_recipe(path).required_gpus for path in SESSION_INPUTS) == {2: 10, 4: 1, 8: 3}
    for days in ("1,3,5", "2,4", "6", "0"):
        policy = ci_policy.resolve_workflow_inputs("schedule", f"0 15 * * {days}", "[]")
        expected = [] if days == "0" else sorted(SESSION_INPUTS)
        assert selected(policy.cadence, policy.raw_labels, policy.skipped_stages) == expected


@pytest.mark.parametrize("filename", sorted(SESSION_INPUTS))
def test_session_lookup_uses_pod_copy(tmp_path, filename):
    model, *datasets = SESSION_INPUTS[filename]
    checkpoint = tmp_path / "models" / model
    checkpoint.mkdir(parents=True)
    (checkpoint / "tokenizer.json").write_text("local tokenizer")
    for dataset in datasets:
        (tmp_path / "datasets" / dataset).mkdir(parents=True)
    revision = "a" * 40
    env = session_environment(filename, tmp_path, revision)
    if filename.startswith("tests/e2e/sglang/"):
        variable = SESSION_MODEL_ENV.get(filename, "SGLANG_SESSION_MULTI_ROLE_MODEL_PATH")
        assert env == {variable: str(checkpoint)}
    else:
        repo = Path(env["HF_HUB_CACHE"]) / f"models--Qwen--{model}"
        assert (repo / "refs" / "main").read_text() == revision
        token = repo / "snapshots" / revision / "tokenizer.json"
        assert token.samefile(checkpoint / "tokenizer.json")
    if datasets:
        cwd = Path(env["TINKER_COOKBOOK_DATA_DIR"])
        assert (cwd / "HuggingFaceH4/no_robots").samefile(tmp_path / "datasets/no_robots")
        assert (cwd / "openai/gsm8k").samefile(tmp_path / "datasets/openai-gsm8k")
    else:
        assert "TINKER_COOKBOOK_DATA_DIR" not in env
