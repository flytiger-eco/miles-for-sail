"""Exercise the original partial-model and LoRA registrations without loading checkpoints."""

from collections import Counter
from pathlib import Path

from tests.ci import ci_policy, ppu_fast
from tests.ci.ci_register import collect_tests, register_cpu_ci
from tests.ci.ppu_partial_inputs import PARTIAL_INPUTS, partial_env

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

_DIR = "tests/e2e/megatron/model_scripts"


def test_partial_model_routes_keep_native_labels_and_backends(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    registrations = collect_tests(sorted(PARTIAL_INPUTS))
    inline = f"{_DIR}/test_glm5_744b_a40b_4layer_r3_inline.py"
    long = f"{_DIR}/test_glm5_2_744b_a40b_5layer_lora_ci.py"
    glm47 = f"{_DIR}/test_glm47_flash_lora_native_ci.py"

    def routes(cadence, labels, skipped=()):
        cases = ppu_fast.plan_cases(registrations, cadence, labels, skipped)
        return {(case.test.filename, case.backend): case.route for case in cases}

    ray = {(filename, "ray"): "training" for filename in PARTIAL_INPUTS}
    regular = {key: route for key, route in ray.items() if key[0] not in (inline, long, glm47)}
    regular[glm47, "kubernetes"] = "pending"
    assert not routes("regular", [])
    assert routes("regular", ["run-ci-model-scripts", "run-ci-lora"]) == regular
    assert routes("regular", ["run-ci-image"]) == regular
    assert routes("regular", ["run-ci-long"]) == {(long, "ray"): "training"}
    assert routes("nightly", ["nightly"]) == {**regular, (inline, "ray"): "training"}

    for day, expected in ((6, ray), (0, {(glm47, "kubernetes"): "pending"})):
        policy = ci_policy.resolve_workflow_inputs("schedule", f"0 15 * * {day}", "[]")
        assert routes(policy.cadence, policy.raw_labels, policy.skipped_stages) == expected


def test_partial_model_inputs_and_profile_overrides(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    devices = Counter(ppu_fast.training_recipe(path).required_gpus for path in PARTIAL_INPUTS)
    assert devices == {2: 6, 4: 7, 8: 2}
    assert PARTIAL_INPUTS[f"{_DIR}/test_kimi_k25_2layer_ci.py"] == ("Kimi-K2.5-2layer", "dapo-math-17k")
    assert PARTIAL_INPUTS[f"{_DIR}/test_kimi_k25_2layer_lora_native_ci.py"] == ("Kimi-K2.5-2layer", "gsm8k")
    assert PARTIAL_INPUTS[f"{_DIR}/test_muse_spark_open_last4_ci.py"] == (
        "Muse-Spark-Open-last4-partial",
        "dapo-math-17k",
    )
    assert {path: partial_env(path) for path in PARTIAL_INPUTS if partial_env(path)} == {
        f"{_DIR}/test_glm5_2_744b_a40b_5layer_ci.py": {"MILES_SCRIPT_HARDWARE": "H200"},
        f"{_DIR}/test_inkling_small_6layer_ci.py": {"MILES_HARDWARE_PLATFORM": "ppu"},
        f"{_DIR}/test_inkling_small_6layer_lora_ci.py": {"MILES_HARDWARE_PLATFORM": "ppu"},
    }
