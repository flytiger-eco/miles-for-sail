"""Inputs for the original Qwen3 MoE, output-store and dump comparison scripts."""

_MODEL = "Qwen3-30B-A3B"
_SLICE = "Qwen3-30B-A3B-5layer"
_DAPO = (_MODEL, "dapo-math-17k", "aime-2024")
# Both FP8 variants train from BF16 and use separate rollout weights.
# INT4 and torch_dist checkpoints are derived locally by the original scripts.
_FP8 = (*_DAPO, "Qwen3-30B-A3B-FP8")

# These scripts compare the same deterministic rollouts with inline and stored routes.
_OUTPUT_STORE_INPUTS = {
    "tests/e2e/megatron/test_qwen3_30B_A3B_session_output_store_r3.py": (_MODEL,),
    "tests/e2e/megatron/test_qwen3_30B_A3B_5layer_output_store_r3.py": (_SLICE, "gsm8k"),
    "tests/e2e/megatron/test_qwen3_30B_A3B_5layer_output_store_r3_pp2.py": (_SLICE, "gsm8k"),
}
OUTPUT_STORE_R3 = frozenset(_OUTPUT_STORE_INPUTS)

QWEN30B_INPUTS: dict[str, tuple[str, ...]] = {
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_deepep_fp8.py": _FP8,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_deepep_fp8_bridge.py": _FP8,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_disagg_broadcast.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_disagg_disk_delta.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_dp_attention.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_int4_rollout.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_nospec_nor3_bf16_sgl_tp4_meg_tp2cp2.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_30B_A3B/test_r3_deepep.py": _DAPO,
    **_OUTPUT_STORE_INPUTS,
    "tests/e2e/short/test_dumper.py": (_MODEL, "gsm8k"),
    "tests/e2e/short/test_run_megatron.py": (_SLICE,),
}
