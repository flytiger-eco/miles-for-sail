"""NAS inputs for the original multi-policy, asynchronous and Megatron scripts."""

_SOLVER_VERIFIER = ("Qwen2.5-0.5B-Instruct", "Qwen3-0.6B", "gsm8k")
_DAPO = ("Qwen3-4B", "dapo-math-17k")
_DAPO_AIME = (*_DAPO, "aime-2024")

# The short and long solver/verifier scripts share a basename but have distinct
# registrations, rollout counts and assertions. Keep the full path as the key.
ASYNC_INPUTS: dict[str, tuple[str, ...]] = {
    "tests/e2e/long/test_multi_policy_solver_verifier_gsm8k.py": _SOLVER_VERIFIER,
    "tests/e2e/short/test_multi_policy_solver_verifier_gsm8k.py": _SOLVER_VERIFIER,
    "tests/e2e/ckpt/test_fully_async_ckpt.py": _DAPO_AIME,
    "tests/e2e/ckpt/test_fully_async_ckpt_missing_step.py": _DAPO_AIME,
    "tests/e2e/megatron/test_qwen3_4b_fully_async_eval.py": ("Qwen3-4B", "gsm8k"),
    "tests/e2e/megatron/test_qwen3_4B_muon_offload_disk.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_4B_offload_disk.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_4B_offload_disk_stream.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_4B_offload_disaggregated.py": _DAPO,
    "tests/e2e/megatron/test_qwen3_4B_ppo.py": _DAPO_AIME,
    "tests/e2e/megatron/test_qwen3_4B_variable_gbs.py": _DAPO,
}
