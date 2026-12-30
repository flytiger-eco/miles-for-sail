"""Offline inputs for the Qwen FSDP, replay and checkpoint scripts on PPU."""

# These four scripts explicitly enable deterministic inference in SGLang.
_TRUE_ON_POLICY = {
    "tests/e2e/fsdp/test_qwen3_0_6b_fsdp_sampling_support_replay_true_on_policy.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy.py": ("Qwen3-4B", "dapo-math-17k", "aime-2024"),
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy_rollout_topk.py": ("Qwen3-4B", "gsm8k"),
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_true_on_policy_rollout_topk_session.py": ("Qwen3-4B", "gsm8k"),
}
DETERMINISTIC_FILES = frozenset(_TRUE_ON_POLICY)

FSDP_INPUTS: dict[str, tuple[str, ...]] = {
    **_TRUE_ON_POLICY,
    "tests/e2e/short/test_qwen3_0.6B_fsdp_colocated_2xGPU.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/fsdp/test_qwen3_0.6B_fsdp_distributed.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/ckpt/test_qwen3_5_0.8B_ckpt.py": ("Qwen3.5-0.8B", "dapo-math-17k", "aime-2024"),
    "tests/e2e/ckpt/test_qwen3_4B_disk_delta_resume.py": ("Qwen3-4B", "dapo-math-17k"),
    "tests/e2e/megatron/test_qwen3_4B_disk_delta.py": ("Qwen3-4B", "dapo-math-17k"),
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_hybrid_shard_r2s2.py": ("Qwen3-4B", "dapo-math-17k"),
    "tests/e2e/fsdp/test_qwen3_4B_fsdp_hybrid_shard_r2s4.py": ("Qwen3-4B", "dapo-math-17k"),
}
