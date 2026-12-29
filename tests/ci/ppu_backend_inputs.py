"""Model and dataset directories used by the backend parity and deployment scripts."""

_KUBERNETES_INPUTS = {
    "tests/e2e/short/test_backend_parity_k8s.py": ("Qwen3-4B", "dapo-math-17k", "aime-2024"),
    "tests/e2e/deploy/test_split_multi_policy.py": ("Qwen2.5-0.5B-Instruct", "Qwen3-0.6B", "gsm8k"),
    "tests/e2e/deploy/test_split_deterministic.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/deploy/test_hot_restart_checkpointed.py": ("Qwen3-0.6B", "gsm8k"),
    "tests/e2e/deploy/test_hot_restart_no_checkpoint.py": ("Qwen3-0.6B", "gsm8k"),
}
KUBERNETES_FILES = frozenset(_KUBERNETES_INPUTS)
RAY_INPUTS = {
    "tests/e2e/short/test_backend_parity.py": ("Qwen3-0.6B", "dapo-math-17k", "aime-2024"),
}
BACKEND_INPUTS: dict[str, tuple[str, ...]] = {**RAY_INPUTS, **_KUBERNETES_INPUTS}
