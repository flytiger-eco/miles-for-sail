"""Pod-local checkpoints for native session, Verifiers and Tinker E2Es."""

from pathlib import Path

# The official SFT and RL clients load these Hub IDs verbatim. OpenAI's
# main split differs from the processed GSM8K files used by Miles training.
COOKBOOK_REPOS = {"no_robots": "HuggingFaceH4/no_robots", "openai-gsm8k": "openai/gsm8k"}
_TINKER = ("Qwen3-4B-Instruct-2507",)
_REPLAY = ("Qwen3-30B-A3B",)
_ADDITION = "tests/e2e/sglang/test_session_server_addition_r3.py"
_ROUTING = "tests/e2e/sglang/test_session_server_routing_replay_forcing.py"
_PARITY = "tests/e2e/sglang/test_session_v1_v2_parity.py"
_MULTI_ROLE = "tests/e2e/sglang/test_session_server_multi_role/"

SESSION_INPUTS: dict[str, tuple[str, ...]] = {
    "tests/e2e/long/test_qwen3_0.6B_verifiers.py": ("Qwen3-0.6B",),
    "tests/e2e/lora/test_tinker_cookbook_gateway.py": (*_TINKER, *COOKBOOK_REPOS),
    "tests/e2e/lora/test_tinker_multi_tenant_gateway.py": _TINKER,
    "tests/e2e/lora/test_tinker_multi_tenant_native_gateway.py": _TINKER,
    _ADDITION: _REPLAY,
    _ROUTING: _REPLAY,
    _PARITY: ("Qwen3-8B",),
    _MULTI_ROLE + "test_glm47.py": ("GLM-4.7-Flash",),
    _MULTI_ROLE + "test_nemotron3.py": ("NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",),
    _MULTI_ROLE + "test_qwen3.py": ("Qwen3-30B-A3B-FP8",),
    _MULTI_ROLE + "test_qwen35.py": ("Qwen3.5-35B-A3B-FP8",),
    _MULTI_ROLE + "test_qwen36.py": ("Qwen3.6-35B-A3B-FP8",),
    _MULTI_ROLE + "test_qwen38small.py": ("Qwen3.8-27B-FP8",),
    _MULTI_ROLE + "test_deepseekv4.py": ("DeepSeek-V4-Flash-FP8",),
}

# These three scripts start standalone deterministic SGLang servers.
SESSION_MODEL_ENV = {
    _ADDITION: "SGLANG_SESSION_ADDITION_R3_MODEL_PATH",
    _ROUTING: "SGLANG_SESSION_ROUTING_REPLAY_FORCING_MODEL_PATH",
    _PARITY: "SGLANG_SESSION_PARITY_MODEL_PATH",
}


def session_environment(filename: str, home: Path, revision: str) -> dict[str, str]:
    name, *datasets = SESSION_INPUTS[filename]
    checkpoint = home / "models" / name
    if filename in SESSION_MODEL_ENV:
        return {SESSION_MODEL_ENV[filename]: str(checkpoint)}
    if filename.startswith(_MULTI_ROLE):
        return {"SGLANG_SESSION_MULTI_ROLE_MODEL_PATH": str(checkpoint)}

    # Verifiers selects its renderer by canonical tokenizer ID. The Tinker client
    # must resolve the same ID the gateway serves. Give both a private offline
    # Hub cache backed by the staged copy, keeping the NAS out of the lookup.
    hub = home / "models" / ".hub"
    repo = hub / f"models--Qwen--{name}"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(revision)
    (repo / "snapshots").mkdir()
    (repo / "snapshots" / revision).symlink_to(checkpoint, target_is_directory=True)
    env = {"HF_HUB_CACHE": str(hub)}

    if datasets:
        # datasets.load_dataset resolves a local directory before contacting
        # the Hub. Only the recipe client runs with this working directory.
        data_dir = home / "datasets"
        for dataset in datasets:
            alias = data_dir / COOKBOOK_REPOS[dataset]
            alias.parent.mkdir()
            alias.symlink_to(data_dir / dataset, target_is_directory=True)
        env["TINKER_COOKBOOK_DATA_DIR"] = str(data_dir)
    return env
