"""Pod-local checkpoints and datasets for the original MoE and LoRA launchers."""

_DIR = "tests/e2e/megatron/model_scripts"
_GLM52 = f"{_DIR}/test_glm5_2_744b_a40b_5layer_ci.py"
_INKLING = f"{_DIR}/test_inkling_small_6layer_ci.py"
_INKLING_LORA = f"{_DIR}/test_inkling_small_6layer_lora_ci.py"
_GLM5_DAPO = ("GLM-5_4layer", "dapo-math-17k")
_GLM52_GSM8K = ("GLM-5.2_5layer", "gsm8k")
_INKLING_DAPO = ("Inkling-Small-6layer", "dapo-math-17k")

PARTIAL_INPUTS: dict[str, tuple[str, ...]] = {
    _GLM52: ("GLM-5.2_5layer", "dapo-math-17k"),
    f"{_DIR}/test_glm5_744b_a40b_4layer_ci.py": _GLM5_DAPO,
    f"{_DIR}/test_glm5_744b_a40b_4layer_r3.py": _GLM5_DAPO,
    f"{_DIR}/test_glm5_744b_a40b_4layer_r3_inline.py": _GLM5_DAPO,
    f"{_DIR}/test_gpt_oss_20b_moe_lora_ci.py": ("gpt-oss-20b-bf16", "dapo-math-17k"),
    f"{_DIR}/test_kimi_k25_2layer_ci.py": ("Kimi-K2.5-2layer", "dapo-math-17k"),
    _INKLING: _INKLING_DAPO,
    _INKLING_LORA: _INKLING_DAPO,
    f"{_DIR}/test_minimax_m3_1_flash_4layer_ci.py": ("MiniMax-M3.1-Flash-4layer-bf16", "dapo-math-17k"),
    f"{_DIR}/test_minimax_m3_4layer_ci.py": ("MiniMax-M3-4layer", "dapo-math-17k"),
    f"{_DIR}/test_muse_spark_open_last4_ci.py": ("Muse-Spark-Open-last4-partial", "dapo-math-17k"),
    f"{_DIR}/test_glm5_2_5layer_lora_native_ci.py": _GLM52_GSM8K,
    f"{_DIR}/test_glm5_2_744b_a40b_5layer_lora_ci.py": _GLM52_GSM8K,
    f"{_DIR}/test_glm47_flash_lora_native_ci.py": ("GLM-4.7-Flash", "gsm8k"),
    f"{_DIR}/test_kimi_k25_2layer_lora_native_ci.py": ("Kimi-K2.5-2layer", "gsm8k"),
}


def partial_env(filename: str) -> dict[str, str]:
    if filename == _GLM52:
        # Like GLM-5, use the launcher's Hopper recipe. Its auto-detection only
        # recognizes NVIDIA and AMD devices. check_devices validates the PPUs.
        return {"MILES_SCRIPT_HARDWARE": "H200"}
    if filename in (_INKLING, _INKLING_LORA):
        # The PPU image has FlashAttention 2/3, while the launcher requests FA4.
        return {"MILES_HARDWARE_PLATFORM": "ppu"}
    return {}
