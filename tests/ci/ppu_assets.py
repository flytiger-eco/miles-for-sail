"""Pinned Hub files for PPU session, partial-model and MoE tests.

Derived checkpoints stay in the pod. Partial models retain the source shard numbers,
so the indices below are deliberately sparse.
"""

from tests.ci.ppu_partial_inputs import PARTIAL_INPUTS
from tests.ci.ppu_qwen30b_inputs import QWEN30B_INPUTS
from tests.ci.ppu_session_inputs import SESSION_INPUTS

MODEL_INPUTS = {**SESSION_INPUTS, **PARTIAL_INPUTS, **QWEN30B_INPUTS}


def _shards(total, indices=None):
    if indices is None:
        indices = range(1, total + 1)
    return tuple(f"model-{i:05d}-of-{total:05d}.safetensors" for i in indices)


def _layers(count):
    return (*(f"layers-{i}.safetensors" for i in range(count)), "mtp.safetensors", "outside.safetensors")


_BASE = ("config.json", "model.safetensors.index.json", "tokenizer_config.json")
_TEXT = (*_BASE, "tokenizer.json", "generation_config.json")
_VOCAB = ("merges.txt", "vocab.json")
_QWEN = (*_TEXT, *_VOCAB)
_VISION = (*_QWEN, "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json")
_GLM = (*_TEXT, "chat_template.jinja")
_MINIMAX = (
    *_QWEN,
    "added_tokens.json",
    "chat_template.jinja",
    "configuration_minimax_m3_vl.py",
    "image_processor.py",
    "preprocessor_config.json",
    "processing_minimax.py",
    "special_tokens_map.json",
    "video_processor.py",
    *(f"model-{i:05d}.safetensors" for i in range(1, 8)),
)

# Map the canonical Hub ID to the revision and an explicit allowlist of runtime files.
CHECKPOINTS = {
    "Qwen/Qwen3-4B-Instruct-2507": ("cdbee75f17c01a7cc42f958dc650907174af0554", (*_QWEN, *_shards(3))),
    "Qwen/Qwen3-30B-A3B": ("ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", (*_QWEN, *_shards(16))),
    "Qwen/Qwen3-8B": ("b968826d9c46dd6066d109eabc6255188de91218", (*_QWEN, *_shards(5))),
    "zai-org/GLM-4.7-Flash": ("7dd20894a642a0aa287e9827cb1a1f7f91386b67", (*_GLM, *_shards(48))),
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": (
        "9bee19446c0dfd01f356e10979d225b2a6621944",
        (
            *_GLM,
            "configuration_nemotron_h.py",
            "hf_quant_config.json",
            "modeling_nemotron_h.py",
            "special_tokens_map.json",
            *_shards(10),
        ),
    ),
    "Qwen/Qwen3-30B-A3B-FP8": ("d206ba732169f29bb77fbf80fc2c4b81d4d30782", (*_QWEN, *_shards(7))),
    "Qwen/Qwen3.5-35B-A3B-FP8": (
        "9d1823d2dee688a6b25e77009dc727688c44936e",
        (*_VISION, *(f"model.safetensors-{i:05d}-of-00014.safetensors" for i in range(1, 15))),
    ),
    "Qwen/Qwen3.6-35B-A3B-FP8": ("c653bba46dfa06e9658dcc0b0dc87fe4685f14a2", (*_VISION, *_layers(40))),
    "Qwen/Qwen3.8-27B-FP8": ("c3a462cc3d38cf351f3b26cbd763469eeb74ef81", (*_VISION, *_layers(64))),
    "sgl-project/DeepSeek-V4-Flash-FP8": ("ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17", (*_TEXT, *_shards(46))),
    "Pinaster/GLM-5.2_5layer": (
        "1c749139f70e158e4420ba67f342bef1de2e650d",
        (*_GLM, *_shards(282, (1, 2, 38, 75, 76, 77, 78, 79, 116, 117, 118, 119, 120, 282))),
    ),
    "Pinaster/GLM-5_4layer": (
        "922c2db73b4463749d4529fbba5af81f124cd6cc",
        (*_GLM, *_shards(282, (1, 2, 38, 39, 75, 76, 77, 78, 79, 282))),
    ),
    "CharyZeng/Kimi-K2.5-2layer": (
        "030ba0cdd075c10543f3e3781c55f3af3bcd46b6",
        (
            *_BASE,
            "chat_template.jinja",
            "configuration_deepseek.py",
            "configuration_kimi_k25.py",
            "generation_config.json",
            "kimi_k25_processor.py",
            "kimi_k25_vision_processing.py",
            "media_utils.py",
            "modeling_deepseek.py",
            "modeling_kimi_k25.py",
            "preprocessor_config.json",
            "tiktoken.model",
            "tokenization_kimi.py",
            "tool_declaration_ts.py",
            *(f"model-{i:05d}-of-000064.safetensors" for i in (1, 2, 62, 63, 64)),
        ),
    ),
    "CharyZeng/MiniMax-M3.1-Flash-4layer-bf16": ("54b516cbff07970fd0cc0ae58c91b4f9c826addd", _MINIMAX),
    "CharyZeng/MiniMax-M3-4layer": ("9a9ea1b0bec461c7a529fd084f742ec6430523bd", _MINIMAX),
    "RadixArk/Muse-Spark-Open-last4-partial": (
        "808596a21e2aafdd0d5d5195a332833e27d74b1f",
        (
            *_GLM,
            "l4_200k_base",
            "processor_config.json",
            "special_tokens_map.json",
            *(f"model-{i:05d}.safetensors" for i in range(12)),
        ),
    ),
    "pb09204048/Inkling-Small-6layer": (
        "0af5629303bf96286c28556815b62c4f982a8615",
        (
            *_BASE,
            "chat_template.jinja",
            "processor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            *_shards(10),
        ),
    ),
    "lmsys/gpt-oss-20b-bf16": (
        "8de8d3dfa4da071323322a4a3049612203a3b1eb",
        (*_GLM, "special_tokens_map.json", *_shards(5)),
    ),
    "fzyzcjy/Qwen3-30B-A3B-5layer": (
        "9c2ee37f22b7ef150675311b3d5e1c671838ffe1",
        (*_BASE, "merges.txt", "tokenizer.json", "vocab.json", *_shards(16, (1, 2, 16))),
    ),
}


# Sum of the listed runtime files at each pinned revision, excluding Hub metadata.
# Reserve space before contacting the Hub, including for an entirely empty cache.
CHECKPOINT_BYTES = {
    "Qwen3-4B-Instruct-2507": 8_060_896_487,
    "Qwen3-30B-A3B": 61_084_157_680,
    "Qwen3-8B": 16_397_431_693,
    "GLM-4.7-Flash": 62_465_276_373,
    "NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 32_701_401_464,
    "Qwen3-30B-A3B-FP8": 32_468_941_879,
    "Qwen3.5-35B-A3B-FP8": 37_494_742_863,
    "Qwen3.6-35B-A3B-FP8": 37_492_931_159,
    "Qwen3.8-27B-FP8": 30_889_960_916,
    "DeepSeek-V4-Flash-FP8": 294_050_582_694,
    "GLM-5.2_5layer": 45_704_439_296,
    "GLM-5_4layer": 25_986_948_345,
    "Kimi-K2.5-2layer": 16_447_446_705,
    "MiniMax-M3.1-Flash-4layer-bf16": 37_685_149_756,
    "MiniMax-M3-4layer": 37_669_418_476,
    "Muse-Spark-Open-last4-partial": 116_139_834_524,
    "Inkling-Small-6layer": 61_209_248_252,
    "gpt-oss-20b-bf16": 22_747_187_669,
    "Qwen3-30B-A3B-5layer": 7_492_177_474,
}

# Some launchers enable trust_remote_code. Pin the Python copied from shared
# storage to the upstream revisions above, even when the weight files are cached.
# SHA-256 of the concatenated binary SHA-256 digests in filename order.
MODEL_CODE_SHA256 = {
    "NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": "8ff61ed132b4524b9da18a3d377373904fcdc96bc2db995e2ccb64d5a6a3f066",
    "Kimi-K2.5-2layer": "3514b131fa675c7bfb5b1b0db8295b5b46d4a7fddf6c1c52027bd48daa551993",
    "MiniMax-M3.1-Flash-4layer-bf16": "d2af5dc3b977568cbc1a57525c09713fd8f46588c739032d55cabbcfe2de365c",
    "MiniMax-M3-4layer": "d2af5dc3b977568cbc1a57525c09713fd8f46588c739032d55cabbcfe2de365c",
}
