"""Run the official Qwen3.5 MTP recipe in a disposable eight-card 810E CI pod."""

import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from safetensors import SafetensorError, safe_open
from scripts import run_qwen3_5_35b_a3b_mtp as recipe

# metadata.total_size of the unquantized Qwen/Qwen3.5-35B-A3B HF index.
_WEIGHT_BYTES = 71_903_655_008


def _check_weights(path: Path) -> None:
    """Inspect metadata and shard bounds without loading 72 GB of tensors."""
    config = json.loads((path / "config.json").read_text())
    if config["model_type"] != "qwen3_5_moe":
        raise ValueError("unexpected model type")
    for name in (
        "tokenizer_config.json",
        "tokenizer.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        if not json.loads((path / name).read_text()):
            raise ValueError(f"empty {name}")
    if not (path / "chat_template.jinja").read_text().strip():
        raise ValueError("empty chat template")

    index = json.loads((path / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    if not isinstance(weights, dict) or not any("mtp" in key for key in weights):
        raise ValueError("missing MTP weights")
    shards = defaultdict(set)
    for key, name in weights.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {name!r}")
        shards[name].add(key)

    size = 0
    for name, keys in shards.items():
        shard = path / name
        with safe_open(str(shard), framework="numpy") as tensors:
            if set(tensors.keys()) != keys:
                raise ValueError(f"tensor index mismatch in {name}")
        with shard.open("rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            size += os.fstat(f.fileno()).st_size - 8 - header_size
    if size != index["metadata"]["total_size"] or size != _WEIGHT_BYTES:
        raise ValueError("unexpected weight size for Qwen3.5-35B-A3B")


def _stage_model(source: Path, target: Path) -> bool:
    try:
        _check_weights(source)
    except (OSError, ValueError, TypeError, KeyError, SafetensorError) as exc:
        print(f"Cannot use {source} ({exc}). Downloading HF weights into {target}.")
        return False
    target.symlink_to(source, target_is_directory=True)
    print(f"Using HF weights from {source}.")
    return True


def _records(path: Path, expected: int) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != expected:
        raise ValueError(f"{path}: expected {expected} records, got {len(rows)}")
    for i, row in enumerate(rows, 1):
        prompt = row["prompt"]
        if (
            not isinstance(prompt, list)
            or len(prompt) != 1
            or prompt[0]["role"] != "user"
            or not prompt[0]["content"].strip()
            or not row["label"].strip()
        ):
            raise ValueError(f"{path}:{i}: invalid prompt or label")
    return rows


def _align_aime(data_dir: Path, destination: Path) -> None:
    train = _records(data_dir / "dapo-math-17k/dapo-math-17k.jsonl", 17398)
    aime = _records(data_dir / "aime-2024/aime-2024.jsonl", 30)
    # DAPO separates its instruction and answer reminder from the problem by
    # blank lines. Split from both ends to preserve paragraphs inside problems.
    sep = "\n\n"
    first = train[0]["prompt"][0]["content"]
    prefix = first.split(sep, 1)[0] + sep
    suffix = sep + first.rsplit(sep, 1)[-1]
    for row in train:
        question = row["prompt"][0]["content"]
        if not (
            question.startswith(prefix) and question.endswith(suffix) and question[len(prefix) : -len(suffix)].strip()
        ):
            raise ValueError("inconsistent DAPO prompt template")

    with destination.open("x", encoding="utf-8") as f:
        for row in aime:
            message = row["prompt"][0]
            body = message["content"].removeprefix(prefix).removesuffix(suffix).strip()
            message["content"] = prefix + body + suffix
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(train)} training prompts and {len(aime)} aligned evaluation prompts.")


def _run(work: Path, nas: Path) -> None:
    models = work / "models"
    models.mkdir()
    data = work / "datasets"
    aligned = data / "aime-2024/aime-2024-aligned.jsonl"
    model = recipe.ScriptArgs.model_name
    local = _stage_model(nas / model, models / model)
    free = shutil.disk_usage(work).free
    # Budget for a BF16 conversion, plus a local HF copy on a NAS miss.
    required = _WEIGHT_BYTES * (1 if local else 2)
    if free < required:
        raise OSError(f"{work} has {free / 1e9:.1f} GB free, need at least {required / 1e9:.1f} GB")
    print(f"Converting into {models} (free space {free / 1e9:.1f} GB).")
    env = {
        "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "false",
        "DEEPEP_TIMEOUT_SECONDS": "3600",
        "HF_HUB_OFFLINE": "1",
        "no_proxy": os.environ["no_proxy"],
        "NO_PROXY": os.environ["no_proxy"],
    }
    args = recipe.ScriptArgs(
        hardware="H200",  # Use the eight-card profile for the unrecognized PPU.
        num_nodes=1,
        parallelism="tp1-ep8",
        rollout_max_response_len=8192,
        sglang_ep_size=8,
        sglang_max_running_requests=512,
        enable_eval=True,
        download_model=not local,
        save_checkpoints=False,
        model_dir=str(models),
        data_dir=str(data),
        output_dir=str(work / "output"),
        graceful_ray_stop=True,
        extra_env_vars=json.dumps(env),
        extra_args=(
            f"--eval-prompt-data aime_aligned {aligned} --num-rollout 3 "
            "--eval-interval 2 --skip-eval-before-train "
            "--n-samples-per-eval-prompt 4 --eval-max-response-len 8192"
        ),
    )
    # Both paths fetch the datasets and convert into a fresh sibling directory.
    recipe.prepare(args)
    _align_aime(data, aligned)
    recipe.execute(args)


if __name__ == "__main__":
    import torch

    if torch.cuda.device_count() != 8:
        raise RuntimeError("Qwen3.5 E2E requires eight visible devices")
    with tempfile.TemporaryDirectory(prefix="miles-qwen35-") as tmp:
        _run(Path(tmp), Path("/mnt/wl_nas/caojingyi.cjy"))
