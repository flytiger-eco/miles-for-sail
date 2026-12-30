"""Copy pinned inputs into one disposable training pod before starting the original Ray test."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.ci import ppu_partial_inputs, ppu_qwen30b_inputs, ppu_session_inputs
from tests.ci.ppu_assets import CHECKPOINT_BYTES, CHECKPOINTS, MODEL_CODE_SHA256
from tests.ci.ppu_fast import STAGED_INPUTS, check_devices, training_recipe

_TOKENIZER = ("config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
_SINGLE = (*_TOKENIZER, "generation_config.json", "model.safetensors")
_LARGE_MODELS = {repo.split("/")[1]: repo for repo in CHECKPOINTS}
_MODELS = {
    **{name: CHECKPOINTS[repo] for name, repo in _LARGE_MODELS.items()},
    "Qwen2.5-0.5B-Instruct": ("7ae557604adf67be50417f59c2c2f167def9a775", _SINGLE),
    "Qwen3-0.6B": ("c1899de289a04d12100db370d81485cdf75e47ca", _SINGLE),
    "Qwen3-4B": (
        "1cfa9a7208912126459214e8b04321603b3df60c",
        (
            *_TOKENIZER,
            "generation_config.json",
            "model.safetensors.index.json",
            *(f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)),
        ),
    ),
    "Qwen3.5-0.8B": (
        "2fc06364715b967f1860aea9cf38778875588b17",
        (
            *_TOKENIZER,
            "chat_template.jinja",
            "model.safetensors.index.json",
            "model.safetensors-00001-of-00001.safetensors",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ),
    ),
}
_DATASETS = {
    "no_robots": (
        "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
        ("README.md", "data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"),
    ),
    "openai-gsm8k": (
        "740312add88f781978c0658806c59bc2815b9866",
        (
            "README.md",
            *(
                f"{config}/{split}-00000-of-00001.parquet"
                for config in ("main", "socratic")
                for split in ("train", "test")
            ),
        ),
    ),
    "gsm8k": ("0cbd9f31d91ac21a7613dcbc7fef992adac459ae", ("train.parquet", "test.parquet")),
    "dapo-math-17k": ("2e65612930298bde4c5d58fd97b3f23a483aaff9", ("dapo-math-17k.jsonl",)),
    "aime-2024": ("1c625e328db94ec7ef7ff169016b097c468d60b9", ("aime-2024.jsonl",)),
}

# Use Triton for deterministic inference. The PPU FlashInfer wheel lacks
# batch_invariant and DeepGEMM does not support this BF16 NN layout.
_DETERMINISTIC_ENV = {
    "SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS": "0",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
}


def _inventory(root, names):
    # Preserve nested NAS layouts. Never follow links to inputs outside the cache.
    directories = {}
    for base, children, _ in os.walk(root, onerror=_raise_io_error):
        for name in set(children).intersection(names):
            cache = Path(base) / name
            if cache.is_symlink() or name in directories:
                raise ValueError(f"Linked or ambiguous NAS cache for {name}")
            directories[name] = cache
    for name in names:
        cache = directories.setdefault(name, root / name)
        if cache.is_symlink():
            raise ValueError(f"Linked NAS cache for {name}")
        _, files = _MODELS[name] if name in _MODELS else _DATASETS[name]
        for file in files:
            src = cache / file
            if src.parent.is_symlink() or src.is_symlink() or (src.exists() and not src.is_file()):
                raise ValueError(f"Unexpected NAS entry for {name}/{file}")
            if name in _LARGE_MODELS and src.is_file() and src.stat().st_size == 0:
                raise ValueError(f"Empty NAS entry for {name}/{file}")
            print("NAS HIT" if src.is_file() else "NAS MISS", f"{name}/{file}", flush=True)
    return directories


def _raise_io_error(error):
    raise error


def _copy_input(name, cache, home):
    if name in _MODELS:
        kind, repo, destination = "model", _LARGE_MODELS.get(name, f"Qwen/{name}"), home / "models" / name
        revision, files = _MODELS[name]
    else:
        kind, repo, destination = (
            "dataset",
            ppu_session_inputs.COOKBOOK_REPOS.get(name, f"zhuzilin/{name}"),
            home / "datasets" / name,
        )
        revision, files = _DATASETS[name]
    # Some launchers use these paths literally and write derived checkpoints beside them.
    # Only pod-local copies may be exposed there, never links into the shared cache.
    destination.mkdir(parents=True)
    missing = []
    for file in files:
        if (cache / file).is_file():
            (destination / file).parent.mkdir(exist_ok=True)
            shutil.copyfile(cache / file, destination / file)
        else:
            missing.append(file)
    if missing:
        subprocess.run(
            [
                "hf",
                "download",
                repo,
                *missing,
                "--repo-type",
                kind,
                "--revision",
                revision,
                "--local-dir",
                destination,
            ],
            env={**os.environ, "HF_HUB_OFFLINE": "0"},
            check=True,
        )
    if name in _LARGE_MODELS:
        actual = sum((destination / file).stat().st_size for file in files)
        if actual != CHECKPOINT_BYTES[name]:
            raise ValueError(f"Checkpoint size mismatch for {name}, expected {CHECKPOINT_BYTES[name]}, got {actual}")
    scripts = sorted(file for file in files if file.endswith(".py"))
    if scripts:
        digest = hashlib.sha256()
        for script in scripts:
            digest.update(hashlib.sha256((destination / script).read_bytes()).digest())
        if digest.hexdigest() != MODEL_CODE_SHA256[name]:
            raise ValueError(f"Unexpected Python code in {name}")
    if missing:
        if name in ppu_session_inputs.COOKBOOK_REPOS:
            # These datasets have separate upstream splits and are private to the client.
            return
        cache.mkdir(exist_ok=True)
        subprocess.run(
            ["rsync", "--ignore-existing", *(destination / file for file in missing), cache],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )


def stage(names, root, home):
    if not root.is_dir() or not os.access(root, os.R_OK | os.X_OK):
        raise ValueError("NAS input directory missing or inaccessible")
    for folder in (home / "models", home / "datasets"):
        if folder.is_symlink() or folder.is_mount() or (folder.exists() and any(folder.iterdir())):
            raise ValueError("Expected empty pod-local model and data directories")
    # Report all misses before a failed download can hide unavailable datasets.
    inputs = _inventory(root, names)
    required = sum(CHECKPOINT_BYTES[name] for name in inputs if name in _LARGE_MODELS)
    if required and required > shutil.disk_usage(home).free:
        raise ValueError(f"Insufficient pod storage for {required} bytes of checkpoints")
    for name, cache in inputs.items():
        _copy_input(name, cache, home)


def _model_env(filename, home):
    env = ppu_partial_inputs.partial_env(filename)
    if filename in ppu_session_inputs.SESSION_INPUTS:
        model = STAGED_INPUTS[filename][0]
        env.update(ppu_session_inputs.session_environment(filename, home, _MODELS[model][0]))
    if filename in ppu_session_inputs.SESSION_MODEL_ENV or filename in ppu_qwen30b_inputs.OUTPUT_STORE_R3:
        env.update(_DETERMINISTIC_ENV)
    return env


def main(filename):
    recipe = training_recipe(filename)
    home = Path("/root")
    try:
        root = Path(os.environ.pop("PPU_UT_ROOT")).resolve(strict=True)
        if Path("/nas_aisw") not in root.parents:
            raise ValueError("Invalid NAS input directory")
        stage(STAGED_INPUTS[recipe.filename], root, home)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        # Exception strings and subprocess arguments can contain private NAS directories.
        raise SystemExit(f"PPU input staging failed ({type(exc).__name__})") from None

    check_devices(recipe.required_gpus)
    env = {"HF_HUB_OFFLINE": "1", "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "false"}
    os.environ.update(env)
    model_env = _model_env(recipe.filename, home)
    os.environ.update(model_env)
    os.environ["MILES_SCRIPT_EXTRA_ENV_VARS"] = json.dumps(env | model_env)
    os.environ["MILES_SCRIPT_MODEL_DIR"] = str(home / "models")
    os.environ["MILES_SCRIPT_DATA_DIR"] = str(home / "datasets")
    if recipe.filename == "tests/e2e/sglang/test_chat_input_ids_equivalence.py":
        # This standalone server needs the local model path to bypass snapshot_download.
        (model,) = STAGED_INPUTS[recipe.filename]
        os.environ["SGLANG_E2E_MODEL_PATH"] = str(home / "models" / model)
        os.environ.update(_DETERMINISTIC_ENV)
    os.execv(sys.executable, [sys.executable, "-u", recipe.filename])


if __name__ == "__main__":
    main(sys.argv[1])
