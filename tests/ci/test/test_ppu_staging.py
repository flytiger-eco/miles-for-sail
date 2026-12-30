"""Exercise offline staging without importing any training dependencies."""

import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.ci import ppu_fast, ppu_staging
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


def _cache(root, name):
    cache = root / "nested" / name
    cache.mkdir(parents=True)
    _, files = (ppu_staging._MODELS | ppu_staging._DATASETS)[name]
    for file in files:
        (cache / file).parent.mkdir(exist_ok=True)
        (cache / file).write_text("cached")
    return cache


def test_all_training_inputs_are_pinned_and_copied_to_pod(tmp_path, monkeypatch):
    root = tmp_path / "nas"
    home = tmp_path / "pod"
    home.mkdir()
    names = {name for inputs in ppu_fast.STAGED_INPUTS.values() for name in inputs}
    assets = ppu_staging._MODELS | ppu_staging._DATASETS
    for name in names:
        assert len(assets[name][0]) == 40
        if name in ppu_staging._LARGE_MODELS:
            assert ppu_staging.CHECKPOINT_BYTES[name] > 0
            monkeypatch.setitem(ppu_staging.CHECKPOINT_BYTES, name, len(assets[name][1]) * len(b"cached"))
        scripts = [file for file in assets[name][1] if file.endswith(".py")]
        if scripts:
            assert len(ppu_staging.MODEL_CODE_SHA256[name]) == 64
            test_digest = hashlib.sha256(hashlib.sha256(b"cached").digest() * len(scripts))
            monkeypatch.setitem(ppu_staging.MODEL_CODE_SHA256, name, test_digest.hexdigest())
        _cache(root, name)
    ppu_staging.stage(names, root, home)
    for name in names:
        folder = "models" if name in ppu_staging._MODELS else "datasets"
        for file in assets[name][1]:
            local = home / folder / name / file
            assert local.read_text() == "cached"
            assert not local.samefile(root / "nested" / name / file)


def test_only_missing_files_are_downloaded_and_existing_data_is_preserved(tmp_path, monkeypatch):
    root, home = tmp_path / "nas", tmp_path / "pod"
    cache = _cache(root, "gsm8k")
    (cache / "test.parquet").unlink()
    calls = []

    def run(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "hf":
            assert argv[1:6] == ["download", "zhuzilin/gsm8k", "test.parquet", "--repo-type", "dataset"]
            assert argv[6:9] == ["--revision", ppu_staging._DATASETS["gsm8k"][0], "--local-dir"]
            assert kwargs["env"]["HF_HUB_OFFLINE"] == "0"
            (Path(argv[-1]) / "test.parquet").write_text("fresh")
        else:
            assert argv == ["rsync", "--ignore-existing", home / "datasets/gsm8k/test.parquet", cache]

    monkeypatch.setattr(ppu_staging.subprocess, "run", run)
    ppu_staging.stage(["gsm8k"], root, home)
    assert calls == ["hf", "rsync"]
    assert (home / "datasets/gsm8k/test.parquet").read_text() == "fresh"
    assert (cache / "train.parquet").read_text() == "cached"


@pytest.mark.parametrize("unsafe", ["duplicate", "link", "file-link", "shared-models"])
def test_unsafe_cache_fails_closed(tmp_path, unsafe):
    root, home = tmp_path / "nas", tmp_path / "pod"
    cache = _cache(root, "gsm8k")
    home.mkdir()
    if unsafe == "duplicate":
        (root / "gsm8k").mkdir()
    elif unsafe == "link":
        (root / "gsm8k").symlink_to(cache)
    elif unsafe == "file-link":
        (cache / "test.parquet").unlink()
        (cache / "test.parquet").symlink_to(cache / "train.parquet")
    else:
        (home / "models").symlink_to(root)
    with pytest.raises(ValueError):
        ppu_staging.stage(["gsm8k"], root, home)


@pytest.mark.parametrize("chat", [True, False])
def test_sglang_stages_offline_model_and_scopes_triton_to_chat(monkeypatch, chat):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    filename = "tests/e2e/sglang/" + ("test_chat_input_ids_equivalence.py" if chat else "test_dp_aware_routing.py")
    env = {"PPU_UT_ROOT": "/nas_aisw/test"}
    stage, check, launch = Mock(), Mock(), Mock()
    monkeypatch.setattr(ppu_staging.os, "environ", env)
    monkeypatch.setattr(Path, "resolve", lambda path, **kwargs: path)
    monkeypatch.setattr(ppu_staging, "stage", stage)
    monkeypatch.setattr(ppu_staging, "check_devices", check)
    monkeypatch.setattr(ppu_staging.os, "execv", launch)

    ppu_staging.main(filename)
    inputs = ("Qwen3-0.6B",) if chat else ("Qwen3-0.6B", "gsm8k")
    stage.assert_called_once_with(inputs, Path("/nas_aisw/test"), Path("/root"))
    check.assert_called_once_with(2)
    launch.assert_called_once()
    assert launch.call_args.args[1][-1] == filename
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env.get("SGLANG_E2E_MODEL_PATH") == ("/root/models/Qwen3-0.6B" if chat else None)
    for key in ("SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS", "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"):
        assert env.get(key) == ("0" if chat else None)


@pytest.mark.parametrize("truncated", [False, True])
def test_partial_checkpoint_fills_only_verified_missing_shards(tmp_path, monkeypatch, truncated):
    root, home = tmp_path / "nas", tmp_path / "pod"
    home.mkdir()
    name = "Qwen3-30B-A3B-5layer"
    checkpoint = _cache(root, name)
    filename = "model-00016-of-00016.safetensors"
    (checkpoint / filename).unlink()
    revision, files = ppu_staging._MODELS[name]
    monkeypatch.setitem(ppu_staging.CHECKPOINT_BYTES, name, len(files) * len(b"cached"))
    destination = home / "models" / name
    calls = []

    def run(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "hf":
            assert argv == [
                "hf",
                "download",
                "fzyzcjy/Qwen3-30B-A3B-5layer",
                filename,
                "--repo-type",
                "model",
                "--revision",
                revision,
                "--local-dir",
                destination,
            ]
            assert kwargs["env"]["HF_HUB_OFFLINE"] == "0"
            (destination / filename).write_bytes(b"x" if truncated else b"cached")
        else:
            assert argv == ["rsync", "--ignore-existing", destination / filename, checkpoint]

    monkeypatch.setattr(ppu_staging.subprocess, "run", run)
    if truncated:
        with pytest.raises(ValueError, match="Checkpoint size mismatch"):
            ppu_staging.stage([name], root, home)
        assert calls == ["hf"]
    else:
        ppu_staging.stage([name], root, home)
        assert calls == ["hf", "rsync"]


def test_refuse_large_checkpoint_if_pod_has_insufficient_space(tmp_path, monkeypatch):
    root, home = tmp_path / "nas", tmp_path / "pod"
    name = "Kimi-K2.5-2layer"
    _cache(root, name)
    monkeypatch.setattr(ppu_staging.shutil, "disk_usage", lambda path: Mock(free=1))
    with pytest.raises(ValueError, match="Insufficient pod storage"):
        ppu_staging.stage([name], root, home)
    assert not home.exists()


def test_cookbook_refuses_linked_split_directory(tmp_path):
    cache = tmp_path / "nas" / "openai-gsm8k"
    cache.mkdir(parents=True)
    (cache / "main").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Unexpected NAS entry"):
        ppu_staging.stage(["openai-gsm8k"], tmp_path / "nas", tmp_path / "pod")


def test_missing_cookbook_split_downloads_from_original_repository(tmp_path, monkeypatch):
    root, home = tmp_path / "nas", tmp_path / "pod"
    name = "openai-gsm8k"
    cache = _cache(root, name)
    split = "main/train-00000-of-00001.parquet"
    (cache / split).unlink()
    run = Mock()
    monkeypatch.setattr(ppu_staging.subprocess, "run", run)
    ppu_staging.stage([name], root, home)
    run.assert_called_once()
    assert run.call_args.args[0] == [
        "hf",
        "download",
        "openai/gsm8k",
        split,
        "--repo-type",
        "dataset",
        "--revision",
        ppu_staging._DATASETS[name][0],
        "--local-dir",
        home / "datasets" / name,
    ]
    assert not (cache / split).exists()


def test_refuse_modified_custom_model_code(tmp_path, monkeypatch):
    root, home = tmp_path / "nas", tmp_path / "pod"
    home.mkdir()
    name = "Kimi-K2.5-2layer"
    _cache(root, name)
    monkeypatch.setitem(ppu_staging.CHECKPOINT_BYTES, name, len(ppu_staging._MODELS[name][1]) * len(b"cached"))
    with pytest.raises(ValueError, match="Unexpected Python code"):
        ppu_staging.stage([name], root, home)
