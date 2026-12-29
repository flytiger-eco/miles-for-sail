"""Exercise offline staging without importing any training dependencies."""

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
        (cache / file).write_text("cached")
    return cache


def test_all_training_inputs_are_pinned_and_copied_to_pod(tmp_path):
    root = tmp_path / "nas"
    home = tmp_path / "pod"
    names = {name for inputs in ppu_fast.STAGED_INPUTS.values() for name in inputs}
    assets = ppu_staging._MODELS | ppu_staging._DATASETS
    for name in names:
        assert len(assets[name][0]) == 40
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
