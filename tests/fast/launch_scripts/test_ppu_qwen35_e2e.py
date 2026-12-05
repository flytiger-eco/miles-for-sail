import importlib.util
import json
import shlex
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("ppu_qwen35", ROOT / ".github/scripts/ppu/qwen35_e2e.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, "_WEIGHT_BYTES", 8)
    path = tmp_path / "nas" / ci.recipe.ScriptArgs.model_name
    path.mkdir(parents=True)
    for name in ("tokenizer_config", "tokenizer", "preprocessor_config", "video_preprocessor_config"):
        (path / f"{name}.json").write_text('{"test": true}')
    (path / "chat_template.jinja").write_text("{{ messages }}")
    (path / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
    weights = {"mtp.weight": "a.safetensors", "model.weight": "b.safetensors"}
    for key, name in weights.items():
        save_file({key: np.ones(1, dtype=np.float32)}, path / name)
    index = {"metadata": {"total_size": 8}, "weight_map": weights}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@pytest.mark.parametrize("damage", ["missing", "truncated", "index", "tokenizer", "permission"])
def test_bad_nas_never_links_download_destination(model, tmp_path, damage, monkeypatch):
    shard = model / "b.safetensors"
    if damage == "missing":
        shard.unlink()
    elif damage == "truncated":
        shard.write_bytes(shard.read_bytes()[:-1])
    elif damage == "index":
        shard.write_bytes((model / "a.safetensors").read_bytes())
    elif damage == "tokenizer":
        (model / "tokenizer.json").write_text("{")
    else:
        monkeypatch.setattr(ci, "_check_weights", Mock(side_effect=PermissionError))
    target = tmp_path / "target"
    assert not ci._stage_model(model, target)
    assert not target.is_symlink()


def _dataset(path, question, count):
    path.parent.mkdir(parents=True)
    row = {"prompt": [{"role": "user", "content": question}], "label": "007"}
    path.write_text((json.dumps(row) + "\n") * count)


@pytest.mark.parametrize("use_nas", [True, False])
def test_recipe_prepares_both_datasets_and_converts_locally(model, tmp_path, monkeypatch, use_nas):
    backend = Mock()
    monkeypatch.setattr(ci.recipe.ScriptArgs, "create_backend", lambda _: backend)
    monkeypatch.setenv("no_proxy", "127.0.0.1,10.0.0.1")
    monkeypatch.setattr(ci.recipe.command_utils, "get_default_wandb_args", lambda *a, **kw: "")
    data = tmp_path / "datasets"
    _dataset(data / "dapo-math-17k/dapo-math-17k.jsonl", "Solve\n\nProblem\n\nAnswer", 17398)
    _dataset(data / "aime-2024/aime-2024.jsonl", "Question\n\nDetails", 30)
    ci._run(tmp_path, model.parent if use_nas else tmp_path / "absent")

    local = tmp_path / "models" / model.name
    assert local.is_symlink() == use_nas
    downloads = [c.args[0] for c in backend.exec_command_cpu.call_args_list if c.args[0].startswith("hf download")]
    assert downloads == ([] if use_nas else [f"hf download Qwen/{model.name} --local-dir {local}"])
    assert [c.args[0] for c in backend.hf_download_dataset.call_args_list] == [
        "zhuzilin/dapo-math-17k",
        "zhuzilin/aime-2024",
    ]
    backend.convert_checkpoint.assert_called_once()
    conversion = backend.convert_checkpoint.call_args.kwargs
    assert conversion["dir_dst"] == str(local.parent)
    assert conversion["hf_checkpoint"] == str(local)
    assert conversion["num_gpus_per_node"] == 8

    aligned = data / "aime-2024/aime-2024-aligned.jsonl"
    rows = ci._records(aligned, 30)
    assert all(
        r["label"] == "007" and r["prompt"][0]["content"] == "Solve\n\nQuestion\n\nDetails\n\nAnswer" for r in rows
    )
    backend.execute_train.assert_called_once()
    argv = shlex.split(backend.execute_train.call_args.kwargs["train_args"])
    assert "--save" not in argv and "--save-interval" not in argv
    assert "--enable-mtp-training" in argv and "--skip-eval-before-train" in argv
    assert "--overlap-cpu-optimizer-d2h-h2d" in argv
    # The recipe appends extra_args last, overriding the normal-mode defaults.
    flags = dict(pairwise(argv))
    assert flags["--ref-load"] == f"{local}_torch_dist"
    assert flags["--num-rollout"] == "3"
    assert flags["--eval-interval"] == "2"
    assert flags["--n-samples-per-eval-prompt"] == "4"
    assert flags["--eval-prompt-data"] == "aime_aligned"
    assert flags["aime_aligned"] == str(aligned)
    assert flags["--moe-token-dispatcher-type"] == "flex"
    assert flags["--sglang-speculative-algorithm"] == "EAGLE"


def test_incomplete_data_rejected(tmp_path):
    _dataset(tmp_path / "dapo-math-17k/dapo-math-17k.jsonl", "Solve\n\nProblem\n\nAnswer", 1)
    with pytest.raises(ValueError, match="expected 17398"):
        ci._align_aime(tmp_path, tmp_path / "aligned.jsonl")
