"""Run the registered Qwen2.5 GSM8K test offline in a two-PPU cluster-task pod."""

import hashlib
import math
import os
import runpy
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import requests
import torch

from miles import platforms
from miles.platforms.sail import SailPlatform
from miles.utils.audit_utils.event_analyzer.rules.sample_ownership.check import completed_actor_steps
from miles.utils.audit_utils.event_logger.logger import EVENTS_DIRNAME, read_events
from miles.utils.audit_utils.event_logger.models import EnvReportEvent, MetricEvent
from miles.utils.run_uuid import generate_run_uuid

TEST = "tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short.py"
NAS = Path("/mnt/wl_nas")


# Pinned Hugging Face snapshots. Large files use LFS SHA-256, regular files use Git blob IDs.
MODEL_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_FILES = {
    "LICENSE": "6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
    "config.json": "0dbb161213629a23f0fc00ef286e6b1e366d180f",
    "generation_config.json": "dfc11073787daf1b0f9c0f1499487ab5f4c93738",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "07bfe0640cb5a0037f9322287fbfc682806cf672",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}
DATA_REV = "0cbd9f31d91ac21a7613dcbc7fef992adac459ae"
DATA_FILES = {
    "test.parquet": "9d52516a0c4beeb4aeaf9d8f1c79546cd4e413d8e386b6ccc519fc8fc43216bd",
    "train.parquet": "b96ce2c49d3fb021b771eb15b2ea4a6de6debe8c8840d89a9fc12827ac3b6d86",
}


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        if len(expected) == 64:
            digest = hashlib.file_digest(source, "sha256")
        else:
            digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
            digest.update(source.read())
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} does not match the pinned snapshot, leaving existing files untouched")


def download(url_path: str, target: Path, expected: str) -> None:
    # Publish a complete, verified file without replacing a concurrent job's download.
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        tmp = Path(staging) / target.name
        for host in ("hf-mirror.com", "huggingface.co"):
            try:
                with requests.get(f"https://{host}/{url_path}", stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in response.iter_content(1024 * 1024):
                            f.write(chunk)
                verify_file(tmp, expected)
                break
            except (requests.RequestException, ValueError):
                if host == "huggingface.co":
                    raise
                print(f"Retrying {target.name} from Hugging Face")
        try:
            os.link(tmp, target)
        except FileExistsError:
            pass


def stage_snapshot(root: Path, work: Path, repo: str, revision: str, files: dict[str, str]) -> None:
    name = repo.split("/")[-1]
    # Also accept an existing snapshot nested under models/ or datasets/.
    candidates = [p for p in root.rglob(name) if p.is_dir() and p.resolve().is_relative_to(root)]
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous NAS cache for {name}")
    cache = candidates[0] if candidates else root / name
    if not cache.resolve().is_relative_to(root):
        raise ValueError("Cache directory escapes PPU_UT_ROOT")
    cache.mkdir(exist_ok=True)
    local = work / name
    local.mkdir()
    print(f"Checking {repo} at {revision}")
    for filename, expected in files.items():
        source = cache / filename
        if not source.resolve().is_relative_to(root):
            raise ValueError(f"{filename} escapes PPU_UT_ROOT")
        if not source.exists():
            print(f"Downloading missing {filename} to NAS")
            download(f"{repo}/resolve/{revision}/{filename}", source, expected)
        # Keep the launcher, its caches and generated files off the shared storage.
        shutil.copyfile(source, local / filename)
        verify_file(local / filename, expected)
        print(f"Verified {name}/{filename} from NAS")


def prepare_inputs(work: Path, model_name: str) -> None:
    if not NAS.is_mount() or not NAS.samefile("/wl_nas"):
        raise RuntimeError("Expected /wl_nas mounted at /mnt/wl_nas")
    root = Path(os.environ.pop("PPU_UT_ROOT")).resolve()
    if not root.is_relative_to(NAS) or root == NAS:
        raise ValueError("Configure PPU_UT_ROOT as a dedicated directory under /mnt/wl_nas")
    root.mkdir(exist_ok=True)
    stage_snapshot(root, work, f"Qwen/{model_name}", MODEL_REV, MODEL_FILES)
    stage_snapshot(root, work, "datasets/zhuzilin/gsm8k", DATA_REV, DATA_FILES)
    for split in ("train", "test"):
        parquet = pq.ParquetFile(work / "gsm8k" / f"{split}.parquet")
        row = next(parquet.iter_batches(batch_size=1, columns=["messages", "label"])).to_pylist()[0]
        if not row["messages"] or not row["messages"][0]["content"] or not row["label"]:
            raise ValueError(f"Invalid GSM8K {split} sample")
        print(f"GSM8K {split} rows={parquet.metadata.num_rows}")


def verify_training(events) -> None:
    devices = {}
    metrics = {}
    for event in events:
        if isinstance(event, EnvReportEvent) and event.source.component == "actor":
            env = event.report.process.env_vars
            local_rank = int(env["LOCAL_RANK"])
            visible = env.get("CUDA_VISIBLE_DEVICES")
            devices[event.source.rank_within_cell] = visible.split(",")[local_rank] if visible else str(local_rank)
        if isinstance(event, MetricEvent) and "train/grad_norm" in event.metrics:
            metrics[event.rollout_id] = (event.metrics["train/loss"], event.metrics["train/grad_norm"])

    print(f"Trainer rank to device: {devices}")
    if set(devices) != {0, 1} or len(set(devices.values())) != 2:
        raise RuntimeError("Expected two trainer ranks on distinct devices")
    steps = completed_actor_steps(events)
    if [step.rollout_id for step in steps] != [0, 1]:
        raise RuntimeError("Expected two completed GRPO rollouts")
    for step in steps:
        if sum(map(len, step.cell_outcomes.values())) != 2:
            raise RuntimeError(f"Expected both ranks to complete rollout {step.rollout_id}")
        loss, grad_norm = metrics[step.rollout_id]
        print(f"rollout={step.rollout_id} loss={loss} grad_norm={grad_norm}")
        if not math.isfinite(loss) or not math.isfinite(grad_norm) or grad_norm <= 0:
            raise RuntimeError("Expected finite training loss and positive finite gradient norm")


def main(work: Path) -> None:
    if not Path(platforms.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError("Miles must be imported from the PR checkout")
    run_id = generate_run_uuid()
    os.environ.update(MILES_SCRIPT_MODEL_DIR=str(work), MILES_SCRIPT_DATA_DIR=str(work), MILES_SCRIPT_RUN_UUID=run_id)
    case = runpy.run_path(TEST)
    count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    print(f"torch={torch.__version__} devices={names}")
    if not isinstance(platforms.current_platform, SailPlatform) or count != case["NUM_GPUS"] or count != 2:
        raise RuntimeError("Expected exactly two SAIL devices")

    if not all("M890" in name for name in names):
        raise RuntimeError("Unexpected PPU model")
    prepare_inputs(work, case["MODEL_NAME"])
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(key, None)
    # prepare() downloads from Hugging Face. Use the same training entry point with verified local copies.
    case["execute"](comm_backend=case["WorkerCommBackend"].RAY, test_file=TEST)
    events = Path(tempfile.gettempdir()) / "miles-ci" / run_id / EVENTS_DIRNAME
    verify_training(read_events(events))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ppu-training-") as tmp:
        main(Path(tmp))
