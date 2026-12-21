#!/usr/bin/env bash
# Run one of the four-PPU Megatron recipes in a fresh cluster-task pod.
set -euo pipefail

test_file="tests/e2e/megatron/${1:?missing test file}"
case "$1" in
    test_qwen3_4B_variable_gbs.py) model=Qwen3-4B ;;
    test_glm47_flash/*) model=GLM-4.7-Flash ;;
    test_qwen3_30B_A3B/*) model=Qwen3-30B-A3B ;;
    *) echo "Unknown model for $test_file" >&2; exit 1 ;;
esac

git config --global --add safe.directory "$PWD"
export PYTHONPATH="$PWD:/root/Megatron-LM:${PYTHONPATH:-}"
export MILES_SCRIPT_GRACEFUL_RAY_STOP=1 MILES_SCRIPT_NUM_NODES=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export no_proxy="127.0.0.1,localhost,${POD_IP},${no_proxy:-${NO_PROXY:-}}"
export NO_PROXY="$no_proxy"
export MILES_SCRIPT_EXTRA_ENV_VARS='{"HF_HUB_OFFLINE":"1","SGLANG_MEMORY_SAVER_CUDA_GRAPH":"false"}'

echo "SGLang $(git -C /sgl-workspace/sglang rev-parse HEAD)"
echo "Megatron $(git -C /root/Megatron-LM rev-parse HEAD)"
python3 - <<'PY'
import torch

count = torch.cuda.device_count()
if count != 4:
    raise SystemExit(f"Expected four PPUs, got {count}")
print("Visible devices", [torch.cuda.get_device_name(i) for i in range(count)])
PY

# Use pod-local destinations so conversion and hf download cannot modify NAS inputs.
mountpoint -q /mnt/wl_nas && [[ /mnt/wl_nas -ef /wl_nas ]] || { echo "Missing NAS mount" >&2; exit 1; }
root=$(realpath -m "${PPU_UT_ROOT:?missing cache root}")
unset PPU_UT_ROOT
[[ $root == /mnt/wl_nas/* && -d $root ]] || { echo "Invalid input cache" >&2; exit 1; }
stage() {
    local name=$1 dest=$2 src
    src=$(find "$root" -type d -name "$name" -print -prune)
    if [[ -z $src || $src == *$'\n'* ]]; then
        echo "Expected one cached copy of $name" >&2
        exit 1
    fi
    mkdir -p "$dest/$name"
    # Only stage regular model and dataset files, never cached credentials or code.
    rsync -rt --include='*.json' --include='*.jsonl' --include='*.txt' --include='*.jinja' \
        --include='*.model' --include='*.safetensors' --exclude='*' "$src/" "$dest/$name/"
    echo "Staged $name"
}
stage "$model" /root/models
stage dapo-math-17k /root/datasets
if [[ $model != Qwen3-4B ]]; then
    stage aime-2024 /root/datasets
fi

# Ray may suppress repeated worker messages on the driver. Preserve the worst
# per-rank check even on failure, without changing the recipe's exit code.
replay_summary() {
    awk '/Replay check \(rank .*stage .*\): mismatch [0-9]+\/[0-9]+ tokens/ {
        split($0, parts, "mismatch ")
        split(parts[2], counts, "/")
        if (counts[2]+0 > 0) {
            ratio = counts[1]/(counts[2]+0)
            if (!n || ratio > worst) { worst = ratio; sample = $0 }
            n++
        }
    } END { if (n) print "Replay records", n, "worst", sample }' /tmp/ray/session_latest/logs/worker-*.err || true
}
trap replay_summary EXIT
python3 -u "$test_file"
