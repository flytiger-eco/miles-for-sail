#!/usr/bin/env bash
# Both workflows compare the same PR merge checkout with its first parent.
set -euo pipefail

if git diff --quiet HEAD^1 HEAD -- \
    .github/workflows/ppu-training.yml \
    .github/workflows/_run-ppu-training.yml \
    scripts/models/qwen2.5-0.5B.py tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short.py \
    docker/sail_patch/; then
    echo "train=false" >> "$GITHUB_OUTPUT"
else
    status=$?
    [[ "$status" == 1 ]] || exit "$status"
    echo "train=true" >> "$GITHUB_OUTPUT"
fi
