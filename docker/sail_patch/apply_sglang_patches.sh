#!/usr/bin/env bash
# Run at the SGLang checkout root. Only skip an existing fix when its reverse diff matches.
set -euo pipefail

patch_dir=$(dirname "$0")
apply_backport() {
    local patch="$patch_dir/sglang_$1.patch"
    if ! git apply --reverse --check "$patch" 2>/dev/null; then
        git apply "$patch"
    fi
}

apply_backport dual_gemm_sail_guard
if grep -q 'def _use_quack_swiglu_gemm' python/sglang/srt/layers/dual_gemm.py; then
    apply_backport quack_sail_guard
fi

jit=python/sglang/kernels/jit
headers=$jit/include/sgl_kernel
if [[ -f "$headers/speculative/sampling.cuh" ]]; then
    apply_backport speculative_sampling_sail
fi

# SGLang #47588 moved the inline HGCC flag filter to sail_flags.py.
if [[ -f "$jit/utils/compile/loader.py" && ! -f "$jit/utils/compile/sail_flags.py" ]]; then
    apply_backport hgcc_sail_flags
fi
if [[ -f "$headers/activation.cuh" ]]; then
    apply_backport activation_sail_math
fi

# Even the BF16 RoPE kernel includes the DeepSeek V4.1 FP4 helpers.
if [[ -f "$headers/deepseek_v4/fp4_utils.cuh" ]]; then
    if [[ -f "$headers/quantization/fp4.cuh" ]]; then
        apply_backport split_fp4_sail
    else
        apply_backport fp4_sail
    fi
    apply_backport kv_layout_sail
fi
