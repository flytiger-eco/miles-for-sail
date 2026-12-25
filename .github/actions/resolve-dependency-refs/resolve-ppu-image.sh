#!/usr/bin/env bash
# Resolve once on the hosted runner, before a job reserves any PPUs.
set -euo pipefail

repo="ghcr.io/$(echo "$GITHUB_REPOSITORY" | tr '[:upper:]' '[:lower:]')"
baseline=$(dirname "$0")/sail-ci.json
tag=${1:-}

if [[ "$GITHUB_REPOSITORY" == flytiger-eco/miles-for-sail && -f "$baseline" ]]; then
    digest=$(jq -er '.ppu_digest | select(test("^sha256:[0-9a-f]{64}$"))' "$baseline")
    ref="$repo@$digest"
    # A missing baseline must fail before allocation, never fall back to a moving tag.
    docker buildx imagetools inspect "$ref" --raw >/dev/null
    echo "::notice::Using the #72 CI baseline. This run does not validate a newly built image."
elif [[ -n "$tag" ]]; then
    if [[ "$tag" != *-ppu && ! "$tag" =~ ^dev-ppu-[0-9]{12}$ ]]; then
        echo "::error::Expected a PPU image tag such as dev-ppu, dev-ppu-YYYYMMDDHHMM or pr-<number>-ppu."
        exit 1
    fi
    digest=$(docker buildx imagetools inspect "$repo:$tag" --raw | sha256sum | cut -d' ' -f1)
    ref="$repo@sha256:$digest"
else
    # Only the fast suite chooses between the development and PR images.
    current=$(python3 docker/image_inputs.py --variant ppu --rev HEAD)
    tag=dev-ppu
    if [[ -n "${PR_NUMBER:-}" ]]; then
        base=$(python3 docker/image_inputs.py --variant ppu --rev HEAD^1)
        if [[ "$base" != "$current" ]]; then
            if [[ "${GITHUB_BASE_REF:-}" != main ]]; then
                echo "::error::Only PRs targeting main publish PPU images. Retarget before testing changed image inputs."
                exit 1
            fi
            tag="pr-${PR_NUMBER}-ppu"
        fi
    fi
    # Either tag can be stale while the independent build publishes. Inspect by
    # digest so a tag change between the two registry requests cannot race us.
    while true; do
        if digest=$(docker buildx imagetools inspect "$repo:$tag" --raw | sha256sum | cut -d' ' -f1); then
            ref="$repo@sha256:$digest"
            if published=$(docker buildx imagetools inspect "$ref" --format '{{ json .Image }}' |
                python3 docker/image_inputs.py --read-label) && [[ "$published" == "$current" ]]; then
                break
            fi
        fi
        echo "Waiting for $tag at image inputs $current"
        sleep 45
    done
fi

echo "ref=$ref" >> "$GITHUB_OUTPUT"
echo "PPU image = $ref"
