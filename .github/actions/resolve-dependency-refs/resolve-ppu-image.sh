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
    digest=$(docker buildx imagetools inspect "$repo:$tag" --raw | sha256sum | cut -d' ' -f1)
    ref="$repo@sha256:$digest"
else
    # Only the fast suite chooses between the development and PR images.
    tag=dev-sail
    if [[ -n "${PR_NUMBER:-}" ]]; then
        current=$(python3 docker/image_inputs.py --variant sail --rev HEAD)
        base=$(python3 docker/image_inputs.py --variant sail --rev HEAD^1)
        if [[ "$base" != "$current" ]]; then
            tag="pr-${PR_NUMBER}-sail"
        fi
    fi
    # Publishing runs independently. A stale PR tag can point to another input hash.
    while true; do
        if digest=$(docker buildx imagetools inspect "$repo:$tag" --raw | sha256sum | cut -d' ' -f1); then
            ref="$repo@sha256:$digest"
            if [[ "$tag" == dev-sail ]]; then
                break
            fi
            published=$(docker buildx imagetools inspect "$ref" --format '{{ json .Image }}' |
                python3 docker/image_inputs.py --read-label)
            if [[ "$published" == "$current" ]]; then
                break
            fi
        fi
        echo "Waiting for $tag${current:+ at image inputs $current}"
        sleep 45
    done
fi

echo "ref=$ref" >> "$GITHUB_OUTPUT"
echo "PPU image = $ref"
