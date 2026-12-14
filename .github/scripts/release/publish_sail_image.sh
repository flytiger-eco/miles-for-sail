#!/usr/bin/env bash
set -euo pipefail

version='[0-9]+\.[0-9]+\.[0-9]+'
if ! [[ $RELEASE_TAG =~ ^${version}\+v${version}$ ]]; then
  echo "::error::Expected a SAIL release tag such as 0.1.2+v0.1.0"
  exit 1
fi

repository="ghcr.io/$(tr '[:upper:]' '[:lower:]' <<< "$GITHUB_REPOSITORY")"
version_tag=${RELEASE_TAG/+/-}
image="$repository:$version_tag-sail"
inspect=(skopeo --override-os linux --override-arch amd64 inspect --retry-times 3 --no-tags)
metadata="$RUNNER_TEMP/m890-manifest.json"

verified_digest() {
  jq -er --arg sha "$GITHUB_SHA" '
    select(.Os == "linux" and .Architecture == "amd64" and .Labels["org.opencontainers.image.revision"] == $sha)
    | .Digest | select(test("^sha256:[0-9a-f]{64}$"))
  ' "$metadata" || { echo "::error::Invalid digest, architecture or source revision on $1" >&2; return 1; }
}

# Reuse only an image from this exact release commit. A transient registry error
# must not turn a retry into an overwrite of an already published version.
if ! "${inspect[@]}" "docker://$image" > "$metadata" 2> "$RUNNER_TEMP/m890-inspect.err"; then
  if ! grep -Eiq 'manifest unknown|name unknown' "$RUNNER_TEMP/m890-inspect.err"; then
    cat "$RUNNER_TEMP/m890-inspect.err" >&2
    exit 1
  fi

  dependency_sha() {
    if [[ -f release-lock.json ]]; then
      echo "$2"
    else
      gh api "repos/$1/commits/$2" --jq .sha
    fi
  }
  sglang=$(dependency_sha sgl-project/sglang "$SGLANG_REF")
  megatron=$(dependency_sha radixark/Megatron-LM "$MEGATRON_REF")
  if ! [[ $sglang =~ ^[0-9a-f]{40}$ && $megatron =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::Both release dependencies must resolve to full Git commit SHAs"
    exit 1
  fi

  candidate="release-build-$GITHUB_RUN_ID"
  python docker/build.py --variant sail --image-repo "$repository" \
    --image-tag custom --custom-tag "$candidate" \
    --build-arg "SGLANG_COMMIT=$sglang" --build-arg "MEGATRON_COMMIT=$megatron" --push
  "${inspect[@]}" "docker://$repository:$candidate-sail" > "$metadata"
  built_digest=$(verified_digest "$candidate-sail")
  docker buildx imagetools create --prefer-index=false --tag "$image" "$repository@$built_digest"
  "${inspect[@]}" "docker://$image" > "$metadata"
fi
digest=$(verified_digest "$image")
if [[ -n ${built_digest:-} && $digest != "$built_digest" ]]; then
  echo "::error::Published image digest differs from the verified build"
  exit 1
fi

echo "image=$image" >> "$GITHUB_OUTPUT"
echo "pinned_image=$repository@$digest" >> "$GITHUB_OUTPUT"
