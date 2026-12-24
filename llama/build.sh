#!/bin/bash
# Rebuild one of the audited llama.cpp variants in a separate ignored directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
if [[ $# -gt 2 || ( $# == 2 && "$2" != --prepare-only ) ]]; then
    echo "Usage: ./llama/build.sh meta|m5 [--prepare-only]" >&2
    exit 2
fi
rev=4ad6576f7e67ee72ca812e6619a0333302aafc8f
expected=c8723d5bc3aef0d3fe2a84ace33cd7a3202b28800f0ae93e420e71b7d06e06d6
case "${1:-}" in
  meta) options=(-DLLAMA_BUILD_TESTS=OFF) ;;
  m5) options=(-DLLAMA_BUILD_TESTS=ON -DGGML_NATIVE=ON -DGGML_LTO=ON) ;;
  *) echo "Usage: ./llama/build.sh meta|m5 [--prepare-only]" >&2; exit 2 ;;
esac
kind=$1
src=llama/work/$kind-src
build=llama/work/$kind-build
mkdir -p llama/work
archive=llama/work/llama-$rev.tar.gz
if [[ ! -e "$archive" ]]; then
    curl -fsSL --retry 4 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o "$archive.part"
    mv "$archive.part" "$archive"
fi
echo "$expected  $archive" | shasum -a 256 -c -
stamp=$rev
if [[ "$kind" == m5 ]]; then
    stamp="$rev-$(shasum -a 256 llama/m5.patch | awk '{print $1}')"
fi
if [[ ! -e "$src" ]]; then
    staging=$(mktemp -d llama/work/staging.XXXXXXXX)
    tar -xzf "$archive" --strip-components=1 -C "$staging"
    if [[ "$kind" == m5 ]]; then
        git apply --no-index --directory="$staging" llama/m5.patch
    fi
    printf '%s\n' "$stamp" > "$staging/.glimmer-revision"
    mv "$staging" "$src"
elif [[ ! -f "$src/.glimmer-revision" || $(cat "$src/.glimmer-revision") != "$stamp" ]]; then
    echo "A different source tree already exists at $src. Move it aside first." >&2
    exit 1
fi
if [[ $# == 2 && "$2" == --prepare-only ]]; then exit 0; fi
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_METAL=ON \
  -DLLAMA_BUILD_COMMIT="$(echo "$rev" | cut -c1-10)" "${options[@]}"
cmake --build "$build" --target llama-server llama-bench
if [[ "$kind" == m5 ]]; then
    cmake --build "$build" --target test-glimmer-i8 test-glimmer-split
fi
