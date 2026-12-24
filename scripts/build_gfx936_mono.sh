#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build both variants in isolation from the normal LightOP extension.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${MONO_BUILD_DIR:-"$root/build/gfx936-mono"}
mkdir -p "$out"
src="$root/csrc/kernels/gfx936/dsv41_mono_ep8.cu"
flags=(-std=c++17 -fPIC -shared -O3 -ffp-contract=off -fno-unroll-loops --offload-arch=gfx936 -x hip)
# Preserve the translation-unit names used for the measured binaries. HIP
# records each basename in the ELF string table, even without debug info.
tmp=$(mktemp -d "$out/.mono.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
for variant in m21 c7; do
    defs=()
    if [[ $variant == c7 ]]; then
        defs+=(-DLIGHTOP_DSV41_C7=1)
    fi
    target="$out/libdsv41_${variant}.so"
    cp "$src" "$tmp/$variant.cu"
    "${HIPCC:-hipcc}" "${flags[@]}" "${defs[@]}" "$tmp/$variant.cu" -o "$tmp/$variant.so"
    mv "$tmp/$variant.so" "$target"
    sha256sum "$target"
done
