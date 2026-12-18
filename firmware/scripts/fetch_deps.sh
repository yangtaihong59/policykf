#!/bin/bash
# Pinned upstream tags and archive SHA-256 digests; extracted into $POLICYKF_MCU_DEPS (default build/mcu/deps), untracked by git.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
deps="${1:-${POLICYKF_MCU_DEPS:-$SCRIPT_DIR/../../c/build/mcu/deps}}"
mkdir -p "$deps"
cd "$deps"

fetch_source() {
    local repo=$1 tag=$2 sha=$3 file
    file="${repo##*/}.tgz"
    if [[ ! -f "$file" ]]; then
        curl -fLsS --retry 2 "https://codeload.github.com/$repo/tar.gz/refs/tags/$tag" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
    shift 3
    tar -xzf "$file" "$@"
}
fetch_source hathach/tinyusb 0.18.0 e7fa1bd723213749a0362c79eaccc99e84c8adea8f0a63588c4e4812608b7aa9
fetch_source STMicroelectronics/cmsis-device-h7 v1.10.5 05d2302fad784c4df593714bc172e65f5a9a4d5095efd92de85879b55680bfee
fetch_source ARM-software/CMSIS_5 5.9.0 9ce693dd15c41f02506adda79323c077912b3211303ca0d9b28b8ebe735a7031 CMSIS_5-5.9.0/CMSIS/Core/Include
fetch_source ARM-software/CMSIS-DSP v1.16.2 725c006d9120a71c462124c3becdae2600fa318d0a86b07150e236a6fc757fa6
fetch_source ARM-software/CMSIS-NN v7.0.0 cc2c0eb090d38bc4d42f87a6f789aa2497039510116e8defa1d5ff95e20981c7
