#!/bin/sh
# Verify Git blob IDs for small files and SHA-256 for LFS objects.
set -eu
cd "$(dirname "$0")"
models=${INKLING_MODELS:-$PWD/models}

verify() {
    case ${#2} in
        64) echo "$2  $1" | shasum -a 256 -c - >/dev/null ;;
        40) test "$(git hash-object --no-filters -- "$1")" = "$2" ;;
        *) return 1 ;;
    esac
}

fetch() {
    component=$1
    base="https://huggingface.co/$2/resolve/$3"
    dir="$models/$component"
    mkdir -p "$dir"
    while read -r file hash; do
        path="$dir/$file"
        if [ -f "$path" ]; then
            verify "$path" "$hash" || { echo "Checksum mismatch: $path" >&2; exit 1; }
        else
            echo "Downloading $component/$file"
            curl -qfsSL --retry 4 -o "$path.part" "$base/$file" </dev/null
            verify "$path.part" "$hash" || { echo "Checksum mismatch: $path.part" >&2; exit 1; }
            mv "$path.part" "$path"
        fi
    done < "checksums/$component.tsv"
    echo "Verified $component"
}

fetch inkling shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB e7b7ac4edce2aeca0e22978df750a9fb17db3bab
fetch drafter shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter 42a8735f2079f0bf8a0258558f0c561b006f9fdf
fetch adapter OpenUncensored/Inkling-2-Mini-Uncensored-LoRA b328f8112173024d0f097aba1ea09e5f475ca7f9
