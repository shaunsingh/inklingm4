#!/bin/sh
set -eu
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt

# Load the MLX-VLM vision tower without importing its language model stack.
mkdir -p vendor
wheel=vendor/mlx_vlm-0.8.5-py3-none-any.whl
sha=7c5220d0d69191fca2c1d26713307002fd1a5cf24d32e740a404ed2dc56010e8
if [ ! -f "$wheel" ]; then
    curl -qfsSL --retry 3 -o "$wheel.part" \
        "https://files.pythonhosted.org/packages/d2/d1/d03188ed4c2a01d8a3e97e3009bf6b73abe9b0f922116ae7440c958d060c/${wheel##*/}"
    echo "$sha  $wheel.part" | shasum -a 256 -c -
    mv "$wheel.part" "$wheel"
else
    echo "$sha  $wheel" | shasum -a 256 -c -
fi
unzip -qo "$wheel" -d vendor mlx_vlm/models/inkling2/vision.py \
    mlx_vlm/models/inkling2/config.py mlx_vlm/models/interpolate.py \
    mlx_vlm/models/kernels.py mlx_vlm-0.8.5.dist-info/licenses/LICENSE
xcrun swiftc -O locate.swift -o locate-fast
