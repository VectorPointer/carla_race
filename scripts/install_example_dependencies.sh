#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CARLA_PYTHON="${CARLA_PYTHON:-/opt/liu/poky/2023r/python3.7_linux/bin/python3.7}"
UV="${UV:-$HOME/.local/bin/uv}"
TARGET="${PYTHON_USER_SITE:-$HOME/.local/lib/python3.7/site-packages}"

if [[ ! -x "$UV" ]]; then
    echo "No se encuentra uv en $UV. Instálalo con: python3.12 -m pip install --user --break-system-packages uv" >&2
    exit 1
fi

mkdir -p "$TARGET"
"$UV" pip install \
    --python "$CARLA_PYTHON" \
    --target "$TARGET" \
    -r "$REPO_ROOT/PythonAPI/examples/requirements.txt"

echo "Dependencias de los ejemplos instaladas en $TARGET"