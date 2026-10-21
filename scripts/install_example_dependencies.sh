#!/usr/bin/env bash
# Install the race runtime, without modifying the shared course interpreter.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/carla_env.sh"

if [[ ! -x "$CARLA_VENV/bin/python" ]]; then
    "$CARLA_PYTHON" -m venv --system-site-packages "$CARLA_VENV"
fi

# Plain `source .venv/bin/activate` must also configure libpython and CARLA imports.
"$CARLA_PYTHON" "$PROJECT_ROOT/scripts/configure_venv_activation.py" "$CARLA_VENV"

# The course Python cannot use HTTPS on hosts without libssl.so.1.1.
# Download Python 3.7 wheels with the system Python, then install them offline.
DOWNLOAD_PYTHON="${CARLA_DOWNLOAD_PYTHON:-/usr/bin/python3}"
WHEELS="$CARLA_VENV/wheels"
mkdir -p "$WHEELS"
"$DOWNLOAD_PYTHON" -m pip download --only-binary=:all: --python-version 37 \
    --implementation cp --abi cp37m --dest "$WHEELS" \
    'pip==24.0' -r "$PROJECT_ROOT/requirements.txt"
# pip 24.0 is the last release supporting Python 3.7.
"$CARLA_VENV/bin/python" -m pip install --no-index --find-links "$WHEELS" --upgrade 'pip==24.0'
"$CARLA_VENV/bin/python" -m pip install --no-index --find-links "$WHEELS" -r "$PROJECT_ROOT/requirements.txt"
"$CARLA_VENV/bin/python" -c 'import carla, numpy, scipy, networkx, pygame, casadi; print("CARLA race dependencies OK")'

echo "Ready. Run: source \"$PROJECT_ROOT/scripts/carla_env.sh\""
