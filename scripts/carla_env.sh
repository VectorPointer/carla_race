#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Usage: source $0" >&2
    exit 1
fi

CARLA_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CARLA_VENV="${CARLA_VENV:-$CARLA_PROJECT_ROOT/.venv}"
CARLA_ROOT="${CARLA_ROOT:-/courses/tsfs12/CARLA_0.9.15}"
CARLA_PYTHON="${CARLA_PYTHON:-/opt/liu/poky/2023r/python3.7_linux/bin/python3.7}"
CARLA_EGG="$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"

if [[ ! -x "$CARLA_PYTHON" ]]; then
    echo "CARLA Python executable not found: $CARLA_PYTHON" >&2
    return 1
fi

if [[ ! -f "$CARLA_EGG" ]]; then
    echo "CARLA package not found: $CARLA_EGG" >&2
    return 1
fi

export CARLA_ROOT CARLA_PYTHON CARLA_EGG CARLA_VENV
export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/bin" && pwd):$PATH"
export LD_LIBRARY_PATH="/opt/liu/poky/2023r/python3.7_linux/lib:/opt/liu/poky/2023r/python3.7_linux/lib/python3.7/lib-dynload${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$CARLA_PROJECT_ROOT/src:$CARLA_EGG${PYTHONPATH:+:$PYTHONPATH}"

if [[ -x "$CARLA_VENV/bin/python" ]]; then
    echo "CARLA environment configured: $CARLA_VENV/bin/python"
else
    echo "CARLA environment configured: $CARLA_PYTHON"
    echo "Install race dependencies once: bash $CARLA_PROJECT_ROOT/scripts/install_example_dependencies.sh" >&2
fi
