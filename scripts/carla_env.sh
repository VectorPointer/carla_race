#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Usa: source $0" >&2
    exit 1
fi

CARLA_ROOT="${CARLA_ROOT:-/courses/tsfs12/CARLA_0.9.15}"
CARLA_PYTHON="${CARLA_PYTHON:-/opt/liu/poky/2023r/python3.7_linux/bin/python3.7}"
CARLA_PYTHON_DIR="$(dirname "$CARLA_PYTHON")"
CARLA_EGG="$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"

if [[ ! -x "$CARLA_PYTHON" ]]; then
    echo "No se encuentra un Python CARLA ejecutable: $CARLA_PYTHON" >&2
    return 1
fi

if [[ ! -f "$CARLA_EGG" ]]; then
    echo "No se encuentra el paquete CARLA: $CARLA_EGG" >&2
    return 1
fi

export CARLA_ROOT CARLA_PYTHON CARLA_EGG
export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/bin" && pwd):$PATH"
export LD_LIBRARY_PATH="/opt/liu/poky/2023r/python3.7_linux/lib:/opt/liu/poky/2023r/python3.7_linux/lib/python3.7/lib-dynload${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src:$CARLA_EGG${PYTHONPATH:+:$PYTHONPATH}"

echo "Entorno CARLA configurado: $CARLA_PYTHON"