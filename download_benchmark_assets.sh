#!/bin/sh
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        PYTHON_BIN="$VIRTUAL_ENV/bin/python"
    elif [ -x "$script_dir/.venv/bin/python" ]; then
        PYTHON_BIN="$script_dir/.venv/bin/python"
    else
        PYTHON_BIN=python3
    fi
fi

exec "$PYTHON_BIN" "$script_dir/download_benchmark_assets.py" "$@"
