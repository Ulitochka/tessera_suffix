#!/bin/sh
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

rust_only=false
if [ "${1:-}" = --rust-only ]; then
    rust_only=true
    shift
fi
if [ "$#" -gt 0 ]; then
    printf 'Usage: %s [--rust-only]\n' "$0" >&2
    exit 2
fi

install_rust() {
    cargo_dir="${CARGO_HOME:-$HOME/.cargo}/bin"
    if { [ -x "$cargo_dir/cargo" ] || command -v cargo >/dev/null 2>&1; } &&
        PATH="$cargo_dir:$PATH" cargo --version; then
        return
    fi

    printf 'Installing Rust 1.92.0 and Cargo for the Tessera shared library\n'
    rustup_installer=$(mktemp)
    trap 'rm -f -- "$rustup_installer"' EXIT
    curl --proto '=https' --tlsv1.2 -fsSL -o "$rustup_installer" https://sh.rustup.rs
    sh "$rustup_installer" -y --profile minimal --default-toolchain 1.92.0 --no-modify-path
    "$cargo_dir/cargo" --version
}

if [ "$rust_only" = true ]; then
    install_rust
    exit 0
fi

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        PYTHON_BIN="$VIRTUAL_ENV/bin/python"
    elif [ -x "$script_dir/.venv/bin/python" ]; then
        PYTHON_BIN="$script_dir/.venv/bin/python"
    else
        PYTHON_BIN=python3
    fi
fi

case "$PYTHON_BIN" in
    /*) ;;
    */*) PYTHON_BIN="$(pwd)/$PYTHON_BIN" ;;
esac

cd "$script_dir"
if [ ! -f vllm/pyproject.toml ]; then
    printf 'Local vLLM checkout not found: %s/vllm\n' "$script_dir" >&2
    exit 1
fi

arch=$(uname -m)
if [ "$(uname -s)" != Linux ] || { [ "$arch" != x86_64 ] && [ "$arch" != aarch64 ]; }; then
    printf 'The CUDA benchmark requires Linux x86_64 or aarch64.\n' >&2
    exit 1
fi

PYTHON_BIN=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')
printf 'Installing uv with %s\n' "$PYTHON_BIN"
"$PYTHON_BIN" -m pip install 'uv>=0.13.16'

# Match the CUDA and PyTorch build used for the v0.35.0 release wheel.
wheel_base=https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914
wheel_name="vllm-0.35.0-cp38-abi3-manylinux_2_28_${arch}.whl"
printf 'Installing the local vLLM checkout with v0.35.0 CUDA 13.2 binaries\n'
VLLM_TARGET_DEVICE=cuda \
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$wheel_base/$wheel_name" \
VLLM_VERSION_OVERRIDE=0.35.0+precompiled \
    "$PYTHON_BIN" -m uv pip install --python "$PYTHON_BIN" --torch-backend cu132 \
        --reinstall-package vllm -r requirements-dev.in

printf 'Checking the installed vLLM, Tessera patch and CUDA extensions\n'
"$PYTHON_BIN" -P - "$script_dir/vllm/vllm" <<'PY'
import sys
from pathlib import Path
from typing import get_args

import vllm
import torch
from vllm.config.speculative import SpeculativeMethod

expected = Path(sys.argv[1]).resolve()
actual = Path(vllm.__file__).resolve().parent
if actual != expected or "tessera_suffix" not in get_args(SpeculativeMethod):
    raise SystemExit(f"Expected the patched vLLM checkout at {expected}, imported {actual}")
if torch.version.cuda != "13.2":
    raise SystemExit(f"Expected PyTorch for CUDA 13.2, found CUDA {torch.version.cuda}")

import vllm._C_stable_libtorch

print(f"vLLM {vllm.__version__} from {actual}, PyTorch {torch.__version__}")
PY

install_rust
