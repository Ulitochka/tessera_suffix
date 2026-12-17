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

config_dir="$script_dir/configs/gsm8k"
single_config=''
output_dir="$script_dir/reports/gsm8k"

# Consume launcher options, preserving the order of the Python arguments.
remaining=$#
while [ "$remaining" -gt 0 ]; do
    case "$1" in
        --config-dir|--config|--output-dir)
            if [ "$remaining" -lt 2 ]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --config-dir) config_dir=$2 ;;
                --config) single_config=$2 ;;
                --output-dir) output_dir=$2 ;;
            esac
            shift 2
            remaining=$((remaining - 2))
            ;;
        -h|--help)
            printf '%s\n\n' 'Launcher options: --config-dir DIR, --config FILE, --output-dir DIR'
            exec "$PYTHON_BIN" "$script_dir/benchmark_gsm8k.py" --help
            ;;
        *)
            argument=$1
            shift
            set -- "$@" "$argument"
            remaining=$((remaining - 1))
            ;;
    esac
done

if [ -n "$single_config" ]; then
    if [ ! -f "$single_config" ]; then
        printf 'Config file not found: %s\n' "$single_config" >&2
        exit 2
    fi
else
    has_configs=false
    for config in "$config_dir"/*.json; do
        if [ -f "$config" ]; then
            has_configs=true
            break
        fi
    done
    if [ "$has_configs" = false ]; then
        printf 'No JSON configs in %s\n' "$config_dir" >&2
        exit 2
    fi
fi

mkdir -p -- "$output_dir"
run_dir=$(mktemp -d "$output_dir/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Results: %s\n' "$run_dir"
failed=0
index=0

stream_log() {
    "$PYTHON_BIN" -c '
import os
import selectors
import sys
from time import monotonic

path = sys.argv[1]
pending = bytearray()
next_write = 0
with open(path, "wb"):
    pass

def write_pending():
    # Close each append so Drive can pick up the log during the run.
    with open(path, "ab") as log:
        log.write(pending)
    pending.clear()

try:
    with selectors.DefaultSelector() as selector:
        selector.register(sys.stdin, selectors.EVENT_READ)
        while True:
            timeout = max(0, next_write - monotonic()) if pending else None
            if selector.select(timeout):
                chunk = os.read(sys.stdin.fileno(), 65536)
                if not chunk:
                    break
                pending.extend(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()

            if pending and monotonic() >= next_write:
                write_pending()
                next_write = monotonic() + 5
finally:
    if pending:
        write_pending()
' "$1"
}

run_config() {
    config=$1
    shift
    index=$((index + 1))
    log_name=$(printf '%02d.log' "$index")
    log="$run_dir/$log_name"
    status_file="$run_dir/.$log_name.status"
    printf 'Running %s\n  Log: %s\n' "$config" "$log"
    # POSIX sh reports the logger's pipeline status. Track Python's status separately.
    if ! {
        benchmark_status=0
        GSM8K_CONFIG_LOG="$log_name" PYTHONUNBUFFERED=1 \
            TQDM_MININTERVAL="${TQDM_MININTERVAL:-2}" \
            "$PYTHON_BIN" "$script_dir/benchmark_gsm8k.py" \
            "$@" --config "$config" --run-dir "$run_dir" || benchmark_status=$?
        printf '%s\n' "$benchmark_status" >"$status_file"
    } 2>&1 | stream_log "$log" || ! read -r benchmark_status <"$status_file" ||
        [ "$benchmark_status" != 0 ]; then
        printf 'Benchmark failed for %s. See %s\n' "$config" "$log" >&2
        failed=1
    fi
    rm -f -- "$status_file"
}

if [ -n "$single_config" ]; then
    run_config "$single_config" "$@"
else
    for config in "$config_dir"/*.json; do
        if [ -f "$config" ]; then
            run_config "$config" "$@"
        fi
    done
fi
if [ -f "$run_dir/summary.md" ]; then
    printf 'Summary: %s/summary.md\n' "$run_dir"
fi
exit "$failed"
