#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
entry_point="$script_dir/app.py"

if [[ ! -f "$entry_point" ]]; then
    printf 'Streamlit entry point not found: %s\n' "$entry_point" >&2
    exit 1
fi

exec python3 -m streamlit run "$entry_point" --server.address 0.0.0.0 --server.port "${PORT:-8502}"
