#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
entry_point="$script_dir/app.py"
python_bin="$script_dir/.venv/bin/python"

if [[ ! -f "$entry_point" ]]; then
    printf 'Streamlit entry point not found: %s\n' "$entry_point" >&2
    exit 1
fi

if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3)"
fi

exec "$python_bin" -m streamlit run "$entry_point" --server.address "${STREAMLIT_ADDRESS:-127.0.0.1}" --server.port "${PORT:-8502}"
