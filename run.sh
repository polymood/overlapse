#!/bin/sh
# Starts Overlapse. Sets up its own Python environment the first time (needs uv: https://docs.astral.sh/uv/).
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 1
[ -x "$here/.venv/bin/overlapse" ] || uv sync --project "$here" || exit 1
exec "$here/.venv/bin/overlapse" "$@"
