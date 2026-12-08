#!/usr/bin/env bash
# Launcher for the RoboCommons MCP stdio server; robocommons-author starts it
# for each authoring session with the session's framework and options.
#
# Choose ROBOCOMMONS_MCP_PYTHON, PYTHON_BIN or python.
# Native repository paths are inherited; stdout is reserved for the MCP wire.
set -euo pipefail

# Resolve this checkout even from another cwd or a stale editable install.
ROBOCOMMONS_SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROBOCOMMONS_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "${ROBOCOMMONS_MCP_PYTHON:-${PYTHON_BIN:-python}}" -m robocommons.tools.server "$@"
