#!/usr/bin/env bash
# CPU-only development install for the hindsight SDK.
#
# Installs into the project-local .venv (gitignored), pinned to the versions
# in requirements-cpu.txt. The venv is self-contained: it neither sees nor
# changes the packages of the sandbox's Python. It lives under the project
# directory, so it survives a sandbox recycle; when the sandbox is rebuilt,
# running this script again restores the same versions.
#
# Usage:
#   bash scripts/setup_cpu.sh      # create or refresh .venv
#   .venv/bin/python -m pytest     # run everything through this interpreter
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "${here}")"
venv="${root}/.venv"

if [ ! -e "${venv}/bin/python" ]; then
  python -m venv "${venv}"
fi

# The PyTorch CPU index avoids downloading the CUDA libraries.
"${venv}/bin/python" -m pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
"${venv}/bin/python" -m pip install --no-cache-dir -r "${here}/requirements-cpu.txt"
"${venv}/bin/python" -m pip install --no-cache-dir -e "${root}"
