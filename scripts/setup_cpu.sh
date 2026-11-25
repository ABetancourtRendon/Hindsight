#!/usr/bin/env bash
# CPU-only development install for the hindsight SDK.
# The PyTorch CPU index avoids downloading the CUDA libraries.
# Usage: bash scripts/setup_cpu.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir numpy gymnasium transformers einops matplotlib pytest
# transformers 5.x also accepts hub 2.x, but gradio 6.x pins huggingface-hub<2.0.
python -m pip install --no-cache-dir "huggingface-hub>=1.31.0,<2.0"
python -m pip install --no-cache-dir -e "${here}/.."
