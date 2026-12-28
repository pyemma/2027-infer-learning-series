#!/usr/bin/env bash
set -euo pipefail

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || true

if ! command -v uv >/dev/null 2>&1; then
  echo "=== Installing uv ==="
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== Syncing environment ==="
if [ -f "pyproject.toml" ]; then
  uv sync --extra dev --extra gpu
else
  uv venv .venv --python 3.11
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv pip install "torch>=2.5.0" "triton>=3.1.0" "pytest>=8.0.0" "numpy>=1.26.0" "einops>=0.8.0" "pyyaml>=6.0" "rich>=13.0"
fi

echo "=== Setup complete ==="
echo "Run tests:           uv run pytest -v"
echo "Run CPU sanity:      uv run pytest -v -m cpu"
echo "Run multi-GPU tests: uv run pytest -v -m multi_gpu"
