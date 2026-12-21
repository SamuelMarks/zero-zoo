#!/bin/bash
set -euo pipefail
# Sets up zero-zoo for development using release wheels by default, or editable
# sibling checkouts when `--local-siblings` is passed.

if [[ "${1:-}" == "--local-siblings" ]]; then
  echo "Setting up local sibling editable environment..."
  python3 -m pip install -e ../ml-switcheroo-types
  python3 -m pip install -e ../ml-ecosystem-snapshots
  python3 -m pip install -e ../ml-switcheroo-ir
  python3 -m pip install -e ../ml-switcheroo-compiler
  python3 -m pip install -e ../ml-switcheroo
  python3 -m pip install -e ../zero-jax
  python3 -m pip install -e ../zero-flax
  python3 -m pip install -e ../zero-pytorch
  python3 -m pip install -e ../zero-keras
  python3 -m pip install -e ../zero-tensorflow
  python3 -m pip install -e ../zero-mlx
  python3 -m pip install -e ../zero-pax
  python3 -m pip install -e ../zero-grain
  python3 -m pip install -e ../zero-optax
  python3 -m pip install -e ../zero-orbax
  python3 -m pip install -e ../zero-chex
  python3 -m pip install -r requirements-dev.txt
  python3 -m pip install --no-deps -e .
else
  echo "Setting up standalone development environment from pinned releases..."
  python3 -m pip install -r requirements-dev.txt
  python3 -m pip install -r requirements.txt
  python3 -m pip install --no-deps -e .
fi
echo "Done!"
