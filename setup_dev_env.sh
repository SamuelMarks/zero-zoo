#!/bin/bash
set -euo pipefail
# Sets up zero-zoo for development using release wheels by default, or editable
# sibling checkouts when `--local-siblings` is passed.

if [[ "${1:-}" == "--local-siblings" ]]; then
  echo "Setting up local sibling editable environment..."
  pypi_deps=()
  while IFS= read -r req; do
    pypi_deps+=("${req}")
  done < <(
    grep -hEv '^\s*(#|-|$)|github\.com/SamuelMarks/' \
      requirements-test.txt \
      requirements-dev.txt
  )
  python3 -m pip install "${pypi_deps[@]}"
  python3 -m pip install --no-deps \
    -e ../ml-switcheroo-types \
    -e ../ml-ecosystem-snapshots \
    -e ../ml-switcheroo-ir \
    -e ../ml-switcheroo-compiler \
    -e ../ml-switcheroo \
    -e ../zero-jax \
    -e ../zero-keras \
    -e ../zero-mlx \
    -e ../zero-pytorch \
    -e ../zero-chex \
    -e ../zero-tensorflow \
    -e ../zero-optax \
    -e ../zero-orbax \
    -e ../zero-flax \
    -e ../zero-grain \
    -e ../zero-pax \
    -e .
else
  echo "Setting up standalone development environment from pinned releases..."
  python3 -m pip install -r requirements-dev.txt -r requirements.txt
  python3 -m pip install --no-deps -e .
fi
echo "Done!"
