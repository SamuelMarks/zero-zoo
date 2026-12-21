# zero-zoo: The Proving Grounds

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/zero-zoo/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-zoo/actions)
[![Test Coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen.svg)](#)
[![Doc Coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen.svg)](#)

Welcome to **zero-zoo**, the end-to-end verification and compilation proving ground for the Abstract ML Compiler ecosystem (`v0.2.0`).

`zero-zoo` proves four guarantees across a standardized zoo of neural architectures and training pipelines:
0. **Tier-0 Identity & Dual-Mode Frontend Routing:** All 16 upstream ecosystem packages share identical Tier-0 [`ml-switcheroo-types`](https://github.com/SamuelMarks/ml-switcheroo-types) (`v0.0.2`) definitions (`DType`, `Device`, `TreeDef`, `OpSchema`, `SpatialLayout`, `StateParadigm`, `PartitionSpec`), and both **Eager** and **Ahead-of-Time (AoT)** execution across all **7 `zero-*` ML framework frontends** (`zero-flax` [NNX & Linen], `zero-pax`, `zero-jax`, `zero-keras`, `zero-mlx`, `zero-pytorch`, `zero-tensorflow`) route directly through [`ml-switcheroo-compiler`](https://github.com/SamuelMarks/ml-switcheroo-compiler) (`v0.0.7`) into [`ml-switcheroo-ir`](https://github.com/SamuelMarks/ml-switcheroo-ir) (`v0.0.12`) backed by [`ml-ecosystem-snapshots`](https://github.com/SamuelMarks/ml-ecosystem-snapshots) (`v0.0.11`).
1. **Verified IR Semantics:** Every generated `ml-switcheroo-ir` graph is algebraically proven (`ProvenGraph[AcyclicAndSchemaPhase]` in Eager mode; `ProvenGraph[FullyVerifiedPhase]` with `hallucination_score == 0.0` in AoT and `grad_proven` reverse-mode AD), checked against per-architecture `IrSemanticContract` invariants and lossless JSON round-trips, and verified for 8-dialect float equivalence.
2. **23-Backend Lowering & Per-Backend Suites:** Verified `ProvenGraph[FullyVerifiedPhase]` workloads lower across all **23 supported `ml-switcheroo-compiler` backends**, backed by **23 dedicated per-backend test suites** in `tests/backends/test_backend_*.py` (skipping cleanly without simulators/emulators when target hardware is absent and concatenating coverage shards in CI).

## 🦁 The Model Zoo & 8 Frontend Dialects

Standardized canonical implementations with shared `FrozenTensorArchive` weights are verified in both Eager and AoT modes:
- **MLP (`mlp.py`)** — 2-layer `Linear -> BatchNorm -> ReLU -> Linear` across all 8 dialects
- **CNN (`cnn.py`)** — Spatial `Conv2D (3x3 SAME) -> BatchNorm -> ReLU -> Flatten -> Linear` with exact `NCHW`/`OIHW`/`OHWI` $\leftrightarrow$ `NHWC`/`HWIO` parity across all 8 dialects
- **NanoGPT (`nanogpt.py`)** — Token embeddings, 2-head self-attention, residual `LayerNorm`, and LM head across all 8 dialects
- **Gemma 4 (`gemma.py`)** — Zero-centered `RMSNorm`, per-head `RoPE`, Grouped-Query Attention (GQA), `GeGLU`, and LM head across all 8 dialects
- **Qwen 3 (`qwen.py`)** — `RMSNorm`, per-head `QK-Norm`, `rope_theta=1e6` `RoPE`, GQA, `SwiGLU`, and LM head across all 8 dialects
- **10-Step Golden-Seed Equivalence (`golden_seed.py`, `tests/test_parity.py`)** — Deterministic 10-step `grad_proven` training trajectories and step-10 forward/backend lowering equivalence across all 5 architectures, 8 dialects, and 23 compiler targets
- **Autodiff & Training (`tests/test_training.py`)** — Reverse-mode `grad_proven` + central finite-difference gradcheck across all 8 dialects and end-to-end training & checkpointing integrating `zero-grain`, `zero-optax`, `zero-orbax`, and `zero-chex`

All 8 frontend dialects:
- **Flax NNX** (`zero_flax.nnx.Module`)
- **Flax Linen** (`zero_flax.linen.Module`)
- **Pax / Praxis** (`zero_pax.praxis.base.BasePraxisLayer`)
- **JAX** (`zero_jax` functional PyTrees)
- **Keras** (`zero_keras.Layer` / `Sequential`)
- **MLX** (`zero_mlx.nn.Module`)
- **PyTorch** (`zero_torch.nn.Module`)
- **TensorFlow** (`zero_tensorflow.Module`)

## 🎯 All 23 Compiler Backend Suites (`tests/backends/`)

Each `ml-switcheroo-compiler` target has a dedicated lowering and AOT parity suite under `tests/backends/`:

| Category | Backends (`tests/backends/test_backend_<name>.py`) |
| :--- | :--- |
| **Core & Framework** | `pure_python`, `numpy`, `jax`, `pytorch`, `tensorflow`, `keras`, `mlx` |
| **Array & Domain** | `dask`, `numba`, `cupy`, `sparse`, `awkward`, `dpnp`, `pyarrow_compute` |
| **Native & GPU Kernels** | `llvm_cpp`, `cuda`, `rocm`, `metal` |
| **Edge, Browser & Wire** | `webgpu`, `edge_wasm_simd`, `edge_webgl`, `edge_onnx`, `edge_stablehlo` |

## 🧩 Ecosystem Shells

**Model Frontend Shells:**
[`zero-flax`](https://github.com/SamuelMarks/zero-flax) · [`zero-jax`](https://github.com/SamuelMarks/zero-jax) · [`zero-keras`](https://github.com/SamuelMarks/zero-keras) · [`zero-mlx`](https://github.com/SamuelMarks/zero-mlx) · [`zero-pax`](https://github.com/SamuelMarks/zero-pax) · [`zero-pytorch`](https://github.com/SamuelMarks/zero-pytorch) · [`zero-tensorflow`](https://github.com/SamuelMarks/zero-tensorflow)

**Data, Optimization, Checkpointing & Assertion Shells:**
[`zero-grain`](https://github.com/SamuelMarks/zero-grain) · [`zero-optax`](https://github.com/SamuelMarks/zero-optax) · [`zero-orbax`](https://github.com/SamuelMarks/zero-orbax) · [`zero-chex`](https://github.com/SamuelMarks/zero-chex)

## 🚀 Usage & Quality Gates

```bash
# Set up standalone development environment (pass --local-siblings for editable sibling repos)
./setup_dev_env.sh

# Formatting, AST typing/reflection lint, 100% docs, dependency isolation & strict mypy
ruff format --check .
ruff check .
python3 scripts/lint_typing.py
python3 scripts/check_docs.py
python3 scripts/check_deps.py
python3 scripts/check_compliance.py
mypy --strict src/zero_zoo scripts tests
interrogate -vv -f 100 -M -i src/zero_zoo scripts tests

# Full test suite enforcing 100% line, branch, and AST function coverage
pytest
python3 scripts/check_function_coverage.py

# Run isolated per-backend environments via tox-uv
tox -e backend-numpy,backend-jax,backend-pytorch,coverage-report
```

For detailed architectural design, see [Architecture Documentation](ARCHITECTURE.md).

---

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.
