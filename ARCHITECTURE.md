# `zero-zoo` Architecture: End-to-End Frontend $\to$ IR $\to$ 23-Backend Proving Ground

**Repository Context:** This document details the Tier-0 shared type foundation, dual-mode compilation bridge, IR semantic contracts, 10-step Golden-Seed training equivalence harness, 23-backend lowering suites, 17-repository zero-JSON/zero-YAML DAG certification, and multi-OS coverage concatenation pipeline in `zero-zoo` (`v0.2.0`).

---

## 1. End-to-End Compilation & Verification Pipeline

`zero-zoo` validates every stage of the Abstract ML Compiler stack without mocking or emulating target hardware:

1. **7 `zero-*` Frontends (8 Dialects):** `zero-flax` (`nnx.Module` & `linen.Module`), `zero-pax` (`BasePraxisLayer`), `zero-jax` (`PurePyTreeModule`), `zero-keras` (`Layer`/`Sequential`), `zero-mlx` (`mlx.nn.Module`), `zero-pytorch` (`torch.nn.Module`), and `zero-tensorflow` (`ztf.Module`).
2. **Dual-Mode Routing (`src/zero_zoo/compiler_bridge.py`):**
   - **Eager Mode (`run_eager_with_ir_audit`):** Executes frontend models inside `eager_ir_audit_scope`, verifying `get_eager_ir_step_count() > 0` and auditing retained `ProvenGraph[AcyclicAndSchemaPhase]` witnesses.
   - **Ahead-of-Time Mode (`trace_aot_to_verified_ir`):** Functionalizes modules via each framework's `FrontendDialectContract`, captures the `LogicalGraph`, strips offline diagnostic nodes, runs `dce_transform` + `cse_transform`, upgrades through all four `ml-switcheroo-ir` proof phases to `ProvenGraph[FullyVerifiedPhase]` (`hallucination_score == 0.0`), and verifies `IrSemanticContract` operator families, lossless JSON round-trips, `evaluate_graph` parity, and 8-way cross-frontend equivalence (`verify_cross_frontend_ir_alignment`).
   - **Reverse-Mode AD (`trace_and_verify_training_grad_ir`):** Differentiates forward/loss `ProvenGraph[FullyVerifiedPhase]` bundles via `grad_proven` and certifies the backward gradient graph to `ProvenGraph[FullyVerifiedPhase]`.
3. **23 Compiler Backends (`lower_ir_to_backend_artifact`, `lower_and_verify_backend`):** Lowers certified `ProvenGraph[FullyVerifiedPhase]` workloads to all 23 `ml-switcheroo-compiler` targets, executing real `compile_aot` binary/runtime numerical parity whenever the host toolchain/GPU is present and skipping cleanly (`pytest.skip`) when absent.

---

## 2. Internal Algebraic Spine (`src/zero_zoo/_algebra/`)

- **Closed Error Sum Type (`errors.py`):** 20 immutable `@dataclass(frozen=True)` fault variants united under `ZeroZooDomainError` (including `EagerIrBypassFault`, `IrTraceCaptureFault`, `IrSchemaValidationFault`, `IrGroundingFault`, `IrSemanticSanityFault`, `BackendLoweringFault`, and `BackendExecutionMismatchFault`) with exhaustive `assert_never` catamorphism (`fold_zero_zoo_error`) and `Eq` / `Pretty` witnesses.
- **Smart Constructors (`identifiers.py`):** Total parsers for `FrontendShellName` (7), `FrontendDialectId` (8), `ExecutionMode` (2), `WorkloadName` (7), and `CompilerBackendName` (23).
- **Dialect Bridges & Layout Permutations (`dialects.py`):** Registry over all 11 `zero-*` `FrontendDialectContract` singletons, `CheckedIso` tensor conversions, and exact spatial/kernel layout bijections (`NHWC <-> NCHW`, `HWIO -> OIHW`, `HWIO -> OHWI`, `permute_nhwc_flatten_fc_to_nchw`).
- **VJP Harmony Preload (`_preload.py`):** Ensures order-independent coexistence of all frontend VJP tables and analytical `ConvGeneralDilated`, `Permute`, `Cast`, `Concat`, and `ConstantOfShape` reverse-mode rules.

---

## 3. Canonical Workloads (`src/zero_zoo/`)

| Module | Architecture / Pipeline | Shared Weights & Verification |
| :--- | :--- | :--- |
| `mlp.py` | 2-Layer `Linear -> BatchNorm -> ReLU -> Linear` | `CanonicalMlpWeights` (`FrozenTensorArchive`), 8-dialect Eager & AoT |
| `cnn.py` | `Conv2D(3x3 SAME) -> BatchNorm -> ReLU -> Flatten -> Linear` | `CanonicalCnnWeights`, layout-bijective 8-dialect Eager & AoT |
| `nanogpt.py` | `Embedding -> 2-Head Self-Attention -> LayerNorm -> Head` | `CanonicalNanoGptWeights`, 8-dialect Eager & AoT |
| `gemma.py` | `RMSNorm`, per-head `RoPE`, GQA, `GeGLU`, `zero-orbax` | `CanonicalGemma4Weights`, 8-dialect Eager & AoT |
| `qwen.py` | `RMSNorm`, `QK-Norm`, configurable `RoPE`, GQA, `SwiGLU` | `CanonicalQwen3Weights`, 8-dialect Eager & AoT |
| `mnist.py` & `golden_seed.py` | Multi-step Adam/SGD via `grad_proven`, `zero-grain`, `zero-optax`, `zero-orbax` | 7-frontend Eager & AoT trajectory equivalence |
| `headless_ci.py` | Edge lowering (`webgpu`, `edge_wasm_simd`, `edge_webgl`, `edge_onnx`, `edge_stablehlo`) | Shader/wire header validation + `emcc`/`node` `.wasm` verification |

---

## 4. Isolation, Packaging & Multi-OS Concatenated Coverage CI

- **Strict Import Isolation (`scripts/check_deps.py`):** `src/zero_zoo/` depends solely on `ml-switcheroo-types` (`v0.0.2`), `ml-switcheroo-ir` (`v0.0.12`), `ml-switcheroo-compiler` (`v0.0.7`), and the 11 `zero-*` packages (`requirements.txt`). `ml-ecosystem-snapshots` (`v0.0.11`) and `ml-switcheroo` (`v0.0.7`) are pinned in `requirements-test.txt` for snapshot compliance and cross-ecosystem Tier-0 identity certification. Optional third-party backend runtimes live in `requirements-backend-*.txt` and may only be imported inside `tests/backends/` (plus `numpy` in `tests/test_parity.py`).
- **Zero Simulators / Concatenated CI (`.github/workflows/ci.yml` & `tox.ini`):** Linux (`lint-and-core`, `backend-matrix-linux`) and Apple Silicon (`backend-matrix-macos-arm64`) jobs emit `.coverage.*` shards combined in `coverage-gate` (`coverage combine` + `--fail-under=100` + `scripts/check_function_coverage.py`).

```mermaid
flowchart TD
    subgraph Frontends["7 zero-* Frontends (8 Dialects)"]
        ZF["zero-flax (NNX + Linen)"]
        ZPX["zero-pax (Praxis)"]
        ZJ["zero-jax (PyTree)"]
        ZK["zero-keras"]
        ZM["zero-mlx"]
        ZPT["zero-pytorch"]
        ZTF["zero-tensorflow"]
    end

    subgraph Bridge["Dual-Mode Compiler Bridge (compiler_bridge.py)"]
        EAGER["Eager IR Audit (ProvenGraph[AcyclicAndSchemaPhase])"]
        AOT["AoT & grad_proven (ProvenGraph[FullyVerifiedPhase])"]
    end

    subgraph Backends["23 Compiler Backends (tests/backends/test_backend_*.py)"]
        PY["Core & Frameworks (pure_python, numpy, jax, pytorch, tf, keras, mlx)"]
        ARR["Array & Domain (dask, numba, cupy, sparse, awkward, dpnp, pyarrow)"]
        GPU["Native & GPU (llvm_cpp, cuda, rocm, metal)"]
        EDGE["Edge & Wire (webgpu, edge_wasm_simd, edge_webgl, edge_onnx, edge_stablehlo)"]
    end

    ZF & ZPX & ZJ & ZK & ZM & ZPT & ZTF --> EAGER & AOT
    AOT --> PY & ARR & GPU & EDGE
```
