"""Validated `NewType` smart constructors and total input parsers for Zero Zoo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NewType, TypeVar

from ml_switcheroo_ir.typeclasses import (
    Err,
    NonEmpty,
    Ok,
    Result,
    Semigroup,
    Valid,
    Validation,
    invalid_one,
    nonempty_semigroup,
    zip_validation2,
)

from .errors import (
    DimensionalityLimitFault,
    EmptyPayloadFault,
    InvalidBatchSizeFault,
    NegativeDimensionFault,
    NonPositiveStepCountFault,
    NumericalToleranceFault,
    UninitializedLayerFault,
    UnsupportedBackendFault,
    ZeroZooDomainError,
)

_OptT = TypeVar("_OptT")


BackendName = Literal[
    "zero_jax",
    "zero_flax",
    "zero_torch",
    "zero_keras",
    "zero_tensorflow",
    "zero_mlx",
    "zero_pax",
    "pure_python",
]

VALID_BACKENDS: tuple[BackendName, ...] = (
    "zero_jax",
    "zero_flax",
    "zero_torch",
    "zero_keras",
    "zero_tensorflow",
    "zero_mlx",
    "zero_pax",
    "pure_python",
)

_BACKEND_LOOKUP: dict[str, BackendName] = {
    "zero_jax": "zero_jax",
    "zero_flax": "zero_flax",
    "zero_torch": "zero_torch",
    "zero_keras": "zero_keras",
    "zero_tensorflow": "zero_tensorflow",
    "zero_mlx": "zero_mlx",
    "zero_pax": "zero_pax",
    "pure_python": "pure_python",
}

FrontendShellName = Literal[
    "zero_flax",
    "zero_pax",
    "zero_jax",
    "zero_keras",
    "zero_mlx",
    "zero_torch",
    "zero_tensorflow",
]

FRONTEND_SHELLS: tuple[FrontendShellName, ...] = (
    "zero_flax",
    "zero_pax",
    "zero_jax",
    "zero_keras",
    "zero_mlx",
    "zero_torch",
    "zero_tensorflow",
)

_FRONTEND_SHELL_LOOKUP: dict[str, FrontendShellName] = {
    "zero_flax": "zero_flax",
    "flax": "zero_flax",
    "zero_pax": "zero_pax",
    "pax": "zero_pax",
    "zero_jax": "zero_jax",
    "jax": "zero_jax",
    "zero_keras": "zero_keras",
    "keras": "zero_keras",
    "zero_mlx": "zero_mlx",
    "mlx": "zero_mlx",
    "zero_torch": "zero_torch",
    "zero_pytorch": "zero_torch",
    "pytorch": "zero_torch",
    "torch": "zero_torch",
    "zero_tensorflow": "zero_tensorflow",
    "tensorflow": "zero_tensorflow",
}

FrontendDialectId = Literal[
    "flax_nnx",
    "flax_linen",
    "zero_pax",
    "zero_jax",
    "zero_keras",
    "zero_mlx",
    "zero_torch",
    "zero_tensorflow",
]

FRONTEND_DIALECTS: tuple[FrontendDialectId, ...] = (
    "flax_nnx",
    "flax_linen",
    "zero_pax",
    "zero_jax",
    "zero_keras",
    "zero_mlx",
    "zero_torch",
    "zero_tensorflow",
)

_FRONTEND_DIALECT_LOOKUP: dict[str, FrontendDialectId] = {
    "flax_nnx": "flax_nnx",
    "zero_flax": "flax_nnx",
    "flax_linen": "flax_linen",
    "zero_pax": "zero_pax",
    "zero_jax": "zero_jax",
    "zero_keras": "zero_keras",
    "zero_mlx": "zero_mlx",
    "zero_torch": "zero_torch",
    "zero_pytorch": "zero_torch",
    "zero_tensorflow": "zero_tensorflow",
}

ExecutionMode = Literal["eager", "aot"]

EXECUTION_MODES: tuple[ExecutionMode, ...] = ("eager", "aot")

_EXECUTION_MODE_LOOKUP: dict[str, ExecutionMode] = {
    "eager": "eager",
    "aot": "aot",
}

WorkloadName = Literal[
    "mlp",
    "cnn",
    "nanogpt",
    "gemma4",
    "qwen3",
    "mnist_mlp_train",
    "mnist_cnn_train",
]

WORKLOAD_NAMES: tuple[WorkloadName, ...] = (
    "mlp",
    "cnn",
    "nanogpt",
    "gemma4",
    "qwen3",
    "mnist_mlp_train",
    "mnist_cnn_train",
)

_WORKLOAD_LOOKUP: dict[str, WorkloadName] = {
    "mlp": "mlp",
    "cnn": "cnn",
    "nanogpt": "nanogpt",
    "gemma4": "gemma4",
    "qwen3": "qwen3",
    "mnist_mlp_train": "mnist_mlp_train",
    "mnist_cnn_train": "mnist_cnn_train",
}

CompilerBackendName = Literal[
    "pure_python",
    "numpy",
    "jax",
    "pytorch",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
    "numba",
    "cupy",
    "sparse",
    "awkward",
    "dpnp",
    "pyarrow_compute",
    "llvm_cpp",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
]

COMPILER_BACKENDS: tuple[CompilerBackendName, ...] = (
    "pure_python",
    "numpy",
    "jax",
    "pytorch",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
    "numba",
    "cupy",
    "sparse",
    "awkward",
    "dpnp",
    "pyarrow_compute",
    "llvm_cpp",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
)

_COMPILER_BACKEND_LOOKUP: dict[str, CompilerBackendName] = {
    "pure_python": "pure_python",
    "numpy": "numpy",
    "jax": "jax",
    "pytorch": "pytorch",
    "torch": "pytorch",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "mlx": "mlx",
    "dask": "dask",
    "numba": "numba",
    "cupy": "cupy",
    "sparse": "sparse",
    "sparse_coo": "sparse",
    "awkward": "awkward",
    "dpnp": "dpnp",
    "pyarrow_compute": "pyarrow_compute",
    "llvm_cpp": "llvm_cpp",
    "cuda": "cuda",
    "rocm": "rocm",
    "metal": "metal",
    "webgpu": "webgpu",
    "edge_wgsl": "webgpu",
    "edge_wasm_simd": "edge_wasm_simd",
    "edge_wasm": "edge_wasm_simd",
    "edge_webgl": "edge_webgl",
    "edge_onnx": "edge_onnx",
    "edge": "edge_onnx",
    "edge_stablehlo": "edge_stablehlo",
}

RandomSeed = NewType("RandomSeed", int)
PositiveStepCount = NewType("PositiveStepCount", int)
NonNegativeBatchSize = NewType("NonNegativeBatchSize", int)
NonNegativeDim = NewType("NonNegativeDim", int)
ValidatedShape = NewType("ValidatedShape", tuple[NonNegativeDim, ...])
Tolerance = NewType("Tolerance", float)
NonEmptyPayload = NewType("NonEmptyPayload", bytes)


@dataclass(frozen=True)
class DataGenRequest:
    """Validated, immutable specification for deterministic random tensor synthesis.

    Attributes:
        shape: Rank-bounded tuple of non-negative dimension sizes.
        seed: Validated deterministic PRNG seed.
        backend: Canonical target backend literal.
    """

    shape: ValidatedShape
    seed: RandomSeed
    backend: BackendName


def parse_backend_name(raw: str) -> Result[ZeroZooDomainError, BackendName]:
    """Parse a raw backend identifier string into a canonical `BackendName`.

    Args:
        raw: Candidate backend string supplied by the caller.

    Returns:
        `Ok(BackendName)` when `raw` is in `VALID_BACKENDS`, otherwise
        `Err(UnsupportedBackendFault)`.
    """
    resolved = _BACKEND_LOOKUP.get(raw)
    if resolved is None:
        return Err(UnsupportedBackendFault(backend=raw, allowed=VALID_BACKENDS))
    return Ok(resolved)


def parse_frontend_shell_name(
    raw: str,
) -> Result[ZeroZooDomainError, FrontendShellName]:
    """Parse a raw frontend framework string into a canonical `FrontendShellName`.

    Args:
        raw: Candidate frontend name string supplied by the caller.

    Returns:
        `Ok(FrontendShellName)` when recognized, otherwise
        `Err(UnsupportedBackendFault)`.
    """
    resolved = _FRONTEND_SHELL_LOOKUP.get(raw)
    if resolved is None:
        return Err(UnsupportedBackendFault(backend=raw, allowed=FRONTEND_SHELLS))
    return Ok(resolved)


def parse_frontend_dialect_id(
    raw: str,
) -> Result[ZeroZooDomainError, FrontendDialectId]:
    """Parse a raw model dialect string into a canonical `FrontendDialectId`.

    Args:
        raw: Candidate dialect identifier string.

    Returns:
        `Ok(FrontendDialectId)` when recognized, otherwise
        `Err(UnsupportedBackendFault)`.
    """
    resolved = _FRONTEND_DIALECT_LOOKUP.get(raw)
    if resolved is None:
        return Err(UnsupportedBackendFault(backend=raw, allowed=FRONTEND_DIALECTS))
    return Ok(resolved)


def parse_execution_mode(raw: str) -> Result[ZeroZooDomainError, ExecutionMode]:
    """Parse an execution mode string (`"eager"` or `"aot"`).

    Args:
        raw: Candidate execution mode string.

    Returns:
        `Ok(ExecutionMode)` when recognized, otherwise
        `Err(UnsupportedBackendFault)`.
    """
    resolved = _EXECUTION_MODE_LOOKUP.get(raw)
    if resolved is None:
        return Err(UnsupportedBackendFault(backend=raw, allowed=EXECUTION_MODES))
    return Ok(resolved)


def parse_workload_name(raw: str) -> Result[ZeroZooDomainError, WorkloadName]:
    """Parse a workload identifier string into a canonical `WorkloadName`.

    Args:
        raw: Candidate workload identifier string.

    Returns:
        `Ok(WorkloadName)` when recognized, otherwise
        `Err(UnsupportedBackendFault)`.
    """
    resolved = _WORKLOAD_LOOKUP.get(raw)
    if resolved is None:
        return Err(UnsupportedBackendFault(backend=raw, allowed=WORKLOAD_NAMES))
    return Ok(resolved)


def parse_compiler_backend_name(
    raw: str,
) -> Result[ZeroZooDomainError, CompilerBackendName]:
    """Parse a compiler target name or alias into one of the 23 `CompilerBackendName`s.

    Args:
        raw: Candidate compiler backend name or alias (`"torch"`, `"edge_wgsl"`, etc.).

    Returns:
        `Ok(CompilerBackendName)` when recognized, otherwise
        `Err(UnsupportedBackendFault)`.
    """
    resolved = _COMPILER_BACKEND_LOOKUP.get(raw)
    if resolved is None:
        return Err(UnsupportedBackendFault(backend=raw, allowed=COMPILER_BACKENDS))
    return Ok(resolved)


def validate_tensor_shape(
    shape: tuple[int, ...],
    max_rank: int = 10,
) -> Result[ZeroZooDomainError, ValidatedShape]:
    """Validate that `shape` has non-negative dimensions and rank at most `max_rank`.

    Args:
        shape: Raw tuple of integer axis sizes.
        max_rank: Maximum permitted tensor rank (defaults to `10`).

    Returns:
        `Ok(ValidatedShape)` on valid dimensions and rank, or `Err` carrying
        `NegativeDimensionFault` or `DimensionalityLimitFault`.
    """
    for dim in shape:
        if dim < 0:
            return Err(NegativeDimensionFault(shape=shape, invalid_dim=dim))
    if len(shape) > max_rank:
        return Err(DimensionalityLimitFault(rank=len(shape), max_rank=max_rank))
    dims = tuple(NonNegativeDim(int(dim)) for dim in shape)
    return Ok(ValidatedShape(dims))


def validate_positive_steps(
    steps: int,
) -> Result[ZeroZooDomainError, PositiveStepCount]:
    """Validate that an iteration or optimization step count is strictly positive.

    Args:
        steps: Raw integer step count.

    Returns:
        `Ok(PositiveStepCount)` when `steps > 0`, otherwise
        `Err(NonPositiveStepCountFault)`.
    """
    if steps <= 0:
        return Err(NonPositiveStepCountFault(steps=steps))
    return Ok(PositiveStepCount(steps))


def validate_batch_size(
    batch_size: int,
) -> Result[ZeroZooDomainError, NonNegativeBatchSize]:
    """Validate that a data-loader batch size is non-negative.

    Args:
        batch_size: Raw integer batch size.

    Returns:
        `Ok(NonNegativeBatchSize)` when `batch_size >= 0`, otherwise
        `Err(InvalidBatchSizeFault)`.
    """
    if batch_size < 0:
        return Err(InvalidBatchSizeFault(batch_size=batch_size))
    return Ok(NonNegativeBatchSize(batch_size))


def validate_tolerance(
    value: float,
) -> Result[ZeroZooDomainError, Tolerance]:
    """Validate that a floating-point tolerance value is non-negative.

    Args:
        value: Candidate relative or absolute tolerance value.

    Returns:
        `Ok(Tolerance)` when `value >= 0.0`, otherwise
        `Err(NumericalToleranceFault)`.
    """
    if value < 0.0:
        return Err(NumericalToleranceFault(rtol=value, atol=value))
    return Ok(Tolerance(float(value)))


def validate_random_seed(seed: int) -> RandomSeed:
    """Wrap an integer seed into the typed `RandomSeed` domain newtype.

    Args:
        seed: Raw integer PRNG seed.

    Returns:
        Typed `RandomSeed` value.
    """
    return RandomSeed(int(seed))


def validate_non_empty_payload(
    payload: bytes,
    log_count: int,
) -> Result[ZeroZooDomainError, NonEmptyPayload]:
    """Validate that both a binary WASM/WebGPU payload and log mapping are non-empty.

    Args:
        payload: Compiled binary WASM or WebGPU payload.
        log_count: Number of reference tensor entries supplied for verification.

    Returns:
        `Ok(NonEmptyPayload)` when both are non-empty, otherwise
        `Err(EmptyPayloadFault)`.
    """
    if len(payload) == 0 or log_count <= 0:
        return Err(EmptyPayloadFault(payload_size=len(payload), log_count=log_count))
    return Ok(NonEmptyPayload(payload))


def require_initialized(
    value: _OptT | None,
    component: str,
) -> Result[ZeroZooDomainError, _OptT]:
    """Lift an optional layer parameter or sublayer into a total `Result`.

    Eliminates runtime `assert x is not None` statements across model modules.

    Args:
        value: Optional parameter or sublayer reference.
        component: Diagnostic name of the component being accessed.

    Returns:
        `Ok(value)` when `value is not None`, else `Err(UninitializedLayerFault)`.
    """
    if value is None:
        return Err(UninitializedLayerFault(component=component))
    return Ok(value)


def _result_to_ne_validation(
    res: Result[ZeroZooDomainError, _OptT],
) -> Validation[NonEmpty[ZeroZooDomainError], _OptT]:
    """Lift a `Result[ZeroZooDomainError, T]` into `Validation[NonEmpty[...], T]`.

    Args:
        res: Monadic `Result` value to lift.

    Returns:
        `Valid(value)` when `res` is `Ok`, or singleton `Invalid(NonEmpty(...))`.
    """
    if isinstance(res, Ok):
        return Valid(res.value)
    err_branch: Err[ZeroZooDomainError] = res
    return invalid_one(err_branch.error)


def validate_data_gen_request(
    shape: tuple[int, ...],
    seed: int,
    backend: str,
) -> Validation[NonEmpty[ZeroZooDomainError], DataGenRequest]:
    """Applicatively validate `(backend, shape, seed)` accumulating all faults.

    Evaluates `parse_backend_name` first and `validate_tensor_shape` second so
    error accumulation preserves deterministic ordering while capturing multiple
    simultaneous input violations.

    Args:
        shape: Candidate tensor shape tuple.
        seed: Integer PRNG seed.
        backend: Candidate backend name string.

    Returns:
        `Valid(DataGenRequest)` if both backend and shape are valid, or
        `Invalid(NonEmpty[ZeroZooDomainError])` containing all detected faults.
    """
    typed_seed = validate_random_seed(seed)
    err_sg: Semigroup[NonEmpty[ZeroZooDomainError]] = nonempty_semigroup()
    v_backend = _result_to_ne_validation(parse_backend_name(backend))
    v_shape = _result_to_ne_validation(validate_tensor_shape(shape))
    return zip_validation2(
        err_sg,
        v_backend,
        v_shape,
        lambda resolved_backend, resolved_shape: DataGenRequest(
            shape=resolved_shape,
            seed=typed_seed,
            backend=resolved_backend,
        ),
    )


__all__ = [
    "BackendName",
    "COMPILER_BACKENDS",
    "CompilerBackendName",
    "DataGenRequest",
    "EXECUTION_MODES",
    "ExecutionMode",
    "FRONTEND_DIALECTS",
    "FRONTEND_SHELLS",
    "FrontendDialectId",
    "FrontendShellName",
    "NonEmptyPayload",
    "NonNegativeBatchSize",
    "NonNegativeDim",
    "PositiveStepCount",
    "RandomSeed",
    "Tolerance",
    "VALID_BACKENDS",
    "ValidatedShape",
    "WORKLOAD_NAMES",
    "WorkloadName",
    "parse_backend_name",
    "parse_compiler_backend_name",
    "parse_execution_mode",
    "parse_frontend_dialect_id",
    "parse_frontend_shell_name",
    "parse_workload_name",
    "require_initialized",
    "validate_batch_size",
    "validate_data_gen_request",
    "validate_non_empty_payload",
    "validate_positive_steps",
    "validate_random_seed",
    "validate_tensor_shape",
    "validate_tolerance",
]
