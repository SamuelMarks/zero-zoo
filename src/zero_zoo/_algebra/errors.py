"""Closed algebraic domain error sum type and total boundary eliminators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NoReturn, TypeVar, Union

from ml_switcheroo_ir.typeclasses import (
    Eq,
    NonEmpty,
    Pretty,
    Result,
    Validation,
    fold_result,
    fold_validation,
)

_R = TypeVar("_R")
_T = TypeVar("_T")

NonFiniteMaskKind = Literal["nan", "pos_inf", "neg_inf"]


@dataclass(frozen=True)
class UnsupportedBackendFault:
    """Fault indicating an unrecognized execution or data-generation backend name.

    Attributes:
        backend: Rejected backend identifier string.
        allowed: Canonical tuple of supported backend names.
    """

    backend: str
    allowed: tuple[str, ...]


@dataclass(frozen=True)
class NegativeDimensionFault:
    """Fault indicating one or more negative axis dimensions in a tensor shape.

    Attributes:
        shape: Raw shape tuple supplied by the caller.
        invalid_dim: First negative dimension encountered.
    """

    shape: tuple[int, ...]
    invalid_dim: int


@dataclass(frozen=True)
class DimensionalityLimitFault:
    """Fault indicating a tensor shape rank exceeding the safety limit.

    Attributes:
        rank: Rank (`len(shape)`) of the rejected shape tuple.
        max_rank: Maximum permitted tensor rank.
    """

    rank: int
    max_rank: int


@dataclass(frozen=True)
class InvalidBatchSizeFault:
    """Fault indicating a negative batch size argument.

    Attributes:
        batch_size: Rejected negative batch size value.
    """

    batch_size: int


@dataclass(frozen=True)
class NonPositiveStepCountFault:
    """Fault indicating a zero or negative training/optimization step count.

    Attributes:
        steps: Rejected non-positive step count.
    """

    steps: int


@dataclass(frozen=True)
class RestoredLeafConversionFault:
    """Fault indicating an unsupported restored checkpoint or optimizer leaf value.

    Attributes:
        detail: Human-readable description of the rejected leaf value.
    """

    detail: str


@dataclass(frozen=True)
class EmptyPayloadFault:
    """Fault indicating an empty WASM/WebGPU payload or empty reference log mapping.

    Attributes:
        payload_size: Byte length of the binary payload.
        log_count: Number of entries in the reference log mapping.
    """

    payload_size: int
    log_count: int


@dataclass(frozen=True)
class NonFiniteReferenceLogFault:
    """Fault indicating `NaN` or `Inf` values in a reference validation tensor.

    Attributes:
        key: Reference log entry key containing non-finite elements.
    """

    key: str


@dataclass(frozen=True)
class ShapeMismatchFault:
    """Fault indicating differing tensor shapes during equivalence verification.

    Attributes:
        lhs_shape: Shape of the left-hand tensor.
        rhs_shape: Shape of the right-hand tensor.
    """

    lhs_shape: tuple[int, ...]
    rhs_shape: tuple[int, ...]


@dataclass(frozen=True)
class NonFiniteMaskMismatchFault:
    """Fault indicating mismatched `NaN`, `+Inf`, or `-Inf` positions across tensors.

    Attributes:
        kind: Category of non-finite mask (`"nan"`, `"pos_inf"`, or `"neg_inf"`).
    """

    kind: NonFiniteMaskKind


@dataclass(frozen=True)
class NumericalToleranceFault:
    """Fault indicating finite tensor values diverging beyond `(rtol, atol)`.

    Attributes:
        rtol: Relative tolerance threshold that was exceeded.
        atol: Absolute tolerance threshold that was exceeded.
    """

    rtol: float
    atol: float


@dataclass(frozen=True)
class UninitializedLayerFault:
    """Fault indicating an unexpectedly missing parameter or sublayer on a module.

    Attributes:
        component: Qualified name of the missing module parameter or sublayer.
    """

    component: str


@dataclass(frozen=True)
class DialectBridgeFault:
    """Fault indicating a `FrontendDialectContract` conversion or isomorphism error.

    Attributes:
        source_dialect: Source frontend dialect name.
        target_dialect: Target frontend or compiler dialect name.
        detail: Formatted upstream compiler domain error message.
    """

    source_dialect: str
    target_dialect: str
    detail: str


@dataclass(frozen=True)
class EagerIrBypassFault:
    """Fault indicating an eager workload bypassed `ml-switcheroo-ir` evaluation.

    Attributes:
        model_name: Canonical workload identifier.
        dialect_name: Frontend dialect identifier.
        recorded_ir_steps: Number of recorded eager `ProvenGraph` evaluations.
    """

    model_name: str
    dialect_name: str
    recorded_ir_steps: int


@dataclass(frozen=True)
class IrTraceCaptureFault:
    """Fault indicating AoT functionalization or graph capture failed.

    Attributes:
        model_name: Canonical workload identifier.
        dialect_name: Frontend dialect identifier.
        detail: Diagnostic error description.
    """

    model_name: str
    dialect_name: str
    detail: str


@dataclass(frozen=True)
class IrSchemaValidationFault:
    """Fault indicating an IR acyclicity, schema, or sharding proof violation.

    Attributes:
        model_name: Canonical workload identifier.
        dialect_name: Frontend dialect identifier.
        diagnostics: Tuple of structured IR validation diagnostics.
    """

    model_name: str
    dialect_name: str
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class IrGroundingFault:
    """Fault indicating non-zero hallucination or ungrounded operators in IR.

    Attributes:
        model_name: Canonical workload identifier.
        dialect_name: Frontend dialect identifier.
        hallucination_score: Measured hallucination score (`> 0.0`).
        diagnostics: Tuple of grounding audit diagnostics.
    """

    model_name: str
    dialect_name: str
    hallucination_score: float
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class IrSemanticSanityFault:
    """Fault indicating an IR semantic topology, degeneracy, or round-trip failure.

    Attributes:
        model_name: Canonical workload identifier.
        dialect_name: Frontend dialect identifier.
        invariant: Violated semantic contract invariant identifier.
        detail: Human-readable explanation of the violation.
    """

    model_name: str
    dialect_name: str
    invariant: str
    detail: str


@dataclass(frozen=True)
class BackendLoweringFault:
    """Fault indicating `ml-switcheroo-compiler` backend codegen or AOT build failed.

    Attributes:
        model_name: Canonical workload identifier.
        backend_name: Target compiler backend identifier.
        detail: Diagnostic compiler or backend error summary.
    """

    model_name: str
    backend_name: str
    detail: str


@dataclass(frozen=True)
class BackendExecutionMismatchFault:
    """Fault indicating lowered backend AOT output diverged from golden reference.

    Attributes:
        model_name: Canonical workload identifier.
        backend_name: Target compiler backend identifier.
        max_abs_diff: Maximum observed absolute elementwise difference.
        rtol: Relative tolerance threshold that was exceeded.
        atol: Absolute tolerance threshold that was exceeded.
    """

    model_name: str
    backend_name: str
    max_abs_diff: float
    rtol: float
    atol: float


ZeroZooDomainError = Union[
    UnsupportedBackendFault,
    NegativeDimensionFault,
    DimensionalityLimitFault,
    InvalidBatchSizeFault,
    NonPositiveStepCountFault,
    RestoredLeafConversionFault,
    EmptyPayloadFault,
    NonFiniteReferenceLogFault,
    ShapeMismatchFault,
    NonFiniteMaskMismatchFault,
    NumericalToleranceFault,
    UninitializedLayerFault,
    DialectBridgeFault,
    EagerIrBypassFault,
    IrTraceCaptureFault,
    IrSchemaValidationFault,
    IrGroundingFault,
    IrSemanticSanityFault,
    BackendLoweringFault,
    BackendExecutionMismatchFault,
]


def fold_zero_zoo_error(
    err: ZeroZooDomainError,
    *,
    on_unsupported_backend: Callable[[UnsupportedBackendFault], _R],
    on_negative_dim: Callable[[NegativeDimensionFault], _R],
    on_dim_limit: Callable[[DimensionalityLimitFault], _R],
    on_invalid_batch_size: Callable[[InvalidBatchSizeFault], _R],
    on_non_positive_steps: Callable[[NonPositiveStepCountFault], _R],
    on_restored_leaf: Callable[[RestoredLeafConversionFault], _R],
    on_empty_payload: Callable[[EmptyPayloadFault], _R],
    on_non_finite_log: Callable[[NonFiniteReferenceLogFault], _R],
    on_shape_mismatch: Callable[[ShapeMismatchFault], _R],
    on_non_finite_mask: Callable[[NonFiniteMaskMismatchFault], _R],
    on_numerical_tolerance: Callable[[NumericalToleranceFault], _R],
    on_uninitialized_layer: Callable[[UninitializedLayerFault], _R],
    on_dialect_bridge: Callable[[DialectBridgeFault], _R],
    on_eager_ir_bypass: Callable[[EagerIrBypassFault], _R],
    on_ir_trace_capture: Callable[[IrTraceCaptureFault], _R],
    on_ir_schema_validation: Callable[[IrSchemaValidationFault], _R],
    on_ir_grounding: Callable[[IrGroundingFault], _R],
    on_ir_semantic_sanity: Callable[[IrSemanticSanityFault], _R],
    on_backend_lowering: Callable[[BackendLoweringFault], _R],
    on_backend_execution_mismatch: Callable[[BackendExecutionMismatchFault], _R],
) -> _R:
    """Exhaustively eliminate a `ZeroZooDomainError` sum value (catamorphism).

    Args:
        err: Closed `ZeroZooDomainError` variant to eliminate.
        on_unsupported_backend: Handler for `UnsupportedBackendFault`.
        on_negative_dim: Handler for `NegativeDimensionFault`.
        on_dim_limit: Handler for `DimensionalityLimitFault`.
        on_invalid_batch_size: Handler for `InvalidBatchSizeFault`.
        on_non_positive_steps: Handler for `NonPositiveStepCountFault`.
        on_restored_leaf: Handler for `RestoredLeafConversionFault`.
        on_empty_payload: Handler for `EmptyPayloadFault`.
        on_non_finite_log: Handler for `NonFiniteReferenceLogFault`.
        on_shape_mismatch: Handler for `ShapeMismatchFault`.
        on_non_finite_mask: Handler for `NonFiniteMaskMismatchFault`.
        on_numerical_tolerance: Handler for `NumericalToleranceFault`.
        on_uninitialized_layer: Handler for `UninitializedLayerFault`.
        on_dialect_bridge: Handler for `DialectBridgeFault`.
        on_eager_ir_bypass: Handler for `EagerIrBypassFault`.
        on_ir_trace_capture: Handler for `IrTraceCaptureFault`.
        on_ir_schema_validation: Handler for `IrSchemaValidationFault`.
        on_ir_grounding: Handler for `IrGroundingFault`.
        on_ir_semantic_sanity: Handler for `IrSemanticSanityFault`.
        on_backend_lowering: Handler for `BackendLoweringFault`.
        on_backend_execution_mismatch: Handler for `BackendExecutionMismatchFault`.

    Returns:
        Result produced by the matching variant continuation.
    """
    if isinstance(err, UnsupportedBackendFault):
        return on_unsupported_backend(err)
    if isinstance(err, NegativeDimensionFault):
        return on_negative_dim(err)
    if isinstance(err, DimensionalityLimitFault):
        return on_dim_limit(err)
    if isinstance(err, InvalidBatchSizeFault):
        return on_invalid_batch_size(err)
    if isinstance(err, NonPositiveStepCountFault):
        return on_non_positive_steps(err)
    if isinstance(err, RestoredLeafConversionFault):
        return on_restored_leaf(err)
    if isinstance(err, EmptyPayloadFault):
        return on_empty_payload(err)
    if isinstance(err, NonFiniteReferenceLogFault):
        return on_non_finite_log(err)
    if isinstance(err, ShapeMismatchFault):
        return on_shape_mismatch(err)
    if isinstance(err, NonFiniteMaskMismatchFault):
        return on_non_finite_mask(err)
    if isinstance(err, NumericalToleranceFault):
        return on_numerical_tolerance(err)
    if isinstance(err, UninitializedLayerFault):
        return on_uninitialized_layer(err)
    if isinstance(err, DialectBridgeFault):
        return on_dialect_bridge(err)
    if isinstance(err, EagerIrBypassFault):
        return on_eager_ir_bypass(err)
    if isinstance(err, IrTraceCaptureFault):
        return on_ir_trace_capture(err)
    if isinstance(err, IrSchemaValidationFault):
        return on_ir_schema_validation(err)
    if isinstance(err, IrGroundingFault):
        return on_ir_grounding(err)
    if isinstance(err, IrSemanticSanityFault):
        return on_ir_semantic_sanity(err)
    if isinstance(err, BackendLoweringFault):
        return on_backend_lowering(err)
    mismatch_err: BackendExecutionMismatchFault = err
    return on_backend_execution_mismatch(mismatch_err)


def format_zero_zoo_error(err: ZeroZooDomainError) -> str:
    """Format any `ZeroZooDomainError` variant into a deterministic message string.

    Args:
        err: Domain error value to format.

    Returns:
        Human-readable diagnostic message preserving upstream error contracts.
    """
    return fold_zero_zoo_error(
        err,
        on_unsupported_backend=lambda f: (
            f"Unsupported backend: {f.backend}. Must be one of {f.allowed}"
        ),
        on_negative_dim=lambda _f: "Shape dimensions must be non-negative.",
        on_dim_limit=lambda f: f"Dimensionality exceeds safety limit of {f.max_rank}.",
        on_invalid_batch_size=lambda _f: "batch_size cannot be negative.",
        on_non_positive_steps=lambda _f: "steps must be positive.",
        on_restored_leaf=lambda f: (
            f"Unsupported restored leaf type for JaxArray conversion: {f.detail}"
        ),
        on_empty_payload=lambda f: (
            f"Empty payload ({f.payload_size} bytes) or reference logs ({f.log_count})."
        ),
        on_non_finite_log=lambda f: (
            f"Reference tensor '{f.key}' contains NaN or Inf values."
        ),
        on_shape_mismatch=lambda f: (
            f"Tensor shape mismatch: {f.lhs_shape} != {f.rhs_shape}."
        ),
        on_non_finite_mask=lambda f: f"Non-finite '{f.kind}' mask mismatch.",
        on_numerical_tolerance=lambda f: (
            f"Finite elements diverged beyond rtol={f.rtol}, atol={f.atol}."
        ),
        on_uninitialized_layer=lambda f: (
            f"Layer parameter or sublayer '{f.component}' is uninitialized."
        ),
        on_dialect_bridge=lambda f: (
            f"Dialect bridge '{f.source_dialect}' -> '{f.target_dialect}' failed: "
            f"{f.detail}"
        ),
        on_eager_ir_bypass=lambda f: (
            f"Eager IR bypass in '{f.model_name}' [{f.dialect_name}]: "
            f"recorded {f.recorded_ir_steps} IR steps."
        ),
        on_ir_trace_capture=lambda f: (
            f"AoT IR trace capture failed for '{f.model_name}' [{f.dialect_name}]: "
            f"{f.detail}"
        ),
        on_ir_schema_validation=lambda f: (
            f"IR schema/proof validation failed for '{f.model_name}' "
            f"[{f.dialect_name}]: {'; '.join(f.diagnostics)}"
        ),
        on_ir_grounding=lambda f: (
            f"IR grounding failed for '{f.model_name}' [{f.dialect_name}] "
            f"(hallucination_score={f.hallucination_score}): "
            f"{'; '.join(f.diagnostics)}"
        ),
        on_ir_semantic_sanity=lambda f: (
            f"IR semantic sanity violation '{f.invariant}' in '{f.model_name}' "
            f"[{f.dialect_name}]: {f.detail}"
        ),
        on_backend_lowering=lambda f: (
            f"Backend lowering failed for '{f.model_name}' -> '{f.backend_name}': "
            f"{f.detail}"
        ),
        on_backend_execution_mismatch=lambda f: (
            f"Backend execution mismatch for '{f.model_name}' on "
            f"'{f.backend_name}': max_abs_diff={f.max_abs_diff} "
            f"(rtol={f.rtol}, atol={f.atol})."
        ),
    )


def _domain_error_eq(lhs: ZeroZooDomainError, rhs: ZeroZooDomainError) -> bool:
    """Check structural equality between two `ZeroZooDomainError` values.

    Args:
        lhs: Left domain error operand.
        rhs: Right domain error operand.

    Returns:
        `True` iff `lhs` and `rhs` are equal variants with equal fields.
    """
    return lhs == rhs


ZERO_ZOO_ERROR_EQ: Eq[ZeroZooDomainError] = Eq(eq=_domain_error_eq)

ZERO_ZOO_ERROR_PRETTY: Pretty[ZeroZooDomainError] = Pretty(
    render=format_zero_zoo_error,
)


def _as_boundary_exc(
    exc: ValueError | TypeError | RuntimeError,
) -> ValueError | TypeError | RuntimeError:
    """Identity helper pinning the union return type for `fold_zero_zoo_error`.

    Args:
        exc: Concrete boundary exception instance.

    Returns:
        Unchanged `ValueError | TypeError | RuntimeError` instance.
    """
    return exc


def to_zoo_exception(
    err: ZeroZooDomainError,
) -> ValueError | TypeError | RuntimeError:
    """Project a pure `ZeroZooDomainError` into its public boundary Python exception.

    Args:
        err: Domain error value to project.

    Returns:
        Standard Python `ValueError`, `TypeError`, or `RuntimeError` instance.
    """
    msg = format_zero_zoo_error(err)
    return fold_zero_zoo_error(
        err,
        on_unsupported_backend=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_negative_dim=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_dim_limit=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_invalid_batch_size=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_non_positive_steps=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_restored_leaf=lambda _f: _as_boundary_exc(TypeError(msg)),
        on_empty_payload=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_non_finite_log=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_shape_mismatch=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_non_finite_mask=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_numerical_tolerance=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_uninitialized_layer=lambda _f: _as_boundary_exc(RuntimeError(msg)),
        on_dialect_bridge=lambda _f: _as_boundary_exc(RuntimeError(msg)),
        on_eager_ir_bypass=lambda _f: _as_boundary_exc(RuntimeError(msg)),
        on_ir_trace_capture=lambda _f: _as_boundary_exc(RuntimeError(msg)),
        on_ir_schema_validation=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_ir_grounding=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_ir_semantic_sanity=lambda _f: _as_boundary_exc(ValueError(msg)),
        on_backend_lowering=lambda _f: _as_boundary_exc(RuntimeError(msg)),
        on_backend_execution_mismatch=lambda _f: _as_boundary_exc(ValueError(msg)),
    )


def raise_zoo_error(err: ZeroZooDomainError) -> NoReturn:
    """Raise the boundary Python exception corresponding to `err`.

    Args:
        err: Domain error value to raise.

    Raises:
        ValueError: When `err` maps to a value/domain validation failure.
        TypeError: When `err` maps to an unsupported leaf type conversion failure.
        RuntimeError: When `err` maps to an uninitialized layer or dialect bridge fault.
    """
    raise to_zoo_exception(err)


def raise_on_zoo_err(res: Result[ZeroZooDomainError, _T]) -> _T:
    """Eliminate a `Result[ZeroZooDomainError, _T]` at a public API boundary.

    Args:
        res: Monadic `Result` containing either `Ok(value)` or `Err(domain_error)`.

    Returns:
        Unwrapped success value of type `_T` when `res` is `Ok`.
    """
    return fold_result(
        res,
        on_err=raise_zoo_error,
        on_ok=lambda value: value,
    )


def raise_on_zoo_validation(
    val: Validation[NonEmpty[ZeroZooDomainError], _T],
) -> _T:
    """Eliminate an applicative `Validation` outcome at a public API boundary.

    Raises the primary (`head`) accumulated domain error if `val` is `Invalid`.

    Args:
        val: Applicative `Validation` outcome with non-empty accumulated errors.

    Returns:
        Validated value of type `_T` when `val` is `Valid`.
    """
    return fold_validation(
        val,
        on_invalid=lambda errs: raise_zoo_error(errs.head),
        on_valid=lambda value: value,
    )


__all__ = [
    "BackendExecutionMismatchFault",
    "BackendLoweringFault",
    "DialectBridgeFault",
    "DimensionalityLimitFault",
    "EagerIrBypassFault",
    "EmptyPayloadFault",
    "InvalidBatchSizeFault",
    "IrGroundingFault",
    "IrSchemaValidationFault",
    "IrSemanticSanityFault",
    "IrTraceCaptureFault",
    "NegativeDimensionFault",
    "NonFiniteMaskKind",
    "NonFiniteMaskMismatchFault",
    "NonFiniteReferenceLogFault",
    "NonPositiveStepCountFault",
    "NumericalToleranceFault",
    "RestoredLeafConversionFault",
    "ShapeMismatchFault",
    "UninitializedLayerFault",
    "UnsupportedBackendFault",
    "ZERO_ZOO_ERROR_EQ",
    "ZERO_ZOO_ERROR_PRETTY",
    "ZeroZooDomainError",
    "fold_zero_zoo_error",
    "format_zero_zoo_error",
    "raise_on_zoo_err",
    "raise_on_zoo_validation",
    "raise_zoo_error",
    "to_zoo_exception",
]
