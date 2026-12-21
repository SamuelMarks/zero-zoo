"""Closed algebraic error sum type and exhaustive catamorphism for Zero Zoo."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar, Union

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
    format_compiler_domain_error,
)
from ml_switcheroo_ir import CyclicGraphError
from ml_switcheroo_types import Err, Result

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True)
class UnknownWorkloadFault:
    """Error raised when an unknown workload identifier is requested from the zoo.

    Attributes:
        workload: Unrecognized workload name string.
    """

    workload: str


@dataclass(frozen=True)
class UnknownDialectFault:
    """Error raised when an unknown frontend dialect identifier is requested.

    Attributes:
        dialect: Unrecognized frontend dialect name string.
    """

    dialect: str


@dataclass(frozen=True)
class UpstreamVerificationFault:
    """Error wrapping a structured `CompilerDomainError` from `ml-switcheroo-compiler`.

    Attributes:
        workload: Canonical zoo workload identifier under verification.
        dialect_or_backend: Frontend dialect or target backend identifier.
        upstream: Underlying typed `CompilerDomainError` value.
    """

    workload: str
    dialect_or_backend: str
    upstream: CompilerDomainError


ZeroZooError = Union[
    UnknownWorkloadFault,
    UnknownDialectFault,
    UpstreamVerificationFault,
]


def fold_zero_zoo_error(
    error: ZeroZooError,
    *,
    on_unknown_workload: Callable[[UnknownWorkloadFault], _R],
    on_unknown_dialect: Callable[[UnknownDialectFault], _R],
    on_upstream: Callable[[UpstreamVerificationFault], _R],
) -> _R:
    """Exhaustively fold a `ZeroZooError` sum value into `_R`.

    Args:
        error: Closed `ZeroZooError` variant to eliminate.
        on_unknown_workload: Handler for `UnknownWorkloadFault`.
        on_unknown_dialect: Handler for `UnknownDialectFault`.
        on_upstream: Handler for `UpstreamVerificationFault`.

    Returns:
        Result produced by the matching branch handler.
    """
    if isinstance(error, UnknownWorkloadFault):
        return on_unknown_workload(error)
    if isinstance(error, UnknownDialectFault):
        return on_unknown_dialect(error)
    return on_upstream(error)


def format_zero_zoo_error(error: ZeroZooError) -> str:
    """Render a `ZeroZooError` into a deterministic diagnostic message string.

    Args:
        error: Closed `ZeroZooError` variant to format.

    Returns:
        Human-readable diagnostic description.
    """
    return fold_zero_zoo_error(
        error,
        on_unknown_workload=lambda f: f"Unknown Zero Zoo workload: {f.workload!r}.",
        on_unknown_dialect=lambda f: f"Unknown Zero Zoo dialect: {f.dialect!r}.",
        on_upstream=lambda f: (
            f"[{f.workload}/{f.dialect_or_backend}] "
            f"{format_compiler_domain_error(f.upstream)}"
        ),
    )


class ZeroZooException(Exception):
    """Boundary exception wrapping a typed `ZeroZooError` value.

    Attributes:
        domain_error: Structured `ZeroZooError` payload.
    """

    def __init__(self, domain_error: ZeroZooError) -> None:
        """Construct a `ZeroZooException` from a `ZeroZooError` sum value.

        Args:
            domain_error: Structured `ZeroZooError` instance.
        """
        self.domain_error: ZeroZooError = domain_error
        super().__init__(format_zero_zoo_error(domain_error))


def unwrap_or_raise_zoo(res: Result[ZeroZooError, _T]) -> _T:
    """Extract `Ok` payload from a `ZeroZooError` `Result` or raise `ZeroZooException`.

    Args:
        res: Typed `Result[ZeroZooError, _T]` value.

    Returns:
        Unwrapped `_T` value when `res` is `Ok`.

    Raises:
        ZeroZooException: When `res` is `Err(ZeroZooError)`.
    """
    if isinstance(res, Err):
        raise ZeroZooException(res.error)
    return res.value


def unwrap_or_raise_compiler(
    res: Result[CompilerDomainError, _T],
    *,
    workload: str,
    dialect_or_backend: str,
) -> _T:
    """Unwrap `Ok` from `CompilerDomainError` `Result` or raise `ZeroZooException`.

    Args:
        res: Typed `Result[CompilerDomainError, _T]` from compiler or dialect contract.
        workload: Canonical workload identifier for error context.
        dialect_or_backend: Dialect or backend name for error context.

    Returns:
        Unwrapped `_T` value when `res` is `Ok`.

    Raises:
        ZeroZooException: When `res` is `Err(CompilerDomainError)`.
    """
    if isinstance(res, Err):
        raise ZeroZooException(
            UpstreamVerificationFault(
                workload=workload,
                dialect_or_backend=dialect_or_backend,
                upstream=res.error,
            )
        )
    return res.value


def unwrap_or_raise_ir(
    res: Result[CyclicGraphError, _T],
    *,
    workload: str,
    dialect_or_backend: str,
) -> _T:
    """Unwrap `Ok` from `CyclicGraphError` `Result` or raise `ZeroZooException`.

    Args:
        res: Typed `Result[CyclicGraphError, _T]` from Tier-2 IR topological passes.
        workload: Canonical workload identifier for error context.
        dialect_or_backend: Dialect or backend name for error context.

    Returns:
        Unwrapped `_T` value when `res` is `Ok`.

    Raises:
        ZeroZooException: When `res` is `Err(CyclicGraphError)`.
    """
    if isinstance(res, Err):
        raise ZeroZooException(
            UpstreamVerificationFault(
                workload=workload,
                dialect_or_backend=dialect_or_backend,
                upstream=InvariantViolationFault(
                    subsystem="zero_zoo.ir",
                    invariant="proven_graph",
                    context=str(res.error),
                ),
            )
        )
    return res.value


__all__ = [
    "UnknownDialectFault",
    "UnknownWorkloadFault",
    "UpstreamVerificationFault",
    "ZeroZooError",
    "ZeroZooException",
    "fold_zero_zoo_error",
    "format_zero_zoo_error",
    "unwrap_or_raise_compiler",
    "unwrap_or_raise_ir",
    "unwrap_or_raise_zoo",
]
