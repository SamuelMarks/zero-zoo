"""Explicit GHC Core-style typeclass witness dictionaries for Zero Zoo verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import zero_jax.numpy as jnp
from ml_switcheroo_compiler.serialization.codecs import (
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FROZEN_TENSOR_ARCHIVE_EQ,
    FrozenTensorArchive,
)
from ml_switcheroo_ir.typeclasses import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    CodecError,
    Eq,
    Err,
    Monoid,
    Ok,
    Pretty,
    Result,
    Semigroup,
    and_then,
    fold_result,
)
from zero_jax.numpy._ndarray import _to_tensor
from zero_jax.numpy._ndarray import ndarray as JaxArray

from .errors import (
    NonFiniteMaskMismatchFault,
    NumericalToleranceFault,
    ShapeMismatchFault,
    ZeroZooDomainError,
)
from .identifiers import Tolerance, validate_tolerance


@dataclass(frozen=True)
class EquivalenceVerdict:
    """Immutable witness record produced by numerical tensor equivalence checks.

    Attributes:
        matched: Whether shape, non-finite mask, and tolerance parity all matched.
        checked_shape: Verified tensor shape (or `()` for monoidal identity).
        rtol: Relative tolerance used in verification.
        atol: Absolute tolerance used in verification.
    """

    matched: bool
    checked_shape: tuple[int, ...]
    rtol: float
    atol: float


def _combine_verdicts(
    lhs: EquivalenceVerdict,
    rhs: EquivalenceVerdict,
) -> EquivalenceVerdict:
    """Associatively combine two `EquivalenceVerdict` records via logical conjunction.

    Args:
        lhs: Left `EquivalenceVerdict` operand.
        rhs: Right `EquivalenceVerdict` operand.

    Returns:
        Combined `EquivalenceVerdict` preserving conjunct `matched` and max bounds.
    """
    resolved_shape = (
        rhs.checked_shape if len(rhs.checked_shape) > 0 else lhs.checked_shape
    )
    return EquivalenceVerdict(
        matched=lhs.matched and rhs.matched,
        checked_shape=resolved_shape,
        rtol=max(lhs.rtol, rhs.rtol),
        atol=max(lhs.atol, rhs.atol),
    )


EQUIVALENCE_VERDICT_SEMIGROUP: Semigroup[EquivalenceVerdict] = Semigroup(
    combine=_combine_verdicts,
)


def _empty_verdict() -> EquivalenceVerdict:
    """Return the neutral monoidal identity `EquivalenceVerdict`.

    Returns:
        Identity `EquivalenceVerdict` with `matched=True` and `checked_shape=()`.
    """
    return EquivalenceVerdict(matched=True, checked_shape=(), rtol=0.0, atol=0.0)


EQUIVALENCE_VERDICT_MONOID: Monoid[EquivalenceVerdict] = Monoid(
    empty=_empty_verdict,
    semigroup=EQUIVALENCE_VERDICT_SEMIGROUP,
)


def verify_all_checks(checks: Sequence[bool]) -> bool:
    """Fold a sequence of boolean invariants with `BOOL_ALL_MONOID` (`&&` / `True`).

    Args:
        checks: Sequence of boolean assertions to combine.

    Returns:
        `True` if every element in `checks` is `True` (or `checks` is empty).
    """
    return bool(BOOL_ALL_MONOID.mconcat(checks))


def verify_any_check(checks: Sequence[bool]) -> bool:
    """Fold a sequence of boolean predicates with `BOOL_ANY_MONOID` (`||` / `False`).

    Args:
        checks: Sequence of boolean predicates to combine.

    Returns:
        `True` if at least one element in `checks` is `True`.
    """
    return bool(BOOL_ANY_MONOID.mconcat(checks))


def concrete_jax_shape(arr: JaxArray) -> tuple[int, ...]:
    """Extract a concrete integer shape tuple from `arr.shape` (eager or symbolic).

    Args:
        arr: Input `JaxArray` with concrete or symbolic integer dimensions.

    Returns:
        Tuple of concrete `int` axis sizes.
    """
    return tuple(
        int(dim)
        for dim in _to_tensor(arr).shape
        if isinstance(dim, int) and not isinstance(dim, bool)
    )


def _evaluate_validated_equivalence(
    arr_a: JaxArray,
    arr_b: JaxArray,
    rtol: Tolerance,
    atol: Tolerance,
) -> Result[ZeroZooDomainError, EquivalenceVerdict]:
    """Compare two `JaxArray` tensors under pre-validated non-negative tolerances.

    Args:
        arr_a: Left `JaxArray` operand.
        arr_b: Right `JaxArray` operand.
        rtol: Validated relative tolerance.
        atol: Validated absolute tolerance.

    Returns:
        `Ok(EquivalenceVerdict)` when shapes, non-finite masks, and finite values
        match; otherwise `Err` describing the exact algebraic discrepancy.
    """
    shape_a = concrete_jax_shape(arr_a)
    shape_b = concrete_jax_shape(arr_b)
    if shape_a != shape_b:
        return Err(ShapeMismatchFault(lhs_shape=shape_a, rhs_shape=shape_b))

    nan_a = jnp.isnan(arr_a)
    nan_b = jnp.isnan(arr_b)
    if not bool(jnp.array_equal(nan_a, nan_b)):
        return Err(NonFiniteMaskMismatchFault(kind="nan"))

    pos_inf_a = jnp.logical_and(jnp.isinf(arr_a), arr_a > 0)
    pos_inf_b = jnp.logical_and(jnp.isinf(arr_b), arr_b > 0)
    if not bool(jnp.array_equal(pos_inf_a, pos_inf_b)):
        return Err(NonFiniteMaskMismatchFault(kind="pos_inf"))

    neg_inf_a = jnp.logical_and(jnp.isinf(arr_a), arr_a < 0)
    neg_inf_b = jnp.logical_and(jnp.isinf(arr_b), arr_b < 0)
    if not bool(jnp.array_equal(neg_inf_a, neg_inf_b)):
        return Err(NonFiniteMaskMismatchFault(kind="neg_inf"))

    inf_a = jnp.isinf(arr_a)
    invalid_mask = jnp.logical_or(nan_a, inf_a)
    if bool(jnp.all(invalid_mask)):
        return Ok(
            EquivalenceVerdict(
                matched=True,
                checked_shape=shape_a,
                rtol=float(rtol),
                atol=float(atol),
            )
        )

    clean_a = jnp.where(invalid_mask, jnp.zeros_like(arr_a), arr_a)
    clean_b = jnp.where(invalid_mask, jnp.zeros_like(arr_b), arr_b)
    if not bool(jnp.allclose(clean_a, clean_b, rtol=float(rtol), atol=float(atol))):
        return Err(NumericalToleranceFault(rtol=float(rtol), atol=float(atol)))

    return Ok(
        EquivalenceVerdict(
            matched=True,
            checked_shape=shape_a,
            rtol=float(rtol),
            atol=float(atol),
        )
    )


def check_jax_arrays_equivalent_result(
    arr_a: JaxArray,
    arr_b: JaxArray,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooDomainError, EquivalenceVerdict]:
    """Totally evaluate tensor equivalence between `arr_a` and `arr_b` as a `Result`.

    Args:
        arr_a: First `JaxArray` operand.
        arr_b: Second `JaxArray` operand.
        rtol: Relative tolerance threshold (`>= 0.0`).
        atol: Absolute tolerance threshold (`>= 0.0`).

    Returns:
        `Ok(EquivalenceVerdict)` if equivalent, or `Err(ZeroZooDomainError)`
        detailing tolerance, shape, or non-finite mask mismatch.
    """
    return and_then(
        validate_tolerance(rtol),
        lambda valid_rtol: and_then(
            validate_tolerance(atol),
            lambda valid_atol: _evaluate_validated_equivalence(
                arr_a,
                arr_b,
                valid_rtol,
                valid_atol,
            ),
        ),
    )


def build_jax_array_eq(rtol: float = 1e-4, atol: float = 1e-4) -> Eq[JaxArray]:
    """Construct an explicit `Eq[JaxArray]` typeclass witness dictionary.

    Args:
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.

    Returns:
        Frozen `Eq[JaxArray]` witness satisfying reflexivity and symmetry.
    """

    def _eq_fn(lhs: JaxArray, rhs: JaxArray) -> bool:
        """Evaluate equivalence of `lhs` and `rhs` under `(rtol, atol)`.

        Args:
            lhs: Left `JaxArray`.
            rhs: Right `JaxArray`.

        Returns:
            `True` when `check_jax_arrays_equivalent_result` yields `Ok`.
        """
        return fold_result(
            check_jax_arrays_equivalent_result(lhs, rhs, rtol=rtol, atol=atol),
            on_err=lambda _err: False,
            on_ok=lambda verdict: verdict.matched,
        )

    return Eq(eq=_eq_fn)


ZOO_ARRAY_DEFAULT_EQ: Eq[JaxArray] = build_jax_array_eq(rtol=1e-4, atol=1e-4)


def _format_jax_array_summary(arr: JaxArray) -> str:
    """Render a concise structural summary string for a `JaxArray`.

    Args:
        arr: Input `JaxArray`.

    Returns:
        Human-readable summary including shape and element count.
    """
    return f"JaxArray(shape={arr.shape}, size={arr.size})"


ZOO_ARRAY_PRETTY: Pretty[JaxArray] = Pretty(render=_format_jax_array_summary)


def build_param_dict_eq(
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Eq[dict[str, JaxArray]]:
    """Construct an `Eq[dict[str, JaxArray]]` witness over parameter dictionaries.

    Args:
        rtol: Relative floating-point tolerance per parameter leaf.
        atol: Absolute floating-point tolerance per parameter leaf.

    Returns:
        Frozen `Eq[dict[str, JaxArray]]` witness comparing keys and aligned leaves.
    """
    leaf_eq = build_jax_array_eq(rtol=rtol, atol=atol)

    def _param_eq(lhs: dict[str, JaxArray], rhs: dict[str, JaxArray]) -> bool:
        """Compare two parameter mappings key-by-key and leaf-by-leaf.

        Args:
            lhs: Left parameter dictionary.
            rhs: Right parameter dictionary.

        Returns:
            `True` iff keys match and all parameter arrays satisfy `leaf_eq`.
        """
        if set(lhs.keys()) != set(rhs.keys()):
            return False
        return verify_all_checks([leaf_eq.eq(lhs[k], rhs[k]) for k in sorted(lhs)])

    return Eq(eq=_param_eq)


PARAM_DICT_DEFAULT_EQ: Eq[dict[str, JaxArray]] = build_param_dict_eq()


def _flatten_jax_floats(arr: JaxArray) -> tuple[float, ...]:
    """Flatten a finite `JaxArray` into a deterministic tuple of Python `float`s.

    Args:
        arr: Input `JaxArray` of any rank.

    Returns:
        Flat tuple of `arr.size` Python `float` elements in row-major order.
    """
    flat = arr.reshape((arr.size,))
    return tuple(float(_to_tensor(flat[idx]).item()) for idx in range(arr.size))


def param_dict_to_frozen_archive(
    params: Mapping[str, JaxArray],
) -> FrozenTensorArchive:
    """Convert a parameter dictionary into a canonical `FrozenTensorArchive`.

    Args:
        params: Mapping from parameter names to `JaxArray` buffers.

    Returns:
        Sorted, immutable `FrozenTensorArchive` instance.
    """
    flat_map = {name: _flatten_jax_floats(arr) for name, arr in params.items()}
    return FrozenTensorArchive.from_dict(flat_map)


def encode_param_archive_bytes(params: Mapping[str, JaxArray]) -> bytes:
    """Deterministically serialize `params` to canonical wire bytes via `Codec`.

    Args:
        params: Mapping from parameter names to finite `JaxArray` values.

    Returns:
        UTF-8 JSON wire bytes encoded by `FROZEN_TENSOR_ARCHIVE_CODEC`.
    """
    archive = param_dict_to_frozen_archive(params)
    return FROZEN_TENSOR_ARCHIVE_CODEC.encode(archive)


def decode_param_archive_bytes(
    payload: bytes,
) -> Result[CodecError, FrozenTensorArchive]:
    """Decode wire `bytes` back into a validated `FrozenTensorArchive`.

    Args:
        payload: Raw wire bytes produced by `encode_param_archive_bytes`.

    Returns:
        `Ok(FrozenTensorArchive)` on valid UTF-8 finite JSON payload, or
        `Err(CodecError)` on malformed wire bytes.
    """
    return FROZEN_TENSOR_ARCHIVE_CODEC.decode(payload)


def verify_archive_bytes_match(
    expected: FrozenTensorArchive,
    payload: bytes,
) -> bool:
    """Verify that wire `payload` decodes to an archive equal to `expected`.

    Args:
        expected: Reference `FrozenTensorArchive` witness value.
        payload: Wire `bytes` to decode and compare via `FROZEN_TENSOR_ARCHIVE_EQ`.

    Returns:
        `True` if `payload` decodes cleanly and equals `expected`; `False` on error.
    """
    return fold_result(
        decode_param_archive_bytes(payload),
        on_err=lambda _err: False,
        on_ok=lambda decoded: FROZEN_TENSOR_ARCHIVE_EQ.eq(expected, decoded),
    )


__all__ = [
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "EQUIVALENCE_VERDICT_MONOID",
    "EQUIVALENCE_VERDICT_SEMIGROUP",
    "EquivalenceVerdict",
    "FROZEN_TENSOR_ARCHIVE_CODEC",
    "FROZEN_TENSOR_ARCHIVE_EQ",
    "FrozenTensorArchive",
    "PARAM_DICT_DEFAULT_EQ",
    "ZOO_ARRAY_DEFAULT_EQ",
    "ZOO_ARRAY_PRETTY",
    "build_jax_array_eq",
    "build_param_dict_eq",
    "check_jax_arrays_equivalent_result",
    "concrete_jax_shape",
    "decode_param_archive_bytes",
    "encode_param_archive_bytes",
    "param_dict_to_frozen_archive",
    "verify_all_checks",
    "verify_any_check",
    "verify_archive_bytes_match",
]
