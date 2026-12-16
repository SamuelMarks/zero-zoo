"""Headless CI validation for WASM, WebGPU, WebGL, ONNX, and StableHLO edge payloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import zero_jax.numpy as jnp
from ml_switcheroo_ir.typeclasses import Err, Ok, Result, and_then, fold_result

from ._algebra import (
    BackendLoweringFault,
    NonEmptyPayload,
    NonFiniteReferenceLogFault,
    WorkloadName,
    ZeroZooDomainError,
    validate_non_empty_payload,
)
from ._types import ZooTensor, ensure_eager_mode, to_jax_array
from .compiler_bridge import (
    BackendVerificationReport,
    VerifiedWorkloadIr,
    lower_and_verify_backend,
    lower_ir_to_backend_artifact,
)

EdgeBackendName = Literal[
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
]

EDGE_BACKENDS: tuple[EdgeBackendName, ...] = (
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
)


def _verify_logs_finite(
    payload: NonEmptyPayload,
    reference_logs: Mapping[str, ZooTensor],
) -> Result[ZeroZooDomainError, NonEmptyPayload]:
    """Verify every reference tensor in `reference_logs` contains only finite numbers.

    Args:
        payload: Validated non-empty WASM/WebGPU binary payload.
        reference_logs: Mapping of layer/output names to reference tensors.

    Returns:
        `Ok(NonEmptyPayload)` when all reference logs are finite, or
        `Err(NonFiniteReferenceLogFault)` identifying the offending key.
    """
    for key, tensor in reference_logs.items():
        arr = to_jax_array(tensor)
        if bool(jnp.any(jnp.isnan(arr))) or bool(jnp.any(jnp.isinf(arr))):
            return Err(NonFiniteReferenceLogFault(key=key))
    return Ok(payload)


def validate_in_browser_result(
    wasm_payload: bytes,
    reference_logs: Mapping[str, ZooTensor],
) -> Result[ZeroZooDomainError, NonEmptyPayload]:
    """Purify WASM/WebGPU payload and reference log validation into a total `Result`.

    Args:
        wasm_payload: Compiled binary WASM or WebGPU shader payload.
        reference_logs: Mapping of layer/output names to reference tensors.

    Returns:
        `Ok(NonEmptyPayload)` when payload and logs are non-empty and finite,
        otherwise `Err(ZeroZooDomainError)`.
    """
    ensure_eager_mode()
    return and_then(
        validate_non_empty_payload(wasm_payload, len(reference_logs)),
        lambda valid_payload: _verify_logs_finite(valid_payload, reference_logs),
    )


def validate_in_browser(
    wasm_payload: bytes,
    reference_logs: Mapping[str, ZooTensor],
) -> bool:
    """Validate a compiled WASM/WebGPU payload against reference tensor logs.

    Verifies that the binary payload and reference log mapping are non-empty
    and that all reference tensors contain finite numerical values (neither
    `NaN` nor `Inf`).

    Args:
        wasm_payload: Compiled binary WASM or WebGPU shader payload.
        reference_logs: Mapping of layer/output names to reference tensors.

    Returns:
        `True` if the payload and logs are non-empty and all reference tensors
        are finite; `False` otherwise.
    """
    return fold_result(
        validate_in_browser_result(wasm_payload, reference_logs),
        on_err=lambda _err: False,
        on_ok=lambda _payload: True,
    )


def _validate_edge_artifact_signature(
    workload: WorkloadName,
    edge_backend: EdgeBackendName,
    payload: str | bytes,
) -> Result[ZeroZooDomainError, bytes]:
    """Validate target shader, MLIR, SIMD C++, or ONNX wire signatures on `payload`.

    Args:
        workload: Canonical workload identifier for fault context.
        edge_backend: Target edge compiler backend literal.
        payload: Raw source text or serialized binary wire payload from lowering.

    Returns:
        `Ok(raw_bytes)` when the expected structural header is present, or
        `Err(BackendLoweringFault)`.
    """
    if edge_backend == "edge_onnx":
        if isinstance(payload, bytes) and len(payload) > 8:
            return Ok(payload)
        return Err(
            BackendLoweringFault(
                model_name=workload,
                backend_name=edge_backend,
                detail="Expected serialized ONNX ModelProto wire bytes of length > 8.",
            )
        )

    if not isinstance(payload, str):
        return Err(
            BackendLoweringFault(
                model_name=workload,
                backend_name=edge_backend,
                detail=(
                    f"Expected textual edge shader/source payload for '{edge_backend}'."
                ),
            )
        )

    required_tokens: dict[EdgeBackendName, tuple[str, ...]] = {
        "webgpu": ("@compute", "@workgroup_size"),
        "edge_wasm_simd": ("wasm_simd128.h", "main_kernel"),
        "edge_webgl": ("#version 300 es",),
        "edge_onnx": (),
        "edge_stablehlo": ("func.func",),
    }
    for token in required_tokens[edge_backend]:
        if token not in payload:
            return Err(
                BackendLoweringFault(
                    model_name=workload,
                    backend_name=edge_backend,
                    detail=(
                        f"Missing required '{token}' token in '{edge_backend}' output."
                    ),
                )
            )
    return Ok(payload.encode("utf-8"))


def compile_and_validate_edge_payload_result(
    verified_ir: VerifiedWorkloadIr,
    edge_backend: EdgeBackendName,
) -> Result[ZeroZooDomainError, BackendVerificationReport]:
    r"""Lower `verified_ir` to `edge_backend`, verify headers, and run headless checks.

    Lowers `verified_ir.proven_graph` through `ml-switcheroo-compiler`'s edge
    generator, verifies format-specific headers (`@compute @workgroup_size`,
    `wasm_simd128.h`, `#version 300 es`, ONNX `ModelProto` wire bytes, or StableHLO
    `func.func`), validates reference logs via `validate_in_browser_result`, and
    executes host AOT validation (`emcc` + `node` `\x00asm` `WebAssembly.validate`,
    ONNX checker, etc.) whenever the host runtime is available.

    Args:
        verified_ir: Certified `VerifiedWorkloadIr` workload bundle.
        edge_backend: Target edge backend (`"webgpu"`, `"edge_wasm_simd"`,
            `"edge_webgl"`, `"edge_onnx"`, or `"edge_stablehlo"`).

    Returns:
        `Ok(BackendVerificationReport)` on valid lowering and verification, or
        `Err(ZeroZooDomainError)`.
    """

    def _check_sig_and_run(
        lowered_pair: tuple[str | bytes, int],
    ) -> Result[ZeroZooDomainError, BackendVerificationReport]:
        """Validate edge format signature, reference logs, and host AOT execution.

        Args:
            lowered_pair: `(payload, byte_length)` returned by backend lowering.

        Returns:
            `Ok(BackendVerificationReport)` or `Err(ZeroZooDomainError)`.
        """
        payload, _byte_len = lowered_pair
        return and_then(
            _validate_edge_artifact_signature(
                verified_ir.workload,
                edge_backend,
                payload,
            ),
            lambda raw_bytes: and_then(
                validate_in_browser_result(
                    raw_bytes,
                    {
                        "eager_ref": verified_ir.eager_reference_output,
                        "aot_ir": verified_ir.aot_interpreted_output,
                    },
                ),
                lambda _non_empty: lower_and_verify_backend(verified_ir, edge_backend),
            ),
        )

    return and_then(
        lower_ir_to_backend_artifact(verified_ir, edge_backend),
        _check_sig_and_run,
    )


__all__ = [
    "EDGE_BACKENDS",
    "EdgeBackendName",
    "compile_and_validate_edge_payload_result",
    "validate_in_browser",
    "validate_in_browser_result",
]
