"""Deterministic 10-step Golden-Seed training equivalence across dialects & backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.contracts._verification_grad_backend import (
    _emit_backend_payload,
    append_mse_loss_to_proven_graph,
)
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.ir.core import unstash_attribute_subgraphs
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_compiler.transforms.passes import (
    cse_transform,
    dce_transform,
    strip_offline_diagnostic_nodes_pass,
)
from ml_switcheroo_compiler.verification import (
    BackendVerificationReport,
    EquivalenceVerdict,
    VerifiedGraphBundle,
    build_float_tensor,
    coerce_interpreter_value_to_tensor,
    extract_tensor_concrete_shape,
    extract_tensor_floats,
    generate_seeded_tensor,
    lower_and_verify_backend,
    verify_cross_dialect_alignment,
)
from ml_switcheroo_ir import prove_acyclic_sorted
from ml_switcheroo_types import (
    Device,
    DeviceType,
    DType,
    Err,
    Ok,
    PartitionSpec,
    Result,
    SeedU32,
    SpatialLayout,
    StateParadigm,
    TreeDef,
    ValidatedShape,
)

from ._errors import (
    UpstreamVerificationFault,
    ZeroZooError,
    unwrap_or_raise_compiler,
    unwrap_or_raise_ir,
    unwrap_or_raise_zoo,
)
from ._registry import (
    ALL_COMPILER_BACKENDS,
    ALL_DIALECTS,
    DialectId,
    WorkloadId,
    ZooModelSuite,
    compute_archive_treedef,
    parse_zoo_seed_u32,
    validate_zoo_shape,
    verify_zoo_suite_alignment,
)

GOLDEN_SEED_TARGET_KEYS: Mapping[WorkloadId, tuple[str, ...] | None] = {
    "mlp": None,
    "cnn": None,
    "nanogpt": ("ln_scale", "ln_bias", "w_head", "b_head"),
    "gemma4": ("w_gate", "w_up", "w_down", "w_lm"),
    "qwen3": ("norm2_scale", "w_gate", "w_up", "w_down", "w_lm"),
}

_UNIVERSAL_19_BACKENDS: tuple[str, ...] = tuple(
    bk
    for bk in ALL_COMPILER_BACKENDS
    if bk not in ("cuda", "rocm", "metal", "edge_webgl")
)

_TRANSFORMER_22_BACKENDS: tuple[str, ...] = tuple(
    bk for bk in ALL_COMPILER_BACKENDS if bk != "edge_webgl"
)

GOLDEN_SEED_CODEGEN_BACKENDS: Mapping[WorkloadId, tuple[str, ...]] = {
    "mlp": ALL_COMPILER_BACKENDS,
    "cnn": _UNIVERSAL_19_BACKENDS,
    "nanogpt": _UNIVERSAL_19_BACKENDS,
    "gemma4": _TRANSFORMER_22_BACKENDS,
    "qwen3": _TRANSFORMER_22_BACKENDS,
}

_DEFAULT_NON_MLP_AOT_BACKENDS: tuple[str, ...] = (
    "numpy",
    "edge_onnx",
    "edge_stablehlo",
)


@dataclass(frozen=True)
class GoldenSeedDialectTrajectory:
    """10-step Golden-Seed SGD trajectory and trained bundle for one frontend dialect.

    Attributes:
        workload: Canonical zoo architecture identifier.
        dialect: Frontend dialect identifier.
        seed: Validated Tier-0 `SeedU32` witness.
        steps: Number of deterministic SGD optimization steps executed.
        dtype: Canonical Tier-0 parameter `DType` (`DType.float32`).
        device: Canonical Tier-0 execution `Device` witness.
        spatial_layout: Frontend Tier-0 `SpatialLayout` convention.
        state_paradigm: Frontend Tier-0 `StateParadigm` witness.
        partition_spec: Data-parallel Tier-0 `PartitionSpec` witness.
        output_shape: Validated Tier-0 `ValidatedShape` of the model output.
        trained_param_ids: Differentiated parameter input identifiers.
        loss_trajectory: Per-step scalar MSE loss values across all `steps` updates.
        trained_bundle: `VerifiedGraphBundle` hydrated with final trained parameters.
    """

    workload: WorkloadId
    dialect: DialectId
    seed: SeedU32
    steps: int
    dtype: DType
    device: Device
    spatial_layout: SpatialLayout
    state_paradigm: StateParadigm
    partition_spec: PartitionSpec
    output_shape: ValidatedShape
    trained_param_ids: tuple[str, ...]
    loss_trajectory: tuple[float, ...]
    trained_bundle: VerifiedGraphBundle


@dataclass(frozen=True)
class GoldenSeedEquivalenceReport:
    """Certified 8-dialect & multi-backend Golden-Seed training equivalence report.

    Attributes:
        workload: Canonical zoo architecture identifier.
        seed: Validated Tier-0 `SeedU32` witness.
        steps: Number of deterministic SGD optimization steps executed.
        learning_rate: Positive SGD learning rate scalar.
        output_shape: Validated Tier-0 `ValidatedShape` of the primary output.
        archive_treedef: Tier-0 `TreeDef` structural witness of `canonical_archive`.
        dialect_trajectories: Per-dialect `GoldenSeedDialectTrajectory` records.
        max_trajectory_abs_diff: Maximum `|loss_d[t] - loss_ref[t]|` across 8 dialects.
        final_output_alignment: 8-way `EquivalenceVerdict` on step-`steps` outputs.
        lowered_backend_bytes: Emitted byte lengths across supported codegen backends.
        backend_reports: `BackendVerificationReport` map across AOT/edge targets.
    """

    workload: WorkloadId
    seed: SeedU32
    steps: int
    learning_rate: float
    output_shape: ValidatedShape
    archive_treedef: TreeDef
    dialect_trajectories: Mapping[DialectId, GoldenSeedDialectTrajectory]
    max_trajectory_abs_diff: float
    final_output_alignment: EquivalenceVerdict
    lowered_backend_bytes: Mapping[str, int]
    backend_reports: Mapping[str, BackendVerificationReport]


def select_canonical_trainable_params(
    bundle: VerifiedGraphBundle,
    archive: FrozenTensorArchive,
    target_keys: Sequence[str] | None,
) -> tuple[str, ...]:
    """Resolve parameter input IDs in `bundle` matching canonical `target_keys`.

    Uses a max-norm sorted multiset match so transposed (`OIHW` / `(out, in)`) and
    untransposed (`HWIO` / `(in, out)`) representations across PyTorch, MLX, JAX, Flax,
    Pax, Keras, and TensorFlow select the exact same physical weight tensors.

    Args:
        bundle: Certified forward `VerifiedGraphBundle` for one frontend dialect.
        archive: Shared `FrozenTensorArchive` from which all dialects were hydrated.
        target_keys: Subset of archive weight keys to differentiate, or `None` for all.

    Returns:
        Tuple of matched parameter identifiers from `bundle.trainable_param_ids`.
    """
    if target_keys is None:
        return bundle.trainable_param_ids

    arch_dict = archive.to_dict()
    sorted_targets: list[list[float]] = [
        sorted(float(val) for val in arch_dict[key]) for key in target_keys
    ]
    matched: list[str] = []
    for param_id in bundle.trainable_param_ids:
        p_sorted = sorted(extract_tensor_floats(bundle.bound_inputs[param_id]))
        for t_sorted in sorted_targets:
            if (
                len(p_sorted) == len(t_sorted)
                and max(
                    abs(lhs - rhs) for lhs, rhs in zip(p_sorted, t_sorted, strict=True)
                )
                < 1e-4
            ):
                matched.append(param_id)
                break
    return tuple(matched)


def _train_single_dialect_bundle(
    suite: ZooModelSuite,
    dialect: DialectId,
    bundle: VerifiedGraphBundle,
    target_tensor: SwitcherooTensor,
    *,
    seed_u32: SeedU32,
    output_shape: ValidatedShape,
    steps: int,
    learning_rate: float,
) -> GoldenSeedDialectTrajectory:
    """Execute `steps` deterministic `grad_proven` SGD updates on `bundle`.

    Args:
        suite: Parent 8-dialect `ZooModelSuite`.
        dialect: Frontend dialect identifier.
        bundle: Certified forward `VerifiedGraphBundle` for `dialect`.
        target_tensor: Deterministic MSE regression target `SwitcherooTensor`.
        seed_u32: Validated Tier-0 `SeedU32` witness.
        output_shape: Validated Tier-0 `ValidatedShape` witness.
        steps: Positive number of SGD steps to run.
        learning_rate: Positive SGD step size.

    Returns:
        Completed `GoldenSeedDialectTrajectory` with updated `trained_bundle`.
    """
    wrt_ids = select_canonical_trainable_params(
        bundle,
        suite.canonical_archive,
        GOLDEN_SEED_TARGET_KEYS[suite.workload],
    )
    scalar_bundle = unwrap_or_raise_compiler(
        append_mse_loss_to_proven_graph(bundle, target_tensor),
        workload=suite.workload,
        dialect_or_backend=dialect,
    )
    loss_out_id = scalar_bundle.proven_graph.graph.outputs[0]
    raw_bwd = unwrap_or_raise_compiler(
        grad_proven(scalar_bundle.proven_graph.thaw(), list(wrt_ids), loss_out_id),
        workload=suite.workload,
        dialect_or_backend=dialect,
    )
    cleaned_bwd = cse_transform(
        dce_transform(
            sanitize_graph_node_identifiers(
                strip_offline_diagnostic_nodes_pass(
                    unstash_attribute_subgraphs(raw_bwd.thaw())
                )
            )
        )
    )
    bwd_proven = unwrap_or_raise_ir(
        prove_acyclic_sorted(cleaned_bwd),
        workload=suite.workload,
        dialect_or_backend=dialect,
    )

    cur_inputs: dict[str, SwitcherooTensor] = dict(scalar_bundle.bound_inputs)
    losses: list[float] = []
    concrete_out_shape = tuple(output_shape)

    with EagerExecutionScope(True):
        for _ in range(steps):
            loss_raw = evaluate_graph(scalar_bundle.proven_graph, cur_inputs)[
                loss_out_id
            ]
            loss_tensor = unwrap_or_raise_compiler(
                coerce_interpreter_value_to_tensor(loss_raw, ()),
                workload=suite.workload,
                dialect_or_backend=dialect,
            )
            losses.append(extract_tensor_floats(loss_tensor)[0])
            grad_map = evaluate_graph(bwd_proven, cur_inputs)
            for param_id, grad_out_id in zip(
                wrt_ids,
                bwd_proven.graph.outputs,
                strict=True,
            ):
                param_t = cur_inputs[param_id]
                param_shape = extract_tensor_concrete_shape(param_t)
                grad_t = unwrap_or_raise_compiler(
                    coerce_interpreter_value_to_tensor(
                        grad_map[grad_out_id], param_shape
                    ),
                    workload=suite.workload,
                    dialect_or_backend=dialect,
                )
                updated_vals = [
                    p_val - learning_rate * g_val
                    for p_val, g_val in zip(
                        extract_tensor_floats(param_t),
                        extract_tensor_floats(grad_t),
                        strict=True,
                    )
                ]
                cur_inputs[param_id] = build_float_tensor(
                    updated_vals,
                    param_shape,
                    dtype=param_t.dtype.value,
                )

        trained_fwd_inputs = {key: cur_inputs[key] for key in bundle.bound_inputs}
        fwd_out_id = bundle.proven_graph.graph.outputs[0]
        trained_out = unwrap_or_raise_compiler(
            coerce_interpreter_value_to_tensor(
                evaluate_graph(bundle.proven_graph, trained_fwd_inputs)[fwd_out_id],
                concrete_out_shape,
            ),
            workload=suite.workload,
            dialect_or_backend=dialect,
        )

    trained_bundle = replace(
        bundle,
        bound_inputs=trained_fwd_inputs,
        eager_reference_output=trained_out,
        aot_interpreted_output=trained_out,
    )
    entry = suite.dialects[dialect]
    pspec = PartitionSpec(
        axes=("data",) + (None,) * max(0, len(concrete_out_shape) - 1)
    )
    return GoldenSeedDialectTrajectory(
        workload=suite.workload,
        dialect=dialect,
        seed=seed_u32,
        steps=steps,
        dtype=DType.float32,
        device=Device(device_type=DeviceType.CPU, index=0),
        spatial_layout=entry.output_layout,
        state_paradigm=entry.state_paradigm,
        partition_spec=pspec,
        output_shape=output_shape,
        trained_param_ids=wrt_ids,
        loss_trajectory=tuple(losses),
        trained_bundle=trained_bundle,
    )


def verify_golden_seed_training_equivalence(
    suite: ZooModelSuite,
    *,
    aligned_bundles: Mapping[DialectId, VerifiedGraphBundle] | None = None,
    seed: int = 777,
    steps: int = 10,
    learning_rate: float = 0.05,
    trajectory_atol: float = 1e-4,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    aot_backends: Sequence[str] | None = None,
) -> Result[ZeroZooError, GoldenSeedEquivalenceReport]:
    """Run `steps`-step Golden-Seed training across all 8 dialects and target backends.

    Certifies that:
    1. All 8 frontend dialects (`flax_nnx`, `flax_linen`, `zero_pax`, `zero_jax`,
       `zero_keras`, `zero_mlx`, `zero_torch`, `zero_tensorflow`) strictly decrease
       MSE training loss over `steps` deterministic `grad_proven` updates.
    2. All 8 per-step loss trajectories agree within `trajectory_atol`.
    3. All 8 step-`steps` trained forward outputs align across dialects within
       `(rtol, atol)`.
    4. All supported compiler backend targets lower the trained `VerifiedGraphBundle`
       and execute native AOT parity whenever available on the host.

    Args:
        suite: Hydrated 8-dialect `ZooModelSuite`.
        aligned_bundles: Optional pre-verified `VerifiedGraphBundle` map for `suite`.
        seed: Deterministic integer seed for target generation (`parse_seed_u32`).
        steps: Positive number of SGD steps to execute (default `10`).
        learning_rate: Positive SGD step size.
        trajectory_atol: Maximum permitted 8-way per-step loss discrepancy.
        rtol: Relative tolerance for cross-dialect and backend output alignment.
        atol: Absolute tolerance for cross-dialect and backend output alignment.
        aot_backends: Optional explicit backend list for `lower_and_verify_backend`.

    Returns:
        `Ok(GoldenSeedEquivalenceReport)` or `Err(ZeroZooError)`.
    """
    seed_res = parse_zoo_seed_u32(seed, workload=suite.workload)
    if isinstance(seed_res, Err):
        return seed_res
    if steps < 1:
        return Err(
            UpstreamVerificationFault(
                workload=suite.workload,
                dialect_or_backend="golden_seed",
                upstream=InvariantViolationFault(
                    subsystem="zero_zoo.golden_seed",
                    invariant="positive_steps",
                    context=f"steps must be >= 1, got {steps}.",
                ),
            )
        )

    if aligned_bundles is not None:
        bundles: Mapping[DialectId, VerifiedGraphBundle] = aligned_bundles
    else:
        aligned_res = verify_zoo_suite_alignment(suite, rtol=rtol, atol=atol)
        if isinstance(aligned_res, Err):
            return aligned_res
        bundles = aligned_res.value

    raw_out_shape = extract_tensor_concrete_shape(
        bundles["flax_nnx"].aot_interpreted_output
    )
    valid_shape = unwrap_or_raise_zoo(
        validate_zoo_shape(raw_out_shape, workload=suite.workload)
    )
    target_tensor = generate_seeded_tensor(
        tuple(valid_shape),
        seed=int(seed_res.value),
        scale=0.25,
    )

    trajectories: dict[DialectId, GoldenSeedDialectTrajectory] = {}
    for dialect in ALL_DIALECTS:
        traj = _train_single_dialect_bundle(
            suite,
            dialect,
            bundles[dialect],
            target_tensor,
            seed_u32=seed_res.value,
            output_shape=valid_shape,
            steps=steps,
            learning_rate=learning_rate,
        )
        if not (traj.loss_trajectory[-1] < traj.loss_trajectory[0]):
            return Err(
                UpstreamVerificationFault(
                    workload=suite.workload,
                    dialect_or_backend=dialect,
                    upstream=InvariantViolationFault(
                        subsystem="zero_zoo.golden_seed",
                        invariant="loss_decrease",
                        context=(
                            f"Loss did not decrease: {traj.loss_trajectory[0]} "
                            f"-> {traj.loss_trajectory[-1]}."
                        ),
                    ),
                )
            )
        trajectories[dialect] = traj

    ref_losses = trajectories["flax_nnx"].loss_trajectory
    max_traj_diff = max(
        abs(trajectories[dialect].loss_trajectory[idx] - ref_losses[idx])
        for dialect in ALL_DIALECTS
        for idx in range(steps)
    )
    if max_traj_diff > trajectory_atol:
        return Err(
            UpstreamVerificationFault(
                workload=suite.workload,
                dialect_or_backend="cross_dialect_trajectory",
                upstream=InvariantViolationFault(
                    subsystem="zero_zoo.golden_seed",
                    invariant="trajectory_equivalence",
                    context=(
                        f"8-way trajectory diff {max_traj_diff} > {trajectory_atol}."
                    ),
                ),
            )
        )

    trained_bundles = [trajectories[dialect].trained_bundle for dialect in ALL_DIALECTS]
    layouts: dict[str, SpatialLayout] = {
        dialect: suite.dialects[dialect].output_layout for dialect in ALL_DIALECTS
    }
    align_res = verify_cross_dialect_alignment(
        trained_bundles,
        layouts=layouts,
        rtol=rtol,
        atol=atol,
    )
    if isinstance(align_res, Err):
        return Err(
            UpstreamVerificationFault(
                workload=suite.workload,
                dialect_or_backend="cross_dialect_trained_output",
                upstream=align_res.error,
            )
        )

    codegen_trained = trajectories["zero_torch"].trained_bundle
    lowered_bytes: dict[str, int] = {}
    for codegen_bk in GOLDEN_SEED_CODEGEN_BACKENDS[suite.workload]:
        _, byte_len = unwrap_or_raise_compiler(
            _emit_backend_payload(codegen_trained, codegen_bk),
            workload=suite.workload,
            dialect_or_backend=codegen_bk,
        )
        lowered_bytes[codegen_bk] = byte_len

    aot_trained = trajectories["flax_nnx"].trained_bundle
    resolved_aot_backends: Sequence[str] = (
        aot_backends
        if aot_backends is not None
        else (
            ALL_COMPILER_BACKENDS
            if suite.workload == "mlp"
            else _DEFAULT_NON_MLP_AOT_BACKENDS
        )
    )
    backend_reports: dict[str, BackendVerificationReport] = {}
    for backend in resolved_aot_backends:
        bk_res = lower_and_verify_backend(
            aot_trained,
            backend,
            rtol=max(rtol, 1e-3),
            atol=max(atol, 1e-3),
        )
        if isinstance(bk_res, Err):
            return Err(
                UpstreamVerificationFault(
                    workload=suite.workload,
                    dialect_or_backend=backend,
                    upstream=bk_res.error,
                )
            )
        backend_reports[backend] = bk_res.value

    treedef = (
        suite.archive_treedef
        if suite.archive_treedef is not None
        else compute_archive_treedef(suite.canonical_archive)
    )
    return Ok(
        GoldenSeedEquivalenceReport(
            workload=suite.workload,
            seed=seed_res.value,
            steps=steps,
            learning_rate=learning_rate,
            output_shape=valid_shape,
            archive_treedef=treedef,
            dialect_trajectories=trajectories,
            max_trajectory_abs_diff=max_traj_diff,
            final_output_alignment=align_res.value,
            lowered_backend_bytes=lowered_bytes,
            backend_reports=backend_reports,
        )
    )


__all__ = [
    "GOLDEN_SEED_CODEGEN_BACKENDS",
    "GOLDEN_SEED_TARGET_KEYS",
    "GoldenSeedDialectTrajectory",
    "GoldenSeedEquivalenceReport",
    "select_canonical_trainable_params",
    "verify_golden_seed_training_equivalence",
]
