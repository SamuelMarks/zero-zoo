"""Core declarative model-zoo workload registry and compiler verification delegates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Generic, Literal, Protocol, TypeVar

from ml_switcheroo_compiler.contracts.frontend_dialect import (
    FrontendDialectContract,
    tensor_tree_leaves,
)
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_compiler.verification import (
    BackendVerificationReport,
    EagerIrRunReport,
    GradVerificationReport,
    IrSemanticContract,
    VerifiedGraphBundle,
    run_eager_with_ir_audit,
    trace_and_verify_module,
    verify_cross_dialect_alignment,
    verify_grad_graph,
)
from ml_switcheroo_types import (
    Device,
    DeviceType,
    DType,
    Err,
    Invalid,
    Ok,
    OpSchema,
    PartitionSpec,
    PyTreeRegistry,
    Result,
    SeedU32,
    SpatialLayout,
    StateParadigm,
    TreeDef,
    ValidatedShape,
    parse_seed_u32,
    validate_concrete_shape,
)
from ml_switcheroo_types.pytree import PyTree

from ._backend_aot import lower_and_verify_zoo_backend
from ._errors import (
    UnknownDialectFault,
    UnknownWorkloadFault,
    UpstreamVerificationFault,
    ZeroZooError,
    unwrap_or_raise_compiler,
    unwrap_or_raise_zoo,
)

WorkloadId = Literal["mlp", "cnn", "nanogpt", "gemma4", "qwen3"]
DialectId = Literal[
    "flax_nnx",
    "flax_linen",
    "zero_pax",
    "zero_jax",
    "zero_keras",
    "zero_mlx",
    "zero_torch",
    "zero_tensorflow",
]

ALL_WORKLOADS: tuple[WorkloadId, ...] = (
    "mlp",
    "cnn",
    "nanogpt",
    "gemma4",
    "qwen3",
)

ALL_DIALECTS: tuple[DialectId, ...] = (
    "flax_nnx",
    "flax_linen",
    "zero_pax",
    "zero_jax",
    "zero_keras",
    "zero_mlx",
    "zero_torch",
    "zero_tensorflow",
)

ALL_COMPILER_BACKENDS: tuple[str, ...] = (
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

_ARCHIVE_PYTREE_REGISTRY: PyTreeRegistry[float] = PyTreeRegistry()

_FTensorT = TypeVar("_FTensorT")
_FDTypeT = TypeVar("_FDTypeT")
_FDeviceT = TypeVar("_FDeviceT")
_FModuleT = TypeVar("_FModuleT")
_FRNGT = TypeVar("_FRNGT")


def parse_zoo_seed_u32(
    seed: int,
    *,
    workload: str = "zero_zoo",
) -> Result[ZeroZooError, SeedU32]:
    """Validate `seed` as an unsigned 32-bit Tier-0 `SeedU32` identifier.

    Args:
        seed: Candidate integer PRNG seed.
        workload: Canonical workload label for structured fault reporting.

    Returns:
        `Ok(SeedU32)` when `0 <= seed <= 0xFFFFFFFF` (and `seed` is not `bool`),
        or `Err(UpstreamVerificationFault)` otherwise.
    """
    parsed = parse_seed_u32(seed)
    if isinstance(parsed, Err):
        return Err(
            UpstreamVerificationFault(
                workload=workload,
                dialect_or_backend="tier0_seed",
                upstream=InvariantViolationFault(
                    subsystem="zero_zoo.seed",
                    invariant="uint32_seed",
                    context=parsed.error.reason,
                ),
            )
        )
    return Ok(parsed.value)


def validate_zoo_shape(
    dims: Sequence[int],
    *,
    workload: str = "zero_zoo",
) -> Result[ZeroZooError, ValidatedShape]:
    """Validate `dims` as a concrete non-negative Tier-0 `ValidatedShape`.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        workload: Canonical workload label for structured fault reporting.

    Returns:
        `Ok(ValidatedShape)` when every dimension is a non-bool non-negative `int`,
        or `Err(UpstreamVerificationFault)` otherwise.
    """
    checked = validate_concrete_shape(dims)
    if isinstance(checked, Invalid):
        reasons = "; ".join(err.reason for err in checked.errors.to_tuple())
        return Err(
            UpstreamVerificationFault(
                workload=workload,
                dialect_or_backend="tier0_shape",
                upstream=InvariantViolationFault(
                    subsystem="zero_zoo.shape",
                    invariant="concrete_shape",
                    context=reasons,
                ),
            )
        )
    return Ok(checked.value)


def compute_archive_treedef(archive: FrozenTensorArchive) -> TreeDef:
    """Compute the Tier-0 `TreeDef` structural witness for a `FrozenTensorArchive`.

    Args:
        archive: Seeded `FrozenTensorArchive` weight dictionary wrapper.

    Returns:
        `ml_switcheroo_types.TreeDef` describing the archive dictionary keys.
    """
    nested: Mapping[str, PyTree[float] | None] = {
        key: [float(val) for val in vals] for key, vals in archive.to_dict().items()
    }
    _, treedef = _ARCHIVE_PYTREE_REGISTRY.flatten(nested)
    return treedef


class ZooWorkloadEntry(Protocol):
    """Existential protocol over concrete `ZooDialectWorkload` instances."""

    @property
    def workload(self) -> WorkloadId:
        """Return the canonical workload identifier.

        Returns:
            Workload literal identifier.
        """

    @property
    def dialect(self) -> DialectId:
        """Return the frontend dialect identifier.

        Returns:
            Dialect literal identifier.
        """

    @property
    def sample_inputs(self) -> tuple[SwitcherooTensor, ...]:
        """Return positional sample compiler `Tensor` inputs.

        Returns:
            Tuple of sample input `SwitcherooTensor` instances.
        """

    @property
    def output_layout(self) -> SpatialLayout:
        """Return the spatial layout convention of the primary forward output.

        Returns:
            `SpatialLayout` enum value.
        """

    @property
    def state_paradigm(self) -> StateParadigm:
        """Return the Tier-0 `StateParadigm` governing this frontend module.

        Returns:
            `StateParadigm` enum value from `self.contract`.
        """

    @property
    def semantic_contract(self) -> IrSemanticContract:
        """Return the `IrSemanticContract` governing the traced `ProvenGraph`.

        Returns:
            `IrSemanticContract` instance.
        """

    def run_eager_audit(self) -> Result[ZeroZooError, EagerIrRunReport]:
        """Execute Eager forward inference inside `eager_ir_audit_scope`.

        Returns:
            `Ok(EagerIrRunReport)` or `Err(ZeroZooError)`.
        """

    def trace_and_verify(
        self,
        *,
        rtol: float = 1e-4,
        atol: float = 1e-4,
    ) -> Result[ZeroZooError, VerifiedGraphBundle]:
        """Run Eager audit, AoT tracing, IR grounding/topology checks, and parity.

        Args:
            rtol: Relative floating-point tolerance.
            atol: Absolute floating-point tolerance.

        Returns:
            `Ok(VerifiedGraphBundle)` or `Err(ZeroZooError)`.
        """


@dataclass(frozen=True)
class ZooDialectWorkload(Generic[_FTensorT, _FDTypeT, _FDeviceT, _FModuleT, _FRNGT]):
    """Typed pairing of a `FrontendDialectContract`, initialized module, and inputs.

    Attributes:
        workload: Canonical zoo workload identifier.
        dialect: Frontend dialect identifier.
        contract: Algebraic `FrontendDialectContract` witness for `module`.
        module: Initialized and archive-hydrated frontend model instance.
        sample_inputs: Positional sample compiler `Tensor` inputs.
        output_layout: Spatial layout convention of the primary output tensor.
        semantic_contract: Topological and architectural `IrSemanticContract`.
    """

    workload: WorkloadId
    dialect: DialectId
    contract: FrontendDialectContract[_FTensorT, _FDTypeT, _FDeviceT, _FModuleT, _FRNGT]
    module: _FModuleT
    sample_inputs: tuple[SwitcherooTensor, ...]
    output_layout: SpatialLayout
    semantic_contract: IrSemanticContract

    @property
    def state_paradigm(self) -> StateParadigm:
        """Return the Tier-0 `StateParadigm` governing `self.contract`.

        Returns:
            `StateParadigm` enum value (`OO_MUTABLE`, `PURE_PYTREE`, or `TREE_MODULE`).
        """
        return self.contract.state_paradigm

    def run_eager_audit(self) -> Result[ZeroZooError, EagerIrRunReport]:
        """Execute Eager forward pass through `ml-switcheroo-compiler` with IR audit.

        Returns:
            `Ok(EagerIrRunReport)` stamped with `self.dialect`, or `Err(ZeroZooError)`.
        """
        split_res = self.contract.functionalize_module(self.module)
        if isinstance(split_res, Err):
            return Err(
                UpstreamVerificationFault(
                    workload=self.workload,
                    dialect_or_backend=self.dialect,
                    upstream=split_res.error,
                )
            )
        f_mod = split_res.value

        def _forward_eager(*in_args: SwitcherooTensor) -> SwitcherooTensor:
            """Evaluate `f_mod.pure_forward` and extract the primary output tensor.

            Args:
                *in_args: Positional compiler `Tensor` inputs.

            Returns:
                Primary output `SwitcherooTensor`.
            """
            out_tree, _ = unwrap_or_raise_compiler(
                f_mod.pure_forward(
                    f_mod.trainable_params,
                    f_mod.non_trainable_buffers,
                    tuple(in_args),
                ),
                workload=self.workload,
                dialect_or_backend=self.dialect,
            )
            return tensor_tree_leaves(out_tree)[0]

        rep_res = run_eager_with_ir_audit(
            _forward_eager,
            self.sample_inputs,
            dialect=self.dialect,
            workload=self.workload,
            require_ir_steps=True,
            contract=self.semantic_contract,
        )
        if isinstance(rep_res, Err):
            return Err(
                UpstreamVerificationFault(
                    workload=self.workload,
                    dialect_or_backend=self.dialect,
                    upstream=rep_res.error,
                )
            )
        return Ok(rep_res.value)

    def trace_and_verify(
        self,
        *,
        rtol: float = 1e-4,
        atol: float = 1e-4,
    ) -> Result[ZeroZooError, VerifiedGraphBundle]:
        """Trace `self.module` AoT via `self.contract` and verify IR grounding & parity.

        Args:
            rtol: Relative floating-point tolerance.
            atol: Absolute floating-point tolerance.

        Returns:
            `Ok(VerifiedGraphBundle)` stamped with `self.dialect` and layout,
            or `Err(ZeroZooError)`.
        """
        bundle_res = trace_and_verify_module(
            self.contract,
            self.module,
            self.sample_inputs,
            workload_name=self.workload,
            semantic_contract=self.semantic_contract,
            require_eager_ir_steps=True,
            rtol=rtol,
            atol=atol,
        )
        if isinstance(bundle_res, Err):
            return Err(
                UpstreamVerificationFault(
                    workload=self.workload,
                    dialect_or_backend=self.dialect,
                    upstream=bundle_res.error,
                )
            )
        return Ok(
            replace(
                bundle_res.value,
                dialect=self.dialect,
                spatial_layout=self.output_layout,
            )
        )


@dataclass(frozen=True)
class ZooModelSuite:
    """Complete 8-dialect model suite for one canonical architecture workload.

    Attributes:
        workload: Canonical zoo workload identifier.
        semantic_contract: Shared `IrSemanticContract` for `workload`.
        canonical_archive: Seeded `FrozenTensorArchive` shared across all 8 dialects.
        dialects: Mapping from each `DialectId` to its `ZooWorkloadEntry`.
        golden_seed: Validated Tier-0 `SeedU32` witness for `canonical_archive`.
        output_shape: Validated Tier-0 `ValidatedShape` of the primary output tensor.
        default_dtype: Canonical Tier-0 `DType` (`DType.float32`) for parameters.
        default_device: Canonical Tier-0 `Device` (`cpu:0`) witness.
        default_partition_spec: Canonical data-parallel Tier-0 `PartitionSpec`.
        archive_treedef: Optional Tier-0 `TreeDef` witness for `canonical_archive`.
    """

    workload: WorkloadId
    semantic_contract: IrSemanticContract
    canonical_archive: FrozenTensorArchive
    dialects: Mapping[DialectId, ZooWorkloadEntry]
    golden_seed: SeedU32 = field(
        default_factory=lambda: unwrap_or_raise_zoo(parse_zoo_seed_u32(42))
    )
    output_shape: ValidatedShape = field(
        default_factory=lambda: unwrap_or_raise_zoo(validate_zoo_shape((1,)))
    )
    default_dtype: DType = DType.float32
    default_device: Device = field(
        default_factory=lambda: Device(device_type=DeviceType.CPU, index=0)
    )
    default_partition_spec: PartitionSpec = field(
        default_factory=lambda: PartitionSpec(axes=("data", None))
    )
    archive_treedef: TreeDef | None = None


def _attach_tier0_suite_metadata(
    suite: ZooModelSuite,
    seed_u32: SeedU32,
) -> ZooModelSuite:
    """Stamp `suite` with validated Tier-0 shape, sharding, and `TreeDef` witnesses.

    Args:
        suite: Base constructed 8-dialect `ZooModelSuite`.
        seed_u32: Validated Tier-0 `SeedU32` witness.

    Returns:
        Enriched `ZooModelSuite` carrying Tier-0 witnesses.
    """
    raw_shape = suite.semantic_contract.expected_output_shape or (1,)
    valid_shape = unwrap_or_raise_zoo(
        validate_zoo_shape(raw_shape, workload=suite.workload)
    )
    pspec = PartitionSpec(axes=("data",) + (None,) * max(0, len(valid_shape) - 1))
    return replace(
        suite,
        golden_seed=seed_u32,
        output_shape=valid_shape,
        default_dtype=DType.float32,
        default_device=Device(device_type=DeviceType.CPU, index=0),
        default_partition_spec=pspec,
        archive_treedef=compute_archive_treedef(suite.canonical_archive),
    )


def resolve_zoo_suite(
    workload: str,
    *,
    seed: int = 42,
) -> Result[ZeroZooError, ZooModelSuite]:
    """Look up and construct the 8-dialect `ZooModelSuite` for `workload`.

    Args:
        workload: Workload name (`'mlp'`, `'cnn'`, `'nanogpt'`, `'gemma4'`, `'qwen3'`).
        seed: Deterministic integer PRNG seed validated via `parse_seed_u32`.

    Returns:
        `Ok(ZooModelSuite)` or `Err(ZeroZooError)`.
    """
    from .cnn import build_cnn_suite
    from .gemma import build_gemma4_suite
    from .mlp import build_mlp_suite
    from .nanogpt import build_nanogpt_suite
    from .qwen import build_qwen3_suite

    seed_res = parse_zoo_seed_u32(seed, workload=workload)
    if isinstance(seed_res, Err):
        return seed_res
    seed_int = int(seed_res.value)

    if workload == "mlp":
        return Ok(
            _attach_tier0_suite_metadata(build_mlp_suite(seed=seed_int), seed_res.value)
        )
    if workload == "cnn":
        return Ok(
            _attach_tier0_suite_metadata(build_cnn_suite(seed=seed_int), seed_res.value)
        )
    if workload == "nanogpt":
        return Ok(
            _attach_tier0_suite_metadata(
                build_nanogpt_suite(seed=seed_int), seed_res.value
            )
        )
    if workload == "gemma4":
        return Ok(
            _attach_tier0_suite_metadata(
                build_gemma4_suite(seed=seed_int), seed_res.value
            )
        )
    if workload == "qwen3":
        return Ok(
            _attach_tier0_suite_metadata(
                build_qwen3_suite(seed=seed_int), seed_res.value
            )
        )
    return Err(UnknownWorkloadFault(workload=workload))


def build_zoo_suite(workload: WorkloadId, *, seed: int = 42) -> ZooModelSuite:
    """Construct the 8-dialect `ZooModelSuite` for a validated `WorkloadId`.

    Args:
        workload: Canonical `WorkloadId` literal.
        seed: Deterministic integer PRNG seed.

    Returns:
        Constructed `ZooModelSuite` instance.
    """
    return unwrap_or_raise_zoo(resolve_zoo_suite(workload, seed=seed))


def resolve_dialect_workload(
    suite: ZooModelSuite,
    dialect: str,
) -> Result[ZeroZooError, ZooWorkloadEntry]:
    """Look up a `ZooWorkloadEntry` by `dialect` name from `suite`.

    Args:
        suite: Constructed 8-dialect `ZooModelSuite`.
        dialect: Candidate frontend dialect identifier string.

    Returns:
        `Ok(ZooWorkloadEntry)` or `Err(UnknownDialectFault)`.
    """
    for known in ALL_DIALECTS:
        if dialect == known:
            return Ok(suite.dialects[known])
    return Err(UnknownDialectFault(dialect=dialect))


def verify_zoo_workload_eager(
    entry: ZooWorkloadEntry,
) -> Result[ZeroZooError, EagerIrRunReport]:
    """Verify Eager-mode `ml-switcheroo-ir` routing and output finiteness for `entry`.

    Args:
        entry: Single dialect workload entry.

    Returns:
        `Ok(EagerIrRunReport)` or `Err(ZeroZooError)`.
    """
    return entry.run_eager_audit()


def verify_zoo_workload_eager_and_aot(
    entry: ZooWorkloadEntry,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooError, VerifiedGraphBundle]:
    """Verify both Eager IR routing and AoT `ProvenGraph[FullyVerifiedPhase]` parity.

    Args:
        entry: Single dialect workload entry.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.

    Returns:
        `Ok(VerifiedGraphBundle)` or `Err(ZeroZooError)`.
    """
    return entry.trace_and_verify(rtol=rtol, atol=atol)


def verify_zoo_suite_alignment(
    suite: ZooModelSuite,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooError, dict[DialectId, VerifiedGraphBundle]]:
    """Verify Eager+AoT IR sanity and 8-way cross-dialect float alignment for `suite`.

    Args:
        suite: 8-dialect `ZooModelSuite` under audit.
        rtol: Relative floating-point tolerance across all 8 dialects.
        atol: Absolute floating-point tolerance across all 8 dialects.

    Returns:
        `Ok(dict[DialectId, VerifiedGraphBundle])` when all 8 dialects prove and align,
        or `Err(ZeroZooError)`.
    """
    bundles: dict[DialectId, VerifiedGraphBundle] = {}
    layouts: dict[str, SpatialLayout] = {}
    for dialect in ALL_DIALECTS:
        entry = suite.dialects[dialect]
        b_res = verify_zoo_workload_eager_and_aot(entry, rtol=rtol, atol=atol)
        if isinstance(b_res, Err):
            return b_res
        bundles[dialect] = b_res.value
        layouts[dialect] = entry.output_layout

    align_res = verify_cross_dialect_alignment(
        list(bundles.values()),
        layouts=layouts,
        rtol=rtol,
        atol=atol,
    )
    if isinstance(align_res, Err):
        return Err(
            UpstreamVerificationFault(
                workload=suite.workload,
                dialect_or_backend="cross_dialect",
                upstream=align_res.error,
            )
        )
    return Ok(bundles)


def verify_zoo_grad(
    bundle: VerifiedGraphBundle,
    *,
    eps: float = 1e-3,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> Result[ZeroZooError, GradVerificationReport]:
    """Differentiate `bundle` via `grad_proven` and check grounding + central FD parity.

    Args:
        bundle: Certified forward `VerifiedGraphBundle`.
        eps: Central finite-difference perturbation step.
        rtol: Relative gradient tolerance.
        atol: Absolute gradient tolerance.

    Returns:
        `Ok(GradVerificationReport)` or `Err(ZeroZooError)`.
    """
    grad_res = verify_grad_graph(bundle, eps=eps, rtol=rtol, atol=atol)
    if isinstance(grad_res, Err):
        return Err(
            UpstreamVerificationFault(
                workload=bundle.workload,
                dialect_or_backend=bundle.dialect,
                upstream=grad_res.error,
            )
        )
    return Ok(grad_res.value)


def verify_zoo_backend(
    bundle: VerifiedGraphBundle,
    backend: str,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> Result[ZeroZooError, BackendVerificationReport]:
    """Lower `bundle` to `backend`, validate edge payloads, and run AOT when available.

    Args:
        bundle: Certified `VerifiedGraphBundle` to lower.
        backend: Target compiler backend identifier (one of the 23 registered targets).
        rtol: Relative floating-point tolerance for native AOT execution.
        atol: Absolute floating-point tolerance for native AOT execution.

    Returns:
        `Ok(BackendVerificationReport)` or `Err(ZeroZooError)`.
    """
    rep_res = lower_and_verify_zoo_backend(bundle, backend, rtol=rtol, atol=atol)
    if isinstance(rep_res, Err):
        return Err(
            UpstreamVerificationFault(
                workload=bundle.workload,
                dialect_or_backend=backend,
                upstream=rep_res.error,
            )
        )
    return Ok(rep_res.value)


__all__ = [
    "ALL_COMPILER_BACKENDS",
    "ALL_DIALECTS",
    "ALL_WORKLOADS",
    "Device",
    "DeviceType",
    "DType",
    "DialectId",
    "OpSchema",
    "PartitionSpec",
    "SeedU32",
    "SpatialLayout",
    "StateParadigm",
    "TreeDef",
    "ValidatedShape",
    "WorkloadId",
    "ZooDialectWorkload",
    "ZooModelSuite",
    "ZooWorkloadEntry",
    "build_zoo_suite",
    "compute_archive_treedef",
    "parse_seed_u32",
    "parse_zoo_seed_u32",
    "resolve_dialect_workload",
    "resolve_zoo_suite",
    "validate_concrete_shape",
    "validate_zoo_shape",
    "verify_zoo_backend",
    "verify_zoo_grad",
    "verify_zoo_suite_alignment",
    "verify_zoo_workload_eager",
    "verify_zoo_workload_eager_and_aot",
]
