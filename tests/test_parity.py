"""Cross-frontend Tier-0 identity, NumPy parity, 10-step Golden-Seed & 17-repo DAG."""

from __future__ import annotations

from pathlib import Path

import ml_ecosystem_snapshots.catalogs as snapshots_catalogs
import ml_ecosystem_snapshots.compiler_manifests as snapshots_manifests
import ml_ecosystem_snapshots.odl as snapshots_odl
import ml_switcheroo.core.compiler.ir as switcheroo_ir_bridge
import ml_switcheroo.core.ghost as switcheroo_ghost
import ml_switcheroo.frameworks.dialect_contracts as switcheroo_dialect_contracts
import ml_switcheroo_compiler.contracts.frontend_dialect as compiler_frontend_dialect
import ml_switcheroo_compiler.core as compiler_core
import ml_switcheroo_compiler.tree_util as compiler_tree_util
import ml_switcheroo_ir
import ml_switcheroo_ir.schema as ir_schema
import ml_switcheroo_ir.types as ir_types
import numpy as np
import numpy.typing as npt
import pytest
import zero_chex._algebra as chex_algebra
import zero_chex._src.pytypes as chex_pytypes
import zero_flax._algebra as flax_algebra
import zero_grain._types as grain_types
import zero_jax
import zero_jax._algebra as jax_algebra
import zero_jax._device as jax_device
import zero_keras.dtype_policies as keras_dtype_policies
import zero_keras.typeclasses as keras_typeclasses
import zero_mlx as zmx
import zero_mlx._contracts as mlx_contracts
import zero_mlx._types as mlx_types
import zero_mlx.device as mlx_device
import zero_mlx.dtypes as mlx_dtypes
import zero_optax._algebra as optax_algebra
import zero_orbax._algebra as orbax_algebra
import zero_pax._algebra as pax_algebra
import zero_tensorflow as ztf
import zero_tensorflow.contracts as tf_contracts
import zero_torch._algebra as torch_algebra
from ml_switcheroo_compiler.verification import extract_tensor_floats
from ml_switcheroo_types import (
    Device,
    DeviceType,
    DType,
    GhostRef,
    Ok,
    OperationDataModel,
    OpSchema,
    PartitionSpec,
    PyTreeRegistry,
    SeedU32,
    SpatialLayout,
    StateParadigm,
    TreeDef,
    Valid,
    ValidatedShape,
    parse_seed_u32,
    validate_concrete_shape,
)

import zero_zoo
from scripts.check_compliance import audit_ecosystem_zero_json_yaml_and_dag
from tests.backends._harness import get_cached_aligned_bundles, get_cached_suite
from zero_zoo import (
    ALL_COMPILER_BACKENDS,
    ALL_DIALECTS,
    ALL_WORKLOADS,
    GOLDEN_SEED_CODEGEN_BACKENDS,
    unwrap_or_raise_compiler,
    unwrap_or_raise_zoo,
    verify_golden_seed_training_equivalence,
)


def _np_conv2d_same_3x3_4x4(
    x: npt.NDArray[np.float64],
    w: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute reference `numpy` 2-D `3x3` `SAME`-padded convolution on `(B, 4, 4, 1)`.

    Args:
        x: Input `numpy` array of shape `(batch, 4, 4, 1)`.
        w: Convolution filter `numpy` array of shape `(3, 3, 1, 2)`.
        b: Bias `numpy` array of shape `(2,)`.

    Returns:
        Convolved `numpy` array of shape `(batch, 4, 4, 2)`.
    """
    x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    out = np.zeros((x.shape[0], 4, 4, 2), dtype=np.float64)
    for r in range(4):
        for c in range(4):
            patch = x_pad[:, r : r + 3, c : c + 3, :]
            out[:, r, c, :] = np.tensordot(patch, w, axes=([1, 2, 3], [0, 1, 2])) + b
    return out


@pytest.mark.parity
def test_cross_frontend_tier0_type_identity_equivalence() -> None:
    """Verify all 16 ecosystem packages share identical Tier-0 `ml_switcheroo_types`."""
    seed_res = parse_seed_u32(777)
    assert isinstance(seed_res, Ok)
    seed_val: SeedU32 = seed_res.value
    assert int(seed_val) == 777

    shape_res = validate_concrete_shape((4, 2))
    assert isinstance(shape_res, Valid)
    shape_val: ValidatedShape = shape_res.value
    assert tuple(shape_val) == (4, 2)

    tf_compiler_tensor = unwrap_or_raise_compiler(
        tf_contracts.TENSORFLOW_FRONTEND_CONTRACT.tensor_iso.to_target(
            ztf.ones((2, 2))
        ),
        workload="mlp",
        dialect_or_backend="zero_tensorflow",
    )
    mlx_compiler_tensor = unwrap_or_raise_compiler(
        mlx_contracts.ZERO_MLX_DIALECT_CONTRACT.tensor_iso.to_target(zmx.ones((2, 2))),
        workload="mlp",
        dialect_or_backend="zero_mlx",
    )
    optax_dev = optax_algebra.ZERO_OPTAX_DIALECT_CONTRACT.device_codec.encode(
        zero_jax.devices()[0]
    )
    sw_torch_dev = (
        switcheroo_dialect_contracts.TORCH_DIALECT_CONTRACT.device_codec.encode("cpu:0")
    )

    assert all(
        candidate is DType
        for candidate in (
            zero_zoo.DType,
            jax_algebra.DType,
            torch_algebra.DType,
            keras_dtype_policies.DType,
            type(tf_compiler_tensor.dtype),
            mlx_dtypes.Tier0DType,
            flax_algebra.Tier0DType,
            pax_algebra.DType,
            optax_algebra.Tier0DType,
            orbax_algebra.DType,
            chex_pytypes.DType,
            grain_types.DType,
            ml_switcheroo_ir.DType,
            compiler_core.DType,
            switcheroo_ir_bridge.DType,
        )
    )

    assert zero_zoo.DeviceType is DeviceType
    assert all(
        dev_cls is Device
        for dev_cls in (
            zero_zoo.Device,
            jax_device.Tier0Device,
            torch_algebra.Device,
            keras_typeclasses.Tier0Device,
            mlx_device.Tier0Device,
            flax_algebra.Tier0Device,
            pax_algebra.Device,
            orbax_algebra.Device,
            chex_algebra.Tier0Device,
            ir_types.Device,
        )
    )
    assert all(
        issubclass(sub_cls, Device)
        for sub_cls in (
            zero_jax.Device,
            grain_types.CompilerDevice,
            compiler_core.Device,
        )
    )
    assert isinstance(tf_compiler_tensor.device, Device)
    assert isinstance(mlx_compiler_tensor.device, Device)
    assert isinstance(optax_dev, Device)
    assert isinstance(sw_torch_dev, Device)

    pytree_reg: PyTreeRegistry[int] = PyTreeRegistry()
    _, sample_td = pytree_reg.flatten({"leaf": 1})
    _, compiler_td = compiler_tree_util.COMPILER_PYTREE_REGISTRY.flatten({"leaf": 1})
    assert all(
        td_cls is TreeDef
        for td_cls in (
            zero_zoo.TreeDef,
            jax_algebra.TreeDef,
            mlx_types.TreeDef,
            flax_algebra.TreeDef,
            pax_algebra.TreeDef,
            optax_algebra.TreeDef,
            orbax_algebra.TreeDef,
            chex_algebra.TreeDef,
            grain_types.TreeDef,
            type(sample_td),
            type(compiler_td),
        )
    )

    assert all(
        op_cls is OpSchema
        for op_cls in (
            zero_zoo.OpSchema,
            pax_algebra.OpSchema,
            ir_schema.OpSchema,
        )
    )
    for catalog_name in ("aten", "chex", "grain", "optax", "orbax", "onnx"):
        cat_res = snapshots_catalogs.load_op_schema_catalog(catalog_name)
        assert isinstance(cat_res, Ok)
        assert len(cat_res.value) > 0
        assert all(type(schema) is OpSchema for schema in cat_res.value.values())

    assert switcheroo_ghost.GhostRef is GhostRef
    odl_add = snapshots_odl.load_odl_operation("Add")
    assert isinstance(odl_add, Ok)
    assert type(odl_add.value) is OperationDataModel

    assert zero_zoo.SpatialLayout is SpatialLayout
    assert compiler_frontend_dialect.SpatialLayout is SpatialLayout
    assert zero_zoo.StateParadigm is StateParadigm
    assert compiler_frontend_dialect.StateParadigm is StateParadigm
    assert all(
        ps_cls is PartitionSpec
        for ps_cls in (
            zero_zoo.PartitionSpec,
            jax_algebra.PartitionSpec,
            pax_algebra.PartitionSpec,
            ml_switcheroo_ir.PartitionSpec,
        )
    )


@pytest.mark.parity
def test_mlp_8_dialects_match_independent_numpy_reference() -> None:
    """Verify all 8 MLP dialect outputs match independent `numpy` BatchNorm + ReLU."""
    suite = get_cached_suite("mlp")
    bundles = get_cached_aligned_bundles("mlp")
    arch = suite.canonical_archive.to_dict()
    x_t = suite.dialects["flax_nnx"].sample_inputs[0]
    x_np = np.array(extract_tensor_floats(x_t), dtype=np.float64).reshape((4, 2))

    w1 = np.array(arch["w1"], dtype=np.float64).reshape((2, 4))
    b1 = np.array(arch["b1"], dtype=np.float64)
    scale = np.array(arch["bn_scale"], dtype=np.float64)
    bias = np.array(arch["bn_bias"], dtype=np.float64)
    mean = np.array(arch["bn_mean"], dtype=np.float64)
    var = np.array(arch["bn_var"], dtype=np.float64)
    w2 = np.array(arch["w2"], dtype=np.float64).reshape((4, 2))
    b2 = np.array(arch["b2"], dtype=np.float64)

    h = np.matmul(x_np, w1) + b1
    h_bn = (h - mean) / np.sqrt(var + 1e-5) * scale + bias
    ref_out = np.matmul(np.maximum(h_bn, 0.0), w2) + b2

    for dialect in ALL_DIALECTS:
        aot_vals = np.array(
            extract_tensor_floats(bundles[dialect].aot_interpreted_output),
            dtype=np.float64,
        ).reshape((4, 2))
        assert np.allclose(aot_vals, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parity
def test_cnn_8_dialects_match_independent_numpy_reference() -> None:
    """Verify all 8 CNN dialect outputs match independent `numpy` Conv2D + BatchNorm."""
    suite = get_cached_suite("cnn")
    bundles = get_cached_aligned_bundles("cnn")
    arch = suite.canonical_archive.to_dict()
    x_t = suite.dialects["flax_nnx"].sample_inputs[0]
    x_np = np.array(extract_tensor_floats(x_t), dtype=np.float64).reshape((4, 4, 4, 1))

    conv_w = np.array(arch["conv_w"], dtype=np.float64).reshape((3, 3, 1, 2))
    conv_b = np.array(arch["conv_b"], dtype=np.float64)
    scale = np.array(arch["bn_scale"], dtype=np.float64)
    bias = np.array(arch["bn_bias"], dtype=np.float64)
    mean = np.array(arch["bn_mean"], dtype=np.float64)
    var = np.array(arch["bn_var"], dtype=np.float64)
    fc_w = np.array(arch["fc_w"], dtype=np.float64).reshape((32, 2))
    fc_b = np.array(arch["fc_b"], dtype=np.float64)

    conv_out = _np_conv2d_same_3x3_4x4(x_np, conv_w, conv_b)
    bn_out = (conv_out - mean) / np.sqrt(var + 1e-5) * scale + bias
    flat_out = np.maximum(bn_out, 0.0).reshape((4, 32))
    ref_out = np.matmul(flat_out, fc_w) + fc_b

    for dialect in ALL_DIALECTS:
        aot_vals = np.array(
            extract_tensor_floats(bundles[dialect].aot_interpreted_output),
            dtype=np.float64,
        ).reshape((4, 2))
        assert np.allclose(aot_vals, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parity
def test_golden_seed_10_step_training_equivalence_all_5_architectures() -> None:
    """Certify 10-step Golden-Seed training equivalence across all 5 architectures."""
    for workload in ALL_WORKLOADS:
        suite = get_cached_suite(workload)
        bundles = get_cached_aligned_bundles(workload)
        report = unwrap_or_raise_zoo(
            verify_golden_seed_training_equivalence(
                suite,
                aligned_bundles=bundles,
                seed=777,
                steps=10,
                learning_rate=0.05,
            )
        )
        assert report.workload == workload
        assert int(report.seed) == 777
        assert report.steps == 10
        assert type(report.archive_treedef) is TreeDef
        assert report.max_trajectory_abs_diff < 1e-5
        assert report.final_output_alignment.matched is True
        assert (
            tuple(report.lowered_backend_bytes.keys())
            == (GOLDEN_SEED_CODEGEN_BACKENDS[workload])
        )
        assert all(size > 0 for size in report.lowered_backend_bytes.values())

        for dialect in ALL_DIALECTS:
            traj = report.dialect_trajectories[dialect]
            assert len(traj.loss_trajectory) == 10
            assert traj.loss_trajectory[-1] < traj.loss_trajectory[0]
            assert traj.dtype is DType.float32
            assert traj.device == Device(device_type=DeviceType.CPU, index=0)
            assert isinstance(traj.spatial_layout, SpatialLayout)
            assert isinstance(traj.state_paradigm, StateParadigm)
            assert isinstance(traj.partition_spec, PartitionSpec)

        np_rep = report.backend_reports["numpy"]
        assert np_rep.executed_aot is True
        assert np_rep.verdict is not None
        assert np_rep.verdict.matched is True

    mlp_report = unwrap_or_raise_zoo(
        verify_golden_seed_training_equivalence(
            get_cached_suite("mlp"),
            aligned_bundles=get_cached_aligned_bundles("mlp"),
            seed=777,
            steps=10,
        )
    )
    assert tuple(mlp_report.backend_reports.keys()) == ALL_COMPILER_BACKENDS
    assert mlp_report.backend_reports["pure_python"].executed_aot is True


@pytest.mark.parity
def test_ecosystem_zero_json_zero_yaml_and_central_snapshots_store() -> None:
    """Certify 0 data JSON/YAML in non-snapshot repos and central ODL/JSON snapshots."""
    repo_root = Path(__file__).resolve().parent.parent
    workspace_parent = repo_root.parent
    assert audit_ecosystem_zero_json_yaml_and_dag(workspace_parent) == []

    assert len(snapshots_catalogs.list_available_op_catalogs()) == 21
    assert len(snapshots_manifests.list_available_compiler_manifests()) == 16
    odl_ops_dir = snapshots_odl.get_odl_operations_dir()
    assert odl_ops_dir.is_dir()
    assert (snapshots_odl.get_odl_root_dir() / "pending_standards.yaml").is_file()
    assert (snapshots_odl.get_odl_root_dir() / "quarantine.yaml").is_file()
