"""Tests for `zero_zoo` packaging metadata, registry lookups, and error algebra."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.verification import IrSemanticContract
from ml_switcheroo_ir import CyclicGraphError
from ml_switcheroo_types import (
    Device,
    DeviceType,
    DType,
    Err,
    Ok,
    PartitionSpec,
    StateParadigm,
    TreeDef,
)

from tests.backends._harness import (
    get_cached_aligned_bundles,
    get_cached_suite,
    get_cached_verified_bundle,
)
from zero_zoo import (
    ALL_DIALECTS,
    ALL_WORKLOADS,
    DialectId,
    UnknownDialectFault,
    UnknownWorkloadFault,
    UpstreamVerificationFault,
    ZeroZooError,
    ZeroZooException,
    ZooDialectWorkload,
    ZooModelSuite,
    ZooWorkloadEntry,
    __all__,
    __version__,
    fold_zero_zoo_error,
    format_zero_zoo_error,
    parse_zoo_seed_u32,
    resolve_dialect_workload,
    resolve_zoo_suite,
    unwrap_or_raise_compiler,
    unwrap_or_raise_ir,
    unwrap_or_raise_zoo,
    validate_zoo_shape,
    verify_golden_seed_training_equivalence,
    verify_zoo_backend,
    verify_zoo_grad,
    verify_zoo_suite_alignment,
    verify_zoo_workload_eager,
    verify_zoo_workload_eager_and_aot,
)
from zero_zoo.mlp import ZeroPyTorchMLP


def test_version_and_packaging_metadata() -> None:
    """Verify `__version__ == '0.2.0'`, Hatch dynamic config, and CI workflow."""
    repo_root = Path(__file__).resolve().parent.parent
    init_text = (repo_root / "src" / "zero_zoo" / "__init__.py").read_text(
        encoding="utf-8"
    )
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")

    assert __version__ == "0.2.0"
    assert "__version__" in __all__
    assert ALL_WORKLOADS == ("mlp", "cnn", "nanogpt", "gemma4", "qwen3")
    assert len(ALL_DIALECTS) == 8
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in (
        pyproject_text
    )
    assert re.findall(r"(?m)^version\s*=", pyproject_text) == []
    patterns = re.findall(r"(?m)^pattern\s*=\s*'([^']+)'$", pyproject_text)
    assert len(patterns) == 1
    assert re.findall(patterns[0], init_text, flags=re.MULTILINE) == [__version__]

    assert (repo_root / "requirements.txt").is_file()
    assert (repo_root / "requirements-dev.txt").is_file()
    assert (repo_root / "requirements-test.txt").is_file()

    ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "tags: [ 'v*' ]" in ci_text
    assert "dist/*-py3-none-any.whl" in ci_text


def test_error_algebra_fold_format_and_unwrappers() -> None:
    """Verify `ZeroZooError` sum type folding, formatting, and boundary exceptions."""
    err_w: ZeroZooError = UnknownWorkloadFault(workload="bad_arch")
    err_d: ZeroZooError = UnknownDialectFault(dialect="bad_dialect")
    upstream = InvariantViolationFault(
        subsystem="zoo.test",
        invariant="non_empty",
        context="synthetic upstream fault",
    )
    err_u: ZeroZooError = UpstreamVerificationFault(
        workload="mlp",
        dialect_or_backend="zero_torch",
        upstream=upstream,
    )

    assert "bad_arch" in format_zero_zoo_error(err_w)
    assert "bad_dialect" in format_zero_zoo_error(err_d)
    assert "[mlp/zero_torch]" in format_zero_zoo_error(err_u)

    tag = fold_zero_zoo_error(
        err_w,
        on_unknown_workload=lambda f: f"W:{f.workload}",
        on_unknown_dialect=lambda f: f"D:{f.dialect}",
        on_upstream=lambda f: f"U:{f.workload}",
    )
    assert tag == "W:bad_arch"

    assert unwrap_or_raise_zoo(Ok(7)) == 7
    assert (
        unwrap_or_raise_compiler(Ok(9), workload="mlp", dialect_or_backend="zero_jax")
        == 9
    )
    assert (
        unwrap_or_raise_ir(Ok(11), workload="mlp", dialect_or_backend="zero_jax") == 11
    )

    with pytest.raises(ZeroZooException) as exc_zoo:
        unwrap_or_raise_zoo(Err(err_d))
    assert exc_zoo.value.domain_error == err_d

    with pytest.raises(ZeroZooException) as exc_comp:
        unwrap_or_raise_compiler(
            Err(upstream),
            workload="mlp",
            dialect_or_backend="zero_torch",
        )
    assert isinstance(exc_comp.value.domain_error, UpstreamVerificationFault)

    ir_err = CyclicGraphError("n0 -> n1 -> n0")
    with pytest.raises(ZeroZooException) as exc_ir:
        unwrap_or_raise_ir(
            Err(ir_err),
            workload="mlp",
            dialect_or_backend="zero_jax",
        )
    assert isinstance(exc_ir.value.domain_error, UpstreamVerificationFault)


def test_tier0_metadata_and_golden_seed_fault_branches() -> None:
    """Verify Tier-0 smart constructors, suite metadata, and Golden-Seed `Err` paths."""
    assert isinstance(parse_zoo_seed_u32(-1, workload="mlp"), Err)
    assert isinstance(resolve_zoo_suite("mlp", seed=-5), Err)
    assert isinstance(validate_zoo_shape((-1, 2), workload="mlp"), Err)

    mlp_suite = get_cached_suite("mlp")
    assert int(mlp_suite.golden_seed) == 17
    assert tuple(mlp_suite.output_shape) == (4, 2)
    assert mlp_suite.default_dtype is DType.float32
    assert mlp_suite.default_device == Device(device_type=DeviceType.CPU, index=0)
    assert isinstance(mlp_suite.default_partition_spec, PartitionSpec)
    assert type(mlp_suite.archive_treedef) is TreeDef
    assert isinstance(mlp_suite.dialects["zero_torch"].state_paradigm, StateParadigm)

    mlp_bundles = get_cached_aligned_bundles("mlp")
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            seed=-1,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            learning_rate=0.0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            trajectory_atol=-1.0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            rtol=-1.0,
            atol=-1.0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            aot_backends=("nonexistent_backend_xyz",),
        ),
        Err,
    )

    suite_no_td = replace(mlp_suite, archive_treedef=None)
    unaligned_ok = verify_golden_seed_training_equivalence(
        suite_no_td,
        steps=2,
        aot_backends=("pure_python",),
    )
    assert isinstance(unaligned_ok, Ok)
    assert type(unaligned_ok.value.archive_treedef) is TreeDef


def test_registry_resolution_and_verification_fault_branches() -> None:
    """Verify `resolve_*` lookups and structured `Err` branches in `_registry.py`."""
    bad_suite = resolve_zoo_suite("unknown_workload")
    assert isinstance(bad_suite, Err)
    assert isinstance(bad_suite.error, UnknownWorkloadFault)

    mlp_suite = get_cached_suite("mlp")
    ok_entry = resolve_dialect_workload(mlp_suite, "zero_torch")
    assert isinstance(ok_entry, Ok)
    assert ok_entry.value.output_layout is not None

    bad_dialect = resolve_dialect_workload(mlp_suite, "unknown_dialect")
    assert isinstance(bad_dialect, Err)
    assert isinstance(bad_dialect.error, UnknownDialectFault)

    impossible_contract = IrSemanticContract(
        workload="mlp",
        min_node_count=999999,
        expected_output_shape=(99, 99),
    )
    torch_entry = mlp_suite.dialects["zero_torch"]
    assert isinstance(torch_entry, ZooDialectWorkload)

    failing_split_contract = replace(
        torch_entry.contract,
        functionalize_module=lambda _m: Err(
            InvariantViolationFault(
                subsystem="test",
                invariant="split_fail",
                context="forced split failure",
            )
        ),
    )
    split_fail_entry = replace(torch_entry, contract=failing_split_contract)
    assert isinstance(verify_zoo_workload_eager(split_fail_entry), Err)

    bad_contract_entry = replace(torch_entry, semantic_contract=impossible_contract)
    assert isinstance(verify_zoo_workload_eager_and_aot(bad_contract_entry), Err)

    nan_pt = ZeroPyTorchMLP()
    nan_pt.eval()
    f_nan = unwrap_or_raise_compiler(
        torch_entry.contract.functionalize_module(nan_pt),
        workload="mlp",
        dialect_or_backend="zero_torch",
    )
    sample_t = torch_entry.sample_inputs[0]
    zero_step_contract = replace(
        torch_entry.contract,
        functionalize_module=lambda _m: Ok(
            replace(
                f_nan,
                pure_forward=lambda _p, _b, _i: Ok((sample_t, {})),
            )
        ),
    )
    zero_step_entry = replace(torch_entry, contract=zero_step_contract)
    assert isinstance(verify_zoo_workload_eager(zero_step_entry), Err)

    broken_dialects_1: dict[DialectId, ZooWorkloadEntry] = dict(mlp_suite.dialects)
    broken_dialects_1["zero_torch"] = bad_contract_entry
    broken_suite_1 = ZooModelSuite(
        workload="mlp",
        semantic_contract=mlp_suite.semantic_contract,
        canonical_archive=mlp_suite.canonical_archive,
        dialects=broken_dialects_1,
    )
    assert isinstance(verify_zoo_suite_alignment(broken_suite_1), Err)
    assert isinstance(verify_golden_seed_training_equivalence(broken_suite_1), Err)

    alt_suite = unwrap_or_raise_zoo(resolve_zoo_suite("mlp", seed=999))
    drifted_dialects: dict[DialectId, ZooWorkloadEntry] = dict(mlp_suite.dialects)
    drifted_dialects["zero_torch"] = alt_suite.dialects["zero_torch"]
    drifted_suite = ZooModelSuite(
        workload="mlp",
        semantic_contract=mlp_suite.semantic_contract,
        canonical_archive=mlp_suite.canonical_archive,
        dialects=drifted_dialects,
    )
    assert isinstance(verify_zoo_suite_alignment(drifted_suite), Err)

    mlp_bundle = get_cached_verified_bundle("mlp", "flax_nnx")
    assert isinstance(verify_zoo_grad(mlp_bundle, rtol=-1.0, atol=-1.0), Err)
    assert isinstance(verify_zoo_backend(mlp_bundle, "nonexistent_backend_xyz"), Err)
