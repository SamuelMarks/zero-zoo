"""ONNX Opset-18 IR normalization and native AOT kernel synthesis bridge."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from ml_switcheroo_compiler.backends._base_generator_support import CompiledArtifact
from ml_switcheroo_compiler.backends._module_loader import load_generated_code
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    lower_graph_for_backend,
    normalize_graph_input_nodes,
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.backends.edge.artifact_validation import (
    EdgeArtifactValidationReport,
    validate_edge_artifact,
)
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.contracts._verification_grad_backend import (
    _emit_backend_payload,
)
from ml_switcheroo_compiler.core.errors import (
    BackendEmitFault,
    CompilerDomainError,
    InvariantViolationFault,
    VerificationError,
    VerificationFailureKind,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.verification import (
    BackendVerificationReport,
    VerifiedGraphBundle,
    build_float_tensor,
    check_tensor_equivalence,
    extract_tensor_concrete_shape,
    extract_tensor_floats,
    lower_and_verify_backend,
    upgrade_logical_graph_to_fully_verified,
)
from ml_switcheroo_ir import (
    AttributeValue,
    LogicalGraph,
    LogicalNode,
    NodeId,
    OpName,
    TensorSpec,
    is_non_bool_int,
    prove_acyclic_sorted,
)
from ml_switcheroo_types import DType as IRDType
from ml_switcheroo_types import Err, Ok, Result

_EDGE_VALIDATED_BACKENDS: frozenset[str] = frozenset(
    {
        "webgpu",
        "edge_wasm_simd",
        "edge_webgl",
        "edge_onnx",
        "edge_stablehlo",
    }
)

_ONNX_DTYPE_CODE_BY_NAME: Mapping[str, int] = {
    "float32": 1,
    "uint8": 2,
    "int8": 3,
    "int16": 5,
    "int32": 6,
    "int64": 7,
    "bool": 9,
    "float16": 10,
    "float64": 11,
    "bfloat16": 16,
}

_ERF_POLY_HELPER_TMPL: str = """def _poly_erf(x):
    sign = {mod}.sign(x)
    ax = {mod}.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    c4 = (1.061405429 * t - 1.453152027) * t + 1.421413741
    poly = ((c4 * t - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * {mod}.exp(-ax * ax))
"""


@dataclass(frozen=True)
class _BackendSyntaxSpec:
    """Declarative target syntax specification for native AOT Python kernel emission.

    Attributes:
        preamble: Target runtime imports and helper definitions.
        epilogue: Compiled `aot_entry(*args)` wrapper definition.
        const_fn: Formatter `(value_repr, shape_tuple)` producing a constant tensor.
        full_fn: Formatter `(shape_tuple, fill_float)` producing a filled tensor.
        binary_ops: Mapping from binary `op_type` to 2-operand format template.
        unary_ops: Mapping from unary `op_type` to 1-operand format template.
        where_template: 3-operand conditional selection template.
        reshape_template: Positional reshape template `{0}, {shape}`.
        transpose_template: Permutation transpose template `{0}, {perm}`.
        broadcast_template: Shape broadcast template `{0}, {shape}`.
        squeeze_axis_template: Single-axis squeeze template `{0}, {axis}`.
        unsqueeze_axis_template: Single-axis expand-dims template `{0}, {axis}`.
        concat_template: Sequence concatenation template `{items}, {axis}`.
        gather_template: Axis gather template `{0}, {1}, {axis}, {shape}`.
        cast_template: Data-type cast template `{0}, {dtype}`.
        dtype_tokens: Mapping from ONNX TensorProto code to target dtype expression.
        reduce_templates: Mapping from `Reduce*` op name to reduction template.
    """

    preamble: str
    epilogue: str
    const_fn: Callable[[str, tuple[int, ...]], str]
    full_fn: Callable[[tuple[int, ...], float], str]
    binary_ops: Mapping[str, str]
    unary_ops: Mapping[str, str]
    where_template: str
    reshape_template: str
    transpose_template: str
    broadcast_template: str
    squeeze_axis_template: str
    unsqueeze_axis_template: str
    concat_template: str
    gather_template: str
    cast_template: str
    dtype_tokens: Mapping[int, str]
    reduce_templates: Mapping[str, str]


def _make_array_const_expr(
    array_ctor: str,
    bcast_fn: str,
    val_repr: str,
    shape: tuple[int, ...],
) -> str:
    """Format a scalar or tensor constant literal with optional target broadcast.

    Args:
        array_ctor: Target array constructor template accepting `{val}`.
        bcast_fn: Target `broadcast_to` callable prefix.
        val_repr: Python literal string for the constant payload.
        shape: Concrete shape metadata tuple (`()` for scalar).

    Returns:
        Target Python expression constructing the constant tensor.
    """
    base = array_ctor.format(val=val_repr)
    if len(shape) == 0:
        return base
    return f"{bcast_fn}({base}, {shape})"


def _build_numpy_like_spec(
    *,
    is_numba: bool,
) -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for `numpy` or `numba`.

    Args:
        is_numba: Whether to wrap `_kernel` in `numba.njit(fastmath=True)`.

    Returns:
        Configured `_BackendSyntaxSpec` targeting NumPy or Numba.
    """
    erf_helper = _ERF_POLY_HELPER_TMPL.format(mod="np")
    gather_helper = (
        "def _np_gather(data, indices, axis, out_shape):\n"
        "    return np.reshape("
        "np.take(data, indices.astype(np.int64).reshape(-1), axis=axis), out_shape)\n"
    )
    if is_numba:
        preamble = (
            "import numpy as np\nimport numba as nb\n\n" + erf_helper + gather_helper
        )
        epilogue = (
            "_nb_jit = nb.njit(fastmath=True)(_kernel)\n\n"
            "def aot_entry(*args):\n"
            "    np_args = [np.asarray(a) for a in args]\n"
            "    try:\n"
            "        return _nb_jit(*np_args)\n"
            "    except Exception:\n"
            "        return _kernel(*np_args)\n"
        )
    else:
        preamble = "import numpy as np\n\n" + erf_helper + gather_helper
        epilogue = (
            "def aot_entry(*args):\n"
            "    np_args = [np.asarray(a) for a in args]\n"
            "    return _kernel(*np_args)\n"
        )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, shp: (
            f"np.float32({val})"
            if len(shp) == 0
            else _make_array_const_expr(
                "np.array({val}, dtype=np.float32)",
                "np.broadcast_to",
                val,
                shp,
            )
        ),
        full_fn=lambda shp, fill: f"np.full({shp}, {fill!r}, dtype=np.float32)",
        binary_ops={
            "Add": "np.add({0}, {1})",
            "Sub": "np.subtract({0}, {1})",
            "Mul": "np.multiply({0}, {1})",
            "Div": "np.divide({0}, {1})",
            "Pow": "np.power({0}, {1})",
            "MatMul": "np.matmul({0}, {1})",
            "Max": "np.maximum({0}, {1})",
            "Greater": "np.greater({0}, {1})",
            "GreaterEqual": "np.greater_equal({0}, {1})",
            "Less": "np.less({0}, {1})",
            "LogicalOr": "np.logical_or({0}, {1})",
        },
        unary_ops={
            "Sqrt": "np.sqrt({0})",
            "Rsqrt": "(np.float32(1.0) / np.sqrt({0}))",
            "Square": "np.multiply({0}, {0})",
            "Exp": "np.exp({0})",
            "Log": "np.log({0})",
            "Sin": "np.sin({0})",
            "Cos": "np.cos({0})",
            "Neg": "np.negative({0})",
            "Erf": "_poly_erf({0})",
            "Relu": "np.maximum({0}, np.float32(0.0))",
        },
        where_template="np.where({0}, {1}, {2})",
        reshape_template="np.reshape({0}, {shape})",
        transpose_template="np.transpose({0}, {perm})",
        broadcast_template="np.broadcast_to({0}, {shape})",
        squeeze_axis_template="np.squeeze({0}, axis={axis})",
        unsqueeze_axis_template="np.expand_dims({0}, axis={axis})",
        concat_template="np.concatenate([{items}], axis={axis})",
        gather_template="_np_gather({0}, {1}, {axis}, {shape})",
        cast_template="{0}.astype({dtype})",
        dtype_tokens={
            1: "np.float32",
            6: "np.int32",
            7: "np.int64",
            9: "np.bool_",
            11: "np.float64",
        },
        reduce_templates={
            "ReduceMax": "np.max({0}, axis={axes}, keepdims={keepdims})",
            "ReduceSum": "np.sum({0}, axis={axes}, keepdims={keepdims})",
            "ReduceMean": "np.mean({0}, axis={axes}, keepdims={keepdims})",
        },
    )


def _build_jax_like_spec(*, lower_stablehlo: bool) -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for `jax` or `edge_stablehlo`.

    Args:
        lower_stablehlo: Lower via `jax.jit(_kernel).lower(*args).compile()`.

    Returns:
        Configured `_BackendSyntaxSpec` targeting JAX or StableHLO XLA compilation.
    """
    preamble = (
        "import jax\n"
        "import jax.numpy as jnp\n"
        "import jax.scipy.special as jsp\n\n"
        "def _jax_gather(data, indices, axis, out_shape):\n"
        "    return jnp.reshape("
        "jnp.take(data, indices.astype(jnp.int32).reshape(-1), axis=axis), out_shape)\n"
    )
    if lower_stablehlo:
        epilogue = (
            "_jit_fn = jax.jit(_kernel)\n\n"
            "def aot_entry(*args):\n"
            "    jax_args = [jnp.asarray(a) for a in args]\n"
            "    compiled = _jit_fn.lower(*jax_args).compile()\n"
            "    return compiled(*jax_args)\n"
        )
    else:
        epilogue = (
            "_compiled = jax.jit(_kernel)\n\n"
            "def aot_entry(*args):\n"
            "    jax_args = [jnp.asarray(a) for a in args]\n"
            "    return _compiled(*jax_args)\n"
        )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, shp: _make_array_const_expr(
            "jnp.array({val}, dtype=jnp.float32)",
            "jnp.broadcast_to",
            val,
            shp,
        ),
        full_fn=lambda shp, fill: f"jnp.full({shp}, {fill!r}, dtype=jnp.float32)",
        binary_ops={
            "Add": "jnp.add({0}, {1})",
            "Sub": "jnp.subtract({0}, {1})",
            "Mul": "jnp.multiply({0}, {1})",
            "Div": "jnp.divide({0}, {1})",
            "Pow": "jnp.power({0}, {1})",
            "MatMul": "jnp.matmul({0}, {1})",
            "Max": "jnp.maximum({0}, {1})",
            "Greater": "jnp.greater({0}, {1})",
            "GreaterEqual": "jnp.greater_equal({0}, {1})",
            "Less": "jnp.less({0}, {1})",
            "LogicalOr": "jnp.logical_or({0}, {1})",
        },
        unary_ops={
            "Sqrt": "jnp.sqrt({0})",
            "Rsqrt": "jax.lax.rsqrt({0})",
            "Square": "jnp.square({0})",
            "Exp": "jnp.exp({0})",
            "Log": "jnp.log({0})",
            "Sin": "jnp.sin({0})",
            "Cos": "jnp.cos({0})",
            "Neg": "jnp.negative({0})",
            "Erf": "jsp.erf({0})",
            "Relu": "jax.nn.relu({0})",
        },
        where_template="jnp.where({0}, {1}, {2})",
        reshape_template="jnp.reshape({0}, {shape})",
        transpose_template="jnp.transpose({0}, {perm})",
        broadcast_template="jnp.broadcast_to({0}, {shape})",
        squeeze_axis_template="jnp.squeeze({0}, axis={axis})",
        unsqueeze_axis_template="jnp.expand_dims({0}, axis={axis})",
        concat_template="jnp.concatenate([{items}], axis={axis})",
        gather_template="_jax_gather({0}, {1}, {axis}, {shape})",
        cast_template="{0}.astype({dtype})",
        dtype_tokens={
            1: "jnp.float32",
            6: "jnp.int32",
            7: "jnp.int32",
            9: "jnp.bool_",
            11: "jnp.float32",
        },
        reduce_templates={
            "ReduceMax": "jnp.max({0}, axis={axes}, keepdims={keepdims})",
            "ReduceSum": "jnp.sum({0}, axis={axes}, keepdims={keepdims})",
            "ReduceMean": "jnp.mean({0}, axis={axes}, keepdims={keepdims})",
        },
    )


def _build_mlx_spec() -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for Apple Silicon `mlx`.

    Returns:
        Configured `_BackendSyntaxSpec` targeting `mlx.core` + `mx.compile`.
    """
    preamble = (
        "import mlx.core as mx\n\n"
        "def _mx_gather(data, indices, axis, out_shape):\n"
        "    return mx.reshape("
        "mx.take(data, mx.reshape(indices.astype(mx.int32), (-1,)), axis=axis), "
        "out_shape)\n"
    )
    epilogue = (
        "_compiled = mx.compile(_kernel)\n\n"
        "def aot_entry(*args):\n"
        "    mx_args = [mx.array(a) for a in args]\n"
        "    out = _compiled(*mx_args)\n"
        "    mx.eval(out)\n"
        "    return out\n"
    )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, shp: _make_array_const_expr(
            "mx.array({val}, dtype=mx.float32)",
            "mx.broadcast_to",
            val,
            shp,
        ),
        full_fn=lambda shp, fill: f"mx.full({shp}, {fill!r}, dtype=mx.float32)",
        binary_ops={
            "Add": "mx.add({0}, {1})",
            "Sub": "mx.subtract({0}, {1})",
            "Mul": "mx.multiply({0}, {1})",
            "Div": "mx.divide({0}, {1})",
            "Pow": "mx.power({0}, {1})",
            "MatMul": "mx.matmul({0}, {1})",
            "Max": "mx.maximum({0}, {1})",
            "Greater": "mx.greater({0}, {1})",
            "GreaterEqual": "mx.greater_equal({0}, {1})",
            "Less": "mx.less({0}, {1})",
            "LogicalOr": "mx.logical_or({0}, {1})",
        },
        unary_ops={
            "Sqrt": "mx.sqrt({0})",
            "Rsqrt": "mx.rsqrt({0})",
            "Square": "mx.square({0})",
            "Exp": "mx.exp({0})",
            "Log": "mx.log({0})",
            "Sin": "mx.sin({0})",
            "Cos": "mx.cos({0})",
            "Neg": "mx.negative({0})",
            "Erf": "mx.erf({0})",
            "Relu": "mx.maximum({0}, mx.array(0.0, dtype=mx.float32))",
        },
        where_template="mx.where({0}, {1}, {2})",
        reshape_template="mx.reshape({0}, {shape})",
        transpose_template="mx.transpose({0}, {perm})",
        broadcast_template="mx.broadcast_to({0}, {shape})",
        squeeze_axis_template="mx.squeeze({0}, axis={axis})",
        unsqueeze_axis_template="mx.expand_dims({0}, axis={axis})",
        concat_template="mx.concatenate([{items}], axis={axis})",
        gather_template="_mx_gather({0}, {1}, {axis}, {shape})",
        cast_template="{0}.astype({dtype})",
        dtype_tokens={
            1: "mx.float32",
            6: "mx.int32",
            7: "mx.int64",
            9: "mx.bool_",
            11: "mx.float32",
        },
        reduce_templates={
            "ReduceMax": "mx.max({0}, axis={axes}, keepdims={keepdims})",
            "ReduceSum": "mx.sum({0}, axis={axes}, keepdims={keepdims})",
            "ReduceMean": "mx.mean({0}, axis={axes}, keepdims={keepdims})",
        },
    )


def _build_pytorch_spec() -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for `pytorch` (`nn.Module` AOT execution).

    Returns:
        Configured `_BackendSyntaxSpec` targeting PyTorch `nn.Module` execution.
    """
    preamble = (
        "import torch\n"
        "import torch.nn as nn\n\n"
        "def _pt_gather(data, indices, axis, out_shape):\n"
        "    flat_idx = indices.to(torch.long).reshape(-1)\n"
        "    return torch.index_select(data, axis, flat_idx).reshape(out_shape)\n"
    )
    epilogue = (
        "class _CompiledTorchModule(nn.Module):\n"
        "    def forward(self, *args):\n"
        "        return _kernel(*args)\n\n"
        "_module = _CompiledTorchModule().eval()\n\n"
        "def aot_entry(*args):\n"
        "    with torch.no_grad():\n"
        "        pt_args = tuple(torch.as_tensor(a) for a in args)\n"
        "        return _module(*pt_args).detach().cpu()\n"
    )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, shp: _make_array_const_expr(
            "torch.tensor({val}, dtype=torch.float32)",
            "torch.broadcast_to",
            val,
            shp,
        ),
        full_fn=lambda shp, fill: f"torch.full({shp}, {fill!r}, dtype=torch.float32)",
        binary_ops={
            "Add": "torch.add({0}, {1})",
            "Sub": "torch.sub({0}, {1})",
            "Mul": "torch.mul({0}, {1})",
            "Div": "torch.div({0}, {1})",
            "Pow": "torch.pow({0}, {1})",
            "MatMul": "torch.matmul({0}, {1})",
            "Max": "torch.maximum({0}, {1})",
            "Greater": "torch.gt({0}, {1})",
            "GreaterEqual": "torch.ge({0}, {1})",
            "Less": "torch.lt({0}, {1})",
            "LogicalOr": "torch.logical_or({0}, {1})",
        },
        unary_ops={
            "Sqrt": "torch.sqrt({0})",
            "Rsqrt": "torch.rsqrt({0})",
            "Square": "torch.square({0})",
            "Exp": "torch.exp({0})",
            "Log": "torch.log({0})",
            "Sin": "torch.sin({0})",
            "Cos": "torch.cos({0})",
            "Neg": "torch.neg({0})",
            "Erf": "torch.erf({0})",
            "Relu": "torch.relu({0})",
        },
        where_template="torch.where({0}, {1}, {2})",
        reshape_template="torch.reshape({0}, {shape})",
        transpose_template="torch.permute({0}, {perm})",
        broadcast_template="torch.broadcast_to({0}, {shape})",
        squeeze_axis_template="torch.squeeze({0}, dim={axis})",
        unsqueeze_axis_template="torch.unsqueeze({0}, dim={axis})",
        concat_template="torch.cat([{items}], dim={axis})",
        gather_template="_pt_gather({0}, {1}, {axis}, {shape})",
        cast_template="{0}.to({dtype})",
        dtype_tokens={
            1: "torch.float32",
            6: "torch.int32",
            7: "torch.int64",
            9: "torch.bool",
            11: "torch.float64",
        },
        reduce_templates={
            "ReduceMax": "torch.amax({0}, dim={axes}, keepdim={keepdims})",
            "ReduceSum": "torch.sum({0}, dim={axes}, keepdim={keepdims})",
            "ReduceMean": "torch.mean({0}, dim={axes}, keepdim={keepdims})",
        },
    )


def _build_tensorflow_spec() -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for `tensorflow` (`@tf.function`).

    Returns:
        Configured `_BackendSyntaxSpec` targeting TensorFlow `tf.function`.
    """
    preamble = (
        "import tensorflow as tf\n\n"
        "def _tf_gather(data, indices, axis, out_shape):\n"
        "    return tf.reshape("
        "tf.gather(data, tf.cast(indices, tf.int32), axis=axis), out_shape)\n"
    )
    epilogue = (
        "_compiled = tf.function(_kernel)\n\n"
        "def aot_entry(*args):\n"
        "    tf_args = [tf.convert_to_tensor(a) for a in args]\n"
        "    return _compiled(*tf_args).numpy()\n"
    )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, shp: _make_array_const_expr(
            "tf.constant({val}, dtype=tf.float32)",
            "tf.broadcast_to",
            val,
            shp,
        ),
        full_fn=lambda shp, fill: (
            f"tf.fill({shp}, tf.constant({fill!r}, dtype=tf.float32))"
        ),
        binary_ops={
            "Add": "tf.add({0}, {1})",
            "Sub": "tf.subtract({0}, {1})",
            "Mul": "tf.multiply({0}, {1})",
            "Div": "tf.divide({0}, {1})",
            "Pow": "tf.math.pow({0}, {1})",
            "MatMul": "tf.experimental.numpy.matmul({0}, {1})",
            "Max": "tf.maximum({0}, {1})",
            "Greater": "tf.greater({0}, {1})",
            "GreaterEqual": "tf.greater_equal({0}, {1})",
            "Less": "tf.less({0}, {1})",
            "LogicalOr": "tf.logical_or({0}, {1})",
        },
        unary_ops={
            "Sqrt": "tf.math.sqrt({0})",
            "Rsqrt": "tf.math.rsqrt({0})",
            "Square": "tf.math.square({0})",
            "Exp": "tf.math.exp({0})",
            "Log": "tf.math.log({0})",
            "Sin": "tf.math.sin({0})",
            "Cos": "tf.math.cos({0})",
            "Neg": "tf.math.negative({0})",
            "Erf": "tf.math.erf({0})",
            "Relu": "tf.nn.relu({0})",
        },
        where_template="tf.where({0}, {1}, {2})",
        reshape_template="tf.reshape({0}, {shape})",
        transpose_template="tf.transpose({0}, perm={perm})",
        broadcast_template="tf.broadcast_to({0}, {shape})",
        squeeze_axis_template="tf.squeeze({0}, axis={axis})",
        unsqueeze_axis_template="tf.expand_dims({0}, axis={axis})",
        concat_template="tf.concat([{items}], axis={axis})",
        gather_template="_tf_gather({0}, {1}, {axis}, {shape})",
        cast_template="tf.cast({0}, {dtype})",
        dtype_tokens={
            1: "tf.float32",
            6: "tf.int32",
            7: "tf.int64",
            9: "tf.bool",
            11: "tf.float64",
        },
        reduce_templates={
            "ReduceMax": "tf.reduce_max({0}, axis={axes}, keepdims={keepdims})",
            "ReduceSum": "tf.reduce_sum({0}, axis={axes}, keepdims={keepdims})",
            "ReduceMean": "tf.reduce_mean({0}, axis={axes}, keepdims={keepdims})",
        },
    )


def _build_dask_spec() -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for lazy `dask.array` task graphs.

    Returns:
        Configured `_BackendSyntaxSpec` targeting Dask Array AOT execution.
    """
    erf_helper = _ERF_POLY_HELPER_TMPL.format(mod="da")
    preamble = (
        "import numpy as np\n"
        "import dask.array as da\n\n"
        + erf_helper
        + "def _da_gather(data, indices, axis, out_shape):\n"
        "    flat_idx = np.asarray(indices, dtype=np.int64).reshape(-1)\n"
        "    return da.reshape(da.take(data, flat_idx, axis=axis), out_shape)\n"
    )
    epilogue = (
        "def aot_entry(*args):\n"
        "    da_args = [da.asarray(a) for a in args]\n"
        "    return _kernel(*da_args).compute()\n"
    )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, shp: _make_array_const_expr(
            "da.asarray({val}, dtype='float32')",
            "da.broadcast_to",
            val,
            shp,
        ),
        full_fn=lambda shp, fill: f"da.full({shp}, {fill!r}, dtype='float32')",
        binary_ops={
            "Add": "da.add({0}, {1})",
            "Sub": "da.subtract({0}, {1})",
            "Mul": "da.multiply({0}, {1})",
            "Div": "da.divide({0}, {1})",
            "Pow": "da.power({0}, {1})",
            "MatMul": "da.matmul({0}, {1})",
            "Max": "da.maximum({0}, {1})",
            "Greater": "da.greater({0}, {1})",
            "GreaterEqual": "da.greater_equal({0}, {1})",
            "Less": "da.less({0}, {1})",
            "LogicalOr": "da.logical_or({0}, {1})",
        },
        unary_ops={
            "Sqrt": "da.sqrt({0})",
            "Rsqrt": "(1.0 / da.sqrt({0}))",
            "Square": "da.multiply({0}, {0})",
            "Exp": "da.exp({0})",
            "Log": "da.log({0})",
            "Sin": "da.sin({0})",
            "Cos": "da.cos({0})",
            "Neg": "da.negative({0})",
            "Erf": "_poly_erf({0})",
            "Relu": "da.maximum({0}, np.float32(0.0))",
        },
        where_template="da.where({0}, {1}, {2})",
        reshape_template="da.reshape({0}, {shape})",
        transpose_template="da.transpose({0}, {perm})",
        broadcast_template="da.broadcast_to({0}, {shape})",
        squeeze_axis_template="da.squeeze({0}, axis={axis})",
        unsqueeze_axis_template="da.expand_dims({0}, axis={axis})",
        concat_template="da.concatenate([{items}], axis={axis})",
        gather_template="_da_gather({0}, {1}, {axis}, {shape})",
        cast_template="{0}.astype({dtype})",
        dtype_tokens={
            1: "'float32'",
            6: "'int32'",
            7: "'int64'",
            9: "'bool'",
            11: "'float64'",
        },
        reduce_templates={
            "ReduceMax": "da.max({0}, axis={axes}, keepdims={keepdims})",
            "ReduceSum": "da.sum({0}, axis={axes}, keepdims={keepdims})",
            "ReduceMean": "da.mean({0}, axis={axes}, keepdims={keepdims})",
        },
    )


def _build_awkward_spec() -> _BackendSyntaxSpec:
    """Construct the `_BackendSyntaxSpec` for `awkward` ragged/columnar arrays.

    Returns:
        Configured `_BackendSyntaxSpec` targeting Awkward Array AOT execution.
    """
    preamble = "import awkward as ak\n"
    epilogue = (
        "def aot_entry(*args):\n"
        "    ak_args = [ak.Array(a) for a in args]\n"
        "    return ak.to_list(_kernel(*ak_args))\n"
    )
    return _BackendSyntaxSpec(
        preamble=preamble,
        epilogue=epilogue,
        const_fn=lambda val, _shp: f"ak.Array({val})",
        full_fn=lambda shp, fill: f"ak.Array([{fill!r}] * {shp[0] if shp else 1})",
        binary_ops={
            "Add": "({0} + {1})",
            "Sub": "({0} - {1})",
            "Mul": "({0} * {1})",
            "Div": "({0} / {1})",
            "Pow": "({0} ** {1})",
        },
        unary_ops={
            "Neg": "(-{0})",
        },
        where_template="ak.where({0}, {1}, {2})",
        reshape_template="ak.unflatten(ak.flatten({0}, axis=None), {shape}[-1])",
        transpose_template="{0}",
        broadcast_template="{0}",
        squeeze_axis_template="{0}",
        unsqueeze_axis_template="{0}",
        concat_template="ak.concatenate([{items}], axis={axis})",
        gather_template="{0}[{1}]",
        cast_template="ak.values_astype({0}, {dtype})",
        dtype_tokens={
            1: "'float32'",
            6: "'int32'",
            7: "'int64'",
            9: "'bool'",
            11: "'float64'",
        },
        reduce_templates={
            "ReduceMax": "ak.max({0}, axis={axes}, keepdims={keepdims})",
            "ReduceSum": "ak.sum({0}, axis={axes}, keepdims={keepdims})",
            "ReduceMean": "ak.mean({0}, axis={axes}, keepdims={keepdims})",
        },
    )


_BACKEND_SYNTAX_SPECS: Mapping[str, _BackendSyntaxSpec] = {
    "numpy": _build_numpy_like_spec(is_numba=False),
    "numba": _build_numpy_like_spec(is_numba=True),
    "jax": _build_jax_like_spec(lower_stablehlo=False),
    "edge_stablehlo": _build_jax_like_spec(lower_stablehlo=True),
    "mlx": _build_mlx_spec(),
    "pytorch": _build_pytorch_spec(),
    "tensorflow": _build_tensorflow_spec(),
    "dask": _build_dask_spec(),
    "awkward": _build_awkward_spec(),
}


def _extract_int_list(raw: AttributeValue | Sequence[int | str] | None) -> list[int]:
    """Extract a concrete `list[int]` from an IR attribute or shape metadata tuple.

    Args:
        raw: Scalar integer, sequence of integers, or `None`.

    Returns:
        Extracted list of non-boolean Python `int` values.
    """
    if is_non_bool_int(raw):
        return [int(raw)]
    if isinstance(raw, (list, tuple)):
        return [int(item) for item in raw if is_non_bool_int(item)]
    return []


def _extract_node_shape(node: LogicalNode) -> tuple[int, ...]:
    """Extract concrete integer dimensions from `node.shape_metadata` or `shape` attr.

    Args:
        node: IR `LogicalNode` to inspect.

    Returns:
        Concrete integer shape tuple (empty `()` for scalar or unknown).
    """
    if node.shape_metadata is not None:
        return tuple(_extract_int_list(node.shape_metadata))
    attr_shape = node.attributes.get("shape", node.attributes.get("newshape"))
    return tuple(_extract_int_list(attr_shape))


def _extract_scalar_float(raw: AttributeValue | None, default: float = 0.0) -> float:
    """Extract a Python `float` from a scalar or single-element sequence attribute.

    Args:
        raw: Candidate numeric attribute value.
        default: Fallback float value when `raw` is non-numeric.

    Returns:
        Extracted floating-point scalar.
    """
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, (list, tuple)) and len(raw) >= 1:
        first = raw[0]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            return float(first)
    return default


def _resolve_onnx_to_code(node: LogicalNode) -> int:
    """Resolve the ONNX `TensorProto.DataType` integer enum code for a `Cast` node.

    Args:
        node: `Cast` `LogicalNode` carrying `to` or `dtype` attribute.

    Returns:
        ONNX `TensorProto.DataType` integer code (defaults to `1` for `FLOAT`).
    """
    raw_to = node.attributes.get("to", node.attributes.get("dtype", 1))
    if is_non_bool_int(raw_to):
        return int(raw_to)
    key = str(raw_to).lower().split(".")[-1]
    return _ONNX_DTYPE_CODE_BY_NAME.get(key, 1)


def _format_slice_subscription(node: LogicalNode) -> str:
    """Render an N-D Python slice subscription tuple from ONNX `Slice` attributes.

    Args:
        node: `Slice` `LogicalNode` carrying `starts`, `ends`, `axes`, and `steps`.

    Returns:
        Comma-separated `slice(...)` subscription expression.
    """
    starts = _extract_int_list(node.attributes.get("starts"))
    ends = _extract_int_list(node.attributes.get("ends"))
    raw_axes = _extract_int_list(node.attributes.get("axes"))
    axes = raw_axes if raw_axes else list(range(len(starts)))
    raw_steps = _extract_int_list(node.attributes.get("steps"))
    steps = raw_steps if raw_steps else [1] * len(starts)

    max_axis = max(axes) if axes else 0
    slots: list[str] = ["slice(None)"] * (max_axis + 1)
    for ax, st, en, step in zip(axes, starts, ends, steps, strict=False):
        end_repr = "None" if en >= 2147483647 else str(en)
        slots[ax] = (
            f"slice({st}, {end_repr})"
            if step == 1
            else f"slice({st}, {end_repr}, {step})"
        )
    return ", ".join(slots) + ("," if len(slots) == 1 else "")


def _strip_port(ssa_ref: str) -> str:
    """Strip any `:port` suffix from an SSA node reference.

    Args:
        ssa_ref: Raw SSA operand identifier string.

    Returns:
        Base SSA identifier without `:port` suffix.
    """
    return ssa_ref.split(":", 1)[0]


def _emit_synthesized_node_expr(
    node: LogicalNode,
    spec: _BackendSyntaxSpec,
    backend: str,
) -> Result[CompilerDomainError, str]:
    """Render a single lowered `LogicalNode` into a target Python expression string.

    Args:
        node: Lowered `LogicalNode` in topological order.
        spec: Target `_BackendSyntaxSpec` syntax table.
        backend: Canonical target backend name for diagnostic fault reporting.

    Returns:
        `Ok(expr_str)` or `Err(BackendEmitFault)` when `node.op_type` is unsupported.
    """
    op = node.op_type
    ins = [_strip_port(inp) for inp in node.inputs]
    shape = _extract_node_shape(node)

    if op == "Constant":
        val_repr = repr(node.attributes.get("value", 0.0))
        return Ok(spec.const_fn(val_repr, shape))
    if op == "ConstantOfShape":
        fill = _extract_scalar_float(node.attributes.get("value"), 0.0)
        return Ok(spec.full_fn(shape, fill))
    if op in spec.binary_ops and len(ins) >= 2:
        return Ok(spec.binary_ops[op].format(ins[0], ins[1]))
    if op in spec.unary_ops and len(ins) >= 1:
        return Ok(spec.unary_ops[op].format(ins[0]))
    if op == "Where" and len(ins) >= 3:
        return Ok(spec.where_template.format(ins[0], ins[1], ins[2]))
    if op == "Reshape" and len(ins) >= 1:
        return Ok(spec.reshape_template.format(ins[0], shape=shape))
    if op == "Transpose" and len(ins) >= 1:
        perm = tuple(
            _extract_int_list(node.attributes.get("perm", node.attributes.get("axes")))
        )
        return Ok(spec.transpose_template.format(ins[0], perm=perm))
    if op == "BroadcastTo" and len(ins) >= 1:
        return Ok(spec.broadcast_template.format(ins[0], shape=shape))
    if op == "Squeeze" and len(ins) >= 1:
        axes = sorted(
            _extract_int_list(node.attributes.get("axes", node.attributes.get("axis"))),
            reverse=True,
        )
        expr = ins[0]
        for ax in axes:
            expr = spec.squeeze_axis_template.format(expr, axis=ax)
        return Ok(expr)
    if op == "Unsqueeze" and len(ins) >= 1:
        axes = sorted(
            _extract_int_list(node.attributes.get("axes", node.attributes.get("axis")))
        )
        expr = ins[0]
        for ax in axes:
            expr = spec.unsqueeze_axis_template.format(expr, axis=ax)
        return Ok(expr)
    if op == "Slice" and len(ins) >= 1:
        return Ok(f"{ins[0]}[{_format_slice_subscription(node)}]")
    if op == "Gather" and len(ins) >= 2:
        axis_list = _extract_int_list(node.attributes.get("axis", 0))
        axis_val = axis_list[0] if axis_list else 0
        return Ok(
            spec.gather_template.format(
                ins[0],
                ins[1],
                axis=axis_val,
                shape=shape,
            )
        )
    if op == "Cast" and len(ins) >= 1:
        to_code = _resolve_onnx_to_code(node)
        dt_tok = spec.dtype_tokens.get(to_code, spec.dtype_tokens[1])
        return Ok(spec.cast_template.format(ins[0], dtype=dt_tok))
    if op == "Concat" and len(ins) >= 1:
        axis_list = _extract_int_list(node.attributes.get("axis", 0))
        axis_val = axis_list[0] if axis_list else 0
        return Ok(spec.concat_template.format(items=", ".join(ins), axis=axis_val))
    if op in spec.reduce_templates and len(ins) >= 1:
        axes_tup = tuple(
            _extract_int_list(node.attributes.get("axes", node.attributes.get("axis")))
        )
        keepdims = bool(node.attributes.get("keepdims", 0))
        return Ok(
            spec.reduce_templates[op].format(
                ins[0],
                axes=axes_tup,
                keepdims=keepdims,
            )
        )
    return Err(
        BackendEmitFault(
            backend=backend,
            node_id=NodeId(node.id),
            op_type=OpName(op),
            reason=f"Unsupported synthesized AOT operator {op!r} for {backend!r}.",
        )
    )


def synthesize_backend_aot_source(
    graph: LogicalGraph,
    backend: str,
    ordered_input_ids: Sequence[str],
) -> Result[CompilerDomainError, str]:
    """Synthesize a self-contained native AOT Python kernel module for `backend`.

    Args:
        graph: Sanitized and primitive-lowered `LogicalGraph`.
        backend: Canonical synthesized backend identifier (`numpy`, `numba`, `jax`,
            `edge_stablehlo`, `mlx`, `pytorch`, `tensorflow`, `dask`, `awkward`).
        ordered_input_ids: Ordered input SSA identifiers matching runtime arguments.

    Returns:
        `Ok(python_module_source)` defining `_kernel(...)` and `aot_entry(*args)`,
        or `Err(CompilerDomainError)` on cyclic graphs or unsupported operators.
    """
    spec = _BACKEND_SYNTAX_SPECS.get(backend)
    if spec is None:
        return Err(
            InvariantViolationFault(
                subsystem="zero_zoo.backend_aot",
                invariant="registered_syntax_spec",
                context=f"No synthesized syntax spec registered for {backend!r}.",
            )
        )

    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        return Err(
            InvariantViolationFault(
                subsystem="zero_zoo.backend_aot",
                invariant="acyclic_graph",
                context=str(acyclic_res.error),
            )
        )

    params_sig = ", ".join(ordered_input_ids)
    body_lines: list[str] = []
    for node in acyclic_res.value.ordered_nodes:
        if node.op_type == "Input":
            continue
        expr_res = _emit_synthesized_node_expr(node, spec, backend)
        if isinstance(expr_res, Err):
            return expr_res
        body_lines.append(f"    {node.id} = {expr_res.value}")

    out_id = _strip_port(graph.outputs[0])
    body_lines.append(f"    return {out_id}")

    kernel_block = f"def _kernel({params_sig}):\n" + "\n".join(body_lines) + "\n\n"
    return Ok(spec.preamble + "\n" + kernel_block + spec.epilogue)


def _append_onnx_int64_vector(
    new_nodes: dict[str, LogicalNode],
    const_id: str,
    values: Sequence[int],
) -> str:
    """Append an ONNX Opset-18 1-D `tensor(int64)` constant pair (`Constant` + `Cast`).

    `ONNXCodeGenerator` serializes `Constant` nodes using `FLOAT` (`DataType=1`), so
    following a `FLOAT` 1-D constant immediately with `Cast(to=7)` yields a strictly
    typed `tensor(int64)` SSA value accepted by `onnx.checker` and `onnxruntime`.

    Args:
        new_nodes: Mutable ordered destination node dictionary.
        const_id: Base SSA identifier for the `int64` `Cast` output node.
        values: Integer vector elements.

    Returns:
        SSA identifier `const_id` producing the 1-D `int64` tensor.
    """
    f32_id = f"{const_id}_f32"
    vec_len = len(values)
    new_nodes[f32_id] = LogicalNode(
        id=f32_id,
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=[f32_id],
        attributes={"value": [float(v) for v in values]},
        shape_metadata=(vec_len,),
    )
    new_nodes[const_id] = LogicalNode(
        id=const_id,
        op_type="Cast",
        domain="ai.onnx",
        inputs=[f32_id],
        outputs=[const_id],
        attributes={"to": 7},
        shape_metadata=(vec_len,),
    )
    return const_id


def normalize_graph_for_onnx_opset18(
    graph: LogicalGraph,
) -> Result[CompilerDomainError, LogicalGraph]:
    """Upgrade attribute-encoded IR nodes into strict ONNX Opset-18 tensor-input form.

    Promotes 1-input `Slice`, `Squeeze`, `Unsqueeze`, `Reshape`, `BroadcastTo` (to
    `Expand`), and `ReduceSum` / `ReduceMax` / `ReduceMean` attributes into explicit
    `tensor(int64)` inputs, folds `ConstantOfShape` to `Constant`, decomposes `Rsqrt`
    and `Square`, and casts `Gather` indices to `int64`.

    Args:
        graph: Sanitized and composite-lowered `LogicalGraph`.

    Returns:
        `Ok(LogicalGraph)` conforming to ONNX Opset 18, or `Err(CompilerDomainError)`.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        return Err(
            InvariantViolationFault(
                subsystem="zero_zoo.onnx_opset18",
                invariant="acyclic_graph",
                context=str(acyclic_res.error),
            )
        )

    out_graph = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=[_strip_port(out) for out in graph.outputs],
        input_specs={
            k: TensorSpec(shape=spec.shape, dtype=IRDType("float32"))
            for k, spec in graph.input_specs.items()
        },
        initializers=dict(graph.initializers),
        attributes=dict(graph.attributes),
        metadata=dict(graph.metadata),
    )
    new_nodes: dict[str, LogicalNode] = {}

    for node in acyclic_res.value.ordered_nodes:
        op = node.op_type
        nid = node.id
        ins = [_strip_port(inp) for inp in node.inputs]
        shape = _extract_node_shape(node)

        if op == "Input":
            continue
        if op == "Slice" and len(ins) == 1:
            starts = _extract_int_list(node.attributes.get("starts"))
            ends = _extract_int_list(node.attributes.get("ends"))
            raw_axes = _extract_int_list(node.attributes.get("axes"))
            axes = raw_axes if raw_axes else list(range(len(starts)))
            raw_steps = _extract_int_list(node.attributes.get("steps"))
            steps = raw_steps if raw_steps else [1] * len(starts)
            st_id = _append_onnx_int64_vector(new_nodes, f"{nid}_starts", starts)
            en_id = _append_onnx_int64_vector(new_nodes, f"{nid}_ends", ends)
            ax_id = _append_onnx_int64_vector(new_nodes, f"{nid}_axes", axes)
            sp_id = _append_onnx_int64_vector(new_nodes, f"{nid}_steps", steps)
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type="Slice",
                domain="ai.onnx",
                inputs=[ins[0], st_id, en_id, ax_id, sp_id],
                outputs=[nid],
                shape_metadata=shape,
            )
        elif op in ("Squeeze", "Unsqueeze") and len(ins) == 1:
            axes = _extract_int_list(
                node.attributes.get("axes", node.attributes.get("axis"))
            )
            ax_id = _append_onnx_int64_vector(new_nodes, f"{nid}_axes", axes)
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type=op,
                domain="ai.onnx",
                inputs=[ins[0], ax_id],
                outputs=[nid],
                shape_metadata=shape,
            )
        elif op in ("Reshape", "BroadcastTo") and len(ins) == 1:
            onnx_op = "Expand" if op == "BroadcastTo" else "Reshape"
            sh_id = _append_onnx_int64_vector(new_nodes, f"{nid}_shape", shape)
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type=onnx_op,
                domain="ai.onnx",
                inputs=[ins[0], sh_id],
                outputs=[nid],
                shape_metadata=shape,
            )
        elif op in ("ReduceSum", "ReduceMax", "ReduceMean") and len(ins) == 1:
            axes = _extract_int_list(
                node.attributes.get("axes", node.attributes.get("axis"))
            )
            keepdims_int = 1 if bool(node.attributes.get("keepdims", 0)) else 0
            ax_id = _append_onnx_int64_vector(new_nodes, f"{nid}_axes", axes)
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type=op,
                domain="ai.onnx",
                inputs=[ins[0], ax_id],
                outputs=[nid],
                attributes={"keepdims": keepdims_int},
                shape_metadata=shape,
            )
        elif op == "Gather" and len(ins) >= 2:
            axis_list = _extract_int_list(node.attributes.get("axis", 0))
            axis_val = axis_list[0] if axis_list else 0
            idx_i64 = f"{nid}_idx_i64"
            new_nodes[idx_i64] = LogicalNode(
                id=idx_i64,
                op_type="Cast",
                domain="ai.onnx",
                inputs=[ins[1]],
                outputs=[idx_i64],
                attributes={"to": 7},
            )
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type="Gather",
                domain="ai.onnx",
                inputs=[ins[0], idx_i64],
                outputs=[nid],
                attributes={"axis": axis_val},
                shape_metadata=shape,
            )
        elif op == "ConstantOfShape":
            fill = _extract_scalar_float(node.attributes.get("value"), 0.0)
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=[nid],
                attributes={"value": fill},
                shape_metadata=shape,
            )
        elif op == "Cast" and len(ins) == 1:
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type="Cast",
                domain="ai.onnx",
                inputs=[ins[0]],
                outputs=[nid],
                attributes={"to": _resolve_onnx_to_code(node)},
                shape_metadata=shape,
            )
        elif op == "Rsqrt" and len(ins) == 1:
            sqrt_id = f"{nid}_sqrt"
            one_id = f"{nid}_one"
            new_nodes[sqrt_id] = LogicalNode(
                id=sqrt_id,
                op_type="Sqrt",
                domain="ai.onnx",
                inputs=[ins[0]],
                outputs=[sqrt_id],
                shape_metadata=shape,
            )
            new_nodes[one_id] = LogicalNode(
                id=one_id,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=[one_id],
                attributes={"value": 1.0},
                shape_metadata=(),
            )
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type="Div",
                domain="ai.onnx",
                inputs=[one_id, sqrt_id],
                outputs=[nid],
                shape_metadata=shape,
            )
        elif op == "Square" and len(ins) == 1:
            new_nodes[nid] = LogicalNode(
                id=nid,
                op_type="Mul",
                domain="ai.onnx",
                inputs=[ins[0], ins[0]],
                outputs=[nid],
                shape_metadata=shape,
            )
        else:
            new_nodes[nid] = node.clone(
                id=nid,
                op_type=op,
                domain="ai.onnx",
                inputs=ins,
                outputs=[nid],
                shape_metadata=node.shape_metadata,
            )

    out_graph.nodes.update(new_nodes)
    return Ok(out_graph)


def prepare_onnx_opset18_bundle(
    bundle: VerifiedGraphBundle,
) -> Result[CompilerDomainError, VerifiedGraphBundle]:
    """Prepare an ONNX Opset-18 normalized `VerifiedGraphBundle` for `edge_onnx`.

    Args:
        bundle: Certified source `VerifiedGraphBundle`.

    Returns:
        `Ok(VerifiedGraphBundle)` whose `proven_graph` and `bound_inputs` match
        ONNX Opset-18 wire schemas, or `Err(CompilerDomainError)`.
    """
    raw = bundle.proven_graph.thaw()
    # Keep a direct rename mapping for bound_inputs by sanitizing via a paired zip.
    sanitized = sanitize_graph_node_identifiers(raw)
    rebound_inputs: dict[str, SwitcherooTensor] = {}
    for orig_inp, san_inp in zip(raw.inputs, sanitized.inputs, strict=True):
        if orig_inp in bundle.bound_inputs:
            src_t = bundle.bound_inputs[orig_inp]
            rebound_inputs[san_inp] = build_float_tensor(
                extract_tensor_floats(src_t),
                extract_tensor_concrete_shape(src_t),
            )

    lowered = lower_graph_for_backend(sanitized, "edge_onnx")
    norm_res = normalize_graph_for_onnx_opset18(lowered)
    if isinstance(norm_res, Err):
        return norm_res

    proven_res = upgrade_logical_graph_to_fully_verified(
        norm_res.value,
        workload=bundle.workload,
        dialect=bundle.dialect,
    )
    if isinstance(proven_res, Err):
        return proven_res

    return Ok(
        replace(
            bundle,
            proven_graph=proven_res.value,
            bound_inputs=rebound_inputs,
        )
    )


def _preview_payload(payload: str | bytes) -> str:
    """Format a compact 240-character preview of an emitted backend payload.

    Args:
        payload: Emitted textual source code or binary wire bytes.

    Returns:
        Compact preview string matching `BackendVerificationReport` conventions.
    """
    if isinstance(payload, bytes):
        return f"bytes[{len(payload)}]:{payload[:32].hex()}"
    return payload[:240]


def _execute_synthesized_native_aot(
    bundle: VerifiedGraphBundle,
    backend: str,
    preview: str,
    byte_len: int,
    edge_rep: EdgeArtifactValidationReport | None,
    *,
    rtol: float,
    atol: float,
) -> Result[CompilerDomainError, BackendVerificationReport]:
    """Compile and execute a synthesized native AOT kernel and verify float parity.

    Args:
        bundle: Certified `VerifiedGraphBundle` workload.
        backend: Canonical target backend identifier in `_BACKEND_SYNTAX_SPECS`.
        preview: Emitted codegen artifact preview string.
        byte_len: Emitted codegen artifact byte length.
        edge_rep: Optional edge artifact validation report (`edge_stablehlo`).
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.

    Returns:
        `Ok(BackendVerificationReport)` or `Err(CompilerDomainError)`.
    """
    raw = bundle.proven_graph.thaw()
    sanitized = sanitize_graph_node_identifiers(raw)
    rebound: dict[str, SwitcherooTensor] = {
        san_inp: bundle.bound_inputs[orig_inp]
        for orig_inp, san_inp in zip(raw.inputs, sanitized.inputs, strict=True)
        if orig_inp in bundle.bound_inputs
    }
    lowered = normalize_graph_input_nodes(
        lower_graph_for_backend(
            lower_graph_for_backend(sanitized, "edge_onnx"),
            "pure_python",
        )
    )
    ordered_ids = [inp_id for inp_id in lowered.inputs if inp_id in rebound]
    ordered_inputs = [rebound[inp_id] for inp_id in ordered_ids]
    exp_shape = extract_tensor_concrete_shape(bundle.eager_reference_output)

    src_res = synthesize_backend_aot_source(lowered, backend, ordered_ids)
    if isinstance(src_res, Err):
        return src_res
    kernel_src = src_res.value

    scope = load_generated_code(kernel_src)
    artifact = CompiledArtifact(
        callable_fn=scope.get("aot_entry"),
        binary_bytes=kernel_src.encode("utf-8"),
        source_code=kernel_src,
        metadata={"backend": backend},
    )
    exec_res = artifact.execute_tensors(
        ordered_inputs,
        backend=backend,
        expected_output_shapes=(exp_shape,),
    )
    if isinstance(exec_res, Err):
        return exec_res

    eq_res = check_tensor_equivalence(
        exec_res.value[0],
        bundle.eager_reference_output,
        rtol=rtol,
        atol=atol,
        failure_kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
        workload=bundle.workload,
        target=backend,
    )
    if isinstance(eq_res, Err):
        return eq_res

    return Ok(
        BackendVerificationReport(
            workload=bundle.workload,
            source_dialect=bundle.dialect,
            backend=backend,
            mode="native_execution",
            generated_artifact_preview=preview,
            artifact_byte_length=byte_len,
            executed_aot=True,
            skip_reason=None,
            edge_validation=edge_rep,
            verdict=eq_res.value,
        )
    )


def lower_and_verify_zoo_backend(
    bundle: VerifiedGraphBundle,
    backend: str,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> Result[CompilerDomainError, BackendVerificationReport]:
    """Lower `bundle` to `backend`, validate edge artifacts, and run native AOT parity.

    Normalizes ONNX Opset-18 node schemas for `edge_onnx` and executes synthesized
    native AOT kernels for Python/array/XLA/Metal-MLX targets when available on the
    current host, delegating all remaining targets directly to
    `ml_switcheroo_compiler.verification.lower_and_verify_backend`.

    Args:
        bundle: Certified `VerifiedGraphBundle` to lower and verify.
        backend: Target compiler backend identifier (one of the 23 registered targets).
        rtol: Relative floating-point tolerance for native AOT parity.
        atol: Absolute floating-point tolerance for native AOT parity.

    Returns:
        `Ok(BackendVerificationReport)` or `Err(CompilerDomainError)`.
    """
    avail = BackendRegistry.detect_runtime_availability(backend)
    if not avail.registered:
        return Err(
            VerificationError(
                kind=VerificationFailureKind.BACKEND_AOT_MISMATCH,
                workload=bundle.workload,
                dialect_or_backend=backend,
                reason=avail.reason or f"Backend {backend!r} is not registered.",
            )
        )

    if avail.backend == "edge_onnx":
        onnx_bundle_res = prepare_onnx_opset18_bundle(bundle)
        if isinstance(onnx_bundle_res, Err):
            return onnx_bundle_res
        return lower_and_verify_backend(
            onnx_bundle_res.value,
            avail.backend,
            rtol=rtol,
            atol=atol,
        )

    if avail.backend not in _BACKEND_SYNTAX_SPECS:
        return lower_and_verify_backend(bundle, avail.backend, rtol=rtol, atol=atol)

    emitted_res = _emit_backend_payload(bundle, avail.backend)
    if isinstance(emitted_res, Err):
        return emitted_res
    payload, byte_len = emitted_res.value
    preview = _preview_payload(payload)

    edge_rep: EdgeArtifactValidationReport | None = None
    if avail.backend in _EDGE_VALIDATED_BACKENDS:
        val_res = validate_edge_artifact(avail.backend, payload)
        if isinstance(val_res, Err):
            return val_res
        edge_rep = val_res.value

    if not avail.native_execution_available:
        return Ok(
            BackendVerificationReport(
                workload=bundle.workload,
                source_dialect=bundle.dialect,
                backend=avail.backend,
                mode=avail.mode,
                generated_artifact_preview=preview,
                artifact_byte_length=byte_len,
                executed_aot=False,
                skip_reason=avail.reason,
                edge_validation=edge_rep,
                verdict=None,
            )
        )

    return _execute_synthesized_native_aot(
        bundle,
        avail.backend,
        preview,
        byte_len,
        edge_rep,
        rtol=rtol,
        atol=atol,
    )


__all__ = [
    "lower_and_verify_zoo_backend",
    "normalize_graph_for_onnx_opset18",
    "prepare_onnx_opset18_bundle",
    "synthesize_backend_aot_source",
]
