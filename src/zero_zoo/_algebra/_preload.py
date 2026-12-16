"""Idempotent multi-dialect VJP registry initializer for concurrent `zero-*` imports."""

from __future__ import annotations

import sys
from collections.abc import Mapping

from ml_switcheroo_compiler.ops.base import emit_ir_node
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import (
    _VJP_REGISTRY,
)
from ml_switcheroo_ir import AttributeValue, LogicalGraph, LogicalNode


def _extract_node_or_input_shape(
    graph: LogicalGraph,
    ref_id: str,
) -> tuple[int, ...]:
    """Lookup concrete integer shape for `ref_id` from nodes or `input_specs`.

    Args:
        graph: `LogicalGraph` containing `ref_id`.
        ref_id: Node or graph input identifier.

    Returns:
        Tuple of concrete `int` dimensions, or `()` if unknown.
    """
    base = ref_id.split(":")[0]
    node = graph.nodes.get(base)
    if node is not None and node.shape_metadata is not None:
        dims = [
            int(d)
            for d in node.shape_metadata
            if isinstance(d, int) and not isinstance(d, bool)
        ]
        if dims:
            return tuple(dims)
    spec = graph.input_specs.get(base)
    if spec is not None:
        return tuple(
            int(d) for d in spec.shape if isinstance(d, int) and not isinstance(d, bool)
        )
    return ()


def _conv_spec_to_perm(raw_spec: AttributeValue, target: str) -> list[int]:
    """Convert a `ConvGeneralDilated` layout spec (`"NHWC"` or axes) to a 4-D perm.

    Args:
        raw_spec: String layout code or 4-element integer axis permutation.
        target: Canonical layout string (`"NCHW"` or `"OIHW"`).

    Returns:
        4-element integer permutation mapping `raw_spec` into `target`.
    """
    if isinstance(raw_spec, str) and len(raw_spec) == len(target):
        upper = raw_spec.upper()
        if all(ch in upper for ch in target):
            return [upper.index(ch) for ch in target]
    if isinstance(raw_spec, (list, tuple)) and len(raw_spec) == 4:
        ints = [
            int(v) for v in raw_spec if isinstance(v, int) and not isinstance(v, bool)
        ]
        if len(ints) == 4:
            return ints
    return [0, 1, 2, 3]


def _invert_perm(perm: list[int]) -> list[int]:
    """Return the inverse permutation of `perm`.

    Args:
        perm: 0-indexed axis permutation list.

    Returns:
        Inverse axis permutation list `inv` such that `inv[perm[i]] == i`.
    """
    inv = [0 for _ in perm]
    for idx, ax in enumerate(perm):
        if 0 <= ax < len(inv):
            inv[ax] = idx
    return inv


def _conv_general_dilated_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    /,
) -> tuple[str, ...]:
    """Compute exact analytical `(dX, dW)` VJP for 2-D `ConvGeneralDilated` nodes.

    Normalizes `X`, `W`, and `cotangent` (`dY`) to `NCHW` / `OIHW` via `Transpose`,
    computes `dW` via `ConvGeneralDilated` correlating `X` against `dY` across batch
    axis `N`, computes `dX` via `ConvGeneralDilated` with spatially flipped `W^T`,
    and transposes `(dX, dW)` back to the primal operand layouts.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `ConvGeneralDilated` `LogicalNode`.
        cotangent: Incoming cotangent SSA identifier.

    Returns:
        2-tuple `(grad_x_id, grad_w_id)`.
    """
    x_id = node.inputs[0]
    w_id = node.inputs[1]
    x_shape = _extract_node_or_input_shape(graph, x_id)
    w_shape = _extract_node_or_input_shape(graph, w_id)

    raw_cfg = node.attributes.get("config")
    cfg_map: Mapping[str, AttributeValue] = (
        raw_cfg if isinstance(raw_cfg, Mapping) else {}
    )
    dim_nums = node.attributes.get(
        "dimension_numbers",
        cfg_map.get("dimension_numbers"),
    )
    lhs_perm = [0, 1, 2, 3]
    rhs_perm = [0, 1, 2, 3]
    out_perm = [0, 1, 2, 3]
    if isinstance(dim_nums, (list, tuple)) and len(dim_nums) == 3:
        lhs_perm = _conv_spec_to_perm(dim_nums[0], "NCHW")
        rhs_perm = _conv_spec_to_perm(dim_nums[1], "OIHW")
        out_perm = _conv_spec_to_perm(dim_nums[2], "NCHW")

    w_oihw_shape = (
        tuple(w_shape[p] for p in rhs_perm) if len(w_shape) == 4 else (1, 1, 3, 3)
    )
    x_nchw_shape = (
        tuple(x_shape[p] for p in lhs_perm) if len(x_shape) == 4 else (1, 1, 4, 4)
    )
    kh = w_oihw_shape[2]
    kw = w_oihw_shape[3]

    raw_pad = node.attributes.get("padding", cfg_map.get("padding", "SAME"))
    if isinstance(raw_pad, (list, tuple)) and len(raw_pad) == 2:
        p0, p1 = raw_pad[0], raw_pad[1]
        pad_h0 = (
            int(p0[0])
            if isinstance(p0, (list, tuple)) and len(p0) == 2 and isinstance(p0[0], int)
            else kh // 2
        )
        pad_h1 = (
            int(p0[1])
            if isinstance(p0, (list, tuple)) and len(p0) == 2 and isinstance(p0[1], int)
            else kh - 1 - pad_h0
        )
        pad_w0 = (
            int(p1[0])
            if isinstance(p1, (list, tuple)) and len(p1) == 2 and isinstance(p1[0], int)
            else kw // 2
        )
        pad_w1 = (
            int(p1[1])
            if isinstance(p1, (list, tuple)) and len(p1) == 2 and isinstance(p1[1], int)
            else kw - 1 - pad_w0
        )
    elif isinstance(raw_pad, str) and raw_pad.upper() == "VALID":
        pad_h0, pad_h1, pad_w0, pad_w1 = 0, 0, 0, 0
    else:
        pad_h0 = (kh - 1) // 2
        pad_h1 = (kh - 1) - pad_h0
        pad_w0 = (kw - 1) // 2
        pad_w1 = (kw - 1) - pad_w0

    x_nchw = (
        emit_ir_node(
            graph,
            "Transpose",
            [x_id],
            shape_metadata=x_nchw_shape,
            attributes={"perm": lhs_perm},
        )
        if lhs_perm != [0, 1, 2, 3]
        else x_id
    )
    w_oihw = (
        emit_ir_node(
            graph,
            "Transpose",
            [w_id],
            shape_metadata=w_oihw_shape,
            attributes={"perm": rhs_perm},
        )
        if rhs_perm != [0, 1, 2, 3]
        else w_id
    )
    dy_nchw_shape = (x_nchw_shape[0], w_oihw_shape[0], x_nchw_shape[2], x_nchw_shape[3])
    dy_nchw = (
        emit_ir_node(
            graph,
            "Transpose",
            [cotangent],
            shape_metadata=dy_nchw_shape,
            attributes={"perm": out_perm},
        )
        if out_perm != [0, 1, 2, 3]
        else cotangent
    )

    dw_oihw = emit_ir_node(
        graph,
        "ConvGeneralDilated",
        [x_nchw, dy_nchw],
        shape_metadata=w_oihw_shape,
        attributes={
            "dimension_numbers": [[1, 0, 2, 3], [1, 0, 2, 3], [1, 0, 2, 3]],
            "padding": [[pad_h0, pad_h1], [pad_w0, pad_w1]],
            "window_strides": [1, 1],
            "rhs_dilation": [1, 1],
            "feature_group_count": 1,
        },
    )
    inv_rhs = _invert_perm(rhs_perm)
    grad_w = (
        emit_ir_node(
            graph,
            "Transpose",
            [dw_oihw],
            shape_metadata=w_shape if len(w_shape) == 4 else w_oihw_shape,
            attributes={"perm": inv_rhs},
        )
        if inv_rhs != [0, 1, 2, 3]
        else dw_oihw
    )

    rev_h_const = emit_ir_node(
        graph,
        "Constant",
        [],
        shape_metadata=(kh,),
        attributes={"value": list(range(kh - 1, -1, -1))},
    )
    rev_w_const = emit_ir_node(
        graph,
        "Constant",
        [],
        shape_metadata=(kw,),
        attributes={"value": list(range(kw - 1, -1, -1))},
    )
    w_flip_h = emit_ir_node(
        graph,
        "Gather",
        [w_oihw, rev_h_const],
        shape_metadata=w_oihw_shape,
        attributes={"axis": 2},
    )
    w_flip_hw = emit_ir_node(
        graph,
        "Gather",
        [w_flip_h, rev_w_const],
        shape_metadata=w_oihw_shape,
        attributes={"axis": 3},
    )
    dx_pad_h0 = (kh - 1) - pad_h0
    dx_pad_h1 = (kh - 1) - pad_h1
    dx_pad_w0 = (kw - 1) - pad_w0
    dx_pad_w1 = (kw - 1) - pad_w1
    dx_nchw = emit_ir_node(
        graph,
        "ConvGeneralDilated",
        [dy_nchw, w_flip_hw],
        shape_metadata=x_nchw_shape,
        attributes={
            "dimension_numbers": [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 2, 3]],
            "padding": [[dx_pad_h0, dx_pad_h1], [dx_pad_w0, dx_pad_w1]],
            "window_strides": [1, 1],
            "rhs_dilation": [1, 1],
            "feature_group_count": 1,
        },
    )
    inv_lhs = _invert_perm(lhs_perm)
    grad_x = (
        emit_ir_node(
            graph,
            "Transpose",
            [dx_nchw],
            shape_metadata=x_shape if len(x_shape) == 4 else x_nchw_shape,
            attributes={"perm": inv_lhs},
        )
        if inv_lhs != [0, 1, 2, 3]
        else dx_nchw
    )
    return (grad_x, grad_w)


def _permute_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    /,
) -> tuple[str, ...]:
    """Compute exact inverse-permutation `Transpose` VJP for `Permute` nodes.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Permute` `LogicalNode`.
        cotangent: Incoming cotangent SSA identifier.

    Returns:
        Single-element tuple `(transposed_cotangent_id,)`.
    """
    raw_dims = node.attributes.get("dims", node.attributes.get("perm"))
    if isinstance(raw_dims, (list, tuple)) and len(raw_dims) > 0:
        dims_ints = [
            int(d) for d in raw_dims if isinstance(d, int) and not isinstance(d, bool)
        ]
        if len(dims_ints) == len(raw_dims):
            inv_perm = _invert_perm(dims_ints)
            out_id = emit_ir_node(
                graph,
                "Transpose",
                [cotangent],
                attributes={"perm": inv_perm},
            )
            return (out_id,)
    out_default = emit_ir_node(graph, "Transpose", [cotangent], attributes={})
    return (out_default,)


def _cast_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    /,
) -> tuple[str, ...]:
    """Pass incoming real-valued `cotangent` through floating-point `Cast` nodes.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Cast` `LogicalNode`.
        cotangent: Incoming cotangent SSA identifier.

    Returns:
        Single-element tuple `(cotangent,)`.
    """
    _ = graph, node
    return (cotangent,)


def _concatenate_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    /,
) -> tuple[str, ...]:
    """Compute exact N-ary `Slice` adjoints for `Concat` / `Concatenate` nodes.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Concat` or `Concatenate` `LogicalNode`.
        cotangent: Incoming cotangent SSA identifier.

    Returns:
        Tuple of `len(node.inputs)` `Slice` adjoint identifiers.
    """
    raw_ax = node.attributes.get("axis", 0)
    ax = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    out_shape = _extract_node_or_input_shape(graph, node.id)
    first_shape = (
        _extract_node_or_input_shape(graph, node.inputs[0]) if node.inputs else ()
    )
    rank = len(out_shape) if len(out_shape) > 0 else len(first_shape)
    norm_ax = ax if ax >= 0 or rank == 0 else rank + ax

    adjoints: list[str] = []
    offset = 0
    for inp_id in node.inputs:
        in_shape = _extract_node_or_input_shape(graph, inp_id)
        dim_len = in_shape[norm_ax] if 0 <= norm_ax < len(in_shape) else 1
        end = offset + dim_len
        slice_id = emit_ir_node(
            graph,
            "Slice",
            [cotangent],
            shape_metadata=in_shape if len(in_shape) > 0 else None,
            attributes={
                "starts": [offset],
                "ends": [end],
                "axes": [norm_ax],
                "steps": [1],
            },
        )
        adjoints.append(slice_id)
        offset = end
    return tuple(adjoints)


def _constant_of_shape_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    /,
) -> tuple[UnconnectedGradients, ...]:
    """Return `UnconnectedGradients.NONE` for non-differentiable `ConstantOfShape`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `ConstantOfShape` `LogicalNode`.
        cotangent: Incoming cotangent SSA identifier.

    Returns:
        Tuple of `UnconnectedGradients.NONE` matching `len(node.inputs)`.
    """
    _ = graph, cotangent
    return tuple(UnconnectedGradients.NONE for _ in node.inputs)


def ensure_ecosystem_vjp_harmony() -> bool:
    """Ensure all `zero-*` VJP registrations coexist regardless of import order.

    When `zero_flax` is imported prior to `zero_mlx`, `zero_flax` populates
    `_VJP_REGISTRY` with `"Where"`, which would collide with `zero_mlx.new_ops`'s
    module-level `@register_vjp("Where")` decorator. Clearing `_VJP_REGISTRY`
    immediately before first import of `zero_mlx`, restoring `zero_flax`'s canonical
    compiler VJP table, and registering `"Permute"`, `"Cast"`, `"Concat"`,
    `"Concatenate"`, `"ConstantOfShape"`, and `"ConvGeneralDilated"` rules makes
    arbitrary frontend import orderings and multi-dialect reverse-mode AD total.

    Returns:
        `True` once both `zero_mlx` and `zero_flax` are loaded in `sys.modules`.
    """
    if "zero_mlx" not in sys.modules:
        _VJP_REGISTRY.clear()
        import zero_mlx as _zmx

        _ = _zmx
    from zero_flax.nnx.state import _restore_canonical_compiler_vjp_registry

    _restore_canonical_compiler_vjp_registry()
    _VJP_REGISTRY["Permute"] = _permute_vjp_rule
    _VJP_REGISTRY["Cast"] = _cast_vjp_rule
    _VJP_REGISTRY["Concat"] = _concatenate_vjp_rule
    _VJP_REGISTRY["Concatenate"] = _concatenate_vjp_rule
    _VJP_REGISTRY["ConstantOfShape"] = _constant_of_shape_vjp_rule
    _VJP_REGISTRY["ConvGeneralDilated"] = _conv_general_dilated_vjp_rule
    return "zero_mlx" in sys.modules and "zero_flax" in sys.modules


_HARMONIZED: bool = ensure_ecosystem_vjp_harmony()

__all__ = ["ensure_ecosystem_vjp_harmony"]
