#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Rewrite the exported R3 ONNX graph into a TPU-MLIR friendly form.

``tools/export_onnx.py`` produces a faithful opset-18 graph.  TPU-MLIR 1.30.2
cannot consume it as-is; this tool applies purely mechanical,
semantics-preserving rewrites and writes the deployable ONNX:

1. constant folding with onnxsim (also folds the ``Constant`` node soup the
   dynamo exporter emits into real initializers);
2. ``ReduceMean`` axes input -> attribute, opset 18 -> 17 (the importer's
   optimisation patterns only match the pre-18 operator form);
3. ``CastLike`` -> ``Cast`` (no TPU-MLIR importer support; the target dtype is
   resolved from ONNX shape inference);
4. ``TopK`` on a non-trailing axis is wrapped in explicit ``Transpose`` nodes
   (the struct-optimise pass inserts its own transposes and then aborts with a
   duplicate-name assertion when two such ``TopK`` ops exist; only the full
   graph has ``TopK`` — the split graph keeps median on the host, so this
   step is a no-op there).

Nothing here changes the arithmetic; ``tools/compare_onnx.py`` is used to
confirm the committed graph still matches the frozen PyTorch baseline.

Usage:
    python prepare_tpu_onnx.py --onnx ttm_r3.onnx --output ttm_r3_tpu.onnx --split
    python prepare_tpu_onnx.py --onnx ttm_r3_full.onnx --output ttm_r3_full_tpu.onnx
"""

import argparse
import os

import numpy as np
import onnx
import onnxsim
from onnx import helper, numpy_helper


def _fold_constants(model, input_shapes):
    simplified, ok = onnxsim.simplify(model, overwrite_input_shapes=input_shapes)
    if not ok:
        raise SystemExit("onnxsim could not validate the simplified model")
    return simplified


def _reducemean_to_attribute(model):
    """Move the axes input of ``ReduceMean`` (opset 18) into an attribute."""
    axes_of = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type != "ReduceMean" or len(node.input) < 2:
            continue
        axes = np.atleast_1d(axes_of[node.input[1]])
        for attr in [a for a in node.attribute if a.name != "keepdims"]:
            node.attribute.remove(attr)
        node.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
        del node.input[1]


def _drop_unused_initializers(model):
    used = {name for node in model.graph.node for name in node.input}
    keep = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)


def _castlike_to_cast(model):
    """Replace ``CastLike`` with ``Cast`` using the statically known dtype."""
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    info = {}
    for value in list(inferred.graph.value_info) + list(inferred.graph.input) + \
            list(inferred.graph.output):
        info[value.name] = value
    for node in model.graph.node:
        if node.op_type != "CastLike":
            continue
        target = info.get(node.input[1])
        if target is None or not target.type.tensor_type.elem_type:
            raise SystemExit(
                "cannot resolve the CastLike target dtype of %r" % node.input[1]
            )
        to = int(target.type.tensor_type.elem_type)
        node.CopyFrom(
            helper.make_node(
                "Cast", [node.input[0]], list(node.output), name=node.name, to=to
            )
        )


def _wrap_topk_axis(model):
    """Move a non-trailing ``TopK`` axis to the last dim with transposes."""
    rank = len(model.graph.input[0].type.tensor_type.shape.dim)
    nodes, wrapped = [], 0
    for node in model.graph.node:
        if node.op_type != "TopK":
            nodes.append(node)
            continue
        axis = next((a.i for a in node.attribute if a.name == "axis"), -1)
        axis = axis % rank
        if axis == rank - 1:
            nodes.append(node)
            continue
        perm = [p for p in range(rank) if p != axis] + [axis]
        inv = [0] * rank
        for pos, p in enumerate(perm):
            inv[p] = pos
        nodes.append(
            helper.make_node(
                "Transpose", [node.input[0]], ["topk_in_%d" % wrapped],
                perm=perm, name="topk_in_%d" % wrapped,
            )
        )
        nodes.append(
            helper.make_node(
                "TopK", ["topk_in_%d" % wrapped, node.input[1]],
                ["topk_v_%d" % wrapped, "topk_i_%d" % wrapped],
                axis=rank - 1, largest=0, sorted=1, name="topk_%d" % wrapped,
            )
        )
        for src, dst, tag in (
            ("topk_v_%d", node.output[0], "out"),
            ("topk_i_%d", node.output[1], "idx"),
        ):
            nodes.append(
                helper.make_node(
                    "Transpose", [src % wrapped], [dst],
                    perm=inv, name="topk_%s_%d" % (tag, wrapped),
                )
            )
        wrapped += 1
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def reconcile(model, input_shapes):
    """Apply every rewrite needed by the TPU-MLIR 1.30.2 ONNX importer."""
    model = _fold_constants(model, input_shapes)
    _reducemean_to_attribute(model)
    _drop_unused_initializers(model)
    _castlike_to_cast(model)
    _wrap_topk_axis(model)
    for opset in model.opset_import:
        if opset.domain == "":
            opset.version = 17
    # onnx 1.14 (the version shipped in the TPU-MLIR image) refuses ir_version
    # 10; nothing in this graph needs anything newer than 9.
    model.ir_version = 9
    return model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", required=True, help="graph produced by export_onnx.py")
    ap.add_argument("--output", required=True, help="TPU-MLIR ready graph")
    ap.add_argument("--context_length", type=int, default=512)
    ap.add_argument("--num_channels", type=int, default=1)
    ap.add_argument(
        "--split",
        action="store_true",
        help="Input for the forecasters-only graph exported with "
        "export_onnx.py --split (scaled at context length, residual at "
        "residual_context_length).",
    )
    ap.add_argument(
        "--residual_context_length",
        type=int,
        default=90,
        help="Residual context length of the split graph (default: %(default)s).",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    if args.split:
        shapes = {
            "scaled": [1, args.context_length, args.num_channels],
            "residual": [1, args.residual_context_length, args.num_channels],
        }
    else:
        shapes = {
            name: [1, args.context_length, args.num_channels]
            for name in ("past_values", "past_observed_mask")
        }
    model = reconcile(onnx.load(args.onnx), shapes)
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    onnx.save_model(model, args.output)
    print(
        "wrote %s: %d nodes, opset %d, ir_version %d"
        % (
            args.output,
            len(model.graph.node),
            model.opset_import[0].version,
            model.ir_version,
        )
    )


if __name__ == "__main__":
    main()
