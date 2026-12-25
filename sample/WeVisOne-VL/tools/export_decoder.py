#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Export the trained one-instance decoder. All graph inputs use FP32."""

import argparse
from pathlib import Path

import torch
from wevisone_vl.config import Qwen3VLSegConfig
from wevisone_vl.feature_bridge import premerge_tokens_to_2d
from wevisone_vl.mask_decoder import WeVisOneMaskDecoder


class MaskPredictor(torch.nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, queries, feature):
        """Apply each query's learned 1x1 kernel using a supported matmul."""
        parameters = self.kernel(queries)
        scores = torch.matmul(parameters[:, :-1], feature[0].flatten(1))
        return (scores + parameters[:, -1:]).reshape(-1, *feature.shape[-2:])


class Decoder(torch.nn.Module):
    def __init__(self, weights, grid):
        """Load the released sidecar and fix the patch grid for this graph."""
        super().__init__()
        side = torch.load(weights / "mask_decoder.pt", map_location="cpu", weights_only=True)
        cfg = Qwen3VLSegConfig.from_dict(side["cfg"])
        if tuple(cfg.vision_feature_layers) != (5, 11, 17, 23) or side["seg_token_id"] != 152678:
            raise ValueError("unexpected WeVisOne-VL decoder configuration")
        # ``llm_dim`` (2560 for 4B, 2048 for 2B) is the input width of the
        # <OBJ> content projection stored in the sidecar.
        llm_dim = int(side["state_dict"]["query_builder.content_proj.weight"].shape[1])
        self.llm_dim = llm_dim
        self.model = WeVisOneMaskDecoder([1024] * 4, llm_dim, cfg)
        self.model.load_state_dict(side["state_dict"], strict=True)
        self.model.mask_predictor = MaskPredictor(self.model.mask_predictor.kernel)
        self.grid = grid
        self.merge = side["spatial_merge_size"]

    def forward(self, rgb, layer5, layer11, layer17, layer23, hidden, box):
        """Decode one normalized xyxy box into full-canvas logits."""
        levels = [premerge_tokens_to_2d(x, self.grid, self.merge)
                  for x in (layer5, layer11, layer17, layer23)]
        return self.model.decode(rgb, levels, hidden, box, self.grid)["mask_logits"]


def prepare_tpu_graph(path):
    """Preserve the one-query sampling layout and accept FP32 box Fourier features."""
    import onnx
    from onnx import helper

    model = onnx.load(path)
    info = onnx.shape_inference.infer_shapes(model).graph.value_info
    shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in info}
    nodes = []
    count = 0
    for op in model.graph.node:
        if op.op_type != "GridSample":
            nodes.append(op)
            continue
        grid, output = op.input[1], op.output[0]
        if shapes.get(grid) != (8, 1, 4, 2):
            raise ValueError(f"unexpected deformable sampling grid {grid}: {shapes.get(grid)}")
        # The two identical queries give identical samples. Reduce back to one.
        nodes.append(helper.make_node("Concat", [grid, grid], [grid + "_two_queries"], axis=1))
        op.input[1] = grid + "_two_queries"
        op.output[0] = output + "_two_queries"
        nodes.append(op)
        nodes.append(helper.make_node("ReduceMean", [op.output[0]], [output], axes=[2], keepdims=1))
        count += 1
    if count != 24:
        raise ValueError(f"expected 24 decoder GridSample operations, found {count}")
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Cut immediately before the box MLP. Its phase reaches 2*pi*2**31.
    # Only these 256 input numbers are evaluated by the host in FP32.
    box_encoding = "/query_builder/box_position/Concat_output_0"
    if sum(box_encoding in op.input for op in nodes) != 1:
        raise ValueError("expected one consumer of the Fourier box encoding")
    for op in model.graph.node:
        for i, name in enumerate(op.input):
            if name == box_encoding:
                op.input[i] = "box_fourier"
    model.graph.input.append(helper.make_tensor_value_info("box_fourier", onnx.TensorProto.FLOAT,
                                                           [1, 256]))
    live = {out.name for out in model.graph.output}
    kept = []
    for op in reversed(model.graph.node):
        if any(name in live for name in op.output):
            kept.append(op)
            live.update(op.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    """Export a fixed-grid ONNX model for batch one, one instance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", nargs=2, type=int, default=(16, 16), metavar=("H", "W"))
    args = parser.parse_args()
    h, w = args.grid
    if min(h, w) <= 0 or h % 2 or w % 2:
        parser.error("patch height and width must be positive and even")
    model = Decoder(args.weights, (h, w)).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inputs = (torch.zeros(1, 3, 1024, 1024), *(torch.zeros(h*w, 1024) for _ in range(4)),
              torch.zeros(1, model.llm_dim), torch.tensor([[0.1, 0.2, 0.7, 0.8]]))
    with torch.inference_mode():
        torch.backends.mha.set_fastpath_enabled(False)
        torch.onnx.export(model, inputs, str(args.output), opset_version=17, dynamo=False,
                          input_names=["rgb", "layer5", "layer11", "layer17", "layer23",
                                       "obj_hidden", "box_xyxy"], output_names=["mask_logits"])
    prepare_tpu_graph(args.output)


if __name__ == "__main__":
    main()
