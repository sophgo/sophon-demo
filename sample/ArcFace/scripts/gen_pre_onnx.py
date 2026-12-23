#!/usr/bin/env python3
"""由 w600k_r50.onnx 生成 w600k_r50_pre.onnx。

在模型输入后插入 (x - 127.5) * 0.0078125，输入名保持 input.1 不变，
这样 bmodel 的输入是 0~255 的原始像素，推理例程无需再做归一化。
需在 TPU-MLIR 环境中运行（依赖 onnx）。

用法: python3 gen_pre_onnx.py models/onnx/w600k_r50.onnx models/onnx/w600k_r50_pre.onnx
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

MEAN = 127.5
SCALE = 0.0078125


def main(src, dst):
    model = onnx.load(src)
    graph = model.graph
    inp = graph.input[0].name
    mean = numpy_helper.from_array(np.full((1, 3, 1, 1), MEAN, dtype=np.float32), "pre_mean")
    scale = numpy_helper.from_array(np.full((1, 3, 1, 1), SCALE, dtype=np.float32), "pre_scale")
    sub_out, mul_out = "pre_sub_out", "input.1_norm"

    old_nodes = list(graph.node)
    del graph.node[:len(graph.node)]
    consumers = 0
    for node in old_nodes:
        for i, name in enumerate(node.input):
            if name == inp:
                node.input[i] = mul_out
                consumers += 1
    if consumers == 0:
        raise SystemExit("no node consumes graph input %s" % inp)

    pre_nodes = [
        helper.make_node("Sub", [inp, "pre_mean"], [sub_out], name="pre_sub"),
        helper.make_node("Mul", [sub_out, "pre_scale"], [mul_out], name="pre_mul"),
    ]
    graph.initializer.extend([mean, scale])
    graph.node.extend(pre_nodes + old_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print("generated %s (input %s, %d consumers rewired)" % (dst, inp, consumers))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
