#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Compare an ONNX model against the frozen PyTorch baseline NPZ.

For the deployed forecasters-only graph (``export_onnx.py --split``) the
comparison is end-to-end: the frozen raw-window baseline is preprocessed on
the host (ttm_host_prepost.HostPrePost), the graph runs on the two
scaled-space inputs (scaled/residual), and the host merges + inverse-scales
the two quantile outputs before comparing against the frozen full-model
point/quantile reference.
"""

import argparse

import numpy as np
import onnxruntime as ort

import ttm_host_prepost
from export_onnx import DEFAULT_SOURCE


def cosine(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--baseline", required=True, help="NPZ produced by eval_baseline.py")
    ap.add_argument("--model_dir", required=True, help="Local HF snapshot dir.")
    ap.add_argument("--source_dir", default=DEFAULT_SOURCE, help="granite-tsfm source tree")
    args = ap.parse_args()

    base = np.load(args.baseline)
    pp = ttm_host_prepost.HostPrePost(args.model_dir, args.source_dir)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_shapes = [t.shape for t in sess.get_inputs()]
    split = len(in_shapes) == 2 and in_shapes[1][1] != in_shapes[0][1]

    point_err, quant_err = [], []
    cos_p, cos_q = [], []
    for i in range(base["past"].shape[0]):
        pv = base["past"][i].reshape(1, -1).astype(np.float32)
        pm = np.ones_like(pv, dtype=np.float32)
        ref_p = base["point"][i].reshape(1, -1, 1)
        ref_q = base["quantiles"][i].reshape(9, -1, 1)[None]
        if split:
            scaled, _, residual, _, loc, scale = pp.preprocess(pv, pm)
            tq, rq = sess.run(None, {
                "scaled": scaled.reshape(1, -1, 1),
                "residual": residual.reshape(1, -1, 1),
            })
            pred_p, pred_q = pp.postprocess(
                tq.reshape(1, 9, 30), rq.reshape(1, 9, 30), loc, scale,
            )
            pred_p = pred_p.reshape(1, -1, 1)
            pred_q = pred_q.reshape(1, 9, -1, 1)
        else:
            out = sess.run(None, {
                "past_values": pv.reshape(1, -1, 1),
                "past_observed_mask": pm.reshape(1, -1, 1),
            })
            pred_p, pred_q = out[0], out[1]  # [1,30,1], [1,9,30,1]
        point_err.append(np.abs(pred_p - ref_p).max())
        quant_err.append(np.abs(pred_q - ref_q).max())
        cos_p.append(cosine(pred_p, ref_p))
        cos_q.append(cosine(pred_q, ref_q))

    print(f"point   max_abs_err = {np.max(point_err):.3e}  cos = {np.min(cos_p):.8f}")
    print(f"quant   max_abs_err = {np.max(quant_err):.3e}  cos = {np.min(cos_q):.8f}")


if __name__ == "__main__":
    main()
