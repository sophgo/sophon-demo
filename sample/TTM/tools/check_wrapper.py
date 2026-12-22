#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Verify the export wrapper against the official R3 forward (eager parity).

``export_onnx.TTMR3ForecastWrapper`` replays the official decomposed forward
so it can be exported.  This tool proves the replay is faithful: it runs the
official model and the wrapper on identical windows and reports the maximum
absolute difference.  Must pass before ONNX conversion, otherwise a mismatch
cannot be attributed to the BModel compiler.

Usage:
    python check_wrapper.py --model_dir <hf snapshot> \
        --baseline <predictions_tail.npz from eval_baseline.py>
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from export_onnx import DEFAULT_SOURCE, TTMR3ForecastWrapper, load_model  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--baseline", required=True, help="NPZ produced by eval_baseline.py (predictions_tail.npz)")
    parser.add_argument("--source_dir", default=DEFAULT_SOURCE)
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model_dir, args.source_dir)
    wrapper = TTMR3ForecastWrapper(model).eval()

    base = np.load(args.baseline)
    point_err, quant_err = [], []
    with torch.no_grad():
        for i in range(base["past"].shape[0]):
            pv = torch.from_numpy(base["past"][i]).view(1, -1, 1)
            pm = torch.ones_like(pv)
            ref = model(
                past_values=pv,
                past_observed_mask=pm,
                return_loss=False,
                return_dict=True,
            )
            eager_p, eager_q = wrapper(pv, pm)
            point_err.append(float((eager_p - ref.prediction_outputs).abs().max()))
            quant_err.append(float((eager_q - ref.quantile_outputs).abs().max()))

    print(f"point max abs diff (wrapper vs official): {max(point_err):.3e}")
    print(f"quant max abs diff (wrapper vs official): {max(quant_err):.3e}")
    if max(point_err) > 1e-4 or max(quant_err) > 1e-4:
        raise SystemExit("wrapper replay diverges from the official forward")
    print("wrapper replay: ok")


if __name__ == "__main__":
    main()
