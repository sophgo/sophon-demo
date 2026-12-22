#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#
"""TTM R3 (TinyTimeMixer, granite-timeseries-ttm-r3) SAIL example.

The deployed BModel is the forecasters-only split graph (see
``tools/export_onnx.py --split``): the windows are preprocessed on the HOST
(``tools/gen_test_inputs.py --split`` with the official PyTorch code), so
this script feeds the two scaled-space tensors and saves the two raw
forecaster quantile tensors:

    scaled      float32 [1, 512, 1]
    residual    float32 [1, 90, 1]
  ->
    trend_quantile float32 [1, 9, 30, 1]
    resid_quantile float32 [1, 9, 30, 1]

The point forecasts are exactly ``quantile[:, 4]`` (the median row); the
quantile merge, median sum and inverse scaling run on the host
(``tools/ttm_host_prepost.py``), which keeps them bit-exact with the
official model.  Why the split: the LOWESS Tukey reweighting is
numerically ill-conditioned on heavily masked windows, so it must not run
inside a compiled graph (BUG-015, see docs/test_report.md).

Timing convention (identical in the C++ sample): per window, preprocess,
inference and postprocess are measured separately; the summary reports the
mean over all windows after a warm-up pass so both implementations can be
compared directly.
"""

import argparse
import glob
import os
import time

import numpy as np
import sophon.sail as sail

CONTEXT_LENGTH = 512
RESIDUAL_LENGTH = 90
PREDICTION_LENGTH = 30
QUANTILE_NUM = 9
WARMUP_LOOPS = 5


class TTM:
    def __init__(self, args):
        self.version = "1.1.0"
        self.net = sail.Engine(args.bmodel, args.dev_id, sail.IOMode.SYSIO)
        self.graph_name = self.net.get_graph_names()[0]
        self.input_names = self.net.get_input_names(self.graph_name)
        expected = ["residual", "scaled"]
        if sorted(self.input_names) != sorted(expected):
            raise RuntimeError(
                "unexpected BModel inputs %s (expected %s)"
                % (self.input_names, expected)
            )
        self.output_names = self.net.get_output_names(self.graph_name)
        self.trend_name, self.resid_name = self._resolve_outputs()
        self.preprocess_time = 0.0
        self.inference_time = 0.0
        self.postprocess_time = 0.0

    def _resolve_outputs(self):
        """Locate the two quantile outputs by shape, not by name.

        TPU-MLIR appends the producing op type to the output name (e.g.
        ``trend_quantile_Permute``), so the exact spelling is not part of the
        contract; both outputs have shape ``[1,9,30,1]`` and the graph order
        is trend first (same order as ``--output_names``).
        """
        quantiles = [
            name
            for name in self.output_names
            if tuple(self.net.get_output_shape(self.graph_name, name))
            == (1, QUANTILE_NUM, PREDICTION_LENGTH, 1)
        ]
        if len(quantiles) != 2:
            raise RuntimeError(
                "cannot identify the two quantile outputs among %s"
                % self.output_names
            )
        return quantiles[0], quantiles[1]

    def preprocess(self, scaled, residual):
        scaled = np.asarray(scaled, dtype=np.float32).reshape(-1)
        residual = np.asarray(residual, dtype=np.float32).reshape(-1)
        if scaled.size != CONTEXT_LENGTH:
            raise ValueError(
                "expected %d scaled points, got %d"
                % (CONTEXT_LENGTH, scaled.size)
            )
        if residual.size != RESIDUAL_LENGTH:
            raise ValueError(
                "expected %d residual points, got %d"
                % (RESIDUAL_LENGTH, residual.size)
            )
        if not (np.isfinite(scaled).all() and np.isfinite(residual).all()):
            raise ValueError("input contains NaN or Inf")
        return (
            scaled.reshape(1, CONTEXT_LENGTH, 1),
            residual.reshape(1, RESIDUAL_LENGTH, 1),
        )

    def forecast(self, scaled, residual):
        return self.net.process(
            self.graph_name,
            {
                "scaled": scaled,
                "residual": residual,
            },
        )

    def postprocess(self, outputs):
        return {
            "trend_quantile": np.asarray(outputs[self.trend_name]).reshape(
                QUANTILE_NUM, PREDICTION_LENGTH, 1
            ),
            "resid_quantile": np.asarray(outputs[self.resid_name]).reshape(
                QUANTILE_NUM, PREDICTION_LENGTH, 1
            ),
        }

    def __call__(self, path):
        # Reading the windows is part of preprocess so that the Python and
        # C++ samples time the same work: the C++ sample reads the files
        # inside its preprocess stage as well.
        start = time.time()
        scaled, residual = self.preprocess(load_input(path, "scaled"),
                                           load_input(path, "residual"))
        self.preprocess_time += time.time() - start

        start = time.time()
        raw = self.forecast(scaled, residual)
        self.inference_time += time.time() - start

        start = time.time()
        outputs = self.postprocess(raw)
        self.postprocess_time += time.time() - start
        return outputs


def load_input(path, tag):
    """Read one scaled-space input pair member.

    ``path`` is either the window tag prefix or the full
    ``<tag>_scaled.npy`` path (as produced by ``gen_test_inputs.py
    --split``); the member is ``<prefix>_<tag>.npy``.
    """
    suffix = "_scaled.npy"
    if path.endswith(suffix):
        path = path[: -len(suffix)]
    return np.load(path + "_" + tag + ".npy")


def main(args):
    if not os.path.exists(args.input):
        raise FileNotFoundError("%s does not exist" % args.input)
    if not os.path.exists(args.bmodel):
        raise FileNotFoundError("%s does not exist" % args.bmodel)

    if os.path.isdir(args.input):
        # One window = a `<tag>_scaled.npy` + `<tag>_residual.npy` pair, as
        # written by tools/gen_test_inputs.py --split.  The same set feeds
        # the C++ sample.
        files = sorted(glob.glob(os.path.join(args.input, "*_scaled.npy")))
    else:
        if not args.input.endswith("_scaled.npy"):
            raise ValueError(
                "single-window input must be a *_scaled.npy pair from "
                "tools/gen_test_inputs.py --split"
            )
        files = [args.input]
    if not files:
        raise RuntimeError("no *_scaled.npy input found under %s" % args.input)

    ttm = TTM(args)
    os.makedirs(args.output_dir, exist_ok=True)

    # Warm-up: first SAIL call includes device-side setup and must not be
    # counted, matching bmrt_test and the C++ sample.
    warm = ttm.preprocess(load_input(files[0], "scaled"),
                          load_input(files[0], "residual"))
    for _ in range(WARMUP_LOOPS):
        ttm.forecast(*warm)

    total_start = time.time()
    for path in files:
        prefix = path[: -len("_scaled.npy")]
        name = os.path.basename(prefix)
        outputs = ttm(path)
        trend_q = outputs["trend_quantile"]
        resid_q = outputs["resid_quantile"]
        # The C++ sample writes the NPY files inside its postprocess stage,
        # so add the save time here as well to keep the summaries comparable.
        save_start = time.time()
        np.save(os.path.join(args.output_dir, name + "_trend_quantile.npy"),
                trend_q)
        np.save(os.path.join(args.output_dir, name + "_resid_quantile.npy"),
                resid_q)
        ttm.postprocess_time += time.time() - save_start
        print(
            "[INFO]: %s -> trend_quantile %s resid_quantile %s"
            % (name, trend_q.shape, resid_q.shape)
        )

    title = "SUMMARY: TTM R3 forecast (split graph)"
    print("#" * 28)
    print(title)
    print("#" * 28)
    loops = len(files)
    print("[ TTM preprocess_time]  loops: %4d avg: %.3f ms"
          % (loops, ttm.preprocess_time / loops * 1000))
    print("[ TTM  inference_time]  loops: %4d avg: %.3f ms"
          % (loops, ttm.inference_time / loops * 1000))
    print("[TTM postprocess_time]  loops: %4d avg: %.3f ms"
          % (loops, ttm.postprocess_time / loops * 1000))
    wall = time.time() - total_start
    print("[        TTM   total  ]  loops: %4d avg: %.3f ms"
          % (loops, wall / loops * 1000))
    print("[        TTM    speed  ]  windows/s: %.2f" % (loops / wall))
    print("all done.")


def argsparser():
    parser = argparse.ArgumentParser(prog=__file__)
    parser.add_argument(
        "--input",
        type=str,
        default="../datasets/test",
        help="a *_scaled.npy window or a directory of split windows",
    )
    parser.add_argument(
        "--bmodel",
        type=str,
        default="../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel",
        help="path of bmodel",
    )
    parser.add_argument("--dev_id", type=int, default=0, help="dev id")
    parser.add_argument("--output_dir", type=str, default="./results", help="output directory")
    return parser.parse_args()


if __name__ == "__main__":
    main(argsparser())
