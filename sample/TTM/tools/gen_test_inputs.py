#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Split a prepared window NPZ into per-window ``.npy`` files.

For the deployed forecasters-only graph (``export_onnx.py --split``) pass
``--split`` with the model/source dirs: each window is preprocessed on the
host (masked scaler + LOWESS + residual extraction, see
``ttm_host_prepost.py``) and written as two ``.npy`` files (scaled/residual)
per window, plus one ``<tag>_loc.npy`` and one ``<tag>_scale.npy`` holding
the per-window scaler statistics the samples need for inverse scaling.

The plain (non-split) mode writes the raw 512-point windows and is kept for
the host-side accuracy tools only; the device samples take the preprocessed
split inputs.

Usage:
    python gen_test_inputs.py --windows windows/electricity_H.npz \
        --out_dir datasets/test --split \
        --model_dir <hf snapshot> --source_dir <granite-tsfm source>
"""

import argparse
import os

import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", required=True, help="NPZ from prepare_gift_data.py")
    ap.add_argument("--out_dir", required=True, help="directory for per-window .npy files")
    ap.add_argument("--prefix", default="", help="optional file name prefix")
    ap.add_argument(
        "--split",
        action="store_true",
        help="Emit the two scaled-space inputs of the forecasters-only graph.",
    )
    ap.add_argument("--model_dir", help="Local HF snapshot dir (required with --split).")
    ap.add_argument("--source_dir", help="granite-tsfm source tree (required with --split).")
    return ap.parse_args()


def main():
    args = parse_args()
    data = np.load(args.windows)
    past = data["past_values"].astype(np.float32)
    tag = args.prefix or os.path.splitext(os.path.basename(args.windows))[0]
    mask = data["past_observed_mask"].astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.split:
        import ttm_host_prepost

        pp = ttm_host_prepost.HostPrePost(args.model_dir, args.source_dir)
        scaled, _, residual, _, loc, scale = pp.preprocess(past, mask)
        for i in range(past.shape[0]):
            for name, arr in (("scaled", scaled[i]), ("residual", residual[i])):
                np.save(
                    os.path.join(args.out_dir, "%s_%03d_%s.npy" % (tag, i, name)), arr
                )
        # Per-window scaler statistics [N,1,1]; the samples use them for the
        # inverse scaling on the host side of the split.
        np.save(os.path.join(args.out_dir, "%s_loc.npy" % tag), loc.numpy())
        np.save(os.path.join(args.out_dir, "%s_scale.npy" % tag), scale.numpy())
        print(
            "wrote %d split input windows (2 .npy each + loc/scale) to %s"
            % (past.shape[0], args.out_dir)
        )
        return

    for i in range(past.shape[0]):
        np.save(os.path.join(args.out_dir, "%s_%03d.npy" % (tag, i)), past[i])
    print("wrote %d windows to %s" % (past.shape[0], args.out_dir))


if __name__ == "__main__":
    main()
