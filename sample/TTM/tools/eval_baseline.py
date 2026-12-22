#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Run the official PyTorch baseline on prepared GIFT-Eval windows.

Loads the pinned ``TinyTimeMixerForDecomposedPrediction`` checkpoint, runs
the official zero-shot forward over every window of the prepared NPZ files,
and stores the point / quantile forecasts together with the ground truth so
that ONNX / BModel / SAIL / BMRT outputs can be compared against a frozen
reference.

Usage:
    python eval_baseline.py --model_dir <hf snapshot> --windows <dir> \
        --out <output.npz>
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

DEFAULT_SOURCE = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "models", "origin", "granite-tsfm", "source",
    )
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True, help="Local HF snapshot dir.")
    parser.add_argument("--windows", required=True, help="Directory holding *.npz windows.")
    parser.add_argument("--out", required=True, help="Output NPZ for predictions.")
    parser.add_argument("--source_dir", default=DEFAULT_SOURCE)
    return parser.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, os.path.abspath(args.source_dir))
    from tsfm_public.models.tinytimemixer import TinyTimeMixerForDecomposedPrediction  # noqa: E402

    model = TinyTimeMixerForDecomposedPrediction.from_pretrained(args.model_dir)
    model.eval()

    npz_files = sorted(glob.glob(os.path.join(args.windows, "*.npz")))
    if not npz_files:
        raise SystemExit(f"no .npz windows found under {args.windows}")

    point_all, quant_all, future_all, past_all = [], [], [], []
    meta_all = []
    for path in npz_files:
        data = np.load(path)
        past = data["past_values"]            # [N, 512]
        mask = data["past_observed_mask"]      # [N, 512]
        future = data["future_values"]         # [N, 30]
        for i in range(past.shape[0]):
            pv = torch.from_numpy(past[i]).view(1, -1, 1)
            pm = torch.from_numpy(mask[i]).view(1, -1, 1)
            with torch.no_grad():
                out = model(
                    past_values=pv,
                    past_observed_mask=pm,
                    return_loss=False,
                    return_dict=True,
                )
            point_all.append(out.prediction_outputs.squeeze(-1).numpy())  # [1,30]
            quant_all.append(out.quantile_outputs.squeeze(-1).numpy())    # [9,30]
            future_all.append(future[i])
            past_all.append(past[i])
            meta_all.append({"file": os.path.basename(path), "index": int(i)})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        point=np.stack(point_all).astype(np.float32),
        quantiles=np.stack(quant_all).astype(np.float32),
        future=np.stack(future_all).astype(np.float32),
        past=np.stack(past_all).astype(np.float32),
    )
    with open(args.out.replace(".npz", ".meta.json"), "w", encoding="utf-8") as f:
        json.dump({"windows": meta_all}, f, indent=2)
    print(f"saved {len(point_all)} predictions to {args.out}")


if __name__ == "__main__":
    main()
