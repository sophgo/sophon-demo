#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Prepare fixed univariate evaluation windows from GIFT-Eval.

The official TTM R3 zero-shot evaluation uses the Salesforce GIFT-Eval
benchmark.  This tool materialises a deterministic set of
``[past 512 -> future 30]`` univariate windows from the official HF dataset
splits so that:

* the PyTorch baseline, the exported ONNX graph, the compiled BModels and
  both inference runtimes all consume *identical* inputs;
* accuracy and cross-implementation comparisons are reproducible offline.

For every requested dataset/frequency the window is taken from the *end* of
the series, which is where the official ``gift_eval.data.Dataset.test_data``
places the test instances (``generate_instances`` on the tail).  The model
contract is fixed at 512 -> 30, so the last 512 observations form the context
and the following 30 are the ground truth.  Each window holds:

  past_values        float32 [512]
  past_observed_mask float32 [512]   (all ones; NaN series are skipped)
  future_values      float32 [30]    (ground truth, kept for metric tools)

All arrays are stored in a single NPZ per window set, plus a metadata JSON
with dataset, split, window indices and offsets (the dataset revision is
pinned by scripts/download.sh).

Usage:
    python prepare_gift_data.py --data_root <gift_eval_root> \
        --spec electricity:H --test_num 32 --out_dir <output>
"""

import argparse
import json
import os

import numpy as np

DEFAULT_DATA_ROOT = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "datasets", "gift_eval",
    )
)

# Official default evaluation settings baked into the upstream repo; the
# point of this tool is reproducibility, so we keep them visible here.
CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 30


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_root",
        default=DEFAULT_DATA_ROOT,
        help="Local snapshot of the Salesforce/GiftEval HF dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--spec",
        action="append",
        required=True,
        help="Repeatable '<dataset>:<freq>' selector, e.g. --spec electricity:H. "
        "Available under data_root: one directory per dataset, one arrow file "
        "per frequency.",
    )
    parser.add_argument("--test_num", type=int, default=32, help="windows to emit per spec.")
    parser.add_argument("--out_dir", required=True, help="output directory for NPZ/JSON files.")
    return parser.parse_args()


def _load_series(data_root, dataset, freq):
    """Load one (dataset, freq) config of the HF snapshot as a 2D float array.

    ``Salesforce/GiftEval`` stores each config as a single ``train`` split that
    holds the complete series; the official evaluation code derives its test
    instances from the tail of those series (see the module docstring).
    """
    import datasets  # imported lazily so --help stays light

    pattern = os.path.join(data_root, dataset, freq, "data-*.arrow")
    import glob

    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no arrow files match {pattern}")
    ds = datasets.Dataset.from_file(files[0])
    target = ds["target"]
    arr = np.asarray([np.asarray(t, dtype=np.float32) for t in target], dtype=np.float32)
    return arr


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = {
        "context_length": CONTEXT_LENGTH,
        "prediction_length": PREDICTION_LENGTH,
        "windows": [],
    }

    total = 0
    for spec in args.spec:
        if ":" not in spec:
            raise SystemExit(f"invalid --spec {spec!r}, expected '<dataset>:<freq>'")
        dataset, freq = spec.split(":", 1)
        series = _load_series(args.data_root, dataset, freq)

        need = CONTEXT_LENGTH + PREDICTION_LENGTH

        def window_of(s):
            return s[-need:]

        # GIFT-Eval leaves missing values as NaN; the official adapters impute
        # them, but for a fixed univariate contract we keep only series whose
        # window is fully finite so the observed mask is all ones.
        usable = [
            i
            for i, s in enumerate(series)
            if s.shape[0] >= need and bool(np.isfinite(window_of(s)).all())
        ]
        if not usable:
            raise SystemExit(f"{spec}: no series with a finite tail of {need}")
        usable = usable[: args.test_num]
        if len(usable) < args.test_num:
            print(f"warning: {spec}: only {len(usable)} usable series "
                  f"(requested {args.test_num})")

        past, mask, future, offsets = [], [], [], []
        for idx in usable:
            s = series[idx]
            window = window_of(s)
            past.append(window[:CONTEXT_LENGTH])
            mask.append(np.ones(CONTEXT_LENGTH, dtype=np.float32))
            future.append(window[CONTEXT_LENGTH:])
            offsets.append(int(s.shape[0] - need))
        past = np.stack(past).astype(np.float32)          # [N, 512]
        mask = np.stack(mask).astype(np.float32)          # [N, 512]
        future = np.stack(future).astype(np.float32)      # [N, 30]

        name = f"{dataset}_{freq}"
        npz_path = os.path.join(args.out_dir, f"{name}.npz")
        np.savez(
            npz_path,
            past_values=past,
            past_observed_mask=mask,
            future_values=future,
        )
        manifest["windows"].append(
            {
                "dataset": dataset,
                "freq": freq,
                "split": "test",
                "series_indices": [int(i) for i in usable],
                "window_offsets": offsets,
                "num_windows": int(past.shape[0]),
                "series_length_used": int(series[usable[0]].shape[0]) if usable else 0,
                "npz": os.path.basename(npz_path),
            }
        )
        total += past.shape[0]
        print(f"{name}: wrote {past.shape[0]} windows -> {npz_path}")

    meta_path = os.path.join(args.out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"total {total} windows; metadata -> {meta_path}")


if __name__ == "__main__":
    main()
