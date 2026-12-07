#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Compare board predictions with the official checkpoint on the fixed test image."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_boxes(reference, candidate):
    """Maximize total xyxy IoU and return reference/candidate index pairs and scores."""
    if not reference or not candidate:
        return []
    a = np.asarray(reference, float)[:, None, :]
    b = np.asarray(candidate, float)[None, :, :]
    extent = np.maximum(0., np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]))
    intersection = extent.prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - intersection
    iou = intersection / union
    rows, cols = linear_sum_assignment(-iou)
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols)]


def mask_scores(reference, candidate):
    """Compare full-resolution alpha in [0,1] and masks at threshold 0.5."""
    if reference.shape != candidate.shape:
        raise ValueError("alpha sizes differ")
    for x in (reference, candidate):
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("invalid alpha")
    a, b = reference >= .5, candidate >= .5
    union = (a | b).sum()
    return float(np.abs(reference-candidate).mean()), float((a & b).sum()/union if union else 1.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("board", type=Path)
    args = p.parse_args()
    complete = True
    for task in ("referring", "matting"):
        dirs = args.reference / task, args.board / task
        ref, got = [json.loads((d/"result.json").read_text()) for d in dirs]
        for field in ("prompt", "query", "task", "image_size", "rgb_sha256"):
            if got[field] != ref[field]:
                raise ValueError(f"different {field} in reference and board results")
        pairs = match_boxes(ref["boxes"], got["boxes"])
        nr, ng = len(ref["boxes"]), len(got["boxes"])
        if not nr:
            raise ValueError("expected positive reference case")
        complete &= (nr == ng)
        record = dict(task=task, images=1, reference_instances=nr, board_instances=ng,
                      box_iou=sum(v for _, _, v in pairs)/max(nr, ng),
                      measured_runs=len(got["times_s"]), mean_s=float(np.mean(got["times_s"])),
                      times_s=got["times_s"])
        if task == "matting":
            scores = [mask_scores(np.load(dirs[0]/f"alpha-{i}.npy"),
                                  np.load(dirs[1]/f"alpha-{j}.npy")) for i, j, _ in pairs]
            record.update(mask_iou=sum(v for _, v in scores)/max(nr, ng),
                          alpha_mae_matched=float(np.mean([v for v, _ in scores])) if scores else None)
        print(json.dumps(record, allow_nan=False))
    if not complete:
        raise SystemExit("instance counts differ")


if __name__ == "__main__":
    main()
