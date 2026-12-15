#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def test_score_pairs_by_overlap_and_counts_unmatched_instances():
    from evaluate import match_boxes
    a = [0., 0., .25, .5]
    b = [.75, 0., 1., .5]
    assert match_boxes([a, b], [b, a]) == [(0, 1, 1.), (1, 0, 1.)]
    assert match_boxes([a, b], [b]) == [(1, 0, 1.)]


def test_alpha_compares_probabilities_and_thresholded_support():
    from evaluate import mask_scores
    mae, iou = mask_scores(np.array([[0., .8]]), np.array([[.6, .6]]))
    assert np.isclose(mae, .4)
    assert iou == .5
