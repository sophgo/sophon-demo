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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def test_alpha_downscale_matches_teacher_half_pixel_centres():
    from inference import resize_alpha
    import torch
    for shape in [(3, 5), (10, 11), (1, 2)]:
        alpha = np.random.default_rng(12).random((7, 8)).astype(np.float32)
        ref = torch.nn.functional.interpolate(torch.from_numpy(alpha)[None, None],
                                              size=shape, mode="bilinear", align_corners=False)
        np.testing.assert_allclose(resize_alpha(alpha, shape[::-1]), ref[0, 0], atol=1e-6)


def test_obj_state_is_captured_after_consuming_obj():
    from inference import generate

    class Sequence:
        def __init__(self):
            self.seen = []

        def decode(self, token, position):
            self.seen.append((token, position))
            return {77: 152678, 152678: 151645}[token], np.array([[token]])

    sequence = Sequence()
    ids, states = generate(77, sequence.decode, 9, 8)
    assert sequence.seen == [(77, 9), (152678, 10)]
    assert ids == [77, 152678]
    assert [state.item() for state in states] == [152678]


def test_invalid_or_incomplete_boxes_cannot_shift_instance_alignment():
    from inference import parse_boxes

    assert parse_boxes("<ref>dog</ref><box><1><2><99><88><OBJ></box>", True) == [
        [0.001, 0.002, 0.099, 0.088]]
    assert parse_boxes("None", False) == []
    import pytest
    with pytest.raises(ValueError):
        parse_boxes("<box><100><7><50><9><OBJ></box>", True)
