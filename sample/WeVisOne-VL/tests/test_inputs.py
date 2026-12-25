#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Validate the portable board input against the checkpoint's image processor."""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def test_image_and_prompt_match_processor():
    from transformers import AutoProcessor
    from wevisone_vl.engine import SYSTEM_PROMPT
    from wevisone_vl.prompts import build_prompt
    from inputs import prepare

    folder = Path(os.environ["WEVIS_WEIGHTS"])
    rng = np.random.default_rng(918)
    image = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    prompt = build_prompt("segmentation", "the umbrella")
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ref = processor(text=[text], images=[image], return_tensors="pt")
    tokens, pixels = prepare(folder, image, prompt)
    np.testing.assert_array_equal(tokens, ref.input_ids.numpy())
    np.testing.assert_allclose(pixels, ref.pixel_values.numpy(), atol=2e-7, rtol=0)


def test_rope_positions_compress_visual_spatial_grid():
    from inputs import rope_positions
    tokens = [101, 151655, 151655, 151655, 151655, 99]
    np.testing.assert_array_equal(rope_positions(tokens, 4, 4), [
        [0, 1, 1, 1, 1, 3], [0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3],
    ])


def test_premerge_layer_order_and_bilinear_lookup():
    from inputs import vision_positions
    pos, indices, weights = vision_positions(4, 6)
    np.testing.assert_array_equal(pos[:5], [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2]])
    np.testing.assert_array_equal(indices[-1], [2303] * 4)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)


def test_fourier_box_features_match_reference_for_generated_bins():
    import torch
    from inputs import box_fourier
    from wevisone_vl.mask_decoder import BoxFourierEncoder

    # Compare against the encoder's exact Fourier features: compute its log in
    # float64 before casting to float32, matching the correctly-rounded numpy
    # log used by box_fourier. PyTorch's CPU float32 log is a vectorised
    # approximation (1 ulp off for ~7% of inputs), which the 2**31 frequency
    # amplifies into large phase errors.
    encoder = BoxFourierEncoder(192, 32)
    captured = []
    encoder.mlp.register_forward_pre_hook(lambda module, args: captured.append(args[0].numpy()))
    rng = np.random.default_rng(349)
    with torch.no_grad():
        for _ in range(30):
            points = rng.integers(0, 1001, (2, 2)).astype(np.float32) / 1000
            box = np.r_[points.min(0), points.max(0)]
            box_t = torch.from_numpy(box[None])
            x1, y1, x2, y2 = box_t.unbind(-1)
            width = (x2 - x1).clamp_min(1e-6)
            height = (y2 - y1).clamp_min(1e-6)
            encoded_w = 0.2 * torch.log(width.double()).float() + 0.5
            encoded_h = 0.2 * torch.log(height.double()).float() + 0.5
            encoded = torch.cat([encoder.pe(x1), encoder.pe(y1),
                                 encoder.pe(encoded_w), encoder.pe(encoded_h)], dim=-1)
            encoder.mlp(encoded)
            np.testing.assert_allclose(box_fourier(box), captured.pop(), atol=2e-7, rtol=0)
