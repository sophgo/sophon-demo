#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Prepare one 256-by-256 RGB image for the static WeVisOne graphs."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from jinja2 import Environment
from PIL import Image
from tokenizers import Tokenizer


def box_fourier(box):
    """Encode the four box coordinates before the F16 TPU MLP.

    Tencent uses 32 frequencies, up to 2**31. Rounding a phase to F16
    before taking its sine or cosine loses even the sign at high frequencies.
    """
    box = np.asarray(box, dtype=np.float32).reshape(4)
    lengths = np.maximum(box[2:] - box[:2], np.float32(1e-6))
    # Match the teacher's FP32 log rounding before scaling the width/height.
    log_lengths = np.log(lengths.astype(np.float64)).astype(np.float32)
    coords = np.r_[box[:2], np.float32(0.2) * log_lengths + np.float32(0.5)]
    frequencies = np.exp2(np.arange(32, dtype=np.float32))
    phase = (np.float32(2 * np.pi) * coords[:, None]) * frequencies
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1).reshape(1, 256)


@lru_cache(maxsize=1)
def load_processor(folder):
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        (folder / "chat_template.jinja").read_text(encoding="utf-8"))
    return tokenizer, template


def prepare(folder, image, prompt):
    """Render the checkpoint chat template and pack patches in Qwen merger order."""
    tokenizer, template = load_processor(Path(folder))
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = template.render(messages=messages, add_generation_prompt=True)
    text = text.replace("<|image_pad|>", "<|image_pad|>" * 64, 1)
    tokens = np.array([tokenizer.encode(text, add_special_tokens=False).ids], dtype=np.int32)
    resample = getattr(Image, "Resampling", Image).BICUBIC
    rgb = np.asarray(image.convert("RGB").resize((256, 256), resample),
                     dtype=np.float32) / 255
    frame = ((rgb - 0.5) * 2).transpose(2, 0, 1)
    frames = np.stack([frame, frame])
    blocks = frames.reshape(2, 3, 8, 2, 16, 8, 2, 16)
    pixels = blocks.transpose(2, 5, 3, 6, 1, 0, 4, 7).reshape(256, 1536)
    return tokens, pixels


def vision_positions(h, w):
    """Return patch coordinates, indices, and bilinear weights on the 48x48 table."""
    y, x = np.indices((h, w), dtype=np.int32)
    pos = np.stack([y, x], -1).reshape(h//2, 2, w//2, 2, 2)
    pos = pos.transpose(0, 2, 1, 3, 4).reshape(-1, 2)
    yy = np.linspace(0, 47, h, dtype=np.float32)[pos[:, 0]]
    xx = np.linspace(0, 47, w, dtype=np.float32)[pos[:, 1]]
    top, left = yy.astype(np.int32), xx.astype(np.int32)
    bottom, right = np.minimum(top + 1, 47), np.minimum(left + 1, 47)
    dy, dx = yy - top, xx - left
    indices = np.stack([top * 48 + left, top * 48 + right,
                        bottom * 48 + left, bottom * 48 + right], axis=1)
    weights = np.stack([(1-dy)*(1-dx), (1-dy)*dx, dy*(1-dx), dy*dx], axis=1)
    return pos, indices, weights.astype(np.float32)[..., None]


def rope_positions(tokens, h, w):
    """Assign text and merged-image coordinates in a single-image prompt."""
    tokens = np.asarray(tokens).reshape(-1)
    slots = np.flatnonzero(tokens == 151655)
    rows, cols = h // 2, w // 2
    if len(slots) != rows * cols or np.any(np.diff(slots) != 1):
        raise ValueError("image token span does not match merged patch grid")
    start = int(slots[0])
    after = len(tokens) - start - len(slots)
    row, col = np.indices((rows, cols))
    vision = np.stack([np.zeros_like(row), row, col]).reshape(3, -1) + start
    prefix = np.broadcast_to(np.arange(start), (3, start))
    suffix = np.broadcast_to(np.arange(after) + start + max(rows, cols), (3, after))
    return np.concatenate([prefix, vision, suffix], axis=1).astype(np.int32)
