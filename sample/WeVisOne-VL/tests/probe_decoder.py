#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Generate, run, or score the isolated decoder fixture without a language model."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def reference(args):
    import torch
    from wevisone_vl.config import Qwen3VLSegConfig
    from wevisone_vl.feature_bridge import premerge_tokens_to_2d
    from wevisone_vl.mask_decoder import WeVisOneMaskDecoder

    side = torch.load(args.weights / "mask_decoder.pt", map_location="cpu", weights_only=True)
    llm_dim = int(side["state_dict"]["query_builder.content_proj.weight"].shape[1])
    model = WeVisOneMaskDecoder([1024] * 4, llm_dim,
                                Qwen3VLSegConfig.from_dict(side["cfg"])).eval()
    model.load_state_dict(side["state_dict"], strict=True)
    resample = getattr(Image, "Resampling", Image).BICUBIC
    rgb = Image.open(args.image).convert("RGB").resize((1024, 1024), resample)
    rgb = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float() / 255
    rng = torch.Generator().manual_seed(3248)
    levels = [torch.randn(256, 1024, generator=rng) for _ in range(4)]
    state = torch.randn(1, llm_dim, generator=rng)
    box = torch.tensor([[0.1, 0.2, 0.7, 0.8]])
    encoded = []
    model.query_builder.box_position.mlp.register_forward_pre_hook(
        lambda module, inputs: encoded.append(inputs[0]))
    with torch.inference_mode():
        maps = [premerge_tokens_to_2d(level, (16, 16), 2) for level in levels]
        output = model.decode(rgb, maps, state, box, (16, 16))["mask_logits"]
    with (args.folder / "input_ref_data.dat").open("wb") as stream:
        for value in [rgb, *levels, state, box, *encoded]:
            value.contiguous().numpy().tofile(stream)
    output.numpy().tofile(args.folder / "output_ref_data.dat")


def board(args):
    sys.path.insert(0, str(ROOT / "python"))
    from inputs import box_fourier
    from wevis_bmrt import Model

    model = Model(str(args.model), 0)
    with (args.folder / "input_ref_data.dat").open("rb") as stream:
        tensors = [np.fromfile(stream, dtype, np.prod(shape)).reshape(shape)
                   for shape, dtype in model.inputs("wevis_mask")]
        if stream.read(1):
            raise ValueError("bytes remain after reading the input tensors")
    actual = box_fourier(tensors[-2])
    np.testing.assert_allclose(actual, tensors[-1], rtol=0, atol=2e-7)
    tensors[-1] = actual
    times = []
    for i in range(4):
        started = perf_counter()
        logits, = model.run("wevis_mask", tensors)
        if i:
            times.append(perf_counter() - started)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite decoder output")
    logits.tofile(args.folder / "board.dat")
    print(json.dumps({"warmup": 1, "host_arrays_to_host_arrays_s": times}))


def scores(args):
    values = []
    for filename in ("output_ref_data.dat", "board.dat"):
        logits = np.fromfile(args.folder / filename, np.float32).reshape(1024, 1024)
        values.append(1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -80, 80))))
    a, b = values
    fg, predicted = a >= 0.5, b >= 0.5
    print(json.dumps({"alpha_mae": float(np.abs(a-b).mean()),
                      "mask_iou": float((fg & predicted).sum() / (fg | predicted).sum())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    ref = modes.add_parser("reference")
    ref.add_argument("weights", type=Path)
    ref.add_argument("image", type=Path)
    run = modes.add_parser("board")
    run.add_argument("model", type=Path)
    score = modes.add_parser("scores")
    for sub, fn in [(ref, reference), (run, board), (score, scores)]:
        sub.add_argument("folder", type=Path)
        sub.set_defaults(fn=fn)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    args.fn(args)
