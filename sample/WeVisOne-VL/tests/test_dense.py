#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_decoder_contract(tmp_path):
    """Check the graph wrapper against Tencent's trained decoder at the same inputs."""
    import os
    from wevisone_vl.config import Qwen3VLSegConfig
    from wevisone_vl.mask_decoder import WeVisOneMaskDecoder
    from wevisone_vl.feature_bridge import premerge_tokens_to_2d

    path = ROOT / "tools" / "export_decoder.py"
    assert path.is_file(), "missing fixed-grid decoder export"
    spec = importlib.util.spec_from_file_location("export_decoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights = Path(os.environ["WEVIS_WEIGHTS"])
    side = torch.load(weights / "mask_decoder.pt", weights_only=True)
    cfg = Qwen3VLSegConfig.from_dict(side["cfg"])
    llm_dim = int(side["state_dict"]["query_builder.content_proj.weight"].shape[1])
    reference = WeVisOneMaskDecoder([1024] * 4, llm_dim, cfg).eval()
    reference.load_state_dict(side["state_dict"], strict=True)
    wrapped = mod.Decoder(weights, (12, 16)).eval()
    rng = torch.Generator().manual_seed(821)
    image = torch.rand(1, 3, 1024, 1024, generator=rng)
    levels = [torch.randn(192, 1024, generator=rng) for _ in range(4)]
    state = torch.randn(1, llm_dim, generator=rng)
    boxes = torch.tensor([[0.07, 0.18, 0.65, 0.92]])
    maps = [premerge_tokens_to_2d(x, (12, 16), 2) for x in levels]
    with torch.inference_mode():
        expected = reference(image, maps, state, boxes, (12, 16))["mask_logits"]
        actual = wrapped(image, *levels, state, boxes)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (1, 1024, 1024)
