#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Time the fixed README example on the selected platform, using inference.py."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

from PIL import Image

SAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAMPLE / "python"))
from inference import Backbone, Graphs, load_processor_for, predict, predict_sequential

PLATFORMS = {
    ("CV84X6", "4b"): (
        "models/CV84X6/weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel",
        "models/CV84X6/wevisone_vl_4b_mask_f16_bm1684x2.bmodel", "python/config"),
    ("BM1684X", "4b"): (
        "models/BM1684X/weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel",
        "models/BM1684X/wevisone_vl_4b_mask_bf16_bm1684x.bmodel", "python/config"),
    ("BM1688", "4b"): (
        "models/BM1688/weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel",
        "models/BM1688/wevisone_vl_4b_mask_f16_bm1688.bmodel", "python/config"),
    ("BM1688", "2b"): (
        "models/BM1688/weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel",
        "models/BM1688/wevisone_vl_2b_mask_f16_bm1688.bmodel", "python/config_2b"),
    ("CV186X", "2b"): (
        "models/CV186X/weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel",
        "models/CV186X/wevisone_vl_2b_mask_f16_cv186x.bmodel", "python/config_2b"),
}


def timed_mask(owner, call, name, values):
    """Accumulate pixel-decoder call time on ``owner.mask_seconds``."""
    if name != "wevis_mask":
        return call(name, *values)
    start = perf_counter()
    result = call(name, *values)
    owner.mask_seconds += perf_counter() - start
    return result


class TimedBackbone(Backbone):
    """Record synchronous BMRT call boundaries during one prediction."""

    def prefill(self, ids, pixels):
        """Start the backbone clock and capture the return of the first token."""
        self.decode_steps = 0
        self.mask_seconds = 0.0
        self.prefill_start = perf_counter()
        result = super().prefill(ids, pixels)
        self.first_token = self.decode_end = perf_counter()
        return result

    def decode(self, token, position):
        """Count each KV decode step, including the step that produces EOS."""
        result = super().decode(token, position)
        self.decode_steps += 1
        self.decode_end = perf_counter()
        return result

    def run(self, name, *values):
        """Time the separate pixel decoder for each detected instance."""
        return timed_mask(self, super().run, name, values)


class TimedGraphs(Graphs):
    """Time the pixel decoder launched through a separate Graphs model."""

    def __init__(self, path, device, owner):
        super().__init__(path, device)
        self.owner = owner

    def run(self, name, *values):
        return timed_mask(self.owner, super().run, name, values)


def measure(model, config, task):
    """Return per-image milliseconds and language-generation metrics."""
    start = perf_counter()
    with Image.open(SAMPLE / "datasets/parasol.png") as source:
        image = source.convert("RGB")
    decoded = perf_counter()
    result, _ = predict(model, config, image, task, "the red umbrella in the lower center", 64)
    end = perf_counter()
    if not model.decode_steps or model.decode_steps != len(result["token_ids"]):
        raise ValueError("expected a complete, nonempty answer for the benchmark image")
    return {
        "decode_time": (decoded - start) * 1000,
        "preprocess_time": (model.prefill_start - decoded) * 1000,
        "inference_time": (model.decode_end - model.prefill_start + model.mask_seconds) * 1000,
        "postprocess_time": (end - model.decode_end - model.mask_seconds) * 1000,
        "first_token_latency_s": model.first_token - model.prefill_start,
        "tokens_per_second": model.decode_steps / (model.decode_end - model.first_token),
    }


def measure_sequential(backbone, decoder, config, task, tokenizer, device=0):
    """Time one prediction that reloads the backbone before each run.

    Model load time is excluded from the four stages and reported separately.
    """
    start = perf_counter()
    with Image.open(SAMPLE / "datasets/parasol.png") as source:
        image = source.convert("RGB")
    decoded = perf_counter()
    holder = {}

    def make_backbone(path, device, cfg):
        load_start = perf_counter()
        model = TimedBackbone(path, device, cfg)
        model.backbone_load = perf_counter() - load_start
        model.decoder_load = 0.0
        holder["model"] = model
        return model

    def make_decoder(path, device):
        load_start = perf_counter()
        graphs = TimedGraphs(path, device, holder["model"])
        holder["model"].decoder_load += perf_counter() - load_start
        return graphs

    result, _ = predict_sequential(
        backbone, decoder, config, device, image, task,
        "the red umbrella in the lower center", 64,
        tokenizer=tokenizer, backbone_cls=make_backbone, decoder_cls=make_decoder)
    end = perf_counter()
    model = holder["model"]
    if not model.decode_steps or model.decode_steps != len(result["token_ids"]):
        raise ValueError("expected a complete, nonempty answer for the benchmark image")
    return {
        "decode_time": (decoded - start) * 1000,
        "preprocess_time": (model.prefill_start - decoded - model.backbone_load) * 1000,
        "inference_time": (model.decode_end - model.prefill_start + model.mask_seconds) * 1000,
        "postprocess_time": (end - model.decode_end - model.mask_seconds - model.decoder_load) * 1000,
        "first_token_latency_s": model.first_token - model.prefill_start,
        "tokens_per_second": model.decode_steps / (model.decode_end - model.first_token),
        "load_time": (model.backbone_load + model.decoder_load) * 1000,
    }


def main():
    """Run one warm-up and report three timed predictions plus their means."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("referring", "matting"))
    parser.add_argument("--chip", choices=("CV84X6", "BM1684X", "BM1688", "CV186X"),
                        default="CV84X6")
    parser.add_argument("--model", choices=("auto", "4b", "2b"), default="auto",
                        help="model size (default: auto, 2b on CV186X and 4b elsewhere)")
    parser.add_argument("--device", type=int, default=0,
                        help="TPU device index (default: 0)")
    parser.add_argument("--sequential", action="store_true",
                        help="release the backbone before loading the pixel decoder "
                             "(implied on CV186X)")
    args = parser.parse_args()
    model_name = args.model
    if model_name == "auto":
        model_name = "2b" if args.chip == "CV186X" else "4b"
    if (args.chip, model_name) not in PLATFORMS:
        parser.error(f"{model_name} is not supported on {args.chip}")
    sequential = args.sequential or args.chip == "CV186X"
    backbone_rel, decoder_rel, config_rel = PLATFORMS[(args.chip, model_name)]
    backbone, decoder = SAMPLE / backbone_rel, SAMPLE / decoder_rel
    config = SAMPLE / config_rel
    if sequential:
        tokenizer, _ = load_processor_for(config)
        measure_sequential(backbone, decoder, config, args.task, tokenizer, args.device)
        runs = [measure_sequential(backbone, decoder, config, args.task, tokenizer, args.device)
                for _ in range(3)]
    else:
        model = TimedBackbone(backbone, args.device, config)
        if args.task == "matting":
            model.model.load(str(decoder))
        measure(model, config, args.task)
        runs = [measure(model, config, args.task) for _ in range(3)]
    averages = {key: mean(row[key] for row in runs) for key in runs[0]}
    print(json.dumps({"task": args.task, "chip": args.chip, "model": model_name,
                      "sequential": sequential, "runs": runs, "mean": averages},
                     allow_nan=False))


if __name__ == "__main__":
    main()
