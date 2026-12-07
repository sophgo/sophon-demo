#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Time the fixed README example on CV84X6, using the normal inference path."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

from PIL import Image

SAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAMPLE / "python"))
from inference import Backbone, predict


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
        if name != "wevis_mask":
            return super().run(name, *values)
        start = perf_counter()
        result = super().run(name, *values)
        self.mask_seconds += perf_counter() - start
        return result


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


def main():
    """Run one warm-up and report three timed predictions plus their means."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("referring", "matting"))
    args = parser.parse_args()
    manifest = (SAMPLE / "scripts/bmodels.sha256").read_text()
    backbone, decoder = [SAMPLE / line.split(maxsplit=1)[1] for line in manifest.splitlines()]
    config = SAMPLE / "python/config"
    model = TimedBackbone(backbone, 0, config)
    if args.task == "matting":
        model.model.load(str(decoder))
    measure(model, config, args.task)
    runs = [measure(model, config, args.task) for _ in range(3)]
    averages = {key: mean(row[key] for row in runs) for key in runs[0]}
    print(json.dumps({"task": args.task, "runs": runs, "mean": averages}, allow_nan=False))


if __name__ == "__main__":
    main()
