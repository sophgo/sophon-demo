#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Generate CPU reference outputs with the pinned Tencent engine."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from wevisone_vl import WeVisOneVL


def main():
    """Run the two acceptance prompts on the exact same 256-square input as the board."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image = Image.open(args.image).convert("RGB")
    if image.size != (256, 256):
        parser.error("use the fixed 256x256 evaluation image")
    model = WeVisOneVL(str(args.weights), device="cpu", min_pixels=65536, max_pixels=65536)
    for task in ("referring", "matting"):
        result = model.predict(image, task=task, query="the red umbrella in the lower center", temperature=0,
                               repetition_penalty=1.0, max_new_tokens=64)
        # Localization does not emit OBJ, so the official engine returns an empty
        # dense-box list there. Parse its structured text for the reference boxes.
        if task == "referring":
            import re
            boxes = []
            for body in re.findall(r"<box>(.*?)(?:</box>|$)", result.response, flags=re.DOTALL):
                coords = list(map(int, re.findall(r"<(\d+)>", body)))
                if len(coords) % 4:
                    raise ValueError("malformed reference box")
                boxes.extend([[v/1000 for v in coords[i:i+4]] for i in range(0, len(coords), 4)])
        else:
            boxes = result.boxes
        directory = args.output / task
        directory.mkdir(parents=True, exist_ok=True)
        record = dict(prompt=result.prompt, response=result.response, boxes=boxes,
                      task=task, query="the red umbrella in the lower center", times_s=[result.latency_s],
                      image_size=image.size, rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        (directory / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        for i, alpha in enumerate(result.masks):
            np.save(directory / f"alpha-{i}.npy", alpha)
        if not boxes or (task == "matting" and len(result.masks) != len(boxes)):
            raise RuntimeError(f"missing reference prediction for {task}: {result.response}")


if __name__ == "__main__":
    main()
