#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Prepare the 256x256 RGB acceptance image from Tencent's released photograph."""

import hashlib
import sys
from pathlib import Path

from PIL import Image

source, output = map(Path, sys.argv[1:])
if hashlib.sha256(source.read_bytes()).hexdigest() != "6bc487e06f8b72d74f8660d8fc8f75f98a9c8f9447760f9b862e02103deb72da":
    raise ValueError("unexpected parasol.jpg")
resample = getattr(Image, "Resampling", Image).BICUBIC
image = Image.open(source).convert("RGB").resize((256, 256), resample)
if hashlib.sha256(image.tobytes()).hexdigest() != "cd655ba62984ce224332c08d1803e1c1665a8881f335a0672b838404cbc3ee22":
    raise ValueError("unexpected test pixels after decoding and resizing")
image.save(output)
print("Verified 256x256 RGB test pixels:", output)
