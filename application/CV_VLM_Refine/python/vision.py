# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Shared four-image review prompt, candidate model and verdict parsing."""

import json
import re
from dataclasses import dataclass

from PIL import Image

ANSWERS = ("是", "否")

GROUP_PROMPT = (
    "按顺序独立复核以下四张图片。每张图的绿色框为待验框。绿框内物体与指定类别一致、"
    "且绿框覆盖该物体时答“是”，错类、错位置或框只覆盖物体一小部分时答“否”。"
    "只返回一个长度为4的 JSON 字符串数组，每项只能是“是”或“否”，"
    "第1至4项分别对应图片1至4，不要解释，不要代码块。"
)


@dataclass
class Candidate:
    image: Image.Image
    label: str
    box: tuple
    stream: int = 0
    frame: int = 0
    score: float = 1.0


def parse(text, eos):
    """Return four ordered verdicts from the decoded text.

    Accept common full-width punctuation and optional Markdown fences.
    Raise ValueError if eos is false or an answer is missing or ambiguous.
    A truncated generation must never count as a successful review.
    """
    if not eos:
        raise ValueError("Missing EOS")
    text = (
        text.strip()
        .removeprefix("```json")
        .strip("` \n")
        .translate(str.maketrans("【】“”，‘’'", '[]"","""'))
    )
    if re.fullmatch(r"\[\s*[是否](?:\s*,\s*[是否]){3}\s*\]", text):
        return re.findall("[是否]", text)
    values = json.loads(text)
    if (
        not isinstance(values, list)
        or len(values) != 4
        or any(v not in ANSWERS for v in values)
    ):
        raise ValueError("Expected four verdicts")
    return values


def refine(items, generate):
    """Judge one to four items through the four-image generate callback.

    Repeat the first candidate to fill empty slots, then return verdicts for
    real inputs only, plus the callback's phase timings. Invalid group sizes
    or malformed generations raise ValueError.
    """
    if not 1 <= len(items) <= 4:
        raise ValueError("Expected 1 to 4 images")
    text, eos, times = generate(items + [items[0]] * (4 - len(items)))
    return parse(text, eos)[: len(items)], times
