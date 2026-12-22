# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Typed, synchronous boundary to the SoC runtime."""

import ctypes as C
import os
from functools import lru_cache

import numpy as np
from config import ROOT
from PIL import Image, ImageDraw
from vision import Candidate

# Set this before CDLL loads the SDK, including when importing from the
# spawned CV worker process. Native Open also enforces it for direct callers.
os.environ["BMRT_CORE_FIXED_NEURON"] = "0"
# The channel index in each of the three classification heads is a COCO ID.
COCO = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


@lru_cache(maxsize=1)
def library():
    """Return the cached ctypes library with all C signatures bound.

    Load on first use in each process. Missing libraries or ABI symbols
    raise OSError or AttributeError before the first hardware request.
    Each signature lists the return type first. Explicit pointer results
    prevent truncation of 64-bit handles to the default C int.
    """
    lib = C.CDLL(str(ROOT / "cpp/build/librefine.so"))
    ptr, num, path = C.c_void_p, C.c_int, C.c_char_p
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    uint8s = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    # NumPy passes storage directly. Reject strided views and incorrect
    # dtypes here because native entry points receive only raw pointers.
    signatures = {
        "refine_error": (path,),
        "refine_status": (num,),
        "source_open": (ptr, path, C.POINTER(C.c_double)),
        "source_next": (num, ptr, C.POINTER(ptr)),
        "source_close": (None, ptr),
        "frame_free": (None, ptr),
        "cv_open": (ptr, path, num, num, num),
        "cv_open_slots": (ptr, path, num, num, num, num),
        "cv_close": (None, ptr),
        "cv_prepare_slot": (num, ptr, num, C.POINTER(ptr), num),
        "cv_infer_slot": (num, ptr, num),
        "cv_postprocess_slot": (num, ptr, num, num, C.c_float, floats),
        "cv_read_slot": (num, ptr, num, num, uint8s),
        "cv_run": (num, ptr, C.POINTER(ptr), num, C.c_float, floats),
        "cv_read": (num, ptr, num, uint8s),
    }
    for name, (result, *args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    bind_llamacpp_direct(lib, required=False)
    return lib


def bind_llamacpp_direct(lib, *, required=True):
    """Bind direct llama.cpp C ABI functions on a ctypes CDLL handle."""
    ptr, num, path = C.c_void_p, C.c_int, C.c_char_p
    i32 = C.c_int32
    optional_sigs = {
        "refine_error": (path,),
        "refine_status": (num,),
        "llamacpp_vlm_open": (
            ptr,
            path,
            path,
            path,
            path,
            path,
            path,
            path,
            path,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ),
        "llamacpp_vlm_run": (
            num,
            ptr,
            C.c_char_p,
            i32,
            path,
            C.POINTER(i32),
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            C.POINTER(i32),
        ),
        "llamacpp_vlm_close": (None, ptr),
    }
    for name, (result, *args) in optional_sigs.items():
        if not hasattr(lib, name):
            if required:
                raise AttributeError(f"Library lacks required direct symbol {name}")
            continue
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    return lib


def checked(value):
    """Return a successful handle, count or zero unchanged.

    Raise RuntimeError on a null handle or negative RefineStatus. Read the
    diagnostic here, on the issuing thread, before another guarded call
    can replace it. A zero from source_next means clean EOF.
    """
    if value is None or value < 0:
        raise RuntimeError(library().refine_error().decode(errors="replace"))
    return value


class Detector:
    def __init__(self, cfg, core, *, slots=None):
        """Reserve a detector on physical core using cfg's device, batch and slots.

        Keep the resolved confidence cutoff for every launch. Invalid model
        metadata or a failed allocation raises RuntimeError via checked.
        """
        self.lib = library()
        self.threshold = cfg["threshold"]
        default_slots = 3 if cfg["batch"] == 8 else 1
        requested_slots = int(
            slots if slots is not None else cfg.get("cv_slots", default_slots)
        )
        if hasattr(self.lib, "cv_open_slots"):
            self.slots = requested_slots
            self.handle = checked(
                self.lib.cv_open_slots(
                    os.fsencode(cfg["detector"]),
                    core,
                    cfg["batch"],
                    cfg["dev_id"],
                    self.slots,
                )
            )
        else:
            self.slots = 1
            self.handle = checked(
                self.lib.cv_open(
                    os.fsencode(cfg["detector"]), core, cfg["batch"], cfg["dev_id"]
                )
            )

    def close(self):
        """Drop detector mappings and tensors after the last readback.

        The native destructor accepts a null handle on repeated cleanup.
        """
        self.lib.cv_close(self.handle)
        self.handle = None

    def prepare_slot(self, slot_id, frames):
        """Stage 1: VPP-preprocess borrowed frame handles into slot_id."""
        n = len(frames)
        checked(
            self.lib.cv_prepare_slot(
                self.handle, slot_id, (C.c_void_p * n)(*frames), n
            )
        )

    def infer_slot(self, slot_id):
        """Stage 2: Run synchronous TPU inference for slot_id on the SDK thread."""
        checked(self.lib.cv_infer_slot(self.handle, slot_id))

    def postprocess_slot(self, slot_id, n):
        """Stage 3: Invalidate outputs for slot_id and decode n top proposals."""
        boxes = np.empty((n, 6), dtype=np.float32)
        checked(
            self.lib.cv_postprocess_slot(
                self.handle, slot_id, n, self.threshold, boxes
            )
        )
        return boxes

    def _candidate_from_planes(self, planes, proposal, stream, frame):
        """Convert 640px RGB planar bytes + proposal into a 448px Candidate."""
        image = Image.fromarray(planes.transpose(1, 2, 0)).resize((448, 448))
        score, label, *coords = proposal
        # Both CV and VLM see the same letterboxed square. Rescale by
        # 448/640 without undoing padding or consulting the original video.
        box = tuple(round(float(v) * 0.7) for v in coords)
        x, y, r, b = box
        if not score or x >= r or y >= b:
            return Candidate(image, "", (), stream, frame, 0)
        ImageDraw.Draw(image).rectangle(box, outline="lime", width=2)
        return Candidate(image, COCO[int(label)], box, stream, frame, float(score))

    def read_slot(self, slot_id, batch_idx, proposal, stream, frame):
        """Read back one 640px slice from (slot_id, batch_idx) into a Candidate."""
        planes = np.empty((3, 640, 640), dtype=np.uint8)
        if hasattr(self.lib, "cv_read_slot"):
            checked(self.lib.cv_read_slot(self.handle, slot_id, batch_idx, planes))
        else:
            checked(self.lib.cv_read(self.handle, batch_idx, planes))
        return self._candidate_from_planes(planes, proposal, stream, frame)

    def detect(self, frames):
        """Run CV synchronously on borrowed native frame handles (slot 0).

        Return one float32 row per real frame with score, class and xyxy.
        Zero score means no candidate. The caller releases all frame handles
        even if preprocessing or inference raises RuntimeError.
        """
        n = len(frames)
        boxes = np.empty((n, 6), dtype=np.float32)
        checked(
            self.lib.cv_run(
                self.handle, (C.c_void_p * n)(*frames), n, self.threshold, boxes
            )
        )
        return boxes

    def read(self, slot, proposal, stream, frame):
        """Mark proposal on slot 0's batch slice for stream and frame."""
        planes = np.empty((3, 640, 640), dtype=np.uint8)
        checked(self.lib.cv_read(self.handle, slot, planes))
        return self._candidate_from_planes(planes, proposal, stream, frame)
