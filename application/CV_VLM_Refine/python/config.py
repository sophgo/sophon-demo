# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Resolve the two supported physical core layouts relative to the application."""

import json
import math
import os
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = {"4b": "1plus3", "9b": "2plus2"}
BACKENDS = ("llamacpp",)
DEFAULT_LLAMA_CACHE = Path("/data/llama-data")


def _resolve_gguf_with_cache(path):
    """Return path if present locally, else fall back to ${LLAMA_CACHE:-/data/llama-data}/<name>."""
    p = Path(path)
    if p.is_file():
        return str(p.resolve())
    cache_dir = Path(os.getenv("LLAMA_CACHE") or DEFAULT_LLAMA_CACHE)
    cached = cache_dir / p.name
    if cached.is_file():
        return str(cached.resolve())
    return str(p)


def _validate_llamacpp_section(section):
    """Validate optional llamacpp server parameters in a JSON configuration."""
    if not isinstance(section, dict):
        raise ValueError("llamacpp configuration section must be a JSON object")
    for key in ("ctx_size", "batch_size", "ubatch_size", "parallel", "vit_threads", "n_threads"):
        if key in section:
            val = section[key]
            if type(val) is not int or val <= 0:
                raise ValueError(f"llamacpp.{key} must be a positive int")
    for key in ("ngl", "cache_ram", "max_retries"):
        if key in section:
            val = section[key]
            if type(val) is not int or val < 0:
                raise ValueError(f"llamacpp.{key} must be a non-negative int")
    if "port" in section:
        port = section["port"]
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("llamacpp.port must be an int in 0..65535")
    for key in ("startup_timeout_s", "request_timeout_s", "stop_timeout_s"):
        if key in section:
            val = section[key]
            if (
                type(val) not in (int, float)
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError(f"llamacpp.{key} must be a positive number")
    if "transport" in section and section["transport"] is not None:
        tr = section["transport"]
        if not isinstance(tr, str) or tr.strip().lower() not in ("direct", "server"):
            raise ValueError(
                f"llamacpp.transport must be direct or server, got {tr!r}"
            )
    if "prefill_mode" in section and section["prefill_mode"] is not None:
        pm = section["prefill_mode"]
        if not isinstance(pm, str) or pm.strip().lower() not in ("2b", "2a"):
            raise ValueError(
                f"llamacpp.prefill_mode must be 2b or 2a, got {pm!r}"
            )
    if "decode_mode" in section and section["decode_mode"] is not None:
        dm = section["decode_mode"]
        if not isinstance(dm, str) or dm.strip().lower() not in ("d3", "d6"):
            raise ValueError(
                f"llamacpp.decode_mode must be d3 or d6, got {dm!r}"
            )
    if "restore_mode" in section and section["restore_mode"] is not None:
        rm = section["restore_mode"]
        if not isinstance(rm, str) or rm.strip().lower() not in (
            "device",
            "direct",
            "clear",
        ):
            raise ValueError(
                f"llamacpp.restore_mode must be device, direct, or clear, got {rm!r}"
            )
    if "mtmd_warmup" in section and section["mtmd_warmup"] is not None:
        if type(section["mtmd_warmup"]) is not bool:
            raise ValueError("llamacpp.mtmd_warmup must be a boolean")
    if section.get("backend_sampling"):
        raise ValueError(
            "llamacpp.backend_sampling is prohibited (incompatible with GBNF grammar)"
        )
    if "verdict_format" in section and section["verdict_format"] is not None:
        vfmt = section["verdict_format"]
        if not isinstance(vfmt, str) or vfmt.strip().lower() not in (
            "prefill_compact_json",
            "compact_json",
            "compact_chars",
            "json",
        ):
            raise ValueError(
                "llamacpp.verdict_format must be prefill_compact_json, "
                f"compact_json, compact_chars, or json, got {vfmt!r}"
            )
    if "early_stop" in section and section["early_stop"] is not None:
        if type(section["early_stop"]) is not bool:
            raise ValueError("llamacpp.early_stop must be a boolean")
    if "image_format" in section and section["image_format"] is not None:
        ifmt = section["image_format"]
        if not isinstance(ifmt, str) or ifmt.strip().lower() not in (
            "bmp",
            "jpeg",
            "jpg",
            "png",
            "raw",
        ):
            raise ValueError(
                f"llamacpp.image_format must be bmp, jpeg, png, or raw, got {ifmt!r}"
            )
    if "jpeg_quality" in section and section["jpeg_quality"] is not None:
        jq = section["jpeg_quality"]
        if type(jq) is not int or not 1 <= jq <= 100:
            raise ValueError("llamacpp.jpeg_quality must be an int in 1..100")
    extra_args = section.get("extra_args")
    if extra_args:
        parsed_extra = (
            shlex.split(extra_args)
            if isinstance(extra_args, str)
            else [str(a) for a in extra_args]
        )
        for arg in parsed_extra:
            if arg == "--image-min-tokens" or arg.startswith("--image-min-tokens="):
                raise ValueError(
                    "--image-min-tokens is prohibited by the frozen 448x448 contract"
                )
            if arg == "--backend-sampling" or arg.startswith("--backend-sampling="):
                raise ValueError(
                    "--backend-sampling is prohibited (incompatible with GBNF grammar)"
                )


def validate(mode, cfg):
    """Check a resolved JSON configuration against a physical layout.

    Raise ValueError for overlapping cores, a batch without a matching graph,
    a non-positive confidence cutoff, an invalid backend or a bad device ID.
    """
    width = {"4b": 1, "9b": 2}[mode]
    if (
        cfg["mode"] != mode
        or cfg["vlm_cores"] != list(range(width))
        or cfg["cv_cores"] != list(range(width, 4))
        or type(cfg["batch"]) is not int
        or cfg["batch"] not in (1, 8)
    ):
        raise ValueError(f"Invalid topology or batch for {mode}")
    if set(cfg["vlm_cores"]) & set(cfg["cv_cores"]):
        raise ValueError("vlm_cores and cv_cores must not overlap")
    if type(cfg["dev_id"]) is not int or not 0 <= cfg["dev_id"] < 2**31:
        raise ValueError("dev_id must be a non-negative C int")
    if type(cfg["threshold"]) not in (int, float) or not 0 < cfg["threshold"] <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if "cv_slots" in cfg:
        cv_slots = cfg["cv_slots"]
        if type(cv_slots) is not int or not 1 <= cv_slots <= 4:
            raise ValueError("cv_slots must be an int in 1..4")
    backend = cfg.get("vlm_backend", "llamacpp")
    if backend == "bmodel":
        raise ValueError(
            "vlm_backend='bmodel' has been removed; CV_VLM_Refine now uses "
            "the llama.cpp backend exclusively"
        )
    if backend not in BACKENDS:
        raise ValueError(f"Unsupported vlm_backend: {backend!r}")
    if "llamacpp" in cfg and cfg["llamacpp"] is not None:
        _validate_llamacpp_section(cfg["llamacpp"])


def preset_path(mode):
    """Return the packaged JSON preset path for mode."""
    if mode not in MODES:
        raise ValueError("Unknown mode")
    return ROOT / "configs" / f"cv84x6_{mode}_{MODES[mode]}.json"


def load(
    mode=None,
    batch=None,
    *,
    path=None,
    dev_id=None,
    threshold=None,
    cv_slots=None,
):
    """Return a validated preset or custom JSON with CLI overrides applied.

    An omitted mode follows the JSON, falling back to 4b without a file.
    Relative model paths always start at ROOT, even for an external config.
    Propagate file errors and reject mismatched modes or unsupported backends
    before opening devices.
    """
    if path is None:
        mode = mode or "4b"
        path = preset_path(mode)
    cfg = json.loads(Path(path).read_text())
    if not isinstance(cfg, dict) or cfg.get("mode") not in tuple(MODES):
        raise ValueError("Expected a configuration with mode 4b or 9b")
    cfg.setdefault("dev_id", 0)
    cfg.setdefault("vlm_backend", "llamacpp")
    overrides = {
        "batch": batch,
        "dev_id": dev_id,
        "threshold": threshold,
        "cv_slots": cv_slots,
    }
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if "cv_slots" not in cfg:
        cfg["cv_slots"] = 3 if cfg.get("batch") == 8 else 1
    validate(mode or cfg["mode"], cfg)

    for key in ("model", "mmproj", "detector"):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ValueError(f"Expected a path for {key}")
        resolved = ROOT / cfg[key].replace("{batch}", str(cfg["batch"]))
        if key in ("model", "mmproj"):
            cfg[key] = _resolve_gguf_with_cache(resolved)
        else:
            cfg[key] = str(resolved)

    lcfg = dict(cfg.get("llamacpp") or {})
    for key in (
        "backend_lib",
        "bin_dir",
        "lib_dir",
        "server_bin",
        "direct_lib",
        "profile_out",
    ):
        val = lcfg.get(key)
        if isinstance(val, str) and val:
            lcfg[key] = str(ROOT / val)
    cfg["llamacpp"] = lcfg
    return cfg
