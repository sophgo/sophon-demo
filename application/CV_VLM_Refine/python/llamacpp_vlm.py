# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Managed upstream llama.cpp (llama-server) VLM backend for CV84X6."""

from __future__ import annotations

import base64
import ctypes as C
import hashlib
import http.client
import io
import json
import os
import re
import select
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from config import ROOT
from vision import ANSWERS, GROUP_PROMPT

OFFICIAL_DEB_RELEASE_URL = (
    "https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0"
)
DEFAULT_DEB_ROOT = Path("/opt/sophon/cv84x6-llama-cpp")
DEFAULT_SERVER_BIN = DEFAULT_DEB_ROOT / "bin/llama-server"
DEFAULT_LIB_DIR = DEFAULT_DEB_ROOT / "lib"
DEFAULT_BACKEND_LIB = DEFAULT_LIB_DIR / "libggml-cv84x6.so"
DEFAULT_DIRECT_LIB = ROOT / "cpp/build/librefine.so"
DEFAULT_LLAMA_CACHE = Path("/data/llama-data")
DEFAULT_SOPHON_LIB_DIR = "/opt/sophon/libsophon-current/lib"
_DEB_INSTALL_HINT = (
    f"install official cv84x6-gguf-jit v1.0.0 .deb packages from "
    f"{OFFICIAL_DEB_RELEASE_URL} "
    "(cv84x6-llama-cpp_1.0.0_arm64.deb and libggml-cv84x6_1.0.0_arm64.deb)"
)
GROUP_SIZE = 4
TRANSPORTS = ("direct", "server")
DEFAULT_TRANSPORT = "direct"
PREFILL_MODES = ("2b", "2a")
DEFAULT_PREFILL_MODE = "2b"
DECODE_MODES = ("d3", "d6")
DEFAULT_DECODE_MODE = "d3"
RESTORE_MODES = ("device", "direct", "clear")
DEFAULT_RESTORE_MODE = "device"
DEFAULT_VIT_THREADS = 8
DEFAULT_N_THREADS = 8
DEFAULT_MTMD_WARMUP = False
DIRECT_MEDIA_MARKER = "<__media__>"
RGB448_FRAME_BYTES = 448 * 448 * 3
VERDICT_FORMATS = ("prefill_compact_json", "compact_json", "compact_chars", "json")
IMAGE_FORMATS = ("bmp", "jpeg", "jpg", "png", "raw")
DEFAULT_VERDICT_FORMAT = "prefill_compact_json"
DEFAULT_IMAGE_FORMAT = "jpeg"
DEFAULT_JPEG_QUALITY = 98
PREFILL_COMPACT_JSON_ASSISTANT_PREFIX = '["'
# Verified Qwen3.5 token IDs banning 2-token separator splits and 9B Chinese-comma fallback:
# 487='",', 1='"', 11=',', 328=' "', 3709='，'. Injected only in prefill_compact_json mode.
PREFILL_COMPACT_JSON_LOGIT_BIAS = [
    [487, False],
    [1, False],
    [11, False],
    [328, False],
    [3709, False],
]
COMPACT_CHARS_GROUP_PROMPT = (
    "按顺序独立复核以下四张图片。每张图的绿色框为待验框。绿框内物体与指定类别一致、"
    "且绿框覆盖该物体时答“是”，错类、错位置或框只覆盖物体一小部分时答“否”。"
    "按图片1至4的顺序连续只输出4个汉字，每个字只能是“是”或“否”，例如“是是否否”，"
    "不要引号、逗号、括号、空格、解释或代码块。"
)
_RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
_NO_PROXY_OPENER = build_opener(ProxyHandler({}))
_DIAG_LINE_MARKERS = (
    "[cv84x6-ggml-stats]",
    "[cv84x6-prof-vit]",
    "[cv84x6-prof-pp]",
    "[cv84x6-prof-dec]",
)


def parse_core_spec(value):
    """Parse a core specification string or integer sequence into a list of ints."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            stripped = stripped[1:-1].strip()
        tokens = [tok for tok in re.split(r"[,\s]+", stripped) if tok]
        if not tokens:
            raise ValueError("Core list must not be empty")
        try:
            return [int(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f"Invalid core list {value!r}") from exc
    if isinstance(value, (list, tuple)):
        cores = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"Invalid core index {item!r}")
            cores.append(item)
        if not cores:
            raise ValueError("Core list must not be empty")
        return cores
    raise ValueError(f"Unsupported core list type: {type(value).__name__}")


def validate_cores(vlm_cores, *, cv_cores=None, width=None):
    """Validate CV84X6_CORE_LIST binding and enforce zero overlap with CV cores."""
    cores = parse_core_spec(vlm_cores)
    if not cores:
        raise ValueError("vlm_cores must not be empty")
    if len(set(cores)) != len(cores):
        raise ValueError(f"Duplicate core indices in vlm_cores={cores}")
    if any(c < 0 or c > 3 for c in cores):
        raise ValueError(f"vlm_cores must lie in 0..3, got {cores}")
    count = len(cores)
    if count not in (1, 2) or cores != list(range(cores[0], cores[0] + count)):
        raise ValueError(
            "vlm_cores must be 1 or 2 contiguous ascending CV84X6 cores in 0..3, "
            f"got {cores}"
        )
    if width is not None and count != width:
        raise ValueError(f"vlm_cores={cores} conflicts with declared width={width}")
    if cv_cores is not None:
        parsed_cv = parse_core_spec(cv_cores)
        overlap = sorted(set(cores) & set(parsed_cv))
        if overlap:
            raise ValueError(
                f"CV84X6_CORE_LIST={cores} overlaps with cv_cores={parsed_cv} "
                f"on core(s) {overlap}"
            )
    return cores


def resolve_backend_lib(explicit=None, *, base_env=None):
    """Resolve libggml-cv84x6.so path:
    LLAMACPP_BACKEND_LIB > explicit (JSON) > GGML_BACKEND_PATH > official .deb default.
    """
    env = os.environ if base_env is None else base_env
    raw = (
        env.get("LLAMACPP_BACKEND_LIB")
        or explicit
        or env.get("GGML_BACKEND_PATH")
    )
    path = Path(raw) if raw else DEFAULT_BACKEND_LIB
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"libggml-cv84x6.so not found at {resolved}; set LLAMACPP_BACKEND_LIB / "
            f"GGML_BACKEND_PATH or {_DEB_INSTALL_HINT}"
        )
    return resolved


def resolve_server_binary(explicit=None, *, bin_dir=None, base_env=None):
    """Resolve llama-server binary:
    LLAMACPP_SERVER_BIN > explicit (JSON) > LLAMACPP_BIN_DIR/bin_dir > PATH > .deb default.
    """
    env = os.environ if base_env is None else base_env
    raw = env.get("LLAMACPP_SERVER_BIN") or explicit
    if raw:
        candidate = Path(raw).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(
                f"llama-server binary not found at {candidate}; {_DEB_INSTALL_HINT}"
            )
        return candidate
    directory = env.get("LLAMACPP_BIN_DIR") or bin_dir
    if directory:
        candidate = (Path(directory) / "llama-server").resolve()
        if not candidate.is_file():
            raise FileNotFoundError(
                f"llama-server binary not found in {directory}; {_DEB_INSTALL_HINT}"
            )
        return candidate
    found = shutil.which("llama-server")
    if found:
        return Path(found).resolve()
    deb_bin = DEFAULT_SERVER_BIN.resolve()
    if deb_bin.is_file():
        return deb_bin
    raise FileNotFoundError(
        f"llama-server not found in PATH or {DEFAULT_SERVER_BIN}; set "
        f"LLAMACPP_SERVER_BIN / LLAMACPP_BIN_DIR or {_DEB_INSTALL_HINT}"
    )


def resolve_lib_dir(explicit=None, *, base_env=None, must_exist=False):
    """Resolve official .deb lib directory: LLAMACPP_LIB_DIR > explicit > .deb default."""
    env = os.environ if base_env is None else base_env
    raw = env.get("LLAMACPP_LIB_DIR") or explicit
    path = Path(raw) if raw else DEFAULT_LIB_DIR
    resolved = path.resolve()
    if must_exist and not resolved.is_dir():
        raise FileNotFoundError(
            f"llama.cpp library directory not found at {resolved}; set LLAMACPP_LIB_DIR "
            f"or {_DEB_INSTALL_HINT}"
        )
    return resolved


def resolve_direct_lib(explicit=None, *, base_env=None, must_exist=True):
    """Resolve native C++ direct library (librefine.so):
    LLAMACPP_DIRECT_LIB > explicit (JSON) > cpp/build/librefine.so.
    """
    env = os.environ if base_env is None else base_env
    raw = env.get("LLAMACPP_DIRECT_LIB") or explicit
    path = Path(raw) if raw else DEFAULT_DIRECT_LIB
    resolved = path.resolve()
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(
            f"Direct llama.cpp native library not found at {resolved}; "
            "build cpp/build/librefine.so or set LLAMACPP_DIRECT_LIB"
        )
    return resolved


def normalize_transport(value):
    """Validate and normalize llamacpp transport ('direct' | 'server')."""
    tr = DEFAULT_TRANSPORT if value is None or value == "" else str(value).strip().lower()
    if tr not in TRANSPORTS:
        raise ValueError(
            f"Unsupported transport={value!r}; expected one of {TRANSPORTS}"
        )
    return tr


def normalize_prefill_mode(value):
    """Validate and normalize direct prefill mode ('2b' | '2a')."""
    mode = (
        DEFAULT_PREFILL_MODE
        if value is None or value == ""
        else str(value).strip().lower()
    )
    if mode not in PREFILL_MODES:
        raise ValueError(
            f"Unsupported prefill_mode={value!r}; expected one of {PREFILL_MODES}"
        )
    return mode


def normalize_decode_mode(value):
    """Validate and normalize direct decode mode ('d3' | 'd6')."""
    mode = (
        DEFAULT_DECODE_MODE
        if value is None or value == ""
        else str(value).strip().lower()
    )
    if mode not in DECODE_MODES:
        raise ValueError(
            f"Unsupported decode_mode={value!r}; expected one of {DECODE_MODES}"
        )
    return mode


def normalize_restore_mode(value):
    """Validate and normalize direct KV+GDN prefix restore mode ('device' | 'direct' | 'clear')."""
    mode = (
        DEFAULT_RESTORE_MODE
        if value is None or value == ""
        else str(value).strip().lower()
    )
    if mode not in RESTORE_MODES:
        raise ValueError(
            f"Unsupported restore_mode={value!r}; expected one of {RESTORE_MODES}"
        )
    return mode


def build_direct_user_text(items):
    """Build exact Stage 45 user_text (no trailing newline) for 1..4 candidates."""
    if not 1 <= len(items) <= GROUP_SIZE:
        raise ValueError(f"Expected 1 to {GROUP_SIZE} images")
    lines = []
    for n, item in enumerate(items, 1):
        x, y, r, b = item.box
        if not (
            0 <= x < r <= 448
            and 0 <= y < b <= 448
            and 0 < len(item.label) <= 64
            and "<|" not in item.label
        ):
            raise ValueError("Invalid 448px candidate")
        lines.append(
            f"{DIRECT_MEDIA_MARKER}图片{n}的指定类别：{item.label}，框坐标[{x},{y},{r},{b}]。"
        )
    return "\n".join(lines)


def pack_candidates_rgb448(items):
    """Pack 1..4 candidates directly into contiguous 448x448 RGB888 bytes (zero JPEG)."""
    if not 1 <= len(items) <= GROUP_SIZE:
        raise ValueError(f"Expected 1 to {GROUP_SIZE} images")
    chunks = []
    for item in items:
        rgb = item.image.convert("RGB")
        if rgb.size != (448, 448):
            rgb = rgb.resize((448, 448))
        raw = rgb.tobytes()
        if len(raw) != RGB448_FRAME_BYTES:
            raise ValueError(
                f"Expected {RGB448_FRAME_BYTES} RGB bytes per 448x448 image, got {len(raw)}"
            )
        chunks.append(raw)
    return b"".join(chunks)


def build_direct_env(
    *,
    vlm_cores,
    backend_lib=None,
    lib_dir=None,
    cv_cores=None,
    stats=None,
    profile=None,
    base_env=None,
):
    """Build isolated direct-worker subprocess environment.

    Exports CV84X6_CORE_LIST and CV84X6_GGML_STATS/PROFILE while preserving
    zero-env loading (C++ engine explicitly calls ggml_backend_load when
    GGML_BACKEND_PATH is unset).
    """
    cores = validate_cores(vlm_cores, cv_cores=cv_cores)
    env = dict(os.environ if base_env is None else base_env)
    env["CV84X6_CORE_LIST"] = ",".join(str(c) for c in cores)
    env["CV84X6_GGML_STATS"] = _resolve_diag_flag(
        stats, env, "CV84X6_GGML_STATS", default="1"
    )
    env["CV84X6_GGML_PROFILE"] = _resolve_diag_flag(
        profile, env, "CV84X6_GGML_PROFILE", default="1"
    )
    if backend_lib:
        env["GGML_BACKEND_PATH"] = str(Path(backend_lib).resolve())
    if lib_dir:
        resolved_lib = str(Path(lib_dir).resolve())
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        entries = [resolved_lib]
        if existing_ld:
            entries.extend(part for part in existing_ld.split(":") if part)
        env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(entries))
    return env


def _read_exact(stream, size):
    """Read exactly size bytes from a binary stream, returning None on clean EOF."""
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            return None if not buf else bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _read_exact_fd(fd, size, deadline):
    """Read exactly size bytes from a file descriptor with a monotonic deadline."""
    buf = bytearray()
    while len(buf) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Direct VLM worker IPC timed out")
        ready, _, _ = select.select([fd], [], [], min(0.2, remaining))
        if not ready:
            continue
        chunk = os.read(fd, size - len(buf))
        if not chunk:
            return None if not buf else bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _write_ipc_frame(stream, meta, payload=b""):
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    stream.write(struct.pack("<I", len(meta_bytes)))
    stream.write(meta_bytes)
    if payload:
        stream.write(payload)
    stream.flush()


def _read_ipc_frame_fd(fd, deadline):
    header = _read_exact_fd(fd, 4, deadline)
    if header is None or len(header) < 4:
        return None
    (meta_len,) = struct.unpack("<I", header)
    meta_bytes = _read_exact_fd(fd, meta_len, deadline)
    if meta_bytes is None or len(meta_bytes) < meta_len:
        return None
    return json.loads(meta_bytes.decode("utf-8"))


def _direct_worker_main():
    """Isolated spawned child process hosting C++ dlopen libllama+libmtmd engine."""
    ipc_out_fd = os.dup(1)
    os.dup2(2, 1)
    ipc_out = os.fdopen(ipc_out_fd, "wb", buffering=0)
    ipc_in = os.fdopen(0, "rb", buffering=0)

    lib = None
    handle = None

    def send(obj):
        _write_ipc_frame(ipc_out, obj)

    try:
        hdr = _read_exact(ipc_in, 4)
        if not hdr or len(hdr) < 4:
            return 2
        (open_len,) = struct.unpack("<I", hdr)
        open_raw = _read_exact(ipc_in, open_len)
        if not open_raw or len(open_raw) < open_len:
            return 2
        cfg = json.loads(open_raw.decode("utf-8"))

        from native import bind_llamacpp_direct

        lib = bind_llamacpp_direct(C.CDLL(cfg["direct_lib"]), required=True)
        backend_lib = cfg.get("backend_lib") or ""
        handle = lib.llamacpp_vlm_open(
            os.fsencode(cfg["lib_dir"]),
            os.fsencode(backend_lib) if backend_lib else None,
            os.fsencode(cfg["model_path"]),
            os.fsencode(cfg["mmproj_path"]),
            cfg["system_prompt"].encode("utf-8"),
            cfg["prefill_mode"].encode("utf-8"),
            cfg["decode_mode"].encode("utf-8"),
            cfg["restore_mode"].encode("utf-8"),
            int(cfg["ctx_size"]),
            int(cfg["batch_size"]),
            int(cfg["ubatch_size"]),
            int(cfg["ngl"]),
            int(cfg["n_threads"]),
            int(cfg["vit_threads"]),
            1 if cfg["mtmd_warmup"] else 0,
        )
        if not handle:
            err = lib.refine_error().decode("utf-8", errors="replace")
            send({"status": "error", "error": err or "llamacpp_vlm_open failed"})
            return 1
        send({"status": "ready"})

        while True:
            req_hdr = _read_exact(ipc_in, 4)
            if not req_hdr or len(req_hdr) < 4:
                break
            (req_len,) = struct.unpack("<I", req_hdr)
            req_raw = _read_exact(ipc_in, req_len)
            if not req_raw or len(req_raw) < req_len:
                break
            req = json.loads(req_raw.decode("utf-8"))
            op = req.get("op")
            if op == "close":
                lib.llamacpp_vlm_close(handle)
                handle = None
                send({"status": "closed"})
                break
            if op != "run":
                send({"status": "error", "error": f"Unknown direct worker op: {op!r}"})
                continue
            count = int(req["count"])
            rgb_len = int(req["rgb_len"])
            rgb_bytes = _read_exact(ipc_in, rgb_len)
            if rgb_bytes is None or len(rgb_bytes) != rgb_len:
                send({"status": "error", "error": "Truncated RGB payload"})
                break
            verdicts = (C.c_int32 * count)()
            margins = (C.c_double * count)()
            times_ms = (C.c_double * 7)()
            counts = (C.c_int32 * 4)()
            rc = lib.llamacpp_vlm_run(
                handle,
                rgb_bytes,
                count,
                req["user_text"].encode("utf-8"),
                verdicts,
                margins,
                times_ms,
                counts,
            )
            if rc < 0:
                err = lib.refine_error().decode("utf-8", errors="replace")
                send({"status": "error", "error": err or f"llamacpp_vlm_run rc={rc}"})
                continue
            send(
                {
                    "status": "ok",
                    "verdicts": [
                        ANSWERS[0] if verdicts[i] else ANSWERS[1] for i in range(rc)
                    ],
                    "margins": [float(margins[i]) for i in range(rc)],
                    "times_ms": [float(times_ms[i]) for i in range(7)],
                    "counts": [int(counts[i]) for i in range(4)],
                }
            )
        return 0
    except BaseException as exc:  # noqa: BLE001 - report child failure cleanly
        try:
            send({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        except OSError:
            pass
        return 1
    finally:
        if lib is not None and handle:
            try:
                lib.llamacpp_vlm_close(handle)
            except BaseException:  # noqa: BLE001
                pass
        try:
            ipc_out.flush()
            ipc_out.close()
        except OSError:
            pass
        try:
            ipc_in.close()
        except OSError:
            pass


def resolve_gguf_path(path, *, llama_cache=None, must_exist=False):
    """Resolve a GGUF file path, falling back to ${LLAMA_CACHE:-/data/llama-data}/<filename>."""
    p = Path(path)
    if p.is_file():
        return p.resolve()
    cache_dir = Path(llama_cache or os.getenv("LLAMA_CACHE") or DEFAULT_LLAMA_CACHE)
    cached = cache_dir / p.name
    if cached.is_file():
        return cached.resolve()
    if must_exist:
        raise FileNotFoundError(
            f"GGUF file not found at {p} or in LLAMA_CACHE ({cached})"
        )
    return p


def _resolve_diag_flag(explicit, env_dict, key, default="1"):
    raw = explicit if explicit is not None else env_dict.get(key)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return "1" if raw else "0"
    lowered = str(raw).strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return "1"
    if lowered in ("0", "false", "no", "off"):
        return "0"
    return str(raw).strip()


def build_server_env(
    *,
    vlm_cores,
    backend_lib=None,
    bin_dir=None,
    lib_dir=None,
    cv_cores=None,
    stats=None,
    profile=None,
    base_env=None,
):
    """Build subprocess env exporting GGML_BACKEND_PATH and CV84X6_CORE_LIST.

    In official .deb mode ($ORIGIN RUNPATH self-contained), LD_LIBRARY_PATH is not
    modified. LD_LIBRARY_PATH is assembled only when custom bin_dir or lib_dir is set.
    """
    cores = validate_cores(vlm_cores, cv_cores=cv_cores)
    env = dict(os.environ if base_env is None else base_env)
    lib_path = Path(backend_lib).resolve() if backend_lib else None
    if lib_path is not None:
        env["GGML_BACKEND_PATH"] = str(lib_path)
    elif not env.get("GGML_BACKEND_PATH") and DEFAULT_BACKEND_LIB.is_file():
        lib_path = DEFAULT_BACKEND_LIB.resolve()
        env["GGML_BACKEND_PATH"] = str(lib_path)
    env["CV84X6_CORE_LIST"] = ",".join(str(c) for c in cores)
    env["CV84X6_GGML_STATS"] = _resolve_diag_flag(
        stats, env, "CV84X6_GGML_STATS", default="1"
    )
    env["CV84X6_GGML_PROFILE"] = _resolve_diag_flag(
        profile, env, "CV84X6_GGML_PROFILE", default="1"
    )

    if bin_dir or lib_dir:
        ld_entries = []
        if bin_dir:
            ld_entries.append(str(Path(bin_dir).resolve()))
        if lib_dir:
            ld_entries.append(str(Path(lib_dir).resolve()))
        if lib_path is not None:
            ld_entries.append(str(lib_path.parent))
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        if existing_ld:
            ld_entries.extend(part for part in existing_ld.split(":") if part)
        if not any(part.rstrip("/") == DEFAULT_SOPHON_LIB_DIR for part in ld_entries):
            ld_entries.append(DEFAULT_SOPHON_LIB_DIR)
        env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(ld_entries))
    return env


def build_server_command(
    *,
    server_bin,
    model_path,
    mmproj_path,
    host="127.0.0.1",
    port=0,
    ctx_size=2048,
    batch_size=2048,
    ubatch_size=2048,
    ngl=99,
    flash_attn="on",
    parallel=1,
    cache_ram=0,
    reasoning="off",
    extra_args=(),
    cpu_cores=None,
    nice=0,
):
    """Build upstream llama-server CLI matching the frozen Stage 31A contract."""
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "--mmproj",
        str(mmproj_path),
        "-ngl",
        str(ngl),
        "-fa",
        str(flash_attn),
        "-c",
        str(ctx_size),
        "-b",
        str(batch_size),
        "-ub",
        str(ubatch_size),
        "-np",
        str(parallel),
        "--cache-ram",
        str(cache_ram),
        "--reasoning",
        str(reasoning),
        "--host",
        str(host),
        "--port",
        str(port),
    ]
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
                    "--backend-sampling is prohibited by the Stage 35 frozen contract "
                    "(incompatible with GBNF grammar)"
                )
        cmd.extend(parsed_extra)
    if cpu_cores:
        cmd = ["taskset", "-c", ",".join(str(c) for c in cpu_cores), *cmd]
    if nice:
        cmd = ["nice", "-n", str(nice), *cmd]
    return cmd


def allocate_free_port(host="127.0.0.1"):
    """Reserve and return an available loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def normalize_verdict_format(value):
    """Validate and normalize verdict_format."""
    fmt = DEFAULT_VERDICT_FORMAT if value is None or value == "" else str(value).strip().lower()
    if fmt not in VERDICT_FORMATS:
        raise ValueError(
            f"Unsupported verdict_format={value!r}; expected one of {VERDICT_FORMATS}"
        )
    return fmt


def normalize_image_format(value):
    """Validate and normalize image_format ('bmp' | 'jpeg' | 'png' | 'raw')."""
    fmt = DEFAULT_IMAGE_FORMAT if value is None or value == "" else str(value).strip().lower()
    if fmt not in IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image_format={value!r}; expected one of ('bmp', 'jpeg', 'png', 'raw')"
        )
    return "jpeg" if fmt == "jpg" else fmt


def validate_jpeg_quality(value):
    """Validate JPEG encoding quality in 1..100."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
        raise ValueError(f"jpeg_quality must be an int in 1..100, got {value!r}")
    return value


def _parse_bool_flag(raw, default):
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    lowered = str(raw).strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean flag value: {raw!r}")


def build_verdict_grammar(count=GROUP_SIZE, verdict_format=DEFAULT_VERDICT_FORMAT):
    """Build GBNF grammar for the selected verdict_format and count (1..4)."""
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or not 1 <= count <= GROUP_SIZE
    ):
        raise ValueError(
            f"Verdict grammar count must be in 1..{GROUP_SIZE}, got {count!r}"
        )
    fmt = normalize_verdict_format(verdict_format)
    if fmt == "prefill_compact_json":
        items = ' "\\",\\"" '.join(["val"] * count)
        return f'root ::= {items} "\\"]"\nval ::= "是" | "否"\n'
    if fmt == "compact_json":
        items = ' "," '.join(["item"] * count)
        return f'root ::= "[" {items} "]"\nitem ::= "\\"是\\"" | "\\"否\\""\n'
    if fmt == "compact_chars":
        items = " ".join(["item"] * count)
        return f'root ::= {items}\nitem ::= "是" | "否"\n'
    items = ' "," " "? '.join(["item"] * count)
    return f'root ::= "[" {items} "]"\nitem ::= "\\"是\\"" | "\\"否\\""\n'


def parse_verdict_answers(
    raw,
    count,
    *,
    eos=True,
    verdict_format=DEFAULT_VERDICT_FORMAT,
    finish_reason=None,
    early_stop=False,
):
    """Strictly parse count verdicts ('是'/'否') across all verdict_format modes.

    Validates finish_reason legality and every slot with zero false positives.
    Raises ValueError on any truncation, extra tokens, or format violation.
    """
    fmt = normalize_verdict_format(verdict_format)
    if not isinstance(raw, str):
        raise ValueError("Expected text content")
    stripped = raw.strip()

    if finish_reason is not None and finish_reason not in ("stop", "length"):
        raise ValueError(f"Unexpected finish_reason: {finish_reason!r}")

    if fmt == "compact_chars":
        if finish_reason == "length":
            if not early_stop:
                raise ValueError("Missing EOS")
        elif finish_reason is None and not eos and not early_stop:
            raise ValueError("Missing EOS")
        if len(stripped) != count or any(ch not in ANSWERS for ch in stripped):
            raise ValueError(f"Expected {count} compact_chars verdicts in {ANSWERS}")
        return list(stripped)

    if fmt in ("prefill_compact_json", "compact_json"):
        candidate = stripped
        if fmt == "prefill_compact_json" and not candidate.startswith(
            PREFILL_COMPACT_JSON_ASSISTANT_PREFIX
        ):
            candidate = PREFILL_COMPACT_JSON_ASSISTANT_PREFIX + candidate

        full_pat = rf'\["[是否](?:","[是否]){{{count - 1}}}"\]'
        if re.fullmatch(full_pat, candidate):
            if finish_reason == "length" and not early_stop:
                raise ValueError("Missing EOS")
            if finish_reason is None and not eos and not early_stop:
                raise ValueError("Missing EOS")
            parsed = json.loads(candidate)
            if (
                not isinstance(parsed, list)
                or len(parsed) != count
                or any(v not in ANSWERS for v in parsed)
            ):
                raise ValueError(f"Expected {count} verdicts in {ANSWERS}")
            return parsed

        # Early-stop right after the N-th verdict (missing closing '"]' or ']').
        if early_stop and finish_reason in ("length", None):
            early_no_quote = rf'\["[是否](?:","[是否]){{{count - 1}}}'
            early_with_quote = rf'\["[是否](?:","[是否]){{{count - 1}}}"'
            closed = None
            if re.fullmatch(early_no_quote, candidate):
                closed = candidate + '"]'
            elif re.fullmatch(early_with_quote, candidate):
                closed = candidate + "]"
            if closed is not None:
                parsed = json.loads(closed)
                if (
                    isinstance(parsed, list)
                    and len(parsed) == count
                    and all(v in ANSWERS for v in parsed)
                ):
                    return parsed
        raise ValueError(f"Malformed {fmt} verdict: {stripped!r}")

    # Legacy space-tolerant 'json' mode requires normal EOS completion.
    if not eos or finish_reason == "length":
        raise ValueError("Missing EOS")
    if not (stripped.startswith("[") and stripped.endswith("]")):
        raise ValueError("Expected JSON array verdict")
    try:
        parsed = json.loads(stripped)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed JSON verdict: {exc}") from exc
    if (
        not isinstance(parsed, list)
        or len(parsed) != count
        or any(v not in ANSWERS for v in parsed)
    ):
        raise ValueError(f"Expected {count} verdicts in {ANSWERS}")
    return parsed


def _detect_image_mime(data: bytes, path: Path | None = None) -> str:
    """Detect image MIME type from magic header (BMP/PNG/JPEG) or filename suffix."""
    if data.startswith(b"BM"):
        return "image/bmp"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if path is not None:
        suffix = path.suffix.lower()
        if suffix == ".bmp":
            return "image/bmp"
        if suffix in (".jpg", ".jpeg"):
            return "image/jpeg"
        if suffix == ".png":
            return "image/png"
    return "image/png"


def encode_image_data_url(
    image_or_bytes,
    *,
    image_format=DEFAULT_IMAGE_FORMAT,
    jpeg_quality=DEFAULT_JPEG_QUALITY,
    path: Path | None = None,
):
    """Encode a 448x448 PIL image or raw bytes into a base64 data URL.

    Defaults to high-quality JPEG (quality=98), verified zero accuracy drop on
    CV84X6 while minimizing HTTP payload overhead. Supports 'bmp', 'jpeg' (with
    quality), 'png', and 'raw' passthrough.
    """
    fmt = normalize_image_format(image_format)
    quality = validate_jpeg_quality(jpeg_quality)

    if isinstance(image_or_bytes, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(image_or_bytes)
        if fmt == "raw":
            mime = _detect_image_mime(raw_bytes, path)
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            return f"data:{mime};base64,{b64}"
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(raw_bytes)) as opened:
            rgb = opened.convert("RGB")
    else:
        rgb = image_or_bytes.convert("RGB")
        if rgb.size != (448, 448):
            rgb = rgb.resize((448, 448))

    target = "bmp" if fmt == "raw" else fmt
    buf = io.BytesIO()
    if target == "bmp":
        rgb.save(buf, format="BMP")
        mime = "image/bmp"
    elif target == "jpeg":
        rgb.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        rgb.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _encode_candidate_png_data_url(image):
    """Backward-compatible helper encoding a 448x448 PIL image as PNG."""
    return encode_image_data_url(image, image_format="png")


def build_group_messages(
    items,
    *,
    image_format=DEFAULT_IMAGE_FORMAT,
    jpeg_quality=DEFAULT_JPEG_QUALITY,
    verdict_format=DEFAULT_VERDICT_FORMAT,
):
    """Build system+user OpenAI chat messages for 1..4 marked candidates.

    Placing verbatim GROUP_PROMPT in a system message and images + coordinates
    in a user message allows llama-server to create a GDN context checkpoint at
    the system->user boundary (cache_n=98) for 100% prefix reuse.
    In compact_chars mode only, switches the system instruction to the minimal
    N-character prompt without modifying GROUP_PROMPT.
    """
    if not 1 <= len(items) <= GROUP_SIZE:
        raise ValueError(f"Expected 1 to {GROUP_SIZE} images")
    vfmt = normalize_verdict_format(verdict_format)
    system_prompt = (
        COMPACT_CHARS_GROUP_PROMPT if vfmt == "compact_chars" else GROUP_PROMPT
    )
    user_content = []
    for n, item in enumerate(items, 1):
        x, y, r, b = item.box
        if not (
            0 <= x < r <= 448
            and 0 <= y < b <= 448
            and 0 < len(item.label) <= 64
            and "<|" not in item.label
        ):
            raise ValueError("Invalid 448px candidate")
        user_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_url(
                        item.image,
                        image_format=image_format,
                        jpeg_quality=jpeg_quality,
                    )
                },
            }
        )
        user_content.append(
            {
                "type": "text",
                "text": f"图片{n}的指定类别：{item.label}，框坐标[{x},{y},{r},{b}]。\n",
            }
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    if vfmt == "prefill_compact_json":
        messages.append(
            {"role": "assistant", "content": PREFILL_COMPACT_JSON_ASSISTANT_PREFIX}
        )
    return messages


def build_request_payload(
    messages,
    *,
    model_name="qwen35",
    max_tokens=32,
    grammar=None,
    verdict_format=None,
    logit_bias=None,
    continue_final_message=None,
):
    """Build a deterministic /v1/chat/completions payload matching Stage 31A/42."""
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if grammar is not None:
        payload["grammar"] = grammar
    if verdict_format is not None:
        vfmt = normalize_verdict_format(verdict_format)
        if vfmt == "prefill_compact_json":
            if logit_bias is None:
                logit_bias = [list(pair) for pair in PREFILL_COMPACT_JSON_LOGIT_BIAS]
            if continue_final_message is None:
                continue_final_message = True
    if logit_bias is not None:
        payload["logit_bias"] = (
            [list(pair) for pair in logit_bias]
            if isinstance(logit_bias, (list, tuple))
            else dict(logit_bias)
        )
    if continue_final_message:
        payload["add_generation_prompt"] = False
        payload["continue_final_message"] = True
    return payload


def extract_timings(timings, elapsed_ms, *, usage=None):
    """Extract honest latency breakdown without fabricating residual vit_ms."""
    timings = dict(timings or {})
    usage = dict(usage or {})
    prompt_ms = (
        float(timings["prompt_ms"]) if timings.get("prompt_ms") is not None else None
    )
    predicted_ms = (
        float(timings["predicted_ms"])
        if timings.get("predicted_ms") is not None
        else None
    )
    cache_n = int(timings.get("cache_n") or 0)
    prompt_n = int(
        timings["prompt_n"]
        if timings.get("prompt_n") is not None
        else max(0, int(usage.get("prompt_tokens") or 0) - cache_n)
    )
    predicted_n = int(
        timings["predicted_n"]
        if timings.get("predicted_n") is not None
        else int(usage.get("completion_tokens") or 0)
    )
    tokens = int(
        usage["prompt_tokens"]
        if usage.get("prompt_tokens") is not None
        else (prompt_n + cache_n)
    )

    prompt_plus_vit_ms = prompt_ms
    decode_ms = max(0.0, predicted_ms) if predicted_ms is not None else 0.0
    http_overhead_ms = (
        max(0.0, elapsed_ms - prompt_ms - predicted_ms)
        if prompt_ms is not None and predicted_ms is not None
        else 0.0
    )

    explicit_vit = None
    for key in ("vit_ms", "image_ms", "mmproj_ms"):
        if timings.get(key) is not None:
            explicit_vit = float(timings[key])
            break
    if explicit_vit is not None:
        vit_ms = max(0.0, explicit_vit)
        vit_ms_source = "timings"
    elif prompt_ms is not None:
        vit_ms = None
        vit_ms_source = "bundled_in_prompt_ms"
    else:
        vit_ms = None
        vit_ms_source = "unknown"

    return {
        "vlm_backend": "llamacpp",
        "prompt_plus_vit_ms": prompt_plus_vit_ms,
        "decode_ms": decode_ms,
        "http_overhead_ms": http_overhead_ms,
        "vit_ms": vit_ms,
        "vit_ms_source": vit_ms_source,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "predicted_n": predicted_n,
        "prompt_ms": prompt_ms,
        "predicted_ms": predicted_ms,
        "tokens": tokens,
        "timings": timings,
    }


def _parse_prof_avg_us_line(line):
    """Parse one [cv84x6-prof-pp] or [cv84x6-prof-dec] line."""
    calls_match = re.search(r"\bcalls=(\d+)\b", line)
    calls = int(calls_match.group(1)) if calls_match else 0
    avg_us = {}
    avg_section = re.search(r"avg_us:\s*([^|]+)", line)
    if avg_section:
        for key, val in re.findall(
            r"([a-zA-Z0-9_]+)=([0-9]+(?:\.[0-9]+)?)", avg_section.group(1)
        ):
            avg_us[key] = float(val)
    record = {"calls": calls, "avg_us": avg_us, "raw": line}
    logits_match = re.search(r"\bget_logits=([0-9]+(?:\.[0-9]+)?)", line)
    if logits_match:
        record["get_logits_us"] = float(logits_match.group(1))
    return record


def parse_cv84x6_profile_lines(lines):
    """Parse libggml-cv84x6.so shutdown diagnostic lines into a summary dict."""
    raw_lines = [
        line for line in lines if any(marker in line for marker in _DIAG_LINE_MARKERS)
    ]
    fallback_total = 0
    llm_fused_total = 0
    vit_fused_total = 0
    graphs_total = 0
    bias_topk_rows_total = 0
    bias_mapped_rows_total = 0
    stats_records = []

    vit_calls = 0
    vit_plan_ms = 0.0
    vit_pre_ms = 0.0
    vit_npu_ms = 0.0
    vit_post_ms = 0.0

    prof_pp_records = []
    prof_dec_records = []

    for line in raw_lines:
        if "[cv84x6-ggml-stats]" in line:
            kv = {
                k: int(v) for k, v in re.findall(r"\b([a-zA-Z0-9_]+)=(\d+)\b", line)
            }
            if kv:
                stats_records.append(kv)
                fallback_total += kv.get("fallback", 0)
                llm_fused_total += kv.get("llm_fused", 0)
                vit_fused_total += kv.get("vit_fused", 0)
                graphs_total += kv.get("graphs", 0)
                bias_topk_rows_total += kv.get("bias_topk_rows", 0)
                bias_mapped_rows_total += kv.get("bias_mapped_rows", 0)
        elif "[cv84x6-prof-vit]" in line:
            calls_match = re.search(r"\bcalls=(\d+)\b", line)
            if calls_match:
                vit_calls += int(calls_match.group(1))
            for key in ("plan", "pre", "npu", "post"):
                match = re.search(rf"\b{key}=([0-9]+(?:\.[0-9]+)?)", line)
                if match:
                    val = float(match.group(1))
                    if key == "plan":
                        vit_plan_ms += val
                    elif key == "pre":
                        vit_pre_ms += val
                    elif key == "npu":
                        vit_npu_ms += val
                    elif key == "post":
                        vit_post_ms += val
        elif "[cv84x6-prof-pp]" in line:
            prof_pp_records.append(_parse_prof_avg_us_line(line))
        elif "[cv84x6-prof-dec]" in line:
            prof_dec_records.append(_parse_prof_avg_us_line(line))

    vit_per_group_ms = (
        (vit_pre_ms + vit_npu_ms + vit_post_ms) / (vit_calls / float(GROUP_SIZE))
        if vit_calls > 0
        else None
    )
    prof_pp = next(
        (r for r in reversed(prof_pp_records) if r["calls"] > 0),
        prof_pp_records[-1] if prof_pp_records else None,
    )
    prof_dec = next(
        (r for r in reversed(prof_dec_records) if r["calls"] > 0),
        prof_dec_records[-1] if prof_dec_records else None,
    )
    return {
        "fallback_total": fallback_total,
        "llm_fused_total": llm_fused_total,
        "vit_fused_total": vit_fused_total,
        "graphs_total": graphs_total,
        "bias_topk_rows_total": bias_topk_rows_total,
        "bias_mapped_rows_total": bias_mapped_rows_total,
        "vit_calls": vit_calls,
        "vit_plan_ms": vit_plan_ms,
        "vit_pre_ms": vit_pre_ms,
        "vit_npu_ms": vit_npu_ms,
        "vit_post_ms": vit_post_ms,
        "vit_per_group_ms": vit_per_group_ms,
        "prof_pp": prof_pp,
        "prof_dec": prof_dec,
        "stats_records": stats_records,
        "prof_pp_records": prof_pp_records,
        "prof_dec_records": prof_dec_records,
        "raw_lines": raw_lines,
    }


def _atomic_write_json(path: Path, payload: dict):
    """Write JSON atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LlamaCppVLM:
    """Managed llama.cpp VLM engine (direct C++ dlopen default + server HTTP fallback)."""

    def __init__(
        self,
        cfg,
        *,
        transport=None,
        base_url=None,
        cpu_cores=None,
        nice=0,
        profile_out=None,
        log_file=None,
        require_zero_fallback=False,
        direct_lib=None,
        lib_dir=None,
    ):
        """Launch direct C++ VLM worker or llama-server configured for cfg's physical cores."""
        self.cfg = cfg
        lcfg = dict(cfg.get("llamacpp") or {})
        self.model_path = resolve_gguf_path(cfg["model"], must_exist=False)
        self.mmproj_path = resolve_gguf_path(cfg["mmproj"], must_exist=False)

        vlm_cores = cfg["vlm_cores"]
        cv_cores = cfg.get("cv_cores")
        self.cores = validate_cores(vlm_cores, cv_cores=cv_cores)
        env_core_list = os.getenv("CV84X6_CORE_LIST")
        if env_core_list:
            parsed_env = validate_cores(
                env_core_list, cv_cores=cv_cores, width=len(self.cores)
            )
            if parsed_env != self.cores:
                raise ValueError(
                    f"CV84X6_CORE_LIST={env_core_list!r} conflicts with "
                    f"topology vlm_cores={self.cores}"
                )
        self.core_list_str = ",".join(str(c) for c in self.cores)

        resolved_url = base_url or lcfg.get("base_url") or os.getenv("LLAMACPP_URL")
        env_transport = os.getenv("LLAMACPP_TRANSPORT")
        if transport is not None:
            self.transport = normalize_transport(transport)
        elif env_transport not in (None, ""):
            self.transport = normalize_transport(env_transport)
        elif resolved_url:
            self.transport = "server"
        elif lcfg.get("transport") not in (None, ""):
            self.transport = normalize_transport(lcfg.get("transport"))
        else:
            self.transport = DEFAULT_TRANSPORT

        self.prefill_mode = normalize_prefill_mode(
            os.getenv("LLAMACPP_PREFILL_MODE") or lcfg.get("prefill_mode")
        )
        self.decode_mode = normalize_decode_mode(
            os.getenv("LLAMACPP_DECODE_MODE") or lcfg.get("decode_mode")
        )
        self.restore_mode = normalize_restore_mode(
            os.getenv("LLAMACPP_RESTORE_MODE") or lcfg.get("restore_mode")
        )
        raw_vt = os.getenv("LLAMACPP_VIT_THREADS")
        self.vit_threads = int(
            raw_vt if raw_vt not in (None, "") else lcfg.get("vit_threads", DEFAULT_VIT_THREADS)
        )
        if self.vit_threads <= 0:
            raise ValueError(f"vit_threads must be positive, got {self.vit_threads}")
        raw_nt = os.getenv("LLAMACPP_N_THREADS")
        self.n_threads = int(
            raw_nt if raw_nt not in (None, "") else lcfg.get("n_threads", DEFAULT_N_THREADS)
        )
        if self.n_threads <= 0:
            raise ValueError(f"n_threads must be positive, got {self.n_threads}")
        raw_mw = os.getenv("LLAMACPP_MTMD_WARMUP")
        self.mtmd_warmup = _parse_bool_flag(
            raw_mw if raw_mw not in (None, "") else lcfg.get("mtmd_warmup"),
            DEFAULT_MTMD_WARMUP,
        )

        self.host = str(lcfg.get("host") or os.getenv("LLAMACPP_HOST", "127.0.0.1"))
        self.ctx_size = int(lcfg.get("ctx_size", 2048))
        self.batch_size = int(lcfg.get("batch_size", 2048))
        self.ubatch_size = int(lcfg.get("ubatch_size", 2048))
        self.ngl = int(lcfg.get("ngl", 99))
        self.flash_attn = str(lcfg.get("flash_attn", "on"))
        self.parallel = int(lcfg.get("parallel", 1))
        self.cache_ram = int(lcfg.get("cache_ram", 0))
        self.reasoning = str(lcfg.get("reasoning", "off"))
        self.extra_args = lcfg.get("extra_args") or os.getenv("LLAMACPP_EXTRA_ARGS", "")
        self.max_tokens = int(lcfg.get("max_tokens", 32))
        env_vfmt = os.getenv("LLAMACPP_VERDICT_FORMAT")
        cfg_vfmt = lcfg.get("verdict_format")
        self.verdict_format = normalize_verdict_format(
            env_vfmt or cfg_vfmt or DEFAULT_VERDICT_FORMAT
        )
        default_early = self.verdict_format in (
            "prefill_compact_json",
            "compact_json",
            "compact_chars",
        )
        env_early = os.getenv("LLAMACPP_EARLY_STOP")
        if env_early not in (None, ""):
            raw_early = env_early
        elif env_vfmt not in (None, "") and (
            cfg_vfmt is None
            or normalize_verdict_format(cfg_vfmt) != self.verdict_format
        ):
            raw_early = None
        else:
            raw_early = lcfg.get("early_stop")
        self.early_stop = _parse_bool_flag(raw_early, default_early)
        if self.verdict_format == "json":
            self.early_stop = False
        self.image_format = normalize_image_format(
            os.getenv("LLAMACPP_IMAGE_FORMAT")
            or lcfg.get("image_format")
            or DEFAULT_IMAGE_FORMAT
        )
        raw_jq = os.getenv("LLAMACPP_JPEG_QUALITY")
        if raw_jq not in (None, ""):
            try:
                parsed_jq = int(raw_jq)
            except ValueError as exc:
                raise ValueError(f"Invalid LLAMACPP_JPEG_QUALITY={raw_jq!r}") from exc
            self.jpeg_quality = validate_jpeg_quality(parsed_jq)
        else:
            self.jpeg_quality = validate_jpeg_quality(
                lcfg.get("jpeg_quality", DEFAULT_JPEG_QUALITY)
            )
        self.startup_timeout_s = float(lcfg.get("startup_timeout_s", 180.0))
        self.request_timeout_s = float(lcfg.get("request_timeout_s", 120.0))
        self.stop_timeout_s = float(lcfg.get("stop_timeout_s", 10.0))
        self.max_retries = int(lcfg.get("max_retries", 1))
        self.retry_backoff_s = float(lcfg.get("retry_backoff_s", 0.1))
        self.require_zero_fallback = bool(
            require_zero_fallback or lcfg.get("require_zero_fallback", False)
        )

        raw_profile_out = (
            profile_out
            or lcfg.get("profile_out")
            or os.getenv("LLAMACPP_PROFILE_OUT")
            or None
        )
        self.profile_out = Path(raw_profile_out) if raw_profile_out else None
        self.profile_summary = None

        self._proc = None
        self._log_tail = deque(maxlen=200)
        self._diag_lines = []
        self._diag_lock = threading.Lock()
        self._log_thread = None
        self._log_fp = None
        self._closed = False
        self.backend_lib = None
        self.lib_dir = None
        self.direct_lib = None
        self.server_bin = None
        self.server_env = None
        self.server_cmd = None
        self.base_url = None
        self.port = None

        if self.transport == "direct":
            self.direct_lib = resolve_direct_lib(
                direct_lib or lcfg.get("direct_lib") or None, must_exist=True
            )
            self.lib_dir = resolve_lib_dir(
                lib_dir or lcfg.get("lib_dir") or None, must_exist=True
            )
            explicit_backend = (
                os.getenv("LLAMACPP_BACKEND_LIB")
                or lcfg.get("backend_lib")
                or os.getenv("GGML_BACKEND_PATH")
                or None
            )
            self.backend_lib = Path(explicit_backend).resolve() if explicit_backend else None
            self.server_env = build_direct_env(
                vlm_cores=self.cores,
                backend_lib=self.backend_lib,
                lib_dir=self.lib_dir,
                cv_cores=cv_cores,
            )
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--direct-worker",
            ]
            if cpu_cores:
                cmd = ["taskset", "-c", ",".join(str(c) for c in cpu_cores), *cmd]
            if nice:
                cmd = ["nice", "-n", str(nice), *cmd]
            self.server_cmd = cmd
            self._start_direct_subprocess(
                log_file or lcfg.get("log_file") or os.getenv("LLAMACPP_LOG_FILE")
            )
        elif resolved_url:
            self.base_url = str(resolved_url).rstrip("/")
            self.port = None
            self._wait_health()
        else:
            backend_override = lcfg.get("backend_lib") or None
            self.backend_lib = resolve_backend_lib(backend_override)
            bin_dir = (
                os.getenv("LLAMACPP_BIN_DIR") or lcfg.get("bin_dir") or None
            )
            eff_lib_dir = (
                lib_dir or os.getenv("LLAMACPP_LIB_DIR") or lcfg.get("lib_dir") or None
            )
            self.server_bin = resolve_server_binary(
                lcfg.get("server_bin") or None,
                bin_dir=bin_dir,
            )
            requested_port = int(lcfg.get("port", 0))
            self.port = (
                requested_port if requested_port > 0 else allocate_free_port(self.host)
            )
            self.base_url = f"http://{self.host}:{self.port}"
            self.server_env = build_server_env(
                vlm_cores=self.cores,
                backend_lib=self.backend_lib,
                bin_dir=bin_dir,
                lib_dir=eff_lib_dir,
                cv_cores=cv_cores,
            )
            self.server_cmd = build_server_command(
                server_bin=self.server_bin,
                model_path=self.model_path,
                mmproj_path=self.mmproj_path,
                host=self.host,
                port=self.port,
                ctx_size=self.ctx_size,
                batch_size=self.batch_size,
                ubatch_size=self.ubatch_size,
                ngl=self.ngl,
                flash_attn=self.flash_attn,
                parallel=self.parallel,
                cache_ram=self.cache_ram,
                reasoning=self.reasoning,
                extra_args=self.extra_args,
                cpu_cores=cpu_cores,
                nice=nice,
            )
            self._start_subprocess(
                log_file or lcfg.get("log_file") or os.getenv("LLAMACPP_LOG_FILE")
            )
            try:
                self._wait_health()
            except BaseException:
                self.close()
                raise

    def _start_direct_subprocess(self, log_file=None):
        """Spawn isolated direct C++ VLM worker, drain stderr, and complete open handshake."""
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = log_path.open("a", encoding="utf-8", buffering=1)
        self._proc = subprocess.Popen(
            self.server_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self.server_env,
        )

        def _drain_stderr():
            assert self._proc is not None and self._proc.stderr is not None
            try:
                for raw_line in self._proc.stderr:
                    line = raw_line.decode("utf-8", errors="replace")
                    stripped = line.rstrip("\r\n")
                    self._log_tail.append(stripped)
                    if any(marker in stripped for marker in _DIAG_LINE_MARKERS):
                        with self._diag_lock:
                            self._diag_lines.append(stripped)
                    if self._log_fp is not None:
                        self._log_fp.write(line)
            except (OSError, ValueError):
                return

        self._log_thread = threading.Thread(
            target=_drain_stderr, name="llama-direct-log", daemon=True
        )
        self._log_thread.start()

        try:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            open_req = {
                "direct_lib": str(self.direct_lib),
                "lib_dir": str(self.lib_dir),
                "backend_lib": str(self.backend_lib) if self.backend_lib else "",
                "model_path": str(self.model_path),
                "mmproj_path": str(self.mmproj_path),
                "system_prompt": GROUP_PROMPT,
                "prefill_mode": self.prefill_mode,
                "decode_mode": self.decode_mode,
                "restore_mode": self.restore_mode,
                "ctx_size": self.ctx_size,
                "batch_size": self.batch_size,
                "ubatch_size": self.ubatch_size,
                "ngl": self.ngl,
                "n_threads": self.n_threads,
                "vit_threads": self.vit_threads,
                "mtmd_warmup": self.mtmd_warmup,
            }
            _write_ipc_frame(self._proc.stdin, open_req)
            resp = _read_ipc_frame_fd(
                self._proc.stdout.fileno(),
                time.monotonic() + self.startup_timeout_s,
            )
            if resp is None:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=1.0)
                raise RuntimeError(
                    f"Direct VLM worker exited during startup: {self._stderr_summary()}"
                )
            if resp.get("status") != "ready":
                raise RuntimeError(
                    resp.get("error") or f"Direct VLM worker startup failed: {resp!r}"
                )
        except BaseException:
            self.close()
            raise

    def _predict_direct(self, items):
        """Send 1..4 raw 448x448 RGB frames directly to C++ worker (zero JPEG/HTTP)."""
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError(
                f"Direct VLM worker is not running: {self._stderr_summary()}"
            )
        user_text = build_direct_user_text(items)
        rgb_concat = pack_candidates_rgb448(items)
        count = len(items)
        assert self._proc.stdin is not None and self._proc.stdout is not None
        start = time.monotonic()
        _write_ipc_frame(
            self._proc.stdin,
            {
                "op": "run",
                "count": count,
                "user_text": user_text,
                "rgb_len": len(rgb_concat),
            },
            rgb_concat,
        )
        resp = _read_ipc_frame_fd(
            self._proc.stdout.fileno(),
            time.monotonic() + self.request_timeout_s,
        )
        elapsed_ms = (time.monotonic() - start) * 1000.0
        if resp is None:
            raise RuntimeError(
                f"Direct VLM worker exited unexpectedly: {self._stderr_summary()}"
            )
        if resp.get("status") != "ok":
            raise RuntimeError(resp.get("error") or "Direct VLM inference failed")
        answers = list(resp["verdicts"])
        if len(answers) != count or any(a not in ANSWERS for a in answers):
            raise ValueError(f"Invalid direct verdicts: {answers!r}")
        times_ms = resp["times_ms"]
        counts = resp["counts"]
        restore_ms, tokenize_ms, vit_ms, prefill_build_ms, prefill_ms, decode_ms, total_native_ms = (
            float(times_ms[i]) for i in range(7)
        )
        cache_n, prompt_n, dec_calls, vit_calls = (int(counts[i]) for i in range(4))
        prompt_plus_vit_ms = (
            restore_ms + tokenize_ms + vit_ms + prefill_build_ms + prefill_ms
        )
        timing = {
            "vlm_backend": "llamacpp",
            "transport": "direct",
            "prefill_mode": self.prefill_mode,
            "decode_mode": self.decode_mode,
            "restore_mode": self.restore_mode,
            "restore_ms": restore_ms,
            "tokenize_ms": tokenize_ms,
            "vit_ms": vit_ms,
            "vit_ms_source": "direct_c_api",
            "prefill_build_ms": prefill_build_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_native_ms": total_native_ms,
            "prompt_plus_vit_ms": prompt_plus_vit_ms,
            "http_overhead_ms": 0.0,
            "ipc_overhead_ms": max(0.0, elapsed_ms - total_native_ms),
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "predicted_n": count,
            "dec_calls": dec_calls,
            "vit_calls": vit_calls,
            "tokens": cache_n + prompt_n,
            "margins": list(resp.get("margins") or []),
            "image_format": "raw_rgb888",
            "verdict_format": f"direct_{self.decode_mode}",
            "early_stopped": False,
        }
        return answers, timing

    def _start_subprocess(self, log_file=None):
        """Spawn llama-server and attach a background thread to drain output."""
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = log_path.open("a", encoding="utf-8", buffering=1)
        self._proc = subprocess.Popen(
            self.server_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=self.server_env,
        )

        def _drain():
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for line in self._proc.stdout:
                    stripped = line.rstrip("\r\n")
                    self._log_tail.append(stripped)
                    if any(marker in stripped for marker in _DIAG_LINE_MARKERS):
                        with self._diag_lock:
                            self._diag_lines.append(stripped)
                    if self._log_fp is not None:
                        self._log_fp.write(line)
            except (OSError, ValueError):
                return

        self._log_thread = threading.Thread(
            target=_drain, name="llama-server-log", daemon=True
        )
        self._log_thread.start()

    def _stderr_summary(self, max_lines=20):
        lines = list(self._log_tail)[-max_lines:]
        return " | ".join(lines)[-1000:] if lines else "(no server output)"

    def _wait_health(self):
        """Poll /health until llama-server reports ready or fails."""
        deadline = time.monotonic() + self.startup_timeout_s
        health_url = f"{self.base_url}/health"
        last_err = ""
        while True:
            if self._proc is not None:
                rc = self._proc.poll()
                if rc is not None:
                    if self._log_thread is not None:
                        self._log_thread.join(timeout=1.0)
                    raise RuntimeError(
                        f"llama-server exited early (rc={rc}): {self._stderr_summary()}"
                    )
            try:
                req = Request(health_url, method="GET")
                timeout = min(2.0, max(0.1, deadline - time.monotonic()))
                with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
                    if resp.status == 200:
                        body = resp.read().decode("utf-8", errors="replace").strip()
                        if not body:
                            return
                        try:
                            parsed = json.loads(body)
                            status = parsed.get("status", "ok")
                            if status in ("ok", "ready", "no slot available"):
                                return
                        except json.JSONDecodeError:
                            return
            except HTTPError as exc:
                last_err = f"HTTP {exc.code}"
            except (
                URLError,
                TimeoutError,
                socket.timeout,
                OSError,
                http.client.HTTPException,
            ) as exc:
                last_err = str(exc)
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"llama-server /health timed out after {self.startup_timeout_s}s "
                    f"(last={last_err}): {self._stderr_summary()}"
                )
            time.sleep(0.05)

    def _post_chat_completions(self, payload):
        """Send one chat completion request with bounded retries on transient faults."""
        url = f"{self.base_url}/v1/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        attempts = 0
        max_attempts = 1 + max(0, self.max_retries)
        last_exc = None

        while attempts < max_attempts:
            attempts += 1
            if self._proc is not None and self._proc.poll() is not None:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=1.0)
                raise RuntimeError(
                    f"llama-server exited unexpectedly (rc={self._proc.returncode}): "
                    f"{self._stderr_summary()}"
                )
            req = Request(url, data=data, headers=headers, method="POST")
            try:
                with _NO_PROXY_OPENER.open(req, timeout=self.request_timeout_s) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    return json.loads(body), attempts
            except HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except OSError:
                    pass
                last_exc = RuntimeError(f"llama-server HTTP {exc.code}: {err_body}")
                if exc.code not in _RETRYABLE_HTTP_STATUS or attempts >= max_attempts:
                    raise last_exc from exc
            except (TimeoutError, socket.timeout) as exc:
                last_exc = TimeoutError(
                    f"llama-server request timed out after {self.request_timeout_s}s"
                )
                if attempts >= max_attempts:
                    raise last_exc from exc
            except URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    last_exc = TimeoutError(
                        f"llama-server request timed out after {self.request_timeout_s}s"
                    )
                else:
                    last_exc = RuntimeError(
                        f"llama-server connection error: {exc.reason}"
                    )
                if attempts >= max_attempts:
                    raise last_exc from exc
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                last_exc = RuntimeError(f"llama-server protocol error: {exc}")
                if attempts >= max_attempts:
                    raise last_exc from exc
            if self.retry_backoff_s > 0:
                time.sleep(self.retry_backoff_s * attempts)

        raise last_exc  # pragma: no cover

    def _effective_max_tokens(self, count):
        """Return exact max_tokens budget for verdict_format and early_stop."""
        if self.verdict_format == "compact_chars":
            return count
        if self.verdict_format == "prefill_compact_json" and self.early_stop:
            return 2 * count - 1
        if self.verdict_format == "compact_json" and self.early_stop:
            return 2 * count
        return self.max_tokens

    def predict(self, items):
        """Judge 1..4 marked candidates and return (answers, timings_dict)."""
        if self.transport == "direct":
            return self._predict_direct(items)
        count = len(items)
        messages = build_group_messages(
            items,
            image_format=self.image_format,
            jpeg_quality=self.jpeg_quality,
            verdict_format=self.verdict_format,
        )
        grammar = build_verdict_grammar(count, self.verdict_format)
        payload = build_request_payload(
            messages,
            model_name=self.model_path.name,
            max_tokens=self._effective_max_tokens(count),
            grammar=grammar,
            verdict_format=self.verdict_format,
        )
        start = time.monotonic()
        response, attempts = self._post_chat_completions(payload)
        elapsed_ms = (time.monotonic() - start) * 1000.0

        choices = response.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        raw = message.get("content") or ""
        finish_reason = choice.get("finish_reason")
        eos = finish_reason in ("stop", None)
        answers = parse_verdict_answers(
            raw,
            count,
            eos=eos,
            verdict_format=self.verdict_format,
            finish_reason=finish_reason,
            early_stop=self.early_stop,
        )
        timing = extract_timings(
            response.get("timings"),
            elapsed_ms,
            usage=response.get("usage"),
        )
        timing["transport"] = "server"
        timing["request_attempts"] = attempts
        timing["finish_reason"] = finish_reason
        timing["verdict_format"] = self.verdict_format
        timing["image_format"] = self.image_format
        timing["early_stopped"] = bool(self.early_stop and finish_reason == "length")
        return answers, timing

    def check_fallback(self):
        """Raise RuntimeError if shutdown diagnostics recorded any GGML fallback."""
        if (
            self.profile_summary is not None
            and self.profile_summary.get("fallback_total", 0) > 0
        ):
            raise RuntimeError(
                "libggml-cv84x6.so reported non-zero GGML fallback_total="
                f"{self.profile_summary['fallback_total']}"
            )

    def close(self):
        """Stop direct worker or llama-server, drain logs, and parse diagnostics."""
        proc = self._proc
        self._proc = None
        if proc is not None:
            if self.transport == "direct" and proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        _write_ipc_frame(proc.stdin, {"op": "close"})
                    if proc.stdout is not None:
                        _read_ipc_frame_fd(
                            proc.stdout.fileno(),
                            time.monotonic() + min(5.0, self.stop_timeout_s),
                        )
                except (OSError, TimeoutError, ValueError):
                    pass
                try:
                    proc.wait(timeout=self.stop_timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=min(3.0, self.stop_timeout_s))
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            elif proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=self.stop_timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if self._log_thread is not None:
            self._log_thread.join(timeout=2.0)
            self._log_thread = None
        if proc is not None:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except OSError:
                pass
            self._log_fp = None
        if not self._closed:
            self._closed = True
            with self._diag_lock:
                diag_snapshot = list(self._diag_lines)
            summary = parse_cv84x6_profile_lines(diag_snapshot)
            summary.update(
                {
                    "vlm_backend": "llamacpp",
                    "transport": self.transport,
                    "vlm_cores": list(self.cores),
                    "cv84x6_core_list": self.core_list_str,
                    "model": self.model_path.name,
                }
            )
            self.profile_summary = summary
            if self.profile_out is not None:
                _atomic_write_json(self.profile_out, summary)
            if self.require_zero_fallback:
                self.check_fallback()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--direct-worker":
        sys.exit(_direct_worker_main())
