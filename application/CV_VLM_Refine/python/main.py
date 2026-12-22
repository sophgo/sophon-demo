# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Run one marked group or an independent video analysis session."""

import argparse
import json
import signal
from pathlib import Path
from time import monotonic

import config
from benchmark import add_duty_options, record, validate_duty_options
from llamacpp_vlm import LlamaCppVLM
from PIL import Image
from pipeline import Manager, Pipeline
from vision import Candidate


def group(path):
    """Build an ordered list of candidates from a JSON manifest at path.

    Resolve PNG names relative to the manifest. Keep the original green
    boxes and labels so repeated runs exercise identical VLM prompts.
    Reject empty or oversized groups and images outside the 448px contract.
    File and JSON errors propagate before any device memory is reserved.
    """
    frames = json.loads(path.read_text())["frames"]
    if not 1 <= len(frames) <= 4:
        raise ValueError("Expected 1-4 frames")
    items = []
    for f in frames:
        with Image.open(path.parent / f["vlm448_marked_png"]) as image:
            if image.size != (448, 448):
                raise ValueError("Expected marked 448x448 inputs")
            items.append(
                Candidate(
                    image.convert("RGB"), f["label"], tuple(f["vlm_xyxy_448x448"])
                )
            )
    return items


def sources(paths, streams):
    """Expand paths into a deterministic list of video files and RTSP URLs.

    Repeat inputs in order until streams independent sessions are assigned.
    When streams is omitted, open each entry once. Reject empty input or
    counts outside 1..80. The actual decoder limit depends on the firmware
    and the VPP partition available on the device.
    """
    videos = []
    for path in paths:
        if not path.startswith("rtsp://") and Path(path).is_dir():
            videos.extend(
                str(p)
                for p in sorted(Path(path).rglob("*"))
                if p.suffix.lower() in (".mp4", ".h264", ".mkv", ".ts")
            )
        else:
            videos.append(path)
    if not videos or not 1 <= (streams if streams is not None else len(videos)) <= 80:
        raise ValueError("Expected 1-80 streams and at least one video")
    return [videos[i % len(videos)] for i in range(streams or len(videos))]


def parse_args():
    """Return command arguments and the resolved startup configuration.

    All commands share a single validation path. Report invalid overrides
    and unreadable files as CLI usage errors before starting any workers.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=config.MODES, help="default: config mode or 4b"
    )
    parser.add_argument(
        "--config", type=Path, help="JSON preset for the selected layout"
    )
    parser.add_argument(
        "--dev_id", type=int, help="device index (default: preset or 0)"
    )
    parser.add_argument(
        "--threshold", type=float, help="CV confidence cutoff in (0, 1]"
    )
    # Keep model options global so every local entry point applies the
    # same precedence. Batch overrides only apply to video detectors.
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("group").add_argument("manifest", type=Path)
    switch = commands.add_parser("switch")
    switch.add_argument("--url", default="http://127.0.0.1:8080")
    for name in ("video", "web", "benchmark"):
        p = commands.add_parser(name)
        p.add_argument(
            "--input",
            nargs="+",
            required=True,
            help="video files, directories or RTSP URLs",
        )
        p.add_argument("--streams", type=int)
        p.add_argument("--batch", type=int, choices=(1, 8))
        p.add_argument(
            "--cv-slots",
            type=int,
            choices=(1, 2, 3, 4),
            help="CV async pipeline slots in 1..4 (default: 3 for batch=8, 1 for batch=1)",
        )
        if name == "web":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8080)
        else:
            p.add_argument(
                "--seconds", type=int, default=360 if name == "benchmark" else 60
            )
            p.add_argument("--warmup", type=int, default=10)
            p.add_argument("--output", type=Path)
            add_duty_options(p)
    args = parser.parse_args()
    # Resolve the startup layout before opening a manifest, input stream
    # or model. A custom 9b file can select its own mode when --mode is
    # omitted. An explicit conflicting mode or backend is a configuration error.
    try:
        cfg = config.load(
            args.mode,
            getattr(args, "batch", None),
            path=args.config,
            dev_id=args.dev_id,
            threshold=args.threshold,
            cv_slots=getattr(args, "cv_slots", None),
        )
        if args.command in ("video", "benchmark"):
            validate_duty_options(args)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.command == "switch" and (
        args.dev_id is not None or args.threshold is not None
    ):
        parser.error("Set --dev_id and --threshold when starting web")
    return args, cfg


def _inherit_llamacpp_runtime(source_cfg, target_cfg):
    """Preserve runtime binary/library paths across 4b <-> 9b hot switches."""
    src = source_cfg.get("llamacpp") or {}
    dst = dict(target_cfg.get("llamacpp") or {})
    for key in (
        "transport",
        "prefill_mode",
        "decode_mode",
        "restore_mode",
        "vit_threads",
        "n_threads",
        "mtmd_warmup",
        "direct_lib",
        "backend_lib",
        "bin_dir",
        "lib_dir",
        "server_bin",
        "host",
        "verdict_format",
        "early_stop",
        "image_format",
        "jpeg_quality",
    ):
        if key in src and src[key] not in (None, ""):
            dst[key] = src[key]
    target_cfg["llamacpp"] = dst
    return target_cfg


def main():
    """Dispatch the process arguments to one inference or control command.

    Read global configuration before initializing native workers. Print
    group verdicts, benchmark summaries or switch replies as JSON. Web mode
    serves until stopped. Invalid options exit through argparse. Device and
    I/O failures propagate after the active engines have been closed.
    """
    args, cfg = parse_args()
    mode = cfg["mode"]
    if args.command == "switch":
        # Remote clients may select a layout only. Device settings belong
        # to the process that owns the engines.
        from urllib.request import Request, urlopen

        # The endpoint waits for teardown and a fresh model load. Send
        # only the mode name, never a client-local configuration path.
        req = Request(
            args.url.rstrip("/") + "/api/mode",
            data=json.dumps({"mode": mode}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=180) as response:
            print(response.read().decode())
        return
    if args.command == "group":
        # A manifest already contains detections. Only the VLM needs a
        # device context, so the CV threshold has no effect on this path.
        items = group(args.manifest)
        vlm = LlamaCppVLM(cfg)
        payload = None
        try:
            # Exclude model startup from single-group latency.
            start = monotonic()
            answers, timing = vlm.predict(items)
            payload = dict(
                answers=answers,
                elapsed_ms=(monotonic() - start) * 1000,
                **timing,
            )
        finally:
            vlm.close()
        if payload is not None:
            profile_summary = getattr(vlm, "profile_summary", None)
            if profile_summary is not None:
                payload["vlm_profile"] = profile_summary
            print(json.dumps(payload, ensure_ascii=False))
        return
    # Freeze directory expansion for the session. Hot switches reassign
    # the same logical stream indices to a different number of detectors.
    videos = sources(args.input, args.streams)
    duty_kwargs = {}
    if args.command in ("video", "benchmark"):
        duty_kwargs = {
            "vlm_duty_pct": args.vlm_duty_pct,
            "vlm_cv_guard_fps": args.vlm_cv_guard_fps,
            "vlm_cv_guard_sleep_ms": args.vlm_cv_guard_sleep_ms,
            "cv_cpu_cores": args.cv_cpu_cores,
            "vlm_cpu_cores": args.vlm_cpu_cores,
            "vlm_nice": args.vlm_nice,
        }

    def build(selected):
        """Create a stopped pipeline for the requested mode.

        Keep the device and VLM backend fixed across swaps. Use the other
        mode's packaged model paths and apply explicit batch and threshold
        overrides there.
        """
        if selected == mode:
            current = cfg
        else:
            current = config.load(
                selected,
                args.batch,
                dev_id=cfg["dev_id"],
                threshold=args.threshold,
                cv_slots=getattr(args, "cv_slots", None),
            )
            current = _inherit_llamacpp_runtime(cfg, current)
        return Pipeline(
            selected,
            videos,
            keep_history=args.command != "web",
            cfg=current,
            **duty_kwargs,
        )

    manager = Manager(build)

    def terminate(*_):
        """Turn SIGTERM into KeyboardInterrupt so finally releases device handles."""
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    run = None
    result = None
    out_dir = None
    try:
        run = manager.switch(mode)
        if args.command == "web":
            from webui import create_app

            # Werkzeug's reloader would start a second process and allocate
            # a second copy of the same models on the board.
            create_app(manager).run(host=args.host, port=args.port, use_reloader=False)
        else:
            # Keep the two layouts' default output directories separate.
            # A caller-provided output path takes precedence for repeated runs.
            out_dir = args.output or config.ROOT / "results" / mode
            result = record(run, args.seconds, args.warmup, out_dir)
    finally:
        manager.close()

    if args.command in ("video", "benchmark"):
        if isinstance(result, dict) and run is not None:
            profile_summary = getattr(run, "vlm_profile_summary", None)
            if profile_summary is not None:
                result["vlm_profile"] = profile_summary
                if out_dir is not None and (out_dir / "summary.json").is_file():
                    (out_dir / "summary.json").write_text(
                        json.dumps(result, ensure_ascii=False, indent=2)
                    )
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
