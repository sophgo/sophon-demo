# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Fixed-window throughput, duty-cycle, jitter, and phase timing report."""

import csv
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
from pipeline import DutyPacer, parse_cpu_list, usage

__all__ = [
    "DutyPacer",
    "add_duty_options",
    "jitter_stats",
    "parse_cpu_list",
    "record",
    "summarize",
    "validate_duty_options",
]


def add_duty_options(parser):
    """Attach VLM duty-cycle and CV jitter mitigation flags to an argparse parser."""
    parser.add_argument(
        "--vlm-duty-pct",
        type=float,
        default=100.0,
        help="VLM macro duty-cycle percentage in [0, 100] (0 = CV only, 100 = full load)",
    )
    parser.add_argument(
        "--vlm-cv-guard-fps",
        type=float,
        default=0.0,
        help="minimum CV FPS threshold before inserting extra VLM guard sleep (0 = off)",
    )
    parser.add_argument(
        "--vlm-cv-guard-sleep-ms",
        type=float,
        default=50.0,
        help="extra sleep duration in ms when CV FPS dips below --vlm-cv-guard-fps",
    )
    parser.add_argument(
        "--cv-cpu-cores",
        type=str,
        default=None,
        help="optional Linux CPU affinity list for CV workers (e.g. '0-5')",
    )
    parser.add_argument(
        "--vlm-cpu-cores",
        type=str,
        default=None,
        help="optional Linux CPU affinity list for VLM subprocess (e.g. '6-7')",
    )
    parser.add_argument(
        "--vlm-nice",
        type=int,
        default=0,
        help="nice increment for VLM subprocess in [0, 19] (default: 0)",
    )


def validate_duty_options(args):
    """Validate duty-cycle and CV jitter mitigation CLI arguments."""
    duty = getattr(args, "vlm_duty_pct", 100.0)
    guard_fps = getattr(args, "vlm_cv_guard_fps", 0.0)
    guard_ms = getattr(args, "vlm_cv_guard_sleep_ms", 50.0)
    vlm_nice = getattr(args, "vlm_nice", 0)
    if not math.isfinite(duty) or not 0.0 <= duty <= 100.0:
        raise ValueError("--vlm-duty-pct must be in [0, 100]")
    if not math.isfinite(guard_fps) or guard_fps < 0.0:
        raise ValueError("--vlm-cv-guard-fps must be finite and non-negative")
    if not math.isfinite(guard_ms) or guard_ms < 0.0:
        raise ValueError("--vlm-cv-guard-sleep-ms must be finite and non-negative")
    if isinstance(vlm_nice, bool) or not isinstance(vlm_nice, int) or not 0 <= vlm_nice <= 19:
        raise ValueError("--vlm-nice must be an int in [0, 19]")
    parse_cpu_list(getattr(args, "cv_cpu_cores", None))
    parse_cpu_list(getattr(args, "vlm_cpu_cores", None))


def jitter_stats(values):
    """Return mean, P5, P50, P95, std and CV% for a sequence of FPS samples."""
    if not values:
        return {
            "count": 0,
            "mean": None,
            "p5": None,
            "p50": None,
            "p95": None,
            "std": None,
            "cv_pct": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    return {
        "count": int(arr.size),
        "mean": mean_v,
        "p5": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "std": std_v,
        "cv_pct": float(std_v / mean_v * 100.0) if mean_v > 0 else 0.0,
    }


def _merged_overlap_seconds(intervals, start, end):
    """Return total merged duration of intervals overlapping [start, end]."""
    clipped = []
    for a, b in intervals:
        lo = max(start, float(a))
        hi = min(end, float(b))
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    cur_lo, cur_hi = clipped[0]
    for lo, hi in clipped[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    total += cur_hi - cur_lo
    return total


def summarize(rows, groups, start, end, *, active_intervals=None):
    """Aggregate nonempty per-second rows and timed review groups.

    Return FPS, percentiles, jitter metrics (mean/P5/P50/P95/std/CV%), active
    vs idle segmented CV FPS, and verified images per minute for [start, end].
    Only groups wholly contained in this positive-duration interval count.
    Use the real image count so padding never increases throughput.
    """
    duration = end - start
    complete = [g for g in groups if start <= g["start"] <= g["end"] <= end]
    intervals = (
        list(active_intervals)
        if active_intervals is not None
        else [(g["start"], g["end"]) for g in groups if "start" in g and "end" in g]
    )

    cv = [r["cv_fps"] for r in rows]
    overall_jitter = jitter_stats(cv)

    active_cv = []
    idle_cv = []
    for idx, row in enumerate(rows):
        if "vlm_active" in row and row["vlm_active"] is not None:
            is_active = bool(row["vlm_active"])
        else:
            r_start = row.get("t_start", start + idx)
            r_end = row.get("t_end", start + idx + 1)
            is_active = any(a < r_end and b > r_start for a, b in intervals)
        if is_active:
            active_cv.append(row["cv_fps"])
        else:
            idle_cv.append(row["cv_fps"])

    vlm_active_s = _merged_overlap_seconds(intervals, start, end)
    return {
        "seconds": duration,
        "cv_fps": overall_jitter["mean"],
        "cv_p5": overall_jitter["p5"],
        "cv_p50": overall_jitter["p50"],
        "cv_p95": overall_jitter["p95"],
        "cv_std": overall_jitter["std"],
        "cv_cv_pct": overall_jitter["cv_pct"],
        "cv_jitter": overall_jitter,
        "cv_active": jitter_stats(active_cv),
        "cv_idle": jitter_stats(idle_cv),
        "vlm_active_seconds": vlm_active_s,
        "vlm_duty_actual_pct": (vlm_active_s / duration * 100.0) if duration > 0 else 0.0,
        "decode_fps": float(np.mean([r["decode_fps"] for r in rows])),
        "images_per_min": sum(g["count"] for g in complete) * 60 / duration,
        "groups": complete,
    }


def number(name):
    """Read one integer counter at the filesystem path name.

    Return None for missing permissions, unavailable nodes or malformed
    readings. CSV leaves this field blank rather than implying zero use.
    """
    try:
        return int(Path(name).read_text())
    except (ValueError, OSError):
        return None


def cpu():
    """Return total and idle CPU ticks from the aggregate /proc/stat row.

    Include I/O wait in idle and exclude guest fields already included in
    user time. Missing or invalid system statistics propagate to record.
    """
    a = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(a), sum(a[3:5])


def wait(run, seconds):
    """Wait up to seconds on the active run's stop event.

    An overdue sample proceeds immediately. Raise RuntimeError with the
    worker diagnostic if the run stops before the next sample.
    """
    if run.stop.wait(max(0, seconds)):
        raise RuntimeError(run.error or "Stopped")


def record(run, duration, warmup, out):
    """Sample run for duration seconds after an unmeasured warmup.

    Write incremental metrics.csv and the final summary.json under out.
    Return the JSON-ready summary. Reject invalid intervals and propagate
    worker or I/O errors to the owner responsible for closing the run.
    """
    if duration < 1 or warmup < 0:
        raise ValueError("Invalid duration or warmup")
    out.mkdir(parents=True, exist_ok=True)
    wait(run, warmup)
    rows = []
    row_bounds = []
    total, idle = cpu()
    start, d0, c0 = run.counters()
    prev, d, c = start, d0, c0
    with (out / "metrics.csv").open("w", newline="") as f:
        for sec in range(1, duration + 1):
            # Schedule against the initial timestamp. Sampling overhead
            # must not accumulate as drift over a long benchmark.
            wait(run, start + sec - monotonic())
            now, decoded, cv = run.counters()
            new_total, new_idle = cpu()
            with run.lock:
                intervals_snap = list(getattr(run, "vlm_active_intervals", ()))
                currently_active = bool(getattr(run, "vlm_active", False))
            overlapped = currently_active or any(
                a < now and b > prev for a, b in intervals_snap
            )
            row = {
                "second": sec,
                "elapsed": now - start,
                "decode_fps": (decoded - d) / (now - prev),
                "cv_fps": (cv - c) / (now - prev),
                "vlm_active": int(overlapped),
                "cpu_pct": 100 * (1 - (new_idle - idle) / max(1, new_total - total)),
                "temperature_mC": number("/sys/class/thermal/thermal_zone0/temp"),
            }
            cores = usage(dev_id=run.cfg.get("dev_id", 0))
            row.update({f"tpu{i}": v for i, v in enumerate(cores)})
            for heap in ("npu", "vpp"):
                row[heap + "_bytes"] = number(
                    f"/sys/kernel/debug/ion/cvi_{heap}_heap_dump/alloc_mem"
                )
            rows.append(row)
            row_bounds.append((prev, now))
            if sec == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            total, idle = new_total, new_idle
            prev, d, c = now, decoded, cv
    # The strict VLM window ends on schedule. Normalize cumulative CV
    # and decode counts by actual elapsed time to include sampling jitter.
    with run.lock:
        active_intervals = list(getattr(run, "vlm_active_intervals", ()))
        if not active_intervals:
            active_intervals = [
                (g["start"], g["end"])
                for g in run.groups
                if "start" in g and "end" in g
            ]
        rows_with_bounds = [
            dict(r, t_start=a, t_end=b) for r, (a, b) in zip(rows, row_bounds)
        ]
        report = summarize(
            rows_with_bounds,
            run.groups,
            start,
            start + duration,
            active_intervals=active_intervals,
        )
        report.update(
            mode=run.cfg["mode"],
            vlm_backend=run.cfg.get("vlm_backend", "llamacpp"),
            cv_slots=run.cfg.get("cv_slots"),
            vlm_duty_target_pct=getattr(run, "vlm_duty_pct", 100.0),
            vlm_cv_guard_fps=getattr(run, "vlm_cv_guard_fps", 0.0),
            vlm_cv_guard_sleep_ms=getattr(run, "vlm_cv_guard_sleep_ms", 50.0),
            vlm_guard_hits=getattr(run, "guard_hits", 0),
            vlm_pace_sleep_ms=getattr(run, "pace_sleep_ms", 0.0),
            cv_cpu_cores=getattr(run, "cv_cpu_cores", None),
            vlm_cpu_cores=getattr(run, "vlm_cpu_cores", None),
            vlm_nice=getattr(run, "vlm_nice", 0),
            streams=len(run.sources),
            malformed_groups=getattr(run, "malformed", 0),
            start=start,
            end=start + duration,
            observed_seconds=now - start,
            cv_fps=(cv - c0) / (now - start),
            decode_fps=(decoded - d0) / (now - start),
        )
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
