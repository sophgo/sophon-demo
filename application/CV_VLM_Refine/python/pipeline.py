# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""One latest frame per source, one detector per core, one VLM consumer."""

import base64
import ctypes as C
import io
import math
import multiprocessing as mp
import os
import queue
import re
import threading
from collections import deque
from pathlib import Path
from time import monotonic, sleep

import config
from llamacpp_vlm import LlamaCppVLM
from native import Detector, checked, library
from PIL import Image
from vision import Candidate

_NATIVE_DETECTOR = Detector


def parse_cpu_list(value):
    """Parse a Linux CPU range string (e.g. '0-5' or '0,2,4-5') into sorted ints."""
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        cores = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < 65536:
                raise ValueError(f"Invalid CPU core index: {item!r}")
            cores.append(item)
        if not cores or len(set(cores)) != len(cores):
            raise ValueError("CPU core list must be non-empty and unique")
        return cores
    if not isinstance(value, str):
        raise ValueError(f"Unsupported CPU list type: {type(value).__name__}")
    cores = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Invalid CPU range: {value!r}")
        first, sep, last = part.partition("-")
        try:
            low = int(first)
            high = int(last) if sep else low
        except ValueError as exc:
            raise ValueError(f"Invalid CPU range: {value!r}") from exc
        if not 0 <= low <= high < 65536:
            raise ValueError(f"Invalid CPU range: {value!r}")
        cores.extend(range(low, high + 1))
    if not cores or len(set(cores)) != len(cores):
        raise ValueError(f"Duplicate or empty CPU range: {value!r}")
    return cores


class DutyPacer:
    """Monotonic macro-level VLM duty-cycle pacer with optional CV FPS guard."""

    def __init__(
        self,
        duty_pct,
        *,
        guard_fps=0.0,
        guard_sleep_ms=50.0,
        fps_fn=None,
        clock=monotonic,
        wait_fn=None,
    ):
        """Initialize pacer for duty_pct in (0, 100] and optional CV guard."""
        if not math.isfinite(duty_pct) or not 0 < duty_pct <= 100:
            raise ValueError("duty_pct for DutyPacer must lie in (0, 100]")
        if not math.isfinite(guard_fps) or guard_fps < 0:
            raise ValueError("guard_fps must be finite and non-negative")
        if not math.isfinite(guard_sleep_ms) or guard_sleep_ms < 0:
            raise ValueError("guard_sleep_ms must be finite and non-negative")
        self.duty_pct = float(duty_pct)
        self.ratio = (100.0 - self.duty_pct) / self.duty_pct
        self.guard_fps = float(guard_fps)
        self.guard_s = float(guard_sleep_ms) / 1000.0
        self.fps_fn = fps_fn
        self.clock = clock
        self.wait_fn = wait_fn if wait_fn is not None else sleep
        self.deadline = None
        self.guard_hits = 0
        self.total_sleep_s = 0.0

    def accrue(self, start, stop):
        """Advance the monotonic target deadline for an active interval [start, stop]."""
        if self.deadline is None:
            self.deadline = start
        self.deadline += max(0.0, stop - start) * (1.0 + self.ratio)

    def wait(self, start, stop):
        """Sleep to honor the configured duty cycle and CV FPS guard.

        Return the actual elapsed sleep duration in seconds.
        """
        self.accrue(start, stop)
        now = self.clock()
        delay = max(0.0, self.deadline - now) if self.ratio > 0 else 0.0
        if self.guard_fps > 0 and self.fps_fn is not None:
            cur_fps = self.fps_fn()
            if cur_fps is not None and cur_fps < self.guard_fps:
                self.guard_hits += 1
                self.deadline = max(self.deadline, now) + self.guard_s
                delay += self.guard_s
        if delay <= 0:
            return 0.0
        self.wait_fn(delay)
        slept = max(0.0, self.clock() - now)
        self.total_sleep_s += slept
        return slept


def _apply_cpu_affinity(cpu_cores):
    """Best-effort CPU affinity pinning for isolated CV worker processes."""
    if cpu_cores and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_cores))


def create_vlm(cfg, *, cpu_cores=None, nice=0):
    """Create the llama.cpp VLM engine for cfg."""
    backend = cfg.get("vlm_backend", "llamacpp")
    if backend != "llamacpp":
        raise ValueError(
            f"Unsupported vlm_backend: {backend!r}; CV_VLM_Refine uses llama.cpp exclusively"
        )
    return LlamaCppVLM(cfg, cpu_cores=cpu_cores, nice=nice)


def _cv_subprocess(
    cfg, core, items, stop_ev, ready_q, view_q, cand_q, counters, cpu_cores=None
):
    """Own one CV detector and its assigned decode threads in a fresh process.

    SophonSDK 2.4 shares process-global BMRT state across multiple contexts,
    so each physical CV core runs in its own spawned interpreter. Overlap VPP
    preprocessing (feeder), TPU inference (dedicated single SDK thread), and
    CPU postprocessing/readback (consumer) across cfg['cv_slots'] (1..4)
    independent slot buffers: free -> prepared -> completed -> free.
    Always release borrowed FBC frames immediately after VPP preprocessing,
    and close the detector on the SDK thread after sibling threads exit.
    """
    try:
        _apply_cpu_affinity(cpu_cores)
    except OSError as exc:
        ready_q.put(("error", f"OSError: {exc}"))
        return

    lib = library()
    local_stop = threading.Event()
    ready = threading.Condition()
    pipe_cond = threading.Condition()
    can_close_detector = threading.Event()
    sdk_ready_ev = threading.Event()
    sdk_state = {"detector": None, "error": None}
    slots = {}
    frames = {idx: 0 for idx, _ in items}
    batch = cfg["batch"]
    num_slots = int(cfg.get("cv_slots", 3 if batch == 8 else 1))
    need = min(batch, len(items))
    streams = [idx for idx, _ in items]
    err_lock = threading.Lock()
    first_error = []

    free_slots = deque(range(num_slots))
    prepared_q = deque()
    completed_q = deque()
    stage_done = {"feeder": False, "sdk": False}

    def stopping():
        return local_stop.is_set() or stop_ev.is_set()

    def wake_all():
        with ready:
            ready.notify_all()
        with pipe_cond:
            pipe_cond.notify_all()

    def fail(name, exc):
        """Record the first worker exception and halt all sibling threads."""
        with err_lock:
            if not first_error:
                first_error.append(f"{name}: {exc}")
                try:
                    ready_q.put_nowait(("error", first_error[0]))
                except (OSError, ValueError, queue.Full):
                    pass
        local_stop.set()
        wake_all()

    def sdk_loop():
        """Dedicated single SDK thread owning Detector init, infer, and close."""
        detector = None
        try:
            detector = _NATIVE_DETECTOR(cfg, core)
        except BaseException as exc:  # noqa: BLE001 - report child startup failure
            sdk_state["error"] = f"{type(exc).__name__}: {exc}"
            sdk_ready_ev.set()
            return
        sdk_state["detector"] = detector
        sdk_ready_ev.set()
        try:
            while True:
                with pipe_cond:
                    pipe_cond.wait_for(
                        lambda: bool(prepared_q) or stopping() or stage_done["feeder"],
                        timeout=0.1,
                    )
                    if stopping() or (not prepared_q and stage_done["feeder"]):
                        break
                    if not prepared_q:
                        continue
                    slot_id, selected, seqs = prepared_q.popleft()
                detector.infer_slot(slot_id)
                with pipe_cond:
                    completed_q.append((slot_id, selected, seqs))
                    pipe_cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - report infer failure
            fail("infer", exc)
        finally:
            with pipe_cond:
                stage_done["sdk"] = True
                pipe_cond.notify_all()
            can_close_detector.wait()
            detector.close()

    sdk_thread = threading.Thread(target=sdk_loop, name=f"cv-sdk-{core}")
    sdk_thread.start()
    sdk_ready_ev.wait()
    if sdk_state["error"] is not None:
        sdk_thread.join()
        ready_q.put(("error", sdk_state["error"]))
        return
    detector = sdk_state["detector"]

    def decode(index, path):
        """Decode one assigned stream and retain only its newest FBC frame."""
        try:
            while not stopping():
                fps = C.c_double()
                reader = checked(lib.source_open(os.fsencode(path), C.byref(fps)))
                try:
                    begin = monotonic()
                    count = 0
                    while not stopping():
                        handle = C.c_void_p()
                        if checked(lib.source_next(reader, C.byref(handle))) == 0:
                            if not count:
                                raise RuntimeError(f"Empty stream {index}")
                            break
                        frames[index] += 1
                        sequence = frames[index]
                        with counters[0].get_lock():
                            counters[0].value += 1
                        with ready:
                            old = slots.get(index)
                            slots[index] = (sequence, handle)
                            if len(slots) >= need:
                                ready.notify()
                        if old:
                            lib.frame_free(old[1])
                        count += 1
                        if not str(path).startswith("rtsp://"):
                            if stop_ev.wait(
                                max(0, begin + count / (fps.value or 25) - monotonic())
                            ):
                                break
                finally:
                    lib.source_close(reader)
        except Exception as exc:  # noqa: BLE001 - report decode failure
            fail("decode", exc)

    def feeder():
        """Claim a free slot, VPP-preprocess frames, and release Frame* at once."""
        nonlocal streams
        try:
            while not stopping():
                with pipe_cond:
                    pipe_cond.wait_for(
                        lambda: bool(free_slots) or stopping(),
                        timeout=0.1,
                    )
                    if stopping():
                        break
                    if not free_slots:
                        continue
                    slot_id = free_slots.popleft()
                taken = None
                selected = []
                with ready:
                    ready.wait_for(
                        lambda: stopping() or len(slots) >= need,
                        timeout=0.1,
                    )
                    if not stopping():
                        selected = [i for i in streams if i in slots][:batch]
                        if selected:
                            taken = [slots.pop(i) for i in selected]
                            pivot = streams.index(selected[-1]) + 1
                            streams = streams[pivot:] + streams[:pivot]
                if not taken:
                    with pipe_cond:
                        free_slots.append(slot_id)
                        pipe_cond.notify_all()
                    continue
                seqs = [seq for seq, _ in taken]
                prepared_ok = False
                try:
                    detector.prepare_slot(slot_id, [h for _, h in taken])
                    prepared_ok = True
                finally:
                    for _, h in taken:
                        lib.frame_free(h)
                    if not prepared_ok:
                        with pipe_cond:
                            free_slots.append(slot_id)
                            pipe_cond.notify_all()
                with pipe_cond:
                    prepared_q.append((slot_id, selected, seqs))
                    pipe_cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - report preprocess failure
            fail("prepare", exc)
        finally:
            with pipe_cond:
                stage_done["feeder"] = True
                pipe_cond.notify_all()

    def consumer():
        """Postprocess completed slots, read back previews/candidates, return slot."""
        next_view = 0.0
        try:
            while True:
                with pipe_cond:
                    pipe_cond.wait_for(
                        lambda: bool(completed_q) or stopping() or stage_done["sdk"],
                        timeout=0.1,
                    )
                    if stopping() or (not completed_q and stage_done["sdk"]):
                        break
                    if not completed_q:
                        continue
                    slot_id, selected, seqs = completed_q.popleft()
                try:
                    boxes = detector.postprocess_slot(slot_id, len(selected))
                    with counters[1].get_lock():
                        counters[1].value += len(selected)
                    for j in sorted(range(len(selected)), key=lambda j: -boxes[j][0]):
                        show = monotonic() >= next_view
                        if not show and (cand_q.full() or not boxes[j][0]):
                            break
                        item = detector.read_slot(
                            slot_id, j, boxes[j], selected[j], seqs[j]
                        )
                        if show:
                            try:
                                view_q.put_nowait((core, preview(item)))
                            except queue.Full:
                                pass
                            next_view = monotonic() + 0.5
                        if item.box:
                            payload = (
                                item.image.convert("RGB").tobytes(),
                                item.image.size,
                                item.label,
                                item.box,
                                item.stream,
                                item.frame,
                                item.score,
                            )
                            try:
                                cand_q.put_nowait(payload)
                            except queue.Full:
                                break
                finally:
                    with pipe_cond:
                        free_slots.append(slot_id)
                        pipe_cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - report postprocess failure
            fail("postprocess", exc)

    worker_threads = [
        threading.Thread(target=feeder, name=f"cv-feed-{core}"),
        threading.Thread(target=consumer, name=f"cv-post-{core}"),
    ]
    worker_threads.extend(
        threading.Thread(target=decode, args=(idx, path), name=f"cv-dec-{core}-{idx}")
        for idx, path in items
    )
    for t in worker_threads:
        t.start()
    ready_q.put(("ready", None))
    try:
        while not stopping():
            stop_ev.wait(0.05)
    finally:
        local_stop.set()
        wake_all()
        for t in worker_threads:
            t.join()
        # Only close the detector on the SDK thread after feeder & consumer exit.
        can_close_detector.set()
        wake_all()
        sdk_thread.join()
        for _, handle in slots.values():
            lib.frame_free(handle)
        slots.clear()
        for q in (ready_q, view_q, cand_q):
            if hasattr(q, "close"):
                q.close()
            if hasattr(q, "cancel_join_thread"):
                q.cancel_join_thread()


class CVProcess:
    """Process-isolated CV core worker owning its detector and decode threads."""

    def __init__(
        self,
        cfg,
        core,
        items,
        view_q,
        cand_q,
        target=_cv_subprocess,
        timeout=60,
        cpu_cores=None,
    ):
        """Spawn one isolated CV worker on core for items and await readiness.

        Ensure the BMRT context is opened before returning so sibling cores
        probe HWQs serially. Clean up on startup failure before raising.
        """
        self.core = core
        self._ctx = mp.get_context("spawn")
        self._stop = self._ctx.Event()
        self._ready = self._ctx.Queue()
        self._decoded = self._ctx.Value("q", 0)
        self._detected = self._ctx.Value("q", 0)
        proc_args = (
            cfg,
            core,
            items,
            self._stop,
            self._ready,
            view_q,
            cand_q,
            (self._decoded, self._detected),
        )
        if target is _cv_subprocess:
            proc_args = (*proc_args, cpu_cores)
        self._proc = self._ctx.Process(
            target=target,
            args=proc_args,
            daemon=False,
        )
        self._proc.start()
        try:
            tag, value = self._ready.get(timeout=timeout)
        except queue.Empty as exc:
            self.close()
            raise RuntimeError(f"CV core {core} startup timed out") from exc
        if tag != "ready":
            self.close()
            raise RuntimeError(value or f"CV core {core} failed to start")

    @property
    def decoded(self):
        """Return cumulative decoded frame count from this CV worker."""
        return self._decoded.value

    @property
    def detected(self):
        """Return cumulative CV-processed frame count from this CV worker."""
        return self._detected.value

    def poll_error(self):
        """Return a fatal error string from this worker if one occurred."""
        try:
            tag, value = self._ready.get_nowait()
            if tag == "error":
                return value or f"CV core {self.core} failed"
        except queue.Empty:
            pass
        if self._proc is not None and not self._stop.is_set():
            if not self._proc.is_alive() and self._proc.exitcode not in (None, 0):
                return f"CV core {self.core} exited with code {self._proc.exitcode}"
        return None

    def signal_stop(self):
        """Request an orderly shutdown without blocking."""
        self._stop.set()

    def close(self):
        """Stop the CV worker and wait for all FBC and BMRT handles to release."""
        if self._proc is None:
            return
        self._stop.set()
        if self._proc.is_alive():
            self._proc.join(timeout=30)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=5)
        self._ready.close()
        self._ready.cancel_join_thread()
        self._proc = None


def distribute(count, workers):
    """Return one list of stream indices per detector for count sources.

    Stripe in source order so list sizes differ by at most one. The
    validated topology always supplies a positive number of workers.
    An empty list means this core has no input session.
    """
    return [list(range(i, count, workers)) for i in range(workers)]


def usage(path=None, *, dev_id=0):
    """Read utilization for dev_id or use an explicit sysfs path.

    Return percentages in physical core order 0..3. Probe the legacy bm-tpu
    sysfs node first and fall back to bm-sophon on newer kernels. A missing
    node or incomplete reading yields four unknown values to avoid mixing
    samples.
    """
    candidates = (
        (Path(path),)
        if path is not None
        else (
            Path(f"/sys/class/bm-tpu/bm-tpu{dev_id}/device/npu_usage"),
            Path(f"/sys/class/bm-sophon/bm-sophon{dev_id}/device/npu_usage"),
        )
    )
    for candidate in candidates:
        try:
            values = dict(
                re.findall(
                    r"core(\d+)\s+npu usage\s*:\s*(\d+)", candidate.read_text()
                )
            )
            return [int(values[str(i)]) for i in range(4)]
        except (OSError, KeyError):
            continue
    return [None] * 4


def preview(item):
    """Serialize a marked candidate into a JSON-ready preview.

    Return a JPEG and the stream, frame, label, box and score it belongs
    to. Encoding errors propagate to the worker boundary. No PIL image
    or native frame handle is retained in the published snapshot.
    """
    buf = io.BytesIO()
    item.image.save(buf, "JPEG", quality=82)
    return {
        "image": base64.b64encode(buf.getvalue()).decode(),
        "stream": item.stream,
        "frame": item.frame,
        "label": item.label,
        "box": item.box,
        "score": item.score,
    }


class Manager:
    """Serialize replacement and shutdown, including initialization failures."""

    def __init__(self, factory):
        """Store the mode-to-pipeline factory and start offline.

        The manager lock protects the active run across the complete swap,
        including initialization and cleanup after partial failures.
        """
        self.factory = factory
        self.run = None
        self.lock = threading.Lock()

    def switch(self, mode):
        """Replace the active run with a started pipeline for mode.

        Reject unknown modes before disturbing the current stream. Join the
        old workers before allocating the replacement so the two sets of
        weights and VPP frames never need to fit in memory together.
        On startup failure release acquired resources and propagate the error
        with the manager left offline. Return the new run on success.
        """
        if mode not in config.MODES:
            raise ValueError("Unknown mode")
        with self.lock:
            if self.run:
                self.run.close()
                self.run = None
            run = self.factory(mode)
            try:
                run.start()
            except BaseException:
                run.close()
                raise
            self.run = run
            return run

    def snapshot(self):
        """Return the active run's telemetry or an offline diagnostic.

        Hold the swap lock until the snapshot is assembled so readers never
        combine frames from one topology with counters from another.
        """
        with self.lock:
            return self.run.snapshot() if self.run else {"error": "Offline"}

    def close(self):
        """Serialize shutdown with mode switches and drop the active run.

        Repeated calls are safe. Native teardown errors propagate to the owner.
        """
        with self.lock:
            if self.run:
                self.run.close()
                self.run = None


class Pipeline:
    def __init__(
        self,
        mode,
        sources,
        batch=None,
        keep_history=True,
        *,
        cfg=None,
        vlm_duty_pct=100.0,
        vlm_cv_guard_fps=0.0,
        vlm_cv_guard_sleep_ms=50.0,
        cv_cpu_cores=None,
        vlm_cpu_cores=None,
        vlm_nice=0,
    ):
        """Create a stopped session for mode and a list of input sources.

        Use resolved cfg when supplied, otherwise load the preset and batch.
        keep_history retains timing records for a finite benchmark. Web runs
        keep only the latest group to bound memory independently of uptime.
        Library or configuration errors propagate before worker creation.
        """
        self.cfg = cfg if cfg is not None else config.load(mode, batch)
        if not math.isfinite(vlm_duty_pct) or not 0 <= vlm_duty_pct <= 100:
            raise ValueError("vlm_duty_pct must lie in [0, 100]")
        if not math.isfinite(vlm_cv_guard_fps) or vlm_cv_guard_fps < 0:
            raise ValueError("vlm_cv_guard_fps must be finite and non-negative")
        if not math.isfinite(vlm_cv_guard_sleep_ms) or vlm_cv_guard_sleep_ms < 0:
            raise ValueError("vlm_cv_guard_sleep_ms must be finite and non-negative")
        if isinstance(vlm_nice, bool) or not isinstance(vlm_nice, int) or not 0 <= vlm_nice <= 19:
            raise ValueError("vlm_nice must be an int in [0, 19]")

        self.sources = sources
        self.vlm_duty_pct = float(vlm_duty_pct)
        self.vlm_cv_guard_fps = float(vlm_cv_guard_fps)
        self.vlm_cv_guard_sleep_ms = float(vlm_cv_guard_sleep_ms)
        self.cv_cpu_cores = parse_cpu_list(cv_cpu_cores)
        self.vlm_cpu_cores = parse_cpu_list(vlm_cpu_cores)
        self.vlm_nice = vlm_nice

        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.stream_groups = distribute(len(sources), len(self.cfg["cv_cores"]))
        self.stream_worker = {}
        for worker_idx, group in enumerate(self.stream_groups):
            for stream_idx in group:
                self.stream_worker[stream_idx] = worker_idx
        # One condition protects each detector's latest-frame map. Replacing
        # a pending entry bounds retained surfaces even when CV falls behind.
        self.worker_ready = [threading.Condition() for _ in self.cfg["cv_cores"]]
        self.worker_slots = [{} for _ in self.cfg["cv_cores"]]
        # Bound the backlog to one group. A slow VLM should never hold up
        # CV or accumulate an unbounded queue of host RGB images.
        self.candidates = queue.Queue(maxsize=4)
        self.threads = []
        self.engines = []
        self.cv_procs = []
        self._cv_view_q = None
        self._cv_cand_q = None
        self.frames = [0] * len(sources)
        self.detected = [0] * len(sources)
        self.groups = []
        self.vlm_active_intervals = []
        self.vlm_active = False
        self.guard_hits = 0
        self.pace_sleep_ms = 0.0
        self.vlm_profile_summary = None
        self.keep_history = keep_history
        self.completed = 0
        self.malformed = 0
        self.answers = []
        self.views = {}
        self.error = None
        self.rates = {"cv_fps": 0.0, "decode_fps": 0.0}
        self._rate_ready = False
        self.lib = library()

    def worker(self, fn, *args):
        """Invoke fn with args and relay the first exception to observers.

        Set the shared stop event after publishing the error so benchmark
        waiters can distinguish failure from an orderly shutdown.
        """
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - worker boundary records all failures
            with self.lock:
                self.error = self.error or f"{fn.__name__}: {exc}"
            self.stop.set()

    def _current_cv_fps(self):
        """Return latest measured CV FPS or None before the first 1s sample."""
        with self.lock:
            return self.rates["cv_fps"] if self._rate_ready else None

    def start(self):
        """Open engines and start the threads for this session.

        Initialize each handle serially so HWQ probes do not race each other.
        Register each resource immediately for partial cleanup. The manager
        calls close if model loading or thread creation raises an exception.
        """
        tasks = []
        if self.vlm_duty_pct > 0:
            vlm = create_vlm(
                self.cfg, cpu_cores=self.vlm_cpu_cores, nice=self.vlm_nice
            )
            self.engines.append(vlm)
            tasks.append((self.review, vlm))
        cores = self.cfg["cv_cores"]
        if Detector is _NATIVE_DETECTOR:
            ctx = mp.get_context("spawn")
            self._cv_view_q = ctx.Queue(maxsize=16)
            self._cv_cand_q = ctx.Queue(maxsize=4)
            for core, streams in zip(cores, self.stream_groups):
                if not streams:
                    continue
                assigned = [(i, self.sources[i]) for i in streams]
                proc = CVProcess(
                    self.cfg,
                    core,
                    assigned,
                    self._cv_view_q,
                    self._cv_cand_q,
                    cpu_cores=self.cv_cpu_cores,
                )
                self.cv_procs.append(proc)
                self.engines.append(proc)
            tasks.append((self._bridge_cv,))
        else:
            for worker_idx, (core, streams) in enumerate(zip(cores, self.stream_groups)):
                detector = Detector(self.cfg, core)
                self.engines.append(detector)
                if streams:
                    tasks.append((self.detect, worker_idx, detector, core, streams))
            tasks.extend((self.decode, i, path) for i, path in enumerate(self.sources))
        tasks.append((self.measure,))
        for args in tasks:
            t = threading.Thread(target=self.worker, args=args)
            t.start()
            self.threads.append(t)

    def _bridge_cv(self):
        """Relay previews, candidates and worker errors from CV subprocesses.

        Drain the shared view and candidate queues without blocking shutdown.
        Convert pickled RGB payloads back into Candidate objects for review.
        Propagate the first child fatal error to stop the pipeline cleanly.
        """
        while not self.stop.is_set():
            progressed = False
            while not self.stop.is_set():
                try:
                    core, view = self._cv_view_q.get_nowait()
                except queue.Empty:
                    break
                with self.lock:
                    self.views[core] = view
                progressed = True
            while not self.stop.is_set() and not self.candidates.full():
                try:
                    raw, size, label, box, stream, frame, score = (
                        self._cv_cand_q.get_nowait()
                    )
                except queue.Empty:
                    break
                item = Candidate(
                    Image.frombytes("RGB", size, raw), label, box, stream, frame, score
                )
                try:
                    self.candidates.put_nowait(item)
                except queue.Full:
                    break
                progressed = True
            for proc in self.cv_procs:
                err = proc.poll_error()
                if err:
                    raise RuntimeError(err)
            if not progressed:
                self.stop.wait(0.02)

    def decode(self, index, path):
        """Publish the latest retained frame for source index at path.

        Loop local files at their nominal FPS and let RTSP provide its own
        pacing. Reopen on clean EOF. Reject an empty stream to avoid an
        unbounded retry loop. Native failures propagate through worker.
        A queued frame owns its reader even after this thread closes it.
        """
        worker_idx = self.stream_worker[index]
        ready = self.worker_ready[worker_idx]
        slots = self.worker_slots[worker_idx]
        batch = min(self.cfg["batch"], len(self.stream_groups[worker_idx]))
        while not self.stop.is_set():
            fps = C.c_double()
            reader = checked(self.lib.source_open(os.fsencode(path), C.byref(fps)))
            try:
                begin = monotonic()
                count = 0
                while not self.stop.is_set():
                    handle = C.c_void_p()
                    if checked(self.lib.source_next(reader, C.byref(handle))) == 0:
                        if not count:
                            raise RuntimeError(f"Empty stream {index}")
                        break
                    # Publish counts under the same lock as counters(). Each
                    # stream has one producer. Never nest the two locks.
                    with self.lock:
                        self.frames[index] += 1
                        sequence = self.frames[index]
                    with ready:
                        old = slots.get(index)
                        slots[index] = (sequence, handle)
                        if len(slots) >= batch:
                            ready.notify()
                    # Replacement transfers ownership of the old frame to
                    # this producer. Release outside the condition so device
                    # cleanup cannot stall another source in the same group.
                    if old:
                        self.lib.frame_free(old[1])
                    count += 1
                    if not str(path).startswith("rtsp://"):
                        self.stop.wait(
                            max(0, begin + count / (fps.value or 25) - monotonic())
                        )
            finally:
                self.lib.source_close(reader)

    def detect(self, worker_idx, detector, core, streams):
        """Run detector on core for streams assigned to worker_idx.

        Take the newest frames in rotation, release each borrowed handle once,
        and publish high-confidence candidates without blocking decode.
        An incomplete batch may run after the timeout. Only real frames count.
        Propagate launch and readback failures after releasing input frames.
        """
        batch = self.cfg["batch"]
        ready = self.worker_ready[worker_idx]
        slots = self.worker_slots[worker_idx]
        need = min(batch, len(streams))
        next_view = 0
        while not self.stop.is_set():
            with ready:
                ready.wait_for(
                    lambda: self.stop.is_set() or len(slots) >= need,
                    timeout=0.1,
                )
                selected = [i for i in streams if i in slots][:batch]
                if not selected:
                    continue
                taken = [slots.pop(i) for i in selected]
                # Resume just after the last selected stream. A fast source
                # cannot permanently displace later entries in a full batch.
                pivot = streams.index(selected[-1]) + 1
                streams = streams[pivot:] + streams[:pivot]
            # The pop above transfers ownership from the slot map. Holding
            # no condition during inference allows new frames to arrive.
            try:
                boxes = detector.detect([h for _, h in taken])
            finally:
                for _, h in taken:
                    self.lib.frame_free(h)
            with self.lock:
                for i in selected:
                    self.detected[i] += 1
            # Skip image readback when both the review queue and UI are current.
            for j in sorted(range(len(selected)), key=lambda j: -boxes[j][0]):
                show = monotonic() >= next_view
                # Scores are descending. Once the batch has no useful
                # candidates left, avoid further 640px device transfers.
                if not show and (self.candidates.full() or not boxes[j][0]):
                    break
                item = detector.read(j, boxes[j], selected[j], taken[j][0])
                if show:
                    view = preview(item)
                    with self.lock:
                        self.views[core] = view
                    next_view = monotonic() + 0.5
                if item.box:
                    try:
                        self.candidates.put_nowait(item)
                    except queue.Full:
                        break

    def review(self, vlm):
        """Send groups of up to four candidates to vlm in arrival order.

        Flush a partial group after a short gap. Publish only real answers and
        their source identities. Honor macro duty-cycle pacing and optional CV
        FPS guard between groups. Count malformed output without aborting the
        stream. Unexpected inference failures propagate to worker.
        """
        pacer = None
        if self.vlm_duty_pct < 100.0 or self.vlm_cv_guard_fps > 0.0:
            pacer = DutyPacer(
                self.vlm_duty_pct,
                guard_fps=self.vlm_cv_guard_fps,
                guard_sleep_ms=self.vlm_cv_guard_sleep_ms,
                fps_fn=self._current_cv_fps,
                wait_fn=self.stop.wait,
            )

        while not self.stop.is_set():
            items = []
            while len(items) < 4 and not self.stop.is_set():
                try:
                    items.append(self.candidates.get(timeout=0.25))
                except queue.Empty:
                    break
            if not items or self.stop.is_set():
                continue
            start = monotonic()
            with self.lock:
                self.vlm_active = True
            malformed = False
            try:
                answers, timing = vlm.predict(items)
            except ValueError:
                # Free-form greedy decoding can occasionally emit malformed
                # JSON; record it without aborting the stream.
                malformed = True
                answers, timing = None, {}
            finally:
                end = monotonic()
                with self.lock:
                    self.vlm_active = False
                    if not self.keep_history:
                        self.vlm_active_intervals.clear()
                    self.vlm_active_intervals.append((start, end))
            if malformed:
                with self.lock:
                    self.malformed += 1
            else:
                # JPEG generation stays outside the lock shared with decode.
                # Only the latest previews retain pixels, even in benchmark mode.
                views = [dict(preview(c), answer=a) for c, a in zip(items, answers)]
                with self.lock:
                    self.completed += 1
                    if not self.keep_history:
                        self.groups.clear()
                    self.groups.append(
                        dict(
                            start=start,
                            end=end,
                            count=len(items),
                            answers=answers,
                            sources=[[c.stream, c.frame] for c in items],
                            elapsed_ms=(end - start) * 1000,
                            **timing,
                        )
                    )
                    self.answers = views
            if pacer is not None and not self.stop.is_set():
                slept_s = pacer.wait(start, end)
                with self.lock:
                    self.guard_hits = pacer.guard_hits
                    self.pace_sleep_ms += slept_s * 1000.0

    def counters(self):
        """Return monotonic time, decoded frames and completed CV inputs.

        Sample both totals under the lock used by all counter writers. Counts
        include overwritten decoder frames but exclude static CV padding.
        """
        with self.lock:
            decoded = sum(self.frames) + sum(p.decoded for p in self.cv_procs)
            detected = sum(self.detected) + sum(p.detected for p in self.cv_procs)
            return monotonic(), decoded, detected

    def measure(self):
        """Publish interval FPS until shutdown, independently of HTTP polling.

        Use differences of cumulative counters and elapsed monotonic time so
        a delayed sample does not inflate the displayed per-second rates.
        """
        t, d, c = self.counters()
        while not self.stop.wait(1):
            now, decoded, cv = self.counters()
            with self.lock:
                self.rates = {
                    "cv_fps": (cv - c) / (now - t),
                    "decode_fps": (decoded - d) / (now - t),
                }
                self._rate_ready = True
            t, d, c = now, decoded, cv

    def snapshot(self):
        """Return one JSON-ready view of the session, without input paths.

        Copy the mutable preview map while holding the writer lock. Workers
        replace completed groups and answer lists as whole objects, allowing
        the response to reference their contents after the lock is released.
        """
        # Avoid blocking decoder counter updates during sysfs I/O.
        cores = usage(dev_id=self.cfg["dev_id"])
        with self.lock:
            return dict(
                mode=self.cfg["mode"],
                vlm_backend=self.cfg.get("vlm_backend", "llamacpp"),
                vlm_duty_pct=self.vlm_duty_pct,
                streams=len(self.sources),
                cores=cores,
                views=self.views.copy(),
                answers=self.answers,
                error=self.error,
                groups=self.completed,
                malformed=self.malformed,
                last=self.groups[-1] if self.groups else None,
                **self.rates,
            )

    def close(self):
        """Stop producers and consumers and release all session resources.

        Wake waiting detectors, join every worker and return unconsumed frames
        before closing engines in reverse order. This also handles partial
        startup. The manager must finish this call before opening a new mode.
        """
        self.stop.set()
        for proc in self.cv_procs:
            proc.signal_stop()
        for ready in self.worker_ready:
            with ready:
                ready.notify_all()
        for t in self.threads:
            t.join()
        for slots in self.worker_slots:
            for _, handle in slots.values():
                self.lib.frame_free(handle)
            slots.clear()
        for engine in reversed(self.engines):
            engine.close()
            summary = getattr(engine, "profile_summary", None)
            if summary is not None:
                self.vlm_profile_summary = summary
        self.engines.clear()
        self.cv_procs.clear()
        for q in (self._cv_view_q, self._cv_cand_q):
            if q is not None:
                q.close()
                q.cancel_join_thread()
        self._cv_view_q = None
        self._cv_cand_q = None
