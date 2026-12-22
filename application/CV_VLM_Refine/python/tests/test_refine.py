# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))


@pytest.mark.parametrize("mode,width,cores", [("4b", 1, [1, 2, 3]), ("9b", 2, [2, 3])])
def test_config(mode, width, cores):
    import config

    cfg = config.load(mode)
    assert cfg["dev_id"] == 0
    assert cfg["vlm_backend"] == "llamacpp"
    assert cfg["vlm_cores"] == list(range(width))
    assert cfg["cv_cores"] == cores
    assert cfg["model"].endswith(f"Qwen3.5-{mode.upper()}-Q4_K_M.gguf")
    assert cfg["mmproj"].endswith(f"Qwen3.5-{mode.upper()}-mmproj-BF16.gguf")
    assert cfg["detector"].endswith("ppyoloe_m_int8_1core_b8_u8in.bmodel")
    for key, bad in [
        ("cv_cores", [1, 1]),
        ("vlm_cores", [1]),
        ("threshold", 2),
        ("batch", 2),
        ("vlm_backend", "bmodel"),
    ]:
        with pytest.raises(ValueError):
            config.validate(mode, dict(cfg, **{key: bad}))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_tail(n):
    import vision

    def generate(group):
        assert group == list(range(n)) + [0] * (4 - n)
        return "【“是”，“否”，“是”，“否”】", True, {}

    answers, _ = vision.refine(list(range(n)), generate)
    assert answers == ["是", "否", "是", "否"][:n]


@pytest.mark.parametrize(
    "s,eos",
    [
        ('["是","是","否","否"]', False),
        ('["是"]', True),
        ('["否","否","是",0]', True),
        ("是是否否", True),
    ],
)
def test_reject_invalid(s, eos):
    import vision

    with pytest.raises(ValueError):
        vision.parse(s, eos)


def test_abi():
    env = dict(os.environ, BMRT_CORE_FIXED_NEURON="1")
    cmd = "import native,os;print(os.environ['BMRT_CORE_FIXED_NEURON'])"
    assert (
        subprocess.check_output(
            [sys.executable, "-c", cmd], env=env, cwd=ROOT / "python"
        ).strip()
        == b"0"
    )


def test_quiescent_switch():
    import pipeline

    events = []

    class Run:
        def __init__(self, mode):
            self.mode = mode

        def start(self):
            events.append("start" + self.mode)

        def close(self):
            time.sleep(0.01)
            events.append("end" + self.mode)

        def snapshot(self):
            return {"mode": self.mode}

    from webui import create_app

    manager = pipeline.Manager(Run)
    manager.switch("4b")
    client = create_app(manager).test_client()
    assert client.get("/").status_code == 200
    assert client.post("/api/mode", json={"mode": "bogus"}).status_code == 400
    assert client.post("/api/mode", json={"mode": "9b"}).status_code == 200
    assert client.get("/api/status").json["mode"] == "9b"
    manager.close()
    assert events == ["start4b", "end4b", "start9b", "end9b"]


def test_distribution():
    import pipeline

    groups = pipeline.distribute(80, 3)
    assert sorted(map(len, groups)) == [26, 27, 27]
    assert sorted(i for group in groups for i in group) == list(range(80))
    assert pipeline.distribute(1, 3) == [[0], [], []]


def test_usage(tmp_path):
    import pipeline

    f = tmp_path / "usage"
    assert pipeline.usage(f) == [None] * 4
    f.write_text(
        "usage:2 "
        + " ".join(f"core{i} npu usage : {i + 10} average: 0" for i in range(4))
    )
    assert pipeline.usage(f) == [10, 11, 12, 13]


def test_usage_falls_back_to_bm_sophon(monkeypatch):
    import pipeline

    probed = []

    def fake_read_text(path):
        probed.append(path)
        if path == Path("/sys/class/bm-tpu/bm-tpu2/device/npu_usage"):
            raise FileNotFoundError(path)
        if path == Path("/sys/class/bm-sophon/bm-sophon2/device/npu_usage"):
            return " ".join(f"core{i} npu usage : {20 + i}" for i in range(4))
        raise AssertionError(f"Unexpected path: {path}")

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    assert pipeline.usage(dev_id=2) == [20, 21, 22, 23]
    assert probed == [
        Path("/sys/class/bm-tpu/bm-tpu2/device/npu_usage"),
        Path("/sys/class/bm-sophon/bm-sophon2/device/npu_usage"),
    ]


@pytest.mark.parametrize(
    "name", ["download", "gen_cv_bmodel_mlir", "run", "run_llamacpp_duty_sweep"]
)
def test_shell(name):
    script = ROOT / "scripts" / (name + ".sh")
    assert subprocess.run(["bash", "-n", script], check=False).returncode == 0


def test_native_top_box(tmp_path):
    exe = tmp_path / "box"
    subprocess.run(
        ["c++", "-std=c++17", "-I", str(ROOT / "cpp"), "-o", exe, "-x", "c++", "-"],
        input=b"""
#include "box.h"
#include <cassert>
int main(){
float cls[320]={},reg[272]={},bound[4]={},out[6]={};
cls[4+3]=.9f;
bound[3]=1;
for(int side=0;side<4;++side)reg[side*17*4+3]=100;
SelectBox(cls,reg,bound,2,.5f,out);
assert(out[0]==.9f && out[1]==1 && out[2]==480);
}
""",
        check=True,
    )
    subprocess.run([exe], check=True)


def test_snapshot_and_strict_window():
    from benchmark import summarize

    rows = [{"cv_fps": 20, "decode_fps": 60}, {"cv_fps": 10, "decode_fps": 60}]
    groups = [
        {"start": 4, "end": 6, "count": 2},
        {"start": 5, "end": 6, "count": 4},
        {"start": 6, "end": 8, "count": 4},
    ]
    stats = summarize(rows, groups, 5, 7)
    assert stats["images_per_min"] == 120
    assert stats["cv_fps"] == 15
    assert len(stats["groups"]) == 1


def test_pipeline_releases_frames(monkeypatch):
    import ctypes
    from collections import Counter

    import pipeline

    calls = Counter()

    class Device:
        def source_open(self, path, fps):
            return 1

        def source_next(self, source, dest):
            calls["frames"] += 1
            ctypes.cast(dest, ctypes.POINTER(ctypes.c_void_p))[0] = calls["frames"]
            return 1

        def frame_free(self, frame):
            calls["free"] += 1

        def source_close(self, h):
            calls["close"] += 1

    class Engine:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, frames):
            return [[1]] * len(frames)

        def read(self, slot, box, stream, frame):
            from vision import Candidate

            return Candidate(
                Image.new("RGB", (448, 448)), "car", (1, 1, 5, 5), stream, frame
            )

        def predict(self, items):
            return ["是"] * len(items), {}

        def close(self):
            calls["closed"] += 1

    monkeypatch.setattr(pipeline, "library", Device)
    monkeypatch.setattr(pipeline, "Detector", Engine)
    monkeypatch.setattr(pipeline, "LlamaCppVLM", Engine)
    run = pipeline.Pipeline("4b", ["video"] * 4)
    try:
        run.start()
        deadline = time.monotonic() + 4
        while not run.snapshot()["answers"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(run.snapshot()["answers"]) == 4
    finally:
        run.close()
    assert calls["free"] == calls["frames"] > 0
    assert calls["close"] == 4 and calls["closed"] == 4


def test_failed_switch_cleans_partial_engine():
    from pipeline import Manager

    events = []

    class Broken:
        def __init__(self, mode):
            self.mode = mode

        def start(self):
            if self.mode == "9b":
                raise RuntimeError("allocation failed")

        def close(self):
            events.append(self.mode)

    mgr = Manager(Broken)
    mgr.switch("4b")
    with pytest.raises(RuntimeError):
        mgr.switch("9b")
    assert events == ["4b", "9b"]
    assert mgr.snapshot()["error"]


def test_cli_sources(tmp_path):
    from main import sources

    for name in ("b.mp4", "a.mp4", "info.txt"):
        (tmp_path / name).touch()
    assert [Path(p).name for p in sources([str(tmp_path)], 3)] == [
        "a.mp4",
        "b.mp4",
        "a.mp4",
    ]
    with pytest.raises(ValueError):
        sources(["x"], 81)


@pytest.mark.parametrize("unzip", [True, False])
def test_download(tmp_path, unzip):
    import shutil

    folder = tmp_path / "scripts"
    folder.mkdir()
    shutil.copy(ROOT / "scripts/download.sh", folder)
    tools = tmp_path / "bin"
    tools.mkdir()
    for cmd in ["dirname", "mktemp", "mkdir", "cp", "touch", "rm"] + (
        ["unzip"] if unzip and shutil.which("unzip") else []
    ):
        (tools / cmd).symlink_to(shutil.which(cmd))
    (tools / "python3").symlink_to(sys.executable)
    (tmp_path / "pip.py").write_text("")
    (tmp_path / "dfss.py").write_text("""
import sys,zipfile
url=sys.argv[1]
assert url.startswith('--url=open@sophgo.com:sophon-demo/application/CV_VLM_Refine/')
name=url.split('/')[-1]
folder='datasets' if name.startswith('datasets') else 'CV84X6'
with zipfile.ZipFile(name,'w') as z:
    z.writestr(folder+'/'+name[:-4],b'data')
    if name == 'CV84X6_cv.zip':
        for b in (1, 8):
            z.writestr(f'CV84X6/ppyoloe_m_int8_1core_b{b}_u8in.bmodel', b'model')
    elif name == 'datasets.zip':
        for group in ('1plus3_4b', '2plus2_9b'):
            z.writestr(f'datasets/{group}/manifest.json', b'{}')
    else:
        for i in range(1, 17):
            scene = 'station_crowd' if i == 1 else 'video'
            z.writestr(f'datasets/16scenes/{i:02}_{scene}.mp4', b'mp4')
with open(__file__+'.calls', 'a') as log:
    print(name, file=log)
""")

    def download(target):
        return subprocess.run(
            ["/bin/bash", folder / "download.sh", target],
            env={**os.environ, "PATH": str(tools), "PYTHONPATH": str(tmp_path)},
            capture_output=True,
            text=True,
            check=True,
        )

    all_out = ""
    for target in ("cv", "all", "scenes", "all", "scenes"):
        res = download(target)
        if target == "all":
            all_out = res.stdout
    assert "cv84x6-gguf-jit" in all_out and "Qwen3.5-4B-Q4_K_M.gguf" in all_out
    assert (tmp_path / "models/CV84X6/CV84X6_cv").read_bytes() == b"data"
    assert (tmp_path / "datasets/datasets").is_file()
    assert (tmp_path / "datasets/datasets_16scenes_3mbps").is_file()
    assert not list(tmp_path.rglob("*.zip"))
    assert not list(tmp_path.rglob(".*"))
    calls = tmp_path / "dfss.py.calls"
    assert calls.read_text().splitlines() == [
        "CV84X6_cv.zip",
        "datasets.zip",
        "datasets_16scenes_3mbps.zip",
    ]
    missing = tmp_path / "models/CV84X6/ppyoloe_m_int8_1core_b1_u8in.bmodel"
    missing.unlink()
    download("all")
    assert missing.is_file()
    assert calls.read_text().splitlines()[3:] == ["CV84X6_cv.zip"]
    scene = tmp_path / "datasets/16scenes/16_video.mp4"
    scene.unlink()
    download("scenes")
    assert scene.is_file()
    for removed in ("4b", "9b"):
        bad = subprocess.run(
            ["/bin/bash", folder / "download.sh", removed],
            env={**os.environ, "PATH": str(tools), "PYTHONPATH": str(tmp_path)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad.returncode == 2


@pytest.mark.parametrize("calibrate", [False, True])
def test_compile_contract(tmp_path, calibrate):
    import config

    for tool in (
        "run_calibration.py",
        "model_tool",
        "model_transform.py",
        "model_deploy.py",
    ):
        stub = tmp_path / tool
        stub.write_text("""#!/bin/bash
set -eu
echo "$@" >> "$LOG"
touch artifact.mlir
case "$0" in
  *run_calibration.py)
    [[ "$2" == --dataset && "$3" == "$CALI_DATASET" ]]
    echo fresh > "${!#}" ;;
  *model_deploy.py)
    if [[ -n "${CALI_DATASET:-}" ]]; then
      for ((i=1;i<=$#;i++)); do
        if [[ "${!i}" == --calibration_table ]]; then
          j=$((i+1))
          [[ "$(cat "${!j}")" == fresh ]]
        fi
      done
    fi
    touch "${!#}" ;;
esac
""")
        stub.chmod(0o755)
    (tmp_path / "cv.onnx").touch()
    work = tmp_path / "scratch"
    work.mkdir()
    (work / "keep").touch()
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:" + os.environ["PATH"],
        WORK_ROOT="scratch",
        OUT_DIR="out",
        LOG=str(tmp_path / "log"),
    )
    env["CALI_DATASET"] = str(tmp_path) if calibrate else ""
    subprocess.run(
        ["bash", ROOT / "scripts/gen_cv_bmodel_mlir.sh", "cv.onnx"],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    commands = (tmp_path / "log").read_text()
    assert commands.count("--calibration_table") == 2
    assert commands.count("--dataset") == (2 if calibrate else 0)
    if not calibrate:
        assert "scripts/cali/ppyoloe_m.cali" in commands
    assert "--fuse_preprocess --customization_format RGB_PLANAR" in commands
    assert "--dynamic" not in commands
    for batch in (8, 1):
        assert (tmp_path / "out" / Path(config.load("4b", batch)["detector"]).name).is_file()
    assert list(work.iterdir()) == [work / "keep"]
    assert not list(tmp_path.rglob("*.mlir"))


def test_benchmark_outputs(tmp_path):
    import csv
    import json
    import threading

    from benchmark import record

    class Run:
        def __init__(self):
            self.lock = threading.Lock()
            self.stop = threading.Event()
            self.groups = []
            self.sources = ["stream"]
            self.cfg = {"mode": "9b"}

        def counters(self):
            now = time.monotonic()
            return now, now * 25, now * 8

    record(Run(), 1, 0, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["cv_fps"] == pytest.approx(8)
    assert summary["decode_fps"] == pytest.approx(25)
    with (tmp_path / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and "tpu3" in rows[0]


def test_compiler_help(tmp_path):
    script = ROOT / "scripts/gen_cv_bmodel_mlir.sh"
    for flag in ("--help", "-h"):
        result = subprocess.check_output(
            ["bash", script, flag], env=dict(os.environ, OUT_DIR=str(tmp_path / "out"))
        )
        assert b"Usage" in result
        assert not (tmp_path / "out").exists()


def test_cli_config_and_batch(tmp_path, monkeypatch):
    import json

    import main
    import pipeline

    preset = tmp_path / "custom.json"
    cfg = json.loads((ROOT / "configs/cv84x6_9b_2plus2.json").read_text())
    assert cfg["dev_id"] == 0
    cfg.update(dev_id=2, threshold=0.25, model="custom.gguf")
    preset.write_text(json.dumps(cfg))
    assert main.config.load(path=preset)["dev_id"] == 2
    with pytest.raises(ValueError):
        main.config.load("4b", path=preset)

    monkeypatch.setattr(pipeline, "library", lambda: None)
    monkeypatch.setattr(pipeline.Pipeline, "start", lambda self: None)

    def record(run, *args):
        assert run.cfg["mode"] == "9b"
        assert run.cfg["model"] == str(ROOT / "custom.gguf")
        assert run.cfg["dev_id"] == 3 and run.cfg["threshold"] == 1
        assert run.cfg["batch"] == 1

    monkeypatch.setattr(main, "record", record)
    monkeypatch.setattr(main.signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--config",
            str(preset),
            "--dev_id",
            "3",
            "--threshold",
            "1",
            "benchmark",
            "--input",
            "a",
            "--batch",
            "1",
        ],
    )
    main.main()


@pytest.mark.parametrize(
    "options",
    [
        {"threshold": 0},
        {"threshold": 1.1},
        {"threshold": float("nan")},
        {"dev_id": -1},
        {"dev_id": 2**31},
        {"dev_id": True},
    ],
)
def test_invalid_overrides(options):
    import config

    with pytest.raises(ValueError):
        config.load("4b", **options)


def test_detector_device(monkeypatch):
    import config
    import native

    class Device:
        def cv_open(self, model, core, batch, dev_id):
            assert (core, batch, dev_id) == (3, 8, 7)
            return 1

        def cv_run(self, handle, frames, n, threshold, boxes):
            assert threshold == 0.75
            return -9

        def refine_error(self):
            return b"inference failed"

    monkeypatch.setattr(native, "library", Device)
    detector = native.Detector(config.load("4b", dev_id=7, threshold=0.75), 3)
    with pytest.raises(RuntimeError, match="inference failed"):
        detector.detect([1])


def test_frame_counter_lock(monkeypatch):
    import pipeline

    class Device:
        def source_open(self, path, fps):
            return 1

        def source_next(self, reader, frame):
            run.stop.set()
            return 1

        def source_close(self, reader):
            pass

    class Counts(list):
        def __setitem__(self, i, value):
            assert run.lock.locked()
            super().__setitem__(i, value)

        def __iter__(self):
            assert run.lock.locked()
            return super().__iter__()

    monkeypatch.setattr(pipeline, "library", Device)
    run = pipeline.Pipeline("4b", ["video"])
    run.frames = Counts([0])
    run.decode(0, "video")
    assert run.counters()[1:] == (1, 0)


def test_native_status(tmp_path):
    # Inject SDK faults at the hardware boundary, with no device or SDK installed.
    (tmp_path / "bmlib_runtime.h").write_text("""
using bm_handle_t = void*;
using bm_status_t = int;
using bm_device_mem_t = int;
constexpr int BM_SUCCESS = 0;
int fault, device;
int bm_dev_request(void** h, int id) {
  device = id;
  if (fault == 3) return 12;
  *h = &device;
  return 0;
}
void bm_dev_free(void*) {}
int bm_malloc_device_byte(void*, int*, size_t) { return fault == 6; }
void bm_free_device(void*, int) {}
""")
    (tmp_path / "bmruntime_interface.h").write_text("""
constexpr int BM_RUNTIME_SHARE_MEM = 1;
void* bmrt_create(void* h) { return h; }
void bmrt_set_flags(void*, int) {}
bool bmrt_load_bmodel(void*, const char*) { return fault != 5; }
int bmrt_get_network_number(void*) { return 1; }
void bmrt_destroy(void*) {}
""")
    exe = tmp_path / "status"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-I",
            tmp_path,
            "-I",
            ROOT / "cpp",
            "-o",
            exe,
            "-x",
            "c++",
            "-",
        ],
        input=b"""
#include <cassert>
#include <cstddef>
#include "runtime.h"
using namespace refine;
extern "C" int bm_set_core_affinity(void*, int, int) { return fault == 4; }
int main() {
  for (fault = 3; fault <= 6; ++fault) {
    auto result = Guard([]() -> Runtime* {
      auto r = std::make_unique<Runtime>();
      r->Open("model", 1, 1, 1, 7);
      r->Allocate(64);
      return r.release();
    });
    assert(!result && status == -fault && device == 7);
    if (fault >= 5) assert(error.find("32 GB") != std::string::npos);
  }
  for (auto code : {kErrInvalidArg, kErrEnv, kErrDecode, kErrVpp, kErrInfer}) {
    assert(Guard([&] { Require(false, "failed", code); return 0; }) == code);
  }
  assert(Guard([]() -> int { throw std::bad_alloc(); }) == -6);
  assert(Guard([]() -> int { throw std::runtime_error("oops"); }) == -10);
  assert(Guard([] { return 1; }) == 1 && status == kOk && error.empty());
}
""",
        check=True,
    )
    subprocess.run([exe], check=True)


def test_cli_web_roundtrip(tmp_path, monkeypatch):
    import json

    import main
    import pipeline
    import webui

    cfg = json.loads((ROOT / "configs/cv84x6_4b_1plus3.json").read_text())
    cfg.update(model="custom.gguf", dev_id=3)
    preset = tmp_path / "web.json"
    preset.write_text(json.dumps(cfg))
    monkeypatch.setattr(pipeline, "library", lambda: None)
    monkeypatch.setattr(pipeline.Pipeline, "start", lambda self: None)
    monkeypatch.setattr(main.signal, "signal", lambda *_: None)

    def app(manager):
        from types import SimpleNamespace

        def run(**kwargs):
            assert manager.run.cfg["model"] == str(ROOT / "custom.gguf")
            for mode in ["9b", "4b"]:
                current = manager.switch(mode).cfg
                assert current["dev_id"] == 3
                assert current["threshold"] == 0.8
                assert current["mode"] == mode
            assert current["model"] == str(ROOT / "custom.gguf")

        return SimpleNamespace(run=run)

    monkeypatch.setattr(webui, "create_app", app)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--config",
            str(preset),
            "--threshold",
            "0.8",
            "web",
            "--input",
            "a",
        ],
    )
    main.main()


def test_snapshot_reads_selected_device(monkeypatch):
    import config
    import pipeline

    monkeypatch.setattr(pipeline, "library", lambda: None)
    run = pipeline.Pipeline("4b", ["video"], cfg=config.load("4b", dev_id=7))

    def read(path):
        assert path == Path("/sys/class/bm-tpu/bm-tpu7/device/npu_usage")
        assert not run.lock.locked()
        return " ".join(f"core{i} npu usage : {50 + i}" for i in range(4))

    monkeypatch.setattr(Path, "read_text", read)
    assert run.snapshot()["cores"] == [50, 51, 52, 53]


def _fake_cv_target(cfg, core, items, stop_ev, ready_q, view_q, cand_q, counters):
    ready_q.put(("ready", None))
    with counters[0].get_lock():
        counters[0].value += len(items)
    with counters[1].get_lock():
        counters[1].value += 1
    view_q.put((core, {"stream": items[0][0], "frame": 1, "label": "person"}))
    raw = Image.new("RGB", (448, 448), "green").tobytes()
    cand_q.put((raw, (448, 448), "person", (10, 20, 100, 200), items[0][0], 1, 0.95))
    stop_ev.wait(10)
    for q in (ready_q, view_q, cand_q):
        q.cancel_join_thread()


def _fake_cv_fail_target(cfg, core, items, stop_ev, ready_q, view_q, cand_q, counters):
    ready_q.put(("error", "RuntimeError: core busy"))


def test_cv_process_roundtrip():
    import multiprocessing as mp

    import config
    import pipeline

    ctx = mp.get_context("spawn")
    view_q = ctx.Queue(maxsize=8)
    cand_q = ctx.Queue(maxsize=4)
    proc = pipeline.CVProcess(
        config.load("4b"),
        1,
        [(0, "a.mp4"), (3, "b.mp4")],
        view_q,
        cand_q,
        target=_fake_cv_target,
    )
    try:
        core, view = view_q.get(timeout=5)
        assert core == 1 and view["label"] == "person"
        cand = cand_q.get(timeout=5)
        assert cand[2] == "person" and cand[4] == 0
        assert proc.decoded == 2 and proc.detected == 1
        assert proc.poll_error() is None
    finally:
        proc.close()


def test_cv_process_startup_error():
    import multiprocessing as mp

    import config
    import pipeline

    ctx = mp.get_context("spawn")
    with pytest.raises(RuntimeError, match="core busy"):
        pipeline.CVProcess(
            config.load("4b"),
            1,
            [(0, "a.mp4")],
            ctx.Queue(),
            ctx.Queue(),
            target=_fake_cv_fail_target,
        )


def test_webui_favicon_204():
    import pipeline
    from webui import create_app

    client = create_app(pipeline.Manager(lambda m: None)).test_client()
    assert client.get("/favicon.ico").status_code == 204


def test_native_multislot_detector_and_if_memset(tmp_path):
    """Compile and exercise cpp/source.cpp multi-slot Detector ABI with SDK stubs."""
    (tmp_path / "bmlib_runtime.h").write_text("""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

using bm_handle_t = void*;
using bm_status_t = int;
constexpr int BM_SUCCESS = 0;

struct bm_device_mem_t {
  uint64_t addr = 0;
  unsigned int size = 0;
  void* host_backing = nullptr;
};

struct StubState {
  int live_handles = 0;
  int live_bmrt = 0;
  int live_mems = 0;
  int live_maps = 0;
  int live_images = 0;
  int alloc_calls = 0;
  int map_calls = 0;
  int flush_calls = 0;
  int invalidate_calls = 0;
  int launch_calls = 0;
  int sync_calls = 0;
  int csc_calls = 0;
  int fail_alloc_at = -1;
  int fail_map_at = -1;
  int fail_csc_at = -1;
  uint64_t next_addr = 0x10000000ULL;
  std::vector<int> if_memset_log;
  std::vector<uint64_t> launch_input_addrs;
  std::vector<uint64_t> unmap_addrs;
  std::vector<void*> scratch_ptrs;
  uint64_t last_d2s_addr = 0;
  unsigned int last_d2s_offset = 0;
  unsigned int last_d2s_size = 0;
  std::vector<std::pair<uint64_t, void*>> backing_table;
};
extern StubState g_stub;

inline void* FindBacking(uint64_t addr) {
  for (auto& kv : g_stub.backing_table) {
    if (kv.first == addr) return kv.second;
  }
  return nullptr;
}

inline bm_status_t bm_dev_request(bm_handle_t* h, int) {
  ++g_stub.live_handles;
  *h = &g_stub;
  return BM_SUCCESS;
}
inline void bm_dev_free(bm_handle_t h) {
  if (h) --g_stub.live_handles;
}
inline bm_status_t bm_malloc_device_byte(bm_handle_t, bm_device_mem_t* m,
                                         size_t bytes) {
  ++g_stub.alloc_calls;
  if (g_stub.fail_alloc_at > 0 && g_stub.alloc_calls == g_stub.fail_alloc_at)
    return -1;
  void* p = std::malloc(bytes > 0 ? bytes : 1);
  if (!p) return -1;
  // Fill with non-zero pattern to prove slot init zeroes and flushes input.
  std::memset(p, 0xAB, bytes);
  m->addr = g_stub.next_addr;
  m->size = static_cast<unsigned int>(bytes);
  m->host_backing = p;
  g_stub.next_addr += ((bytes + 4095) & ~size_t(4095));
  g_stub.backing_table.push_back({m->addr, p});
  ++g_stub.live_mems;
  return BM_SUCCESS;
}
inline void bm_free_device(bm_handle_t, bm_device_mem_t m) {
  if (m.host_backing) {
    std::free(m.host_backing);
    --g_stub.live_mems;
  }
}
inline uint64_t bm_mem_get_device_addr(bm_device_mem_t m) { return m.addr; }
inline unsigned int bm_mem_get_device_size(bm_device_mem_t m) { return m.size; }
inline bm_device_mem_t bm_mem_from_device(uint64_t addr, unsigned int size) {
  bm_device_mem_t m{};
  m.addr = addr;
  m.size = size;
  return m;
}
inline bm_status_t bm_mem_mmap_device_mem(bm_handle_t, bm_device_mem_t* m,
                                          unsigned long long* addr) {
  ++g_stub.map_calls;
  if (g_stub.fail_map_at > 0 && g_stub.map_calls == g_stub.fail_map_at)
    return -1;
  void* p = m->host_backing ? m->host_backing : FindBacking(m->addr);
  *addr = reinterpret_cast<unsigned long long>(p);
  ++g_stub.live_maps;
  return BM_SUCCESS;
}
inline bm_status_t bm_mem_unmap_device_mem(bm_handle_t, void* p, size_t) {
  g_stub.unmap_addrs.push_back(reinterpret_cast<uint64_t>(p));
  --g_stub.live_maps;
  return BM_SUCCESS;
}
inline bm_status_t bm_mem_flush_device_mem(bm_handle_t, bm_device_mem_t*) {
  ++g_stub.flush_calls;
  return BM_SUCCESS;
}
inline bm_status_t bm_mem_invalidate_device_mem(bm_handle_t, bm_device_mem_t*) {
  ++g_stub.invalidate_calls;
  return BM_SUCCESS;
}
inline bm_status_t bm_thread_sync(bm_handle_t) {
  ++g_stub.sync_calls;
  return BM_SUCCESS;
}
inline bm_status_t bm_memcpy_d2s_partial_offset(bm_handle_t, void* dst,
                                                bm_device_mem_t src,
                                                unsigned int size,
                                                unsigned int offset) {
  g_stub.last_d2s_addr = src.addr;
  g_stub.last_d2s_offset = offset;
  g_stub.last_d2s_size = size;
  void* p = src.host_backing ? src.host_backing : FindBacking(src.addr);
  if (p) std::memcpy(dst, static_cast<unsigned char*>(p) + offset, size);
  return BM_SUCCESS;
}
""")
    (tmp_path / "bmruntime_interface.h").write_text("""
#pragma once
#include <cstring>
#include <string>
#include "bmlib_runtime.h"

constexpr int BM_RUNTIME_SHARE_MEM = 1;
enum bm_data_type_t { BM_FLOAT32 = 0, BM_UINT8 = 4 };
struct bm_shape_t {
  int num_dims = 0;
  int dims[8]{};
};
struct bm_tensor_t {
  bm_data_type_t dtype = BM_FLOAT32;
  bm_shape_t shape{};
  bm_device_mem_t device_mem{};
};
struct bm_stage_info_t {
  bm_shape_t input_shapes[1];
  bm_shape_t output_shapes[9];
};
struct bm_net_info_t {
  const char* name = nullptr;
  int core_num = 1;
  int addr_mode = 2;
  int stage_num = 1;
  int input_num = 1;
  int output_num = 9;
  bm_data_type_t input_dtypes[1]{BM_UINT8};
  bm_data_type_t output_dtypes[9]{};
  bm_stage_info_t stages[1]{};
};

inline void* bmrt_create(bm_handle_t h) {
  ++g_stub.live_bmrt;
  return h;
}
inline void bmrt_set_flags(void*, int) {}
inline bool bmrt_load_bmodel(void*, const char*) { return true; }
inline int bmrt_get_network_number(void*) { return 1; }
inline void bmrt_destroy(void* rt) {
  if (rt) --g_stub.live_bmrt;
}
inline void bmrt_tensor_with_device(bm_tensor_t* t, bm_device_mem_t mem,
                                    bm_data_type_t dtype, bm_shape_t shape) {
  t->device_mem = mem;
  t->dtype = dtype;
  t->shape = shape;
}
inline const bm_net_info_t* bmrt_get_network_info(void*, const char* name) {
  static bm_net_info_t info;
  static std::string stored_name;
  stored_name = name ? name : "";
  int batch = stored_name.find("_b8_") != std::string::npos ? 8 : 1;
  info.name = stored_name.c_str();
  info.core_num = 1;
  info.addr_mode = 2;
  info.stage_num = 1;
  info.input_num = 1;
  info.output_num = 9;
  info.input_dtypes[0] = BM_UINT8;
  info.stages[0].input_shapes[0] = {4, {batch, 3, 640, 640}};
  constexpr int ch[3] = {68, 80, 1};
  for (int i = 0; i < 9; ++i) {
    int side = 20 << (i / 3);
    info.output_dtypes[i] = BM_FLOAT32;
    info.stages[0].output_shapes[i] = {4, {batch, ch[i % 3], side, side}};
  }
  return &info;
}
inline bool bmrt_launch_tensor_ex(void*, const char*, const bm_tensor_t* in,
                                  int, bm_tensor_t* out, int, bool, bool) {
  ++g_stub.launch_calls;
  g_stub.launch_input_addrs.push_back(in[0].device_mem.addr);
  // Zero output buffers so SelectBox sees deterministic scores.
  for (int i = 0; i < 9; ++i) {
    if (out[i].device_mem.host_backing) {
      std::memset(out[i].device_mem.host_backing, 0, out[i].device_mem.size);
    }
  }
  return true;
}
""")
    (tmp_path / "bmcv_api_ext.h").write_text("""
#pragma once
#include "bmlib_runtime.h"

enum bm_image_format_ext {
  FORMAT_RGB_PLANAR = 0,
  FORMAT_YUV420P = 1,
  FORMAT_COMPRESSED = 2,
};
enum bm_image_data_format_ext { DATA_TYPE_EXT_1N_BYTE = 0 };
enum bmcv_resize_algorithm { BMCV_INTER_NEAREST = 0, BMCV_INTER_LINEAR = 1 };
enum csc_type_t {
  CSC_YCbCr2RGB_BT601 = 0,
  CSC_YPbPr2RGB_BT601 = 1,
  CSC_YCbCr2RGB_BT709 = 2,
  CSC_YPbPr2RGB_BT709 = 3,
};
constexpr int BMCV_HEAP1_ID = 1;

struct bm_image {
  int width = 0;
  int height = 0;
  bm_image_format_ext fmt = FORMAT_RGB_PLANAR;
  int id = 0;
};
struct bmcv_rect_t {
  int start_x = 0, start_y = 0, crop_w = 0, crop_h = 0;
};
struct bmcv_padding_attr_t {
  unsigned int dst_crop_stx = 0, dst_crop_sty = 0, dst_crop_w = 0,
               dst_crop_h = 0;
  int if_memset = 0;
};

inline bm_status_t bm_image_create(bm_handle_t, int h, int w,
                                   bm_image_format_ext fmt,
                                   bm_image_data_format_ext, bm_image* img,
                                   int*) {
  static int next_id = 1;
  img->width = w;
  img->height = h;
  img->fmt = fmt;
  img->id = next_id++;
  ++g_stub.live_images;
  return BM_SUCCESS;
}
inline bm_status_t bm_image_destroy(bm_image* img) {
  if (img && img->id) {
    img->id = 0;
    --g_stub.live_images;
  }
  return BM_SUCCESS;
}
inline bm_status_t bm_image_attach(bm_image, bm_device_mem_t*) {
  return BM_SUCCESS;
}
inline bm_status_t bm_image_alloc_dev_mem(bm_image, int) { return BM_SUCCESS; }
inline bm_status_t bmcv_image_vpp_convert(bm_handle_t, int, bm_image,
                                          bm_image* dst, void*,
                                          bmcv_resize_algorithm) {
  g_stub.scratch_ptrs.push_back(dst);
  return BM_SUCCESS;
}
inline bm_status_t bmcv_image_csc_convert_to(bm_handle_t, int, bm_image*,
                                             bm_image*, int*, bmcv_rect_t*,
                                             bmcv_padding_attr_t* pad,
                                             bmcv_resize_algorithm, csc_type_t,
                                             void*, void*) {
  ++g_stub.csc_calls;
  g_stub.if_memset_log.push_back(pad ? pad->if_memset : -1);
  if (g_stub.fail_csc_at > 0 && g_stub.csc_calls == g_stub.fail_csc_at)
    return -1;
  return BM_SUCCESS;
}
""")
    (tmp_path / "libavcodec").mkdir()
    (tmp_path / "libavformat").mkdir()
    (tmp_path / "libavcodec/avcodec.h").write_text("""
#pragma once
#include <cstdint>
#include <cstdlib>
#define AV_ERROR_MAX_STRING_SIZE 64
#define AVERROR_EOF (-100)
#define AVERROR(e) (-(e))
enum AVCodecID { AV_CODEC_ID_H264 = 1, AV_CODEC_ID_HEVC = 2 };
enum AVMediaType { AVMEDIA_TYPE_VIDEO = 0 };
enum AVColorRange { AVCOL_RANGE_MPEG = 1, AVCOL_RANGE_JPEG = 2 };
enum AVColorSpace { AVCOL_SPC_BT709 = 1, AVCOL_SPC_BT470BG = 5 };
struct AVRational { int num = 25; int den = 1; };
struct AVDictionary {};
struct AVCodec {};
struct AVCodecParameters { AVCodecID codec_id = AV_CODEC_ID_H264; };
struct AVPacket { int stream_index = 0; };
struct AVFrame {
  int width = 1920;
  int height = 1080;
  uint64_t channel_layout = 101;
  uint8_t* data[8]{};
  int linesize[8]{};
  AVColorRange color_range = AVCOL_RANGE_MPEG;
  AVColorSpace colorspace = AVCOL_SPC_BT709;
};
struct AVCodecContext {
  int coded_width = 1920;
  int coded_height = 1088;
  AVRational pkt_timebase{};
};
inline AVFrame* av_frame_alloc() { return new AVFrame(); }
inline void av_frame_free(AVFrame** f) { if (f) { delete *f; *f = nullptr; } }
inline AVPacket* av_packet_alloc() { return new AVPacket(); }
inline void av_packet_free(AVPacket** p) { if (p) { delete *p; *p = nullptr; } }
inline void av_packet_unref(AVPacket*) {}
inline const AVCodec* avcodec_find_decoder_by_name(const char*) { return nullptr; }
inline AVCodecContext* avcodec_alloc_context3(const AVCodec*) { return nullptr; }
inline void avcodec_free_context(AVCodecContext** c) { if (c) { delete *c; *c = nullptr; } }
inline int avcodec_parameters_to_context(AVCodecContext*, const AVCodecParameters*) { return 0; }
inline int avcodec_open2(AVCodecContext*, const AVCodec*, AVDictionary**) { return 0; }
inline int avcodec_receive_frame(AVCodecContext*, AVFrame*) { return AVERROR_EOF; }
inline int avcodec_send_packet(AVCodecContext*, const AVPacket*) { return 0; }
inline int av_strerror(int, char* b, size_t n) { if (n) b[0] = 0; return 0; }
inline int av_dict_set(AVDictionary**, const char*, const char*, int) { return 0; }
inline void av_dict_free(AVDictionary**) {}
inline double av_q2d(AVRational a) { return a.den ? double(a.num) / a.den : 0.0; }
""")
    (tmp_path / "libavformat/avformat.h").write_text("""
#pragma once
#include "libavcodec/avcodec.h"
struct AVIOInterruptCB { int (*callback)(void*) = nullptr; void* opaque = nullptr; };
struct AVStream { AVCodecParameters* codecpar = nullptr; AVRational time_base{}; AVRational avg_frame_rate{}; };
struct AVFormatContext { AVIOInterruptCB interrupt_callback{}; AVStream** streams = nullptr; };
inline AVFormatContext* avformat_alloc_context() { return new AVFormatContext(); }
inline int avformat_open_input(AVFormatContext**, const char*, void*, AVDictionary**) { return 0; }
inline int avformat_find_stream_info(AVFormatContext*, AVDictionary**) { return 0; }
inline int av_find_best_stream(AVFormatContext*, AVMediaType, int, int, void*, int) { return 0; }
inline int av_read_frame(AVFormatContext*, AVPacket*) { return AVERROR_EOF; }
inline void avformat_close_input(AVFormatContext** c) { if (c) { delete *c; *c = nullptr; } }
""")
    driver = tmp_path / "test_driver.cpp"
    driver.write_text("""
#include <cassert>
#include <cstdint>
#include <memory>
#include <set>
#include "bmlib_runtime.h"
StubState g_stub;
extern "C" bm_status_t bm_set_core_affinity(bm_handle_t, int, int) {
  return BM_SUCCESS;
}
#include "source.cpp"

static Frame* MakeFrame(int w, int h, int cw, int ch) {
  auto r = std::make_shared<Reader>();
  r->codec = new AVCodecContext();
  r->codec->coded_width = cw;
  r->codec->coded_height = ch;
  auto* f = new Frame(r);
  f->value->width = w;
  f->value->height = h;
  static uint8_t dummy[8]{1, 2, 3, 4, 5, 6, 7, 8};
  for (int i = 4; i <= 7; ++i) {
    f->value->data[i] = dummy + i;
    f->value->linesize[i] = cw;
  }
  return f;
}

int main() {
  // 1) Invalid slot counts rejected and refine_status/refine_error exported.
  assert(cv_open_slots("m.bmodel", 1, 8, 0, 0) == nullptr);
  assert(refine_status() == refine::kErrInvalidArg);
  assert(std::strlen(refine_error()) > 0);
  assert(cv_open_slots("m.bmodel", 1, 8, 0, 5) == nullptr);
  assert(refine_status() == refine::kErrInvalidArg);

  // 2) Partial init rollback frees all resources (0 leaks).
  g_stub = StubState{};
  g_stub.fail_map_at = 14;  // Fails during slot 1 output mapping.
  assert(cv_open_slots("m.bmodel", 1, 8, 0, 3) == nullptr);
  assert(refine::status == refine::kErrAlloc);
  assert(g_stub.live_maps == 0 && g_stub.live_images == 0 &&
         g_stub.live_mems == 0 && g_stub.live_bmrt == 0 &&
         g_stub.live_handles == 0);

  // 3) 3-slot Detector: zero-init flush, independent scratch, safe if_memset.
  g_stub = StubState{};
  Detector* det = cv_open_slots("m.bmodel", 1, 8, 0, 3);
  assert(det != nullptr);
  assert(g_stub.flush_calls == 3);       // 1 input zero-init flush per slot.
  assert(g_stub.live_mems == 30);        // 3 * (1 input + 9 outputs).
  assert(g_stub.live_maps == 27);        // 3 * 9 outputs mapped (inputs unmapped).
  assert(g_stub.live_images == 24);      // 3 * 8 RGB bm_images.

  Frame* f1080 = MakeFrame(1920, 1080, 1920, 1088);
  Frame* f43 = MakeFrame(1280, 960, 1280, 960);

  // Prepare slot 0, 1, 2 with 1080p -> first write to each slot uses if_memset=1.
  Frame* batch1[1] = {f1080};
  assert(cv_prepare_slot(det, 0, batch1, 1) == 0);
  assert(g_stub.if_memset_log.size() == 8);
  for (int v : g_stub.if_memset_log) assert(v == 1);

  // Second prepare on slot 0 with SAME 1080p geometry -> if_memset=0!
  g_stub.if_memset_log.clear();
  assert(cv_prepare_slot(det, 0, batch1, 1) == 0);
  assert(g_stub.if_memset_log.size() == 8);
  for (int v : g_stub.if_memset_log) assert(v == 0);

  // Failed CSC on geometry change must NOT poison cached geometry.
  g_stub.if_memset_log.clear();
  g_stub.csc_calls = 0;
  g_stub.fail_csc_at = 1;
  Frame* batch43[1] = {f43};
  assert(cv_prepare_slot(det, 0, batch43, 1) == refine::kErrVpp);
  assert(g_stub.if_memset_log.size() == 1 && g_stub.if_memset_log[0] == 1);

  // Retry 1280x960 -> still if_memset=1, then subsequent 1280x960 -> if_memset=0!
  g_stub.fail_csc_at = -1;
  g_stub.if_memset_log.clear();
  assert(cv_prepare_slot(det, 0, batch43, 1) == 0);
  for (int v : g_stub.if_memset_log) assert(v == 1);
  g_stub.if_memset_log.clear();
  assert(cv_prepare_slot(det, 0, batch43, 1) == 0);
  for (int v : g_stub.if_memset_log) assert(v == 0);

  // Failed CSC on an already warmed slot must invalidate prev.valid so the
  // next retry (even with the previously cached geometry) resets if_memset=1.
  g_stub.if_memset_log.clear();
  g_stub.csc_calls = 0;
  g_stub.fail_csc_at = 1;
  assert(cv_prepare_slot(det, 0, batch43, 1) == refine::kErrVpp);
  assert(g_stub.if_memset_log.size() == 1 && g_stub.if_memset_log[0] == 0);
  g_stub.fail_csc_at = -1;
  g_stub.if_memset_log.clear();
  assert(cv_prepare_slot(det, 0, batch43, 1) == 0);
  assert(g_stub.if_memset_log.size() == 8);
  assert(g_stub.if_memset_log[0] == 1);
  for (size_t i = 1; i < g_stub.if_memset_log.size(); ++i)
    assert(g_stub.if_memset_log[i] == 0);
  g_stub.if_memset_log.clear();
  assert(cv_prepare_slot(det, 0, batch43, 1) == 0);
  for (int v : g_stub.if_memset_log) assert(v == 0);

  // Prepare slots 1 and 2 -> distinct scratch bm_image pointers.
  g_stub.scratch_ptrs.clear();
  assert(cv_prepare_slot(det, 0, batch1, 1) == 0);
  assert(cv_prepare_slot(det, 1, batch1, 1) == 0);
  assert(cv_prepare_slot(det, 2, batch1, 1) == 0);
  std::set<void*> distinct_scratch(g_stub.scratch_ptrs.begin(),
                                   g_stub.scratch_ptrs.end());
  assert(distinct_scratch.size() == 3);

  // Infer slots 0, 1, 2 -> distinct input device addresses.
  assert(cv_infer_slot(det, 0) == 0);
  assert(cv_infer_slot(det, 1) == 0);
  assert(cv_infer_slot(det, 2) == 0);
  std::set<uint64_t> distinct_inputs(g_stub.launch_input_addrs.begin(),
                                     g_stub.launch_input_addrs.end());
  assert(distinct_inputs.size() == 3);

  // Postprocess and read_slot on slot 2, batch_idx 3.
  float boxes[6]{};
  assert(cv_postprocess_slot(det, 2, 1, 0.5f, boxes) == 0);
  std::vector<unsigned char> rgb(3 * 640 * 640, 0xFF);
  assert(cv_read_slot(det, 2, 3, rgb.data()) == 0);
  assert(g_stub.last_d2s_addr == g_stub.launch_input_addrs[2]);
  assert(g_stub.last_d2s_offset == 3 * 3 * 640 * 640);
  assert(rgb[0] == 0);  // Input was zero-initialized at slot init!

  // Out-of-range slot rejected.
  assert(cv_prepare_slot(det, 3, batch1, 1) == refine::kErrInvalidArg);
  assert(cv_infer_slot(det, -1) == refine::kErrInvalidArg);
  assert(cv_postprocess_slot(det, 3, 1, 0.5f, boxes) == refine::kErrInvalidArg);
  assert(cv_read_slot(det, 3, 0, rgb.data()) == refine::kErrInvalidArg);

  // Clean close releases every map, bm_image, ION mem, bmrt, handle.
  cv_close(det);
  assert(g_stub.live_maps == 0 && g_stub.live_images == 0 &&
         g_stub.live_mems == 0 && g_stub.live_bmrt == 0 &&
         g_stub.live_handles == 0);

  // 4) Legacy single-slot API (cv_open / cv_run / cv_read) stays compatible.
  g_stub = StubState{};
  Detector* single = cv_open("m.bmodel", 1, 1, 0);
  assert(single != nullptr);
  assert(cv_run(single, batch1, 1, 0.5f, boxes) == 0);
  assert(cv_read(single, 0, rgb.data()) == 0);
  cv_close(single);
  assert(g_stub.live_maps == 0 && g_stub.live_images == 0 &&
         g_stub.live_mems == 0 && g_stub.live_bmrt == 0 &&
         g_stub.live_handles == 0);

  frame_free(f1080);
  frame_free(f43);
  return 0;
}
""")
    exe = tmp_path / "test_multislot"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wsign-compare",
            "-Werror",
            "-I",
            str(tmp_path),
            "-I",
            str(ROOT / "cpp"),
            "-o",
            str(exe),
            str(driver),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_config_cv_slots_defaults_and_validation(tmp_path):
    import json

    import config

    assert config.load("4b")["cv_slots"] == 3
    assert config.load("4b", batch=1)["cv_slots"] == 1
    assert config.load("9b")["cv_slots"] == 3
    assert config.load("9b", batch=1)["cv_slots"] == 1
    assert config.load("4b", cv_slots=1)["cv_slots"] == 1
    assert config.load("4b", cv_slots=4)["cv_slots"] == 4

    # Custom JSON with explicit cv_slots.
    preset = tmp_path / "slots.json"
    raw = json.loads(config.preset_path("4b").read_text())
    raw["cv_slots"] = 2
    preset.write_text(json.dumps(raw))
    assert config.load(path=preset)["cv_slots"] == 2
    assert config.load(path=preset, cv_slots=1)["cv_slots"] == 1

    base = config.load("4b")
    for bad in (0, -1, 5, True, False, 1.5, "3", None):
        with pytest.raises(ValueError, match="cv_slots"):
            config.validate("4b", dict(base, cv_slots=bad))


def test_native_detector_multislot_methods(monkeypatch):
    import config
    import native

    seen = {}

    class Device:
        def cv_open_slots(self, path, core, batch, dev_id, slots):
            seen["open"] = (core, batch, dev_id, slots)
            return 99

        def cv_prepare_slot(self, handle, slot_id, frames, n):
            seen["prepare"] = (handle, slot_id, n)
            return 0

        def cv_infer_slot(self, handle, slot_id):
            seen["infer"] = (handle, slot_id)
            return 0

        def cv_postprocess_slot(self, handle, slot_id, n, threshold, boxes):
            seen["post"] = (handle, slot_id, n, threshold)
            boxes[0] = [0.9, 2.0, 10.0, 20.0, 110.0, 120.0]
            return 0

        def cv_read_slot(self, handle, slot_id, batch_idx, planes):
            seen["read"] = (handle, slot_id, batch_idx, planes.shape)
            planes[:] = 0
            return 0

        def cv_close(self, handle):
            seen["close"] = handle

    monkeypatch.setattr(native, "library", Device)
    det = native.Detector(config.load("4b", dev_id=2, threshold=0.6, cv_slots=3), 1)
    assert det.slots == 3
    assert seen["open"] == (1, 8, 2, 3)
    det.prepare_slot(2, [101, 102])
    assert seen["prepare"] == (99, 2, 2)
    det.infer_slot(2)
    assert seen["infer"] == (99, 2)
    boxes = det.postprocess_slot(2, 2)
    assert seen["post"] == (99, 2, 2, pytest.approx(0.6))
    cand = det.read_slot(2, 0, boxes[0], 7, 15)
    assert seen["read"] == (99, 2, 0, (3, 640, 640))
    assert cand.label == "car" and cand.stream == 7 and cand.frame == 15
    det.close()
    assert seen["close"] == 99


def _run_cv_subprocess_with_fakes(monkeypatch, cfg, items, fake_lib, fake_det_cls):
    import multiprocessing as mp
    import queue
    import threading

    import pipeline

    monkeypatch.setattr(pipeline, "library", lambda: fake_lib)
    monkeypatch.setattr(pipeline, "_NATIVE_DETECTOR", fake_det_cls)
    stop_ev = threading.Event()
    ready_q = queue.Queue()
    view_q = queue.Queue(maxsize=16)
    cand_q = queue.Queue(maxsize=16)
    counters = (mp.Value("q", 0), mp.Value("q", 0))
    t = threading.Thread(
        target=pipeline._cv_subprocess,
        args=(cfg, 1, items, stop_ev, ready_q, view_q, cand_q, counters),
    )
    t.start()
    return t, stop_ev, ready_q, view_q, cand_q, counters


def test_cv_subprocess_async_3slot_overlap_and_early_frame_free(monkeypatch):
    import ctypes
    import threading

    import config
    from vision import Candidate

    lock = threading.Lock()
    state = {
        "next_frame": 0,
        "freed": set(),
        "allocated": set(),
        "sdk_init_tid": None,
        "sdk_close_tid": None,
        "infer_tids": [],
        "events": [],
        "in_infer": threading.Event(),
        "release_infer": threading.Event(),
        "overlapped": False,
        "early_free_ok": True,
        "slot_frames": {},
        "active_prepare_or_post": 0,
        "closed_while_active": False,
        "post_order": [],
    }

    class FakeLib:
        def source_open(self, path, fps):
            fps._obj.value = 1000.0
            return 1

        def source_next(self, reader, out):
            with lock:
                state["next_frame"] += 1
                fid = state["next_frame"]
                state["allocated"].add(fid)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = fid
            time.sleep(0.001)
            return 1

        def frame_free(self, handle):
            if handle:
                fid = handle.value if hasattr(handle, "value") else int(handle)
                with lock:
                    state["freed"].add(fid)

        def source_close(self, reader):
            pass

    class FakeDetector:
        def __init__(self, cfg, core):
            self.slots = cfg["cv_slots"]
            state["sdk_init_tid"] = threading.get_ident()

        def prepare_slot(self, slot_id, frames):
            with lock:
                state["active_prepare_or_post"] += 1
                state["slot_frames"][slot_id] = [
                    h.value if hasattr(h, "value") else int(h) for h in frames
                ]
                if state["in_infer"].is_set():
                    state["overlapped"] = True
                    state["release_infer"].set()
            try:
                time.sleep(0.002)
            finally:
                with lock:
                    state["active_prepare_or_post"] -= 1

        def infer_slot(self, slot_id):
            with lock:
                state["infer_tids"].append(threading.get_ident())
                fids = state["slot_frames"][slot_id]
                # Every borrowed Frame* MUST already be freed before infer_slot starts!
                if not all(fid in state["freed"] for fid in fids):
                    state["early_free_ok"] = False
            if len(state["infer_tids"]) == 1:
                state["in_infer"].set()
                state["release_infer"].wait(timeout=2.0)
                state["in_infer"].clear()

        def postprocess_slot(self, slot_id, n):
            with lock:
                state["active_prepare_or_post"] += 1
                state["post_order"].append(slot_id)
            try:
                out = np.zeros((n, 6), dtype=np.float32)
                out[0] = [0.9, 0.0, 10.0, 20.0, 100.0, 120.0]
                return out
            finally:
                with lock:
                    state["active_prepare_or_post"] -= 1

        def read_slot(self, slot_id, batch_idx, box, stream, frame):
            return Candidate(
                Image.new("RGB", (448, 448)), "person", (7, 14, 70, 84), stream, frame, 0.9
            )

        def close(self):
            with lock:
                state["sdk_close_tid"] = threading.get_ident()
                if state["active_prepare_or_post"] > 0:
                    state["closed_while_active"] = True

    cfg = config.load("4b", batch=8, cv_slots=3)
    items = [(i, f"rtsp://fake/{i}") for i in range(4)]
    t, stop_ev, ready_q, view_q, cand_q, counters = _run_cv_subprocess_with_fakes(
        monkeypatch, cfg, items, FakeLib(), FakeDetector
    )
    try:
        tag, val = ready_q.get(timeout=5)
        assert tag == "ready", val
        deadline = time.monotonic() + 5.0
        while (not state["overlapped"] or len(state["post_order"]) < 4) and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        stop_ev.set()
        t.join(timeout=5)
        assert not t.is_alive()

    assert state["overlapped"] is True
    assert state["early_free_ok"] is True
    assert state["sdk_init_tid"] is not None
    assert state["sdk_close_tid"] == state["sdk_init_tid"]
    assert all(tid == state["sdk_init_tid"] for tid in state["infer_tids"])
    assert state["closed_while_active"] is False
    # Strict FIFO rotation across slots 0, 1, 2, 0...
    assert state["post_order"][:4] == [0, 1, 2, 0]
    assert counters[1].value > 0
    assert state["freed"] == state["allocated"] and len(state["allocated"]) > 0


def test_cv_subprocess_single_slot_compat(monkeypatch):
    import ctypes
    import threading

    import config
    from vision import Candidate

    lock = threading.Lock()
    active_slot0 = [0]
    concurrent_violation = [False]
    next_id = [0]
    allocated = set()
    freed = set()
    completed = [0]

    class FakeLib:
        def source_open(self, path, fps):
            fps._obj.value = 500.0
            return 1

        def source_next(self, reader, out):
            with lock:
                next_id[0] += 1
                fid = next_id[0]
                allocated.add(fid)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = fid
            time.sleep(0.001)
            return 1

        def frame_free(self, handle):
            if handle:
                fid = handle.value if hasattr(handle, "value") else int(handle)
                with lock:
                    freed.add(fid)

        def source_close(self, reader):
            pass

    class FakeDetector:
        def __init__(self, cfg, core):
            assert cfg["cv_slots"] == 1
            self.slots = 1

        def _enter_slot(self, slot_id):
            assert slot_id == 0
            with lock:
                active_slot0[0] += 1
                if active_slot0[0] > 1:
                    concurrent_violation[0] = True

        def _exit_slot(self):
            with lock:
                active_slot0[0] -= 1

        def prepare_slot(self, slot_id, frames):
            self._enter_slot(slot_id)
            try:
                time.sleep(0.002)
            finally:
                self._exit_slot()

        def infer_slot(self, slot_id):
            self._enter_slot(slot_id)
            try:
                time.sleep(0.002)
            finally:
                self._exit_slot()

        def postprocess_slot(self, slot_id, n):
            self._enter_slot(slot_id)
            try:
                completed[0] += 1
                return np.zeros((n, 6), dtype=np.float32)
            finally:
                self._exit_slot()

        def read_slot(self, slot_id, batch_idx, box, stream, frame):
            return Candidate(Image.new("RGB", (448, 448)), "", (), stream, frame, 0.0)

        def close(self):
            pass

    cfg = config.load("4b", batch=1)
    assert cfg["cv_slots"] == 1
    t, stop_ev, ready_q, _, _, counters = _run_cv_subprocess_with_fakes(
        monkeypatch, cfg, [(0, "rtsp://fake/0")], FakeLib(), FakeDetector
    )
    try:
        assert ready_q.get(timeout=5)[0] == "ready"
        deadline = time.monotonic() + 3.0
        while completed[0] < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        stop_ev.set()
        t.join(timeout=5)
        assert not t.is_alive()

    assert completed[0] >= 3
    assert concurrent_violation[0] is False
    assert counters[1].value >= 3
    assert freed == allocated and len(allocated) > 0


@pytest.mark.parametrize("fail_stage", ["prepare", "infer", "postprocess", "decode"])
def test_cv_subprocess_stage_failure_no_deadlock_and_zero_leak(monkeypatch, fail_stage):
    import ctypes
    import threading

    import config
    from vision import Candidate

    lock = threading.Lock()
    next_id = [0]
    allocated = set()
    freed = set()
    closed = [False]

    class FakeLib:
        def source_open(self, path, fps):
            if fail_stage == "decode":
                raise RuntimeError("decode boom")
            fps._obj.value = 500.0
            return 1

        def source_next(self, reader, out):
            with lock:
                next_id[0] += 1
                fid = next_id[0]
                allocated.add(fid)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = fid
            time.sleep(0.001)
            return 1

        def frame_free(self, handle):
            if handle:
                fid = handle.value if hasattr(handle, "value") else int(handle)
                with lock:
                    freed.add(fid)

        def source_close(self, reader):
            pass

    class FakeDetector:
        def __init__(self, cfg, core):
            self.slots = cfg["cv_slots"]

        def prepare_slot(self, slot_id, frames):
            if fail_stage == "prepare":
                raise RuntimeError("prepare boom")

        def infer_slot(self, slot_id):
            if fail_stage == "infer":
                raise RuntimeError("infer boom")

        def postprocess_slot(self, slot_id, n):
            if fail_stage == "postprocess":
                raise RuntimeError("postprocess boom")
            return np.zeros((n, 6), dtype=np.float32)

        def read_slot(self, slot_id, batch_idx, box, stream, frame):
            return Candidate(Image.new("RGB", (448, 448)), "", (), stream, frame, 0.0)

        def close(self):
            closed[0] = True

    cfg = config.load("4b", batch=8, cv_slots=3)
    t, stop_ev, ready_q, _, _, _ = _run_cv_subprocess_with_fakes(
        monkeypatch, cfg, [(0, "rtsp://fake/0"), (1, "rtsp://fake/1")], FakeLib(), FakeDetector
    )
    messages = []
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            messages.append(ready_q.get(timeout=0.1))
            if messages[-1][0] == "error":
                break
        except Exception:
            if not t.is_alive():
                break
    t.join(timeout=5)
    assert not t.is_alive(), f"deadlocked on {fail_stage} failure"
    assert any(tag == "error" and f"{fail_stage} boom" in (val or "") for tag, val in messages)
    assert closed[0] is True
    assert freed == allocated
