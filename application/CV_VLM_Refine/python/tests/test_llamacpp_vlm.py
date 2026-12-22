# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Device-free unit tests for the CV84X6 llama.cpp VLM backend and duty sweep."""

import csv
import hashlib
import json
import os
import stat
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

OFFICIAL_RELEASE_URL = "https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0"
OFFICIAL_DEB_BIN = Path("/opt/sophon/cv84x6-llama-cpp/bin/llama-server")
OFFICIAL_DEB_LIB = Path("/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so")
OFFICIAL_LLAMA_DEB_SHA256 = (
    "296caeb090e7ad12a84812dec2ac1393b1105ebbdc628efb3f0c4d1ae1f43f26"
)
OFFICIAL_PLUGIN_DEB_SHA256 = (
    "19e9db00adee83f47bcd4098c11f03a7afb02a6abca0cfb7724773a9ece85e28"
)


def _make_candidates(count=4):
    from vision import Candidate

    labels = ["person", "car", "bus", "bicycle"]
    return [
        Candidate(
            Image.new("RGB", (448, 448), (20 * i, 40 * i, 60 * i)),
            labels[i % len(labels)],
            (10 + i, 20 + i, 200 + i, 220 + i),
            stream=i,
            frame=i + 1,
            score=0.9,
        )
        for i in range(count)
    ]


def test_deb_defaults_auto_discovery_stripped_env_and_llama_cache(
    tmp_path, monkeypatch
):
    import config
    import llamacpp_vlm

    # Temporary bundled third_party/.so directory must be completely removed.
    assert not (ROOT / "third_party/cv84x6_gguf_jit").exists()
    assert llamacpp_vlm.DEFAULT_SERVER_BIN == OFFICIAL_DEB_BIN
    assert llamacpp_vlm.DEFAULT_BACKEND_LIB == OFFICIAL_DEB_LIB
    assert llamacpp_vlm.DEFAULT_LLAMA_CACHE == Path("/data/llama-data")

    # Simulate official .deb installation under tmp_path.
    deb_bin = tmp_path / "opt/bin/llama-server"
    deb_lib = tmp_path / "opt/lib/libggml-cv84x6.so"
    deb_bin.parent.mkdir(parents=True)
    deb_lib.parent.mkdir(parents=True)
    deb_bin.write_text("#!/bin/sh\nexit 0\n")
    deb_bin.chmod(0o755)
    deb_lib.write_bytes(b"deb-plugin")
    monkeypatch.setattr(llamacpp_vlm, "DEFAULT_SERVER_BIN", deb_bin)
    monkeypatch.setattr(llamacpp_vlm, "DEFAULT_BACKEND_LIB", deb_lib)
    monkeypatch.setattr(llamacpp_vlm.shutil, "which", lambda _name: None)

    for key in (
        "LLAMACPP_SERVER_BIN",
        "LLAMACPP_BIN_DIR",
        "LLAMACPP_LIB_DIR",
        "LLAMACPP_BACKEND_LIB",
        "GGML_BACKEND_PATH",
        "LD_LIBRARY_PATH",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1) Stripped environment falls back to .deb paths and exports GGML_BACKEND_PATH
    #    without force-injecting LD_LIBRARY_PATH ($ORIGIN RUNPATH self-contained).
    assert llamacpp_vlm.resolve_server_binary() == deb_bin.resolve()
    assert llamacpp_vlm.resolve_backend_lib() == deb_lib.resolve()
    deb_env = llamacpp_vlm.build_server_env(
        vlm_cores=[0],
        cv_cores=[1, 2, 3],
        backend_lib=deb_lib,
        base_env={},
    )
    assert deb_env["GGML_BACKEND_PATH"] == str(deb_lib.resolve())
    assert "LD_LIBRARY_PATH" not in deb_env

    # 2) Backend plugin priority: LLAMACPP_BACKEND_LIB > JSON explicit > GGML_BACKEND_PATH > .deb.
    env_so = tmp_path / "env_ggml.so"
    env_so.write_bytes(b"env-so")
    monkeypatch.setenv("GGML_BACKEND_PATH", str(env_so))
    assert llamacpp_vlm.resolve_backend_lib() == env_so.resolve()

    json_so = tmp_path / "json_ggml.so"
    json_so.write_bytes(b"json-so")
    assert llamacpp_vlm.resolve_backend_lib(str(json_so)) == json_so.resolve()

    override_so = tmp_path / "override_ggml.so"
    override_so.write_bytes(b"override-so")
    monkeypatch.setenv("LLAMACPP_BACKEND_LIB", str(override_so))
    assert llamacpp_vlm.resolve_backend_lib(str(json_so)) == override_so.resolve()

    # 3) Server binary priority: LLAMACPP_SERVER_BIN > LLAMACPP_BIN_DIR > PATH > .deb.
    path_bin = tmp_path / "path_bin/llama-server"
    path_bin.parent.mkdir()
    path_bin.write_text("#!/bin/sh\nexit 0\n")
    path_bin.chmod(0o755)
    monkeypatch.setattr(llamacpp_vlm.shutil, "which", lambda _name: str(path_bin))
    assert llamacpp_vlm.resolve_server_binary() == path_bin.resolve()

    custom_dir = tmp_path / "custom_bin"
    custom_dir.mkdir()
    dir_bin = custom_dir / "llama-server"
    dir_bin.write_text("#!/bin/sh\nexit 0\n")
    dir_bin.chmod(0o755)
    monkeypatch.setenv("LLAMACPP_BIN_DIR", str(custom_dir))
    assert llamacpp_vlm.resolve_server_binary() == dir_bin.resolve()

    explicit_bin = tmp_path / "explicit-server"
    explicit_bin.write_text("#!/bin/sh\nexit 0\n")
    explicit_bin.chmod(0o755)
    monkeypatch.setenv("LLAMACPP_SERVER_BIN", str(explicit_bin))
    assert llamacpp_vlm.resolve_server_binary() == explicit_bin.resolve()

    # 4) Missing .deb gives clear install error pointing to v1.0.0 release.
    for key in (
        "LLAMACPP_SERVER_BIN",
        "LLAMACPP_BIN_DIR",
        "LLAMACPP_BACKEND_LIB",
        "GGML_BACKEND_PATH",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(llamacpp_vlm.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        llamacpp_vlm, "DEFAULT_SERVER_BIN", tmp_path / "missing/llama-server"
    )
    monkeypatch.setattr(
        llamacpp_vlm, "DEFAULT_BACKEND_LIB", tmp_path / "missing/libggml-cv84x6.so"
    )
    with pytest.raises(FileNotFoundError, match=r"cv84x6-gguf-jit/releases/tag/v1\.0\.0"):
        llamacpp_vlm.resolve_server_binary()
    with pytest.raises(FileNotFoundError, match=r"cv84x6-gguf-jit/releases/tag/v1\.0\.0"):
        llamacpp_vlm.resolve_backend_lib()

    # 5) GGUF fallback discovery via LLAMA_CACHE (/data/llama-data).
    cache_dir = tmp_path / "llama-data"
    cache_dir.mkdir()
    cached_m = cache_dir / "Qwen3.5-4B-Q4_K_M.gguf"
    cached_mm = cache_dir / "Qwen3.5-4B-mmproj-BF16.gguf"
    cached_m.write_bytes(b"MODEL")
    cached_mm.write_bytes(b"MMPROJ")
    monkeypatch.setenv("LLAMA_CACHE", str(cache_dir))

    cfg_cached = config.load("4b")
    assert Path(cfg_cached["model"]).resolve() == cached_m.resolve()
    assert Path(cfg_cached["mmproj"]).resolve() == cached_mm.resolve()
    assert (
        llamacpp_vlm.resolve_gguf_path(
            tmp_path / "missing/Qwen3.5-4B-Q4_K_M.gguf", must_exist=True
        )
        == cached_m.resolve()
    )
    with pytest.raises(FileNotFoundError, match="LLAMA_CACHE"):
        llamacpp_vlm.resolve_gguf_path(
            tmp_path / "missing/nonexistent.gguf", must_exist=True
        )

    # 6) cpp/runtime.h probes /proc/bmtpu{dev_id}/kernel_info before /proc/bmtpu/kernel_info.
    runtime_h = (ROOT / "cpp/runtime.h").read_text(encoding="utf-8")
    idx_dev = runtime_h.index("/proc/bmtpu")
    assert '"/proc/bmtpu" + std::to_string(dev_id) + "/kernel_info"' in runtime_h
    assert '"/proc/bmtpu/kernel_info"' in runtime_h[idx_dev:]


@pytest.mark.parametrize(
    "mode,vlm_cores,cv_cores,model_name,mmproj_name",
    [
        (
            "4b",
            [0],
            [1, 2, 3],
            "Qwen3.5-4B-Q4_K_M.gguf",
            "Qwen3.5-4B-mmproj-BF16.gguf",
        ),
        (
            "9b",
            [0, 1],
            [2, 3],
            "Qwen3.5-9B-Q4_K_M.gguf",
            "Qwen3.5-9B-mmproj-BF16.gguf",
        ),
    ],
)
def test_llamacpp_presets_and_validation(
    mode, vlm_cores, cv_cores, model_name, mmproj_name, tmp_path
):
    import config

    cfg = config.load(mode)
    assert cfg["mode"] == mode
    assert cfg["vlm_backend"] == "llamacpp"
    assert cfg["vlm_cores"] == vlm_cores
    assert cfg["cv_cores"] == cv_cores
    assert cfg["model"].endswith(model_name)
    assert cfg["mmproj"].endswith(mmproj_name)
    assert not (ROOT / f"configs/cv84x6_{mode}_{config.MODES[mode]}_llamacpp.json").exists()
    assert cfg["llamacpp"]["transport"] == "direct"
    assert cfg["llamacpp"]["prefill_mode"] == "2b"
    assert cfg["llamacpp"]["decode_mode"] == "d3"
    assert cfg["llamacpp"]["restore_mode"] == "device"
    assert cfg["llamacpp"]["vit_threads"] == 8
    assert cfg["llamacpp"]["mtmd_warmup"] is False
    assert cfg["llamacpp"]["ctx_size"] == 2048
    assert cfg["llamacpp"]["batch_size"] == 2048
    assert cfg["llamacpp"]["ubatch_size"] == 2048
    assert cfg["llamacpp"]["cache_ram"] == 0
    assert cfg["llamacpp"]["reasoning"] == "off"
    assert cfg["llamacpp"]["backend_lib"] == ""
    assert cfg["llamacpp"]["verdict_format"] == "prefill_compact_json"
    assert cfg["llamacpp"]["early_stop"] is True
    assert cfg["llamacpp"]["image_format"] == "jpeg"
    assert cfg["llamacpp"]["jpeg_quality"] == 98
    for allowed_fmt in ("prefill_compact_json", "compact_json", "compact_chars", "json"):
        config.validate(
            mode, dict(cfg, llamacpp=dict(cfg["llamacpp"], verdict_format=allowed_fmt))
        )

    # Legacy bmodel VLM config must be rejected with a clear llama.cpp migration message.
    legacy = json.loads(config.preset_path(mode).read_text())
    legacy["vlm_backend"] = "bmodel"
    legacy_path = tmp_path / f"legacy_{mode}.json"
    legacy_path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="llama\\.cpp"):
        config.load(path=legacy_path)

    # Bad backend or llamacpp sub-fields must raise ValueError.
    with pytest.raises(ValueError, match="vlm_backend"):
        config.validate(mode, dict(cfg, vlm_backend="unknown"))
    for bad_lcfg in (
        {"ctx_size": 0},
        {"batch_size": -1},
        {"ubatch_size": True},
        {"cache_ram": -1},
        {"port": 70000},
        {"startup_timeout_s": 0},
        {"max_retries": -1},
        {"backend_sampling": True},
        {"extra_args": ["--backend-sampling"]},
        {"extra_args": ["--image-min-tokens", "1024"]},
        "not_a_dict",
    ):
        with pytest.raises(ValueError):
            config.validate(mode, dict(cfg, llamacpp=bad_lcfg))

    # Missing mmproj must fail at load().
    broken = json.loads(config.preset_path(mode).read_text())
    del broken["mmproj"]
    broken_path = tmp_path / "broken.json"
    broken_path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="mmproj"):
        config.load(path=broken_path)


def test_core_list_conflict_detection(monkeypatch):
    import config
    import llamacpp_vlm

    assert llamacpp_vlm.validate_cores([0], cv_cores=[1, 2, 3], width=1) == [0]
    assert llamacpp_vlm.validate_cores("0,1", cv_cores="2,3", width=2) == [0, 1]

    for bad_vlm, bad_cv, width in [
        ([0], [0, 1, 2], 1),
        ([0, 1], [1, 2], 2),
        ([0, 2], [1, 3], 2),
        ([1, 1], [2, 3], 2),
        ([4], [1, 2, 3], 1),
        ([], [1, 2, 3], None),
        ([0, 1], [2, 3], 1),
    ]:
        with pytest.raises(ValueError):
            llamacpp_vlm.validate_cores(bad_vlm, cv_cores=bad_cv, width=width)

    # Conflicting CV84X6_CORE_LIST env var must be rejected before launching server.
    cfg4 = config.load("4b")
    monkeypatch.setenv("CV84X6_CORE_LIST", "1")
    with pytest.raises(ValueError, match="overlaps"):
        llamacpp_vlm.LlamaCppVLM(cfg4, base_url="http://127.0.0.1:1")

    monkeypatch.setenv("CV84X6_CORE_LIST", "0,1")
    with pytest.raises(ValueError, match="conflicts"):
        llamacpp_vlm.LlamaCppVLM(cfg4, base_url="http://127.0.0.1:1")


def test_frozen_cli_env_grammar_and_messages(tmp_path, monkeypatch):
    import llamacpp_vlm
    from vision import GROUP_PROMPT

    # Frozen CLI flags (and explicit prohibition of --image-min-tokens).
    cmd = llamacpp_vlm.build_server_command(
        server_bin="/opt/bin/llama-server",
        model_path="/models/Qwen3.5-4B-Q4_K_M.gguf",
        mmproj_path="/models/Qwen3.5-4B-mmproj-BF16.gguf",
        port=18080,
    )
    assert cmd == [
        "/opt/bin/llama-server",
        "-m",
        "/models/Qwen3.5-4B-Q4_K_M.gguf",
        "--mmproj",
        "/models/Qwen3.5-4B-mmproj-BF16.gguf",
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        "2048",
        "-b",
        "2048",
        "-ub",
        "2048",
        "-np",
        "1",
        "--cache-ram",
        "0",
        "--reasoning",
        "off",
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
    ]
    assert "--image-min-tokens" not in cmd
    assert "--backend-sampling" not in cmd

    with pytest.raises(ValueError, match="image-min-tokens"):
        llamacpp_vlm.build_server_command(
            server_bin="/opt/bin/llama-server",
            model_path="m.gguf",
            mmproj_path="mm.gguf",
            port=18080,
            extra_args=["--image-min-tokens", "1024"],
        )
    for bad_bs in (["--backend-sampling"], "--backend-sampling"):
        with pytest.raises(ValueError, match="backend-sampling"):
            llamacpp_vlm.build_server_command(
                server_bin="/opt/bin/llama-server",
                model_path="m.gguf",
                mmproj_path="mm.gguf",
                port=18080,
                extra_args=bad_bs,
            )

    # CPU pinning + nice wrapper.
    pinned = llamacpp_vlm.build_server_command(
        server_bin="/opt/bin/llama-server",
        model_path="m.gguf",
        mmproj_path="mm.gguf",
        port=18080,
        cpu_cores=[6, 7],
        nice=5,
    )
    assert pinned[:5] == ["nice", "-n", "5", "taskset", "-c"]
    assert pinned[5] == "6,7"

    # Environment variable export and LLAMACPP_BACKEND_LIB override.
    custom_so = tmp_path / "custom_lib" / "libggml-cv84x6.so"
    custom_so.parent.mkdir(parents=True)
    custom_so.write_bytes(b"fake-so")
    monkeypatch.setenv("LLAMACPP_BACKEND_LIB", str(custom_so))
    assert llamacpp_vlm.resolve_backend_lib() == custom_so.resolve()

    bin_dir = tmp_path / "bin"
    lib_dir = tmp_path / "lib"
    bin_dir.mkdir()
    lib_dir.mkdir()
    env = llamacpp_vlm.build_server_env(
        vlm_cores=[0, 1],
        cv_cores=[2, 3],
        backend_lib=custom_so,
        bin_dir=bin_dir,
        lib_dir=lib_dir,
        base_env={"LD_LIBRARY_PATH": "/existing/lib"},
    )
    assert env["GGML_BACKEND_PATH"] == str(custom_so.resolve())
    assert env["CV84X6_CORE_LIST"] == "0,1"
    assert env["CV84X6_GGML_STATS"] == "1"
    assert env["CV84X6_GGML_PROFILE"] == "1"
    ld_parts = env["LD_LIBRARY_PATH"].split(":")
    assert str(bin_dir.resolve()) in ld_parts
    assert str(lib_dir.resolve()) in ld_parts
    assert str(custom_so.parent.resolve()) in ld_parts
    assert "/existing/lib" in ld_parts
    assert "/opt/sophon/libsophon-current/lib" in ld_parts

    # Default prefill_compact_json continuation GBNF, plus explicit json & compact_json.
    g4 = llamacpp_vlm.build_verdict_grammar(4)
    assert g4 == (
        'root ::= val "\\",\\"" val "\\",\\"" val "\\",\\"" val "\\"]"\n'
        'val ::= "是" | "否"\n'
    )
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","否","是","否',
        4,
        verdict_format="prefill_compact_json",
        finish_reason="length",
        early_stop=True,
    ) == ["是", "否", "是", "否"]
    g4_json = llamacpp_vlm.build_verdict_grammar(4, "json")
    assert g4_json.count('"," " "?') == 3
    assert '"\\"是\\"" | "\\"否\\""' in g4_json
    assert llamacpp_vlm.parse_verdict_answers(
        '["是", "否", "是", "否"]', 4, verdict_format="json"
    ) == ["是", "否", "是", "否"]
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","否"]', 2, verdict_format="json"
    ) == ["是", "否"]
    g4_compact = llamacpp_vlm.build_verdict_grammar(4, "compact_json")
    assert '"," " "?' not in g4_compact
    assert g4_compact.count(' "," ') == 3
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","否","是","否"]', 4, verdict_format="compact_json"
    ) == ["是", "否", "是", "否"]

    # Default prefill_compact_json messages: system + user + assistant prefill '["'.
    items = _make_candidates(4)
    messages = llamacpp_vlm.build_group_messages(items)
    assert len(messages) == 3
    assert messages[0] == {"role": "system", "content": GROUP_PROMPT}
    assert messages[1]["role"] == "user"
    assert messages[2] == {"role": "assistant", "content": '["'}
    content = messages[1]["content"]
    assert len(content) == 8
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "图片1的指定类别：person，框坐标[10,20,200,220]。" in content[1]["text"]

    payload = llamacpp_vlm.build_request_payload(
        messages,
        model_name="Qwen3.5-4B-Q4_K_M.gguf",
        max_tokens=7,
        grammar=g4,
        verdict_format="prefill_compact_json",
    )
    assert payload["temperature"] == 0.0
    assert payload["top_k"] == 1
    assert payload["cache_prompt"] is True
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["grammar"] == g4
    assert payload["add_generation_prompt"] is False
    assert payload["continue_final_message"] is True
    assert payload["logit_bias"] == [
        [487, False],
        [1, False],
        [11, False],
        [328, False],
        [3709, False],
    ]

    # Legacy json mode keeps 2 messages (system + user) with zero logit_bias/prefill leakage.
    json_messages = llamacpp_vlm.build_group_messages(items, verdict_format="json")
    assert len(json_messages) == 2
    assert json_messages[0] == {"role": "system", "content": GROUP_PROMPT}
    json_payload = llamacpp_vlm.build_request_payload(
        json_messages,
        model_name="Qwen3.5-4B-Q4_K_M.gguf",
        grammar=g4_json,
        verdict_format="json",
    )
    assert "logit_bias" not in json_payload
    assert "add_generation_prompt" not in json_payload
    assert "continue_final_message" not in json_payload


def test_honest_timings_and_profile_parsing():
    import llamacpp_vlm

    # Without explicit vit_ms, never fabricate residual vit_ms.
    t = llamacpp_vlm.extract_timings(
        {
            "cache_n": 98,
            "prompt_n": 923,
            "prompt_ms": 2898.2,
            "predicted_n": 13,
            "predicted_ms": 805.2,
        },
        elapsed_ms=3794.6,
    )
    assert t["prompt_plus_vit_ms"] == pytest.approx(2898.2)
    assert t["decode_ms"] == pytest.approx(805.2)
    assert t["http_overhead_ms"] == pytest.approx(3794.6 - 2898.2 - 805.2)
    assert t["vit_ms"] is None
    assert t["vit_ms_source"] == "bundled_in_prompt_ms"
    assert t["cache_n"] == 98
    assert t["tokens"] == 1021

    # Shutdown diagnostics parser (including Stage 35 v1.0.0 bias_topk_rows / bias_mapped_rows tail fields).
    lines = [
        "unrelated server line",
        "[cv84x6-ggml-stats] graphs=237 llm_fused=201 vit_fused=36 fallback=0 bias_topk_rows=14 bias_mapped_rows=6",
        "[cv84x6-prof-vit] calls=24 | total_ms: plan=120.0 pre=60.0 npu=5520.0 post=120.0",
        "[cv84x6-prof-pp] calls=6 | avg_us: pre=100.5 npu=1800000.0 | get_logits=42.5",
        "[cv84x6-prof-dec] calls=72 | avg_us: pre=50.0 npu=63130.0 | get_logits=15.0",
    ]
    summary = llamacpp_vlm.parse_cv84x6_profile_lines(lines)
    assert summary["fallback_total"] == 0
    assert summary["llm_fused_total"] == 201
    assert summary["vit_fused_total"] == 36
    assert summary["graphs_total"] == 237
    assert summary["bias_topk_rows_total"] == 14
    assert summary["bias_mapped_rows_total"] == 6
    assert summary["stats_records"][0]["bias_topk_rows"] == 14
    assert summary["stats_records"][0]["bias_mapped_rows"] == 6
    assert summary["vit_calls"] == 24
    assert summary["vit_per_group_ms"] == pytest.approx((60.0 + 5520.0 + 120.0) / 6.0)
    assert summary["prof_pp"]["calls"] == 6
    assert summary["prof_pp"]["get_logits_us"] == pytest.approx(42.5)
    assert summary["prof_dec"]["avg_us"]["npu"] == pytest.approx(63130.0)


def test_mock_http_server_e2e_retry_timeout_and_malformed():
    import config
    import llamacpp_vlm

    state = {"calls": 0, "mode": "retry_once", "payloads": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            state["payloads"].append(payload)
            state["calls"] += 1
            mode = state["mode"]
            if mode == "retry_once" and state["calls"] == 1:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"busy")
                return
            if mode == "timeout":
                time.sleep(0.5)
                self.send_response(200)
                self.end_headers()
                return
            if mode == "bad_request":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"bad payload")
                return
            content = '["是","否","是","否"]'
            finish = "stop"
            if mode == "malformed":
                content = "not-json"
            elif mode == "no_eos":
                content = '["是","否","是'
                finish = "length"
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": content},
                            "finish_reason": finish,
                        }
                    ],
                    "usage": {"prompt_tokens": 1021, "completion_tokens": 13},
                    "timings": {
                        "cache_n": 98,
                        "prompt_n": 923,
                        "prompt_ms": 20.0,
                        "predicted_n": 13,
                        "predicted_ms": 10.0,
                    },
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = config.load("4b")
        cfg["llamacpp"].update(
            request_timeout_s=0.15, max_retries=1, retry_backoff_s=0.01
        )
        vlm = llamacpp_vlm.LlamaCppVLM(cfg, base_url=f"http://127.0.0.1:{port}")
        try:
            items = _make_candidates(4)
            # Transient 503 succeeds on retry.
            answers, timing = vlm.predict(items)
            assert answers == ["是", "否", "是", "否"]
            assert timing["request_attempts"] == 2
            assert timing["cache_n"] == 98
            assert timing["prompt_plus_vit_ms"] == pytest.approx(20.0)
            assert timing["decode_ms"] == pytest.approx(10.0)
            assert timing["vit_ms"] is None
            assert state["payloads"][-1]["messages"][0]["role"] == "system"
            assert state["payloads"][-1]["messages"][-1] == {
                "role": "assistant",
                "content": '["',
            }
            assert state["payloads"][-1]["max_tokens"] == 7
            assert state["payloads"][-1]["add_generation_prompt"] is False
            assert state["payloads"][-1]["continue_final_message"] is True
            assert state["payloads"][-1]["logit_bias"] == [
                [487, False],
                [1, False],
                [11, False],
                [328, False],
                [3709, False],
            ]
            assert state["payloads"][-1]["grammar"] == llamacpp_vlm.build_verdict_grammar(
                4, "prefill_compact_json"
            )

            # Malformed JSON & truncated output raise ValueError.
            state["mode"] = "malformed"
            with pytest.raises(ValueError):
                vlm.predict(items)
            state["mode"] = "no_eos"
            with pytest.raises(ValueError):
                vlm.predict(items)

            # Non-retryable 400 fails immediately without retrying.
            state["mode"] = "bad_request"
            before = state["calls"]
            with pytest.raises(RuntimeError, match="HTTP 400"):
                vlm.predict(items)
            assert state["calls"] == before + 1

            # Request timeout raises TimeoutError.
            state["mode"] = "timeout"
            with pytest.raises(TimeoutError):
                vlm.predict(items)
        finally:
            vlm.close()
    finally:
        server.shutdown()
        server.server_close()


def test_subprocess_lifecycle_stats_dump_and_sigkill_fallback(tmp_path, monkeypatch):
    import config
    import llamacpp_vlm

    # Fake llama-server script that serves /health & /v1/chat/completions,
    # prints [cv84x6-*] diagnostics on SIGTERM, or ignores SIGTERM when asked.
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, os, signal, sys, time
            from http.server import BaseHTTPRequestHandler, HTTPServer

            args = sys.argv[1:]
            port = int(args[args.index("--port") + 1])
            ignore_term = os.environ.get("FAKE_IGNORE_TERM") == "1"
            fallback_n = int(os.environ.get("FAKE_FALLBACK", "0"))

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass
                def do_GET(self):
                    body = b'{{"status":"ok"}}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    self.rfile.read(n)
                    body = json.dumps({{
                        "choices": [{{"message": {{"content": '["是","是","否","是"]'}}, "finish_reason": "stop"}}],
                        "usage": {{"prompt_tokens": 1021, "completion_tokens": 13}},
                        "timings": {{"cache_n": 98, "prompt_n": 923, "prompt_ms": 15.0, "predicted_n": 13, "predicted_ms": 5.0}},
                    }}, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = HTTPServer(("127.0.0.1", port), H)
            running = True
            def on_term(*_):
                global running
                if ignore_term:
                    return
                running = False
            signal.signal(signal.SIGTERM, on_term)
            srv.timeout = 0.05
            while running:
                srv.handle_request()
            print(f"[cv84x6-ggml-stats] graphs=40 llm_fused=36 vit_fused=4 fallback={{fallback_n}} bias_topk_rows=0 bias_mapped_rows=0", flush=True)
            print("[cv84x6-prof-vit] calls=4 | total_ms: plan=10.0 pre=5.0 npu=100.0 post=5.0", flush=True)
            """
        ),
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    fake_deb_so = tmp_path / "opt/lib/libggml-cv84x6.so"
    fake_deb_so.parent.mkdir(parents=True)
    fake_deb_so.write_bytes(b"deb-so")
    monkeypatch.setattr(llamacpp_vlm, "DEFAULT_BACKEND_LIB", fake_deb_so)
    for key in (
        "LLAMACPP_BACKEND_LIB",
        "GGML_BACKEND_PATH",
        "LLAMACPP_BIN_DIR",
        "LLAMACPP_LIB_DIR",
        "LLAMACPP_SERVER_BIN",
        "LD_LIBRARY_PATH",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1) Normal SIGTERM -> drain logs -> parse [cv84x6-*] -> atomic JSON dump.
    profile_out = tmp_path / "profile.json"
    cfg = config.load("4b")
    cfg["llamacpp"].update(
        transport="server",
        server_bin=str(fake_bin),
        startup_timeout_s=10,
        stop_timeout_s=5,
        profile_out=str(profile_out),
    )
    monkeypatch.delenv("CV84X6_CORE_LIST", raising=False)
    vlm = llamacpp_vlm.LlamaCppVLM(cfg, require_zero_fallback=True)
    answers, timing = vlm.predict(_make_candidates(4))
    assert answers == ["是", "是", "否", "是"]
    assert timing["cache_n"] == 98
    assert timing["transport"] == "server"
    assert vlm.server_env["CV84X6_CORE_LIST"] == "0"
    assert vlm.server_env["GGML_BACKEND_PATH"] == str(fake_deb_so.resolve())
    assert "LD_LIBRARY_PATH" not in vlm.server_env
    vlm.close()
    assert vlm.profile_summary["fallback_total"] == 0
    assert vlm.profile_summary["vit_per_group_ms"] == pytest.approx(110.0)
    dumped = json.loads(profile_out.read_text(encoding="utf-8"))
    assert dumped["fallback_total"] == 0 and dumped["vlm_cores"] == [0]

    # 2) Non-zero fallback fails require_zero_fallback gate on close().
    monkeypatch.setenv("FAKE_FALLBACK", "3")
    vlm_fb = llamacpp_vlm.LlamaCppVLM(cfg, require_zero_fallback=True)
    with pytest.raises(RuntimeError, match="fallback_total=3"):
        vlm_fb.close()
    monkeypatch.delenv("FAKE_FALLBACK", raising=False)

    # 3) Hung subprocess ignoring SIGTERM is reaped cleanly via SIGKILL.
    monkeypatch.setenv("FAKE_IGNORE_TERM", "1")
    cfg_kill = config.load("4b")
    cfg_kill["llamacpp"].update(
        transport="server",
        server_bin=str(fake_bin),
        startup_timeout_s=10,
        stop_timeout_s=0.2,
    )
    vlm_kill = llamacpp_vlm.LlamaCppVLM(cfg_kill)
    pid = vlm_kill._proc.pid
    vlm_kill.close()
    assert vlm_kill._proc is None
    # Verify child is fully reaped (no zombie / live process).
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    monkeypatch.delenv("FAKE_IGNORE_TERM", raising=False)

    # 4) LLAMACPP_SERVER_BIN env var takes precedence over JSON server_bin.
    cfg_env = config.load("4b")
    cfg_env["llamacpp"].update(
        transport="server",
        server_bin=str(tmp_path / "nonexistent-llama-server"),
        startup_timeout_s=10,
        stop_timeout_s=5,
    )
    monkeypatch.setenv("LLAMACPP_SERVER_BIN", str(fake_bin))
    vlm_env = llamacpp_vlm.LlamaCppVLM(cfg_env)
    try:
        assert vlm_env.server_bin == fake_bin.resolve()
        assert vlm_env.server_cmd[0] == str(fake_bin.resolve())
    finally:
        vlm_env.close()


def test_pipeline_and_webui_llamacpp_switch_and_teardown(monkeypatch):
    import config
    import main
    import pipeline
    import webui

    events = []

    class FakeLlamaVLM:
        def __init__(self, cfg, *, cpu_cores=None, nice=0):
            self.cfg = cfg
            self.profile_summary = {"fallback_total": 0, "vlm_cores": cfg["vlm_cores"]}
            events.append(("start", cfg["mode"], cfg["vlm_backend"], cfg["vlm_cores"]))

        def predict(self, items):
            return ["是"] * len(items), {
                "vlm_backend": "llamacpp",
                "prompt_plus_vit_ms": 10.0,
                "decode_ms": 5.0,
                "http_overhead_ms": 1.0,
            }

        def close(self):
            events.append(("close", self.cfg["mode"]))

    class FakeDetector:
        def __init__(self, cfg, core):
            self.core = core

        def detect(self, frames):
            return [[0]] * len(frames)

        def read(self, slot, box, stream, frame):
            from vision import Candidate

            return Candidate(
                Image.new("RGB", (448, 448)), "", (), stream, frame, 0.0
            )

        def close(self):
            pass

    class FakeDevice:
        def source_open(self, path, fps):
            return 1

        def source_next(self, reader, frame):
            time.sleep(0.02)
            return 1

        def frame_free(self, frame):
            pass

        def source_close(self, reader):
            pass

    monkeypatch.setattr(pipeline, "LlamaCppVLM", FakeLlamaVLM)
    monkeypatch.setattr(pipeline, "Detector", FakeDetector)
    monkeypatch.setattr(pipeline, "library", FakeDevice)
    monkeypatch.setattr(main.signal, "signal", lambda *_: None)

    real_create_app = webui.create_app

    def fake_app_factory(manager):
        client = real_create_app(manager).test_client()

        def run(**kwargs):
            st4 = client.get("/api/status").json
            assert st4["mode"] == "4b" and st4["vlm_backend"] == "llamacpp"
            r9 = client.post("/api/mode", json={"mode": "9b"})
            assert r9.status_code == 200
            assert r9.json == {"mode": "9b", "vlm_backend": "llamacpp"}
            st9 = client.get("/api/status").json
            assert st9["mode"] == "9b" and st9["vlm_backend"] == "llamacpp"
            r4 = client.post("/api/mode", json={"mode": "4b"})
            assert r4.status_code == 200

        return SimpleNamespace(run=run)

    monkeypatch.setattr(webui, "create_app", fake_app_factory)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--mode",
            "4b",
            "web",
            "--input",
            "stream.mp4",
        ],
    )
    main.main()
    # Every switch must close the previous llama-server BEFORE starting the next.
    assert events == [
        ("start", "4b", "llamacpp", [0]),
        ("close", "4b"),
        ("start", "9b", "llamacpp", [0, 1]),
        ("close", "9b"),
        ("start", "4b", "llamacpp", [0]),
        ("close", "4b"),
    ]


def test_duty_pacer_zero_duty_and_benchmark_jitter(tmp_path, monkeypatch):
    import benchmark
    import config
    import pipeline

    # 1) CPU list parser.
    assert benchmark.parse_cpu_list("0-3,6-7") == [0, 1, 2, 3, 6, 7]
    with pytest.raises(ValueError):
        benchmark.parse_cpu_list("3-1")
    with pytest.raises(ValueError):
        benchmark.parse_cpu_list("0,0")

    # 2) DutyPacer 50% duty + CV guard.
    now = [100.0]
    sleeps = []

    def fake_clock():
        return now[0]

    def fake_sleep(dt):
        sleeps.append(dt)
        now[0] += dt

    pacer = benchmark.DutyPacer(
        50.0,
        guard_fps=150.0,
        guard_sleep_ms=50.0,
        fps_fn=lambda: 120.0,
        clock=fake_clock,
        wait_fn=fake_sleep,
    )
    # Active for 2.0 s at 50% duty -> 2.0 s duty sleep + 0.05 s guard sleep.
    now[0] = 102.0
    slept = pacer.wait(100.0, 102.0)
    assert slept == pytest.approx(2.05)
    assert pacer.guard_hits == 1

    # 100% duty without guard -> zero sleep.
    pacer100 = benchmark.DutyPacer(100.0, clock=fake_clock, wait_fn=fake_sleep)
    assert pacer100.wait(105.0, 107.0) == 0.0

    # 3) 0% duty in Pipeline never creates VLM (CV-only mode).
    vlm_created = []
    monkeypatch.setattr(
        pipeline,
        "LlamaCppVLM",
        lambda *a, **kw: vlm_created.append(1),
    )

    class StubDetector:
        def __init__(self, cfg, core):
            pass

        def detect(self, frames):
            return [[0]] * len(frames)

        def close(self):
            pass

    class StubDevice:
        def source_open(self, path, fps):
            return 1

        def source_next(self, reader, frame):
            time.sleep(0.02)
            return 1

        def frame_free(self, frame):
            pass

        def source_close(self, reader):
            pass

    monkeypatch.setattr(pipeline, "Detector", StubDetector)
    monkeypatch.setattr(pipeline, "library", StubDevice)
    run0 = pipeline.Pipeline(
        "4b",
        ["video.mp4"],
        cfg=config.load("4b"),
        vlm_duty_pct=0.0,
    )
    try:
        run0.start()
        assert vlm_created == []
        assert run0.snapshot()["vlm_duty_pct"] == 0.0
    finally:
        run0.close()

    # 4) Segmented active/idle CV FPS + jitter stats in summarize().
    rows = [
        {"cv_fps": 200.0, "decode_fps": 1000.0, "t_start": 10.0, "t_end": 11.0},
        {"cv_fps": 220.0, "decode_fps": 1000.0, "t_start": 11.0, "t_end": 12.0},
        {"cv_fps": 300.0, "decode_fps": 1000.0, "t_start": 12.0, "t_end": 13.0},
        {"cv_fps": 320.0, "decode_fps": 1000.0, "t_start": 13.0, "t_end": 14.0},
    ]
    groups = [{"start": 10.0, "end": 12.0, "count": 4}]
    summary = benchmark.summarize(rows, groups, 10.0, 14.0)
    assert summary["vlm_active_seconds"] == pytest.approx(2.0)
    assert summary["vlm_duty_actual_pct"] == pytest.approx(50.0)
    assert summary["cv_active"]["count"] == 2
    assert summary["cv_active"]["mean"] == pytest.approx(210.0)
    assert summary["cv_idle"]["count"] == 2
    assert summary["cv_idle"]["mean"] == pytest.approx(310.0)
    assert summary["cv_jitter"]["p50"] == pytest.approx(260.0)
    assert summary["cv_jitter"]["std"] > 0
    assert summary["cv_jitter"]["cv_pct"] > 0

    # 5) record() writes vlm_active column and duty metadata.
    class FakeRun:
        def __init__(self):
            self.lock = threading.Lock()
            self.stop = threading.Event()
            self.groups = []
            self.vlm_active_intervals = []
            self.vlm_active = False
            self.vlm_duty_pct = 0.0
            self.vlm_cv_guard_fps = 150.0
            self.vlm_cv_guard_sleep_ms = 50.0
            self.guard_hits = 0
            self.pace_sleep_ms = 0.0
            self.cv_cpu_cores = [0, 1, 2, 3, 4, 5]
            self.vlm_cpu_cores = [6, 7]
            self.vlm_nice = 5
            self.sources = ["stream"]
            self.cfg = {"mode": "4b", "vlm_backend": "llamacpp"}

        def counters(self):
            now_t = time.monotonic()
            return now_t, now_t * 25, now_t * 10

    out = benchmark.record(FakeRun(), 1, 0, tmp_path)
    assert out["vlm_backend"] == "llamacpp"
    assert out["vlm_duty_target_pct"] == 0.0
    assert out["vlm_duty_actual_pct"] == 0.0
    assert out["cv_idle"]["count"] == 1
    assert out["cv_active"]["count"] == 0
    with (tmp_path / "metrics.csv").open() as fp:
        csv_rows = list(csv.DictReader(fp))
    assert len(csv_rows) == 1 and csv_rows[0]["vlm_active"] == "0"


def test_scripts_run_duty_sweep_and_download_llamacpp(tmp_path):
    run_sh = ROOT / "scripts/run.sh"
    sweep_sh = ROOT / "scripts/run_llamacpp_duty_sweep.sh"
    dl_sh = ROOT / "scripts/download.sh"

    # Syntax checks and zero leftover third_party references.
    for sh in (run_sh, sweep_sh, dl_sh):
        assert subprocess.run(["bash", "-n", sh], check=False).returncode == 0
        assert "third_party/cv84x6_gguf_jit" not in sh.read_text(encoding="utf-8")

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "LLAMACPP_BACKEND_LIB",
            "GGML_BACKEND_PATH",
            "LLAMACPP_VPSS_WORK_MASK",
            "LLAMA_CACHE",
        )
    }

    # run.sh --dry-run runs llama.cpp direct by default and falls back to official .deb plugin path.
    out = subprocess.check_output(
        [
            "bash",
            str(run_sh),
            "--dry-run",
            "--mode",
            "4b",
            "group",
            "datasets/1plus3_4b/manifest.json",
        ],
        env=clean_env,
        text=True,
    )
    assert "backend=llamacpp" in out
    assert "LLAMACPP_TRANSPORT=direct" in out
    assert "GGML_BACKEND_PATH=/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so" in out
    assert "CV84X6_GGML_STATS=1" in out
    assert "CV84X6_GGML_PROFILE=1" in out

    # run.sh preserves caller-provided GGML_BACKEND_PATH when LLAMACPP_BACKEND_LIB is unset.
    out_env_ggml = subprocess.check_output(
        [
            "bash",
            str(run_sh),
            "--dry-run",
            "--mode",
            "4b",
            "group",
            "datasets/1plus3_4b/manifest.json",
        ],
        env=dict(clean_env, GGML_BACKEND_PATH="/custom/libggml-cv84x6.so"),
        text=True,
    )
    assert "GGML_BACKEND_PATH=/custom/libggml-cv84x6.so" in out_env_ggml

    # run.sh works with unified --config JSON.
    out_auto = subprocess.check_output(
        [
            "bash",
            str(run_sh),
            "--dry-run",
            "--config",
            str(ROOT / "configs/cv84x6_9b_2plus2.json"),
            "group",
            "datasets/2plus2_9b/manifest.json",
        ],
        env=clean_env,
        text=True,
    )
    assert "backend=llamacpp" in out_auto
    assert "GGML_BACKEND_PATH=/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so" in out_auto

    # Removed --backend flag fails cleanly with exit code 2.
    for flag in (["--backend", "bmodel"], ["--backend=llamacpp"]):
        res = subprocess.run(
            ["bash", str(run_sh), "--dry-run", *flag, "--mode", "4b", "group", "m.json"],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2
        assert "llama.cpp" in res.stderr

    # run_llamacpp_duty_sweep.sh --help, --dry-run, and dual VPSS work_mask compatibility.
    sweep_src = sweep_sh.read_text(encoding="utf-8")
    assert "/sys/module/soph_vpss/parameters/work_mask" in sweep_src
    assert "/sys/module/cv186x_vpss/parameters/work_mask" in sweep_src

    help_out = subprocess.check_output(
        ["bash", str(sweep_sh), "--help"], stderr=subprocess.STDOUT, text=True
    )
    assert "Usage: run_llamacpp_duty_sweep.sh" in help_out
    assert "8706" in help_out and "LLAMACPP_VPSS_WORK_MASK" in help_out

    for profile, vlm_cores, cv_cores in [
        ("4b", "0", "1,2,3"),
        ("9b", "0,1", "2,3"),
    ]:
        dry = subprocess.check_output(
            ["bash", str(sweep_sh), "--profile", profile, "--dry-run"],
            env=clean_env,
            text=True,
        )
        lines = dry.strip().splitlines()
        # 1 quality + 1 peak (360s) + 11 duty (0..100) + 6 mitigation A/B = 19 lines.
        assert len(lines) == 19
        assert f"vlm_cores={vlm_cores} cv_cores={cv_cores} work_mask=8706" in dry
        assert "backend_lib=/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so" in dry
        assert "--backend" not in dry
        assert f"cv84x6_{profile}_" in dry and "_llamacpp.json" not in dry
        assert "seconds=360 duty=100" in dry
        for pct in range(0, 101, 10):
            assert f"name={profile}_duty_{pct}pct" in dry

        # LLAMACPP_VPSS_WORK_MASK env override takes effect for both 4b and 9b.
        dry_override = subprocess.check_output(
            ["bash", str(sweep_sh), "--profile", profile, "--dry-run"],
            env=dict(clean_env, LLAMACPP_VPSS_WORK_MASK="4095"),
            text=True,
        )
        assert f"vlm_cores={vlm_cores} cv_cores={cv_cores} work_mask=4095" in dry_override

    # download.sh llamacpp (read-only, zero network) checks .deb + LLAMA_CACHE weights
    # and prints official v1.0.0 release install command.
    fake_cache = tmp_path / "llama-data"
    fake_cache.mkdir()
    (fake_cache / "Qwen3.5-4B-Q4_K_M.gguf").write_bytes(b"MODEL")
    dl_out = subprocess.check_output(
        ["bash", str(dl_sh), "llamacpp"],
        env=dict(clean_env, LLAMA_CACHE=str(fake_cache)),
        text=True,
    )
    assert OFFICIAL_RELEASE_URL in dl_out
    assert "--install-deb" in dl_out
    assert "Qwen3.5-4B-Q4_K_M.gguf" in dl_out
    assert str(fake_cache / "Qwen3.5-4B-Q4_K_M.gguf") in dl_out
    assert "Qwen3.5-9B-Q4_K_M.gguf" in dl_out

    dl_src = dl_sh.read_text(encoding="utf-8")
    assert OFFICIAL_LLAMA_DEB_SHA256 in dl_src
    assert OFFICIAL_PLUGIN_DEB_SHA256 in dl_src
    assert "SHA256SUMS" in dl_src
    assert "apt-get install -y" in dl_src


def test_cli_group_and_benchmark_llamacpp(tmp_path, monkeypatch, capsys):
    import main
    import pipeline

    # 1) main.py --mode 4b group <manifest>
    img_path = tmp_path / "f1.png"
    Image.new("RGB", (448, 448), "blue").save(img_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "vlm448_marked_png": "f1.png",
                        "label": "person",
                        "vlm_xyxy_448x448": [10, 20, 100, 200],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    class StubGroupVLM:
        def __init__(self, cfg):
            assert cfg["vlm_backend"] == "llamacpp"
            assert cfg["mode"] == "4b"
            self.profile_summary = None

        def predict(self, items):
            assert len(items) == 1
            return ["是"], {
                "vlm_backend": "llamacpp",
                "prompt_plus_vit_ms": 12.5,
                "decode_ms": 4.5,
                "http_overhead_ms": 1.0,
                "vit_ms": None,
            }

        def close(self):
            self.profile_summary = {"fallback_total": 0, "vit_per_group_ms": 9.0}

    monkeypatch.setattr(main, "LlamaCppVLM", StubGroupVLM)
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--mode", "4b", "group", str(manifest)],
    )
    main.main()
    group_out = json.loads(capsys.readouterr().out)
    assert group_out["answers"] == ["是"]
    assert group_out["vlm_backend"] == "llamacpp"
    assert group_out["vlm_profile"]["fallback_total"] == 0

    # 2) main.py --mode 9b benchmark --vlm-duty-pct 50 + CPU pinning
    captured = {}

    def fake_record(run, seconds, warmup, out_dir):
        captured["cfg"] = run.cfg
        captured["duty"] = run.vlm_duty_pct
        captured["guard_fps"] = run.vlm_cv_guard_fps
        captured["cv_cpus"] = run.cv_cpu_cores
        captured["vlm_cpus"] = run.vlm_cpu_cores
        captured["vlm_nice"] = run.vlm_nice
        return {"cv_fps": 250.0, "vlm_duty_target_pct": run.vlm_duty_pct}

    monkeypatch.setattr(pipeline, "library", lambda: None)
    monkeypatch.setattr(pipeline.Pipeline, "start", lambda self: None)
    monkeypatch.setattr(main, "record", fake_record)
    monkeypatch.setattr(main.signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--mode",
            "9b",
            "benchmark",
            "--input",
            "a.mp4",
            "--vlm-duty-pct",
            "50",
            "--vlm-cv-guard-fps",
            "110",
            "--cv-cpu-cores",
            "0-5",
            "--vlm-cpu-cores",
            "6-7",
            "--vlm-nice",
            "5",
        ],
    )
    main.main()
    assert captured["cfg"]["vlm_backend"] == "llamacpp"
    assert captured["cfg"]["mode"] == "9b"
    assert captured["duty"] == 50.0
    assert captured["guard_fps"] == 110.0
    assert captured["cv_cpus"] == [0, 1, 2, 3, 4, 5]
    assert captured["vlm_cpus"] == [6, 7]
    assert captured["vlm_nice"] == 5

    # Invalid duty percentage and removed --backend flag must fail argparse.
    for bad_argv in (
        [
            "main.py",
            "benchmark",
            "--input",
            "a.mp4",
            "--vlm-duty-pct",
            "120",
        ],
        [
            "main.py",
            "--backend",
            "bmodel",
            "--mode",
            "4b",
            "group",
            str(manifest),
        ],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc_info:
            main.parse_args()
        assert exc_info.value.code == 2


def test_vlm_opt_a_verdict_formats_grammars_early_stop_and_strict_parser():
    import config
    import llamacpp_vlm
    import main
    from vision import GROUP_PROMPT

    # 1) Default preset & validation for verdict_format / early_stop / image_format / jpeg_quality.
    assert llamacpp_vlm.VERDICT_FORMATS == (
        "prefill_compact_json",
        "compact_json",
        "compact_chars",
        "json",
    )
    assert llamacpp_vlm.DEFAULT_VERDICT_FORMAT == "prefill_compact_json"
    assert llamacpp_vlm.DEFAULT_IMAGE_FORMAT == "jpeg"
    assert llamacpp_vlm.DEFAULT_JPEG_QUALITY == 98
    assert llamacpp_vlm.PREFILL_COMPACT_JSON_LOGIT_BIAS == [
        [487, False],
        [1, False],
        [11, False],
        [328, False],
        [3709, False],
    ]
    cfg = config.load("4b")
    assert cfg["llamacpp"]["verdict_format"] == "prefill_compact_json"
    assert cfg["llamacpp"]["early_stop"] is True
    assert cfg["llamacpp"]["image_format"] == "jpeg"
    assert cfg["llamacpp"]["jpeg_quality"] == 98

    # Hot-switch inheritance preserves verdict_format and early_stop (both True and False).
    cfg9_target = config.load("9b")
    cfg4_override = config.load("4b")
    cfg4_override["llamacpp"]["verdict_format"] = "prefill_compact_json"
    cfg4_override["llamacpp"]["early_stop"] = False
    inherited = main._inherit_llamacpp_runtime(cfg4_override, cfg9_target)
    assert inherited["llamacpp"]["verdict_format"] == "prefill_compact_json"
    assert inherited["llamacpp"]["early_stop"] is False

    for bad_lcfg in (
        {"verdict_format": "xml"},
        {"early_stop": "yes"},
        {"image_format": "webp"},
        {"jpeg_quality": 0},
        {"jpeg_quality": 101},
        {"jpeg_quality": True},
    ):
        with pytest.raises(ValueError):
            config.validate("4b", dict(cfg, llamacpp=bad_lcfg))

    # 2) prefill_compact_json GBNF (default): continuation grammar starting at first val for count=1..4.
    expected_prefill_grammars = {
        1: 'root ::= val "\\"]"\nval ::= "是" | "否"\n',
        2: 'root ::= val "\\",\\"" val "\\"]"\nval ::= "是" | "否"\n',
        3: 'root ::= val "\\",\\"" val "\\",\\"" val "\\"]"\nval ::= "是" | "否"\n',
        4: 'root ::= val "\\",\\"" val "\\",\\"" val "\\",\\"" val "\\"]"\nval ::= "是" | "否"\n',
    }
    for count, expected_g in expected_prefill_grammars.items():
        assert llamacpp_vlm.build_verdict_grammar(count) == expected_g
        assert (
            llamacpp_vlm.build_verdict_grammar(count, "prefill_compact_json")
            == expected_g
        )

    # 3) json GBNF (explicit fallback): space-tolerant separator preserved, zero change to GROUP_PROMPT.
    g_json = llamacpp_vlm.build_verdict_grammar(4, "json")
    assert g_json.count('"," " "?') == 3
    assert '"\\"是\\"" | "\\"否\\""' in g_json

    # 4) compact_json GBNF (explicit opt-in): strict no-space grammar.
    g_compact = llamacpp_vlm.build_verdict_grammar(4, "compact_json")
    assert '"," " "?' not in g_compact
    assert g_compact.count(' "," ') == 3
    assert '"\\"是\\"" | "\\"否\\""' in g_compact

    # 5) compact_chars GBNF (explicit opt-in): minimal N-char grammar + dedicated prompt leaving GROUP_PROMPT intact.
    g_chars = llamacpp_vlm.build_verdict_grammar(4, "compact_chars")
    assert g_chars == 'root ::= item item item item\nitem ::= "是" | "否"\n'
    g_chars2 = llamacpp_vlm.build_verdict_grammar(2, "compact_chars")
    assert g_chars2 == 'root ::= item item\nitem ::= "是" | "否"\n'
    assert llamacpp_vlm.COMPACT_CHARS_GROUP_PROMPT != GROUP_PROMPT
    assert "JSON" in GROUP_PROMPT

    with pytest.raises(ValueError, match="verdict_format"):
        llamacpp_vlm.build_verdict_grammar(4, "invalid")

    # 6) Strict prefill_compact_json parsing for count=1..4: echoed and non-echoed server responses.
    sample_seq = ["是", "否", "是", "否"]
    for count in (1, 2, 3, 4):
        expected = sample_seq[:count]
        joined = '","'.join(expected)
        # Echoed prefix variants
        assert (
            llamacpp_vlm.parse_verdict_answers(
                f'["{joined}',
                count,
                verdict_format="prefill_compact_json",
                finish_reason="length",
                early_stop=True,
            )
            == expected
        )
        assert (
            llamacpp_vlm.parse_verdict_answers(
                f'["{joined}"',
                count,
                verdict_format="prefill_compact_json",
                finish_reason="length",
                early_stop=True,
            )
            == expected
        )
        assert (
            llamacpp_vlm.parse_verdict_answers(
                f'["{joined}',
                count,
                eos=False,
                verdict_format="prefill_compact_json",
                finish_reason=None,
                early_stop=True,
            )
            == expected
        )
        assert (
            llamacpp_vlm.parse_verdict_answers(
                f'["{joined}"]',
                count,
                verdict_format="prefill_compact_json",
                finish_reason="stop",
                early_stop=False,
            )
            == expected
        )
        # Non-echoed prefix variants (future server without prefill echo)
        assert (
            llamacpp_vlm.parse_verdict_answers(
                joined,
                count,
                verdict_format="prefill_compact_json",
                finish_reason="length",
                early_stop=True,
            )
            == expected
        )
        assert (
            llamacpp_vlm.parse_verdict_answers(
                f'{joined}"',
                count,
                verdict_format="prefill_compact_json",
                finish_reason="length",
                early_stop=True,
            )
            == expected
        )
        assert (
            llamacpp_vlm.parse_verdict_answers(
                f'{joined}"]',
                count,
                verdict_format="prefill_compact_json",
                finish_reason="stop",
                early_stop=False,
            )
            == expected
        )

    # Rejects every illegal output in prefill_compact_json (zero false positives).
    for bad_raw, fr, es in [
        ("", "length", True),
        ('["是","是","否","否', "stop", True),
        ('是","是","否","否', "stop", True),
        ('["是","是","否","否', "length", False),
        ('是","是","否","否', "length", False),
        ('["是","是","否","否"]', "length", False),
        ('是","是","否","否"]', "length", False),
        ('["是","是","否', "length", True),
        ('是","是","否', "length", True),
        ('["是","是","否",', "length", True),
        ('["是", "是", "否", "否"]', "stop", True),
        ('是", "是", "否", "否"]', "stop", True),
        ('["是","是","否","X', "length", True),
        ('是","是","否","X', "length", True),
        ('["是","是","否","否"]', "content_filter", True),
        ('["["是","是","否","否"]', "stop", True),
        ('"是","是","否","否"]', "stop", True),
    ]:
        with pytest.raises(ValueError):
            llamacpp_vlm.parse_verdict_answers(
                bad_raw,
                4,
                verdict_format="prefill_compact_json",
                finish_reason=fr,
                early_stop=es,
            )

    # compact_json must NOT accept non-echoed missing '["' prefix.
    with pytest.raises(ValueError):
        llamacpp_vlm.parse_verdict_answers(
            '是","是","否","否',
            4,
            verdict_format="compact_json",
            finish_reason="length",
            early_stop=True,
        )

    # 7) Strict parsing & early-stop verification across legacy/opt-in formats (zero false positives).
    # compact_json: full closed + early-stop at 2*N (missing '"]' or ']') with finish_reason="length".
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","是","否","否"]', 4, verdict_format="compact_json", finish_reason="stop"
    ) == ["是", "是", "否", "否"]
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","是","否","否',
        4,
        verdict_format="compact_json",
        finish_reason="length",
        early_stop=True,
    ) == ["是", "是", "否", "否"]
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","是","否","否"',
        4,
        verdict_format="compact_json",
        finish_reason="length",
        early_stop=True,
    ) == ["是", "是", "否", "否"]
    assert llamacpp_vlm.parse_verdict_answers(
        '["是","否',
        2,
        verdict_format="compact_json",
        finish_reason="length",
        early_stop=True,
    ) == ["是", "否"]
    # Rejects premature stop on unclosed prefix, truncated <N slots, spaces, bad finish_reason, or early_stop=False.
    for bad_raw, fr, es in [
        ('["是","是","否","否', "stop", True),
        ('["是","是","否","否', "length", False),
        ('["是","是","否', "length", True),
        ('["是","是","否",', "length", True),
        ('["是", "是", "否", "否"]', "stop", True),
        ('["是","是","否","否"]', "content_filter", True),
        ('["是","是","否","否"]', "length", False),
    ]:
        with pytest.raises(ValueError):
            llamacpp_vlm.parse_verdict_answers(
                bad_raw, 4, verdict_format="compact_json", finish_reason=fr, early_stop=es
            )

    # compact_chars: exact N chars of 是/否, accepts stop or length when early_stop=True.
    assert llamacpp_vlm.parse_verdict_answers(
        "是是否否", 4, verdict_format="compact_chars", finish_reason="stop", early_stop=True
    ) == ["是", "是", "否", "否"]
    assert llamacpp_vlm.parse_verdict_answers(
        "是是是是", 4, verdict_format="compact_chars", finish_reason="length", early_stop=True
    ) == ["是", "是", "是", "是"]
    for bad_raw, fr in [
        ("是是否", "length"),
        ("是是否否是", "stop"),
        ("是 是 否 否", "stop"),
        ('["是","是","否","否"]', "stop"),
        ("是是否X", "stop"),
        ("是是否否", "content_filter"),
    ]:
        with pytest.raises(ValueError):
            llamacpp_vlm.parse_verdict_answers(
                bad_raw, 4, verdict_format="compact_chars", finish_reason=fr, early_stop=True
            )

    # json legacy mode: accepts spaced & compact JSON on stop only, rejects length / unclosed.
    assert llamacpp_vlm.parse_verdict_answers(
        '["是", "否", "是", "否"]', 4, verdict_format="json", finish_reason="stop"
    ) == ["是", "否", "是", "否"]
    with pytest.raises(ValueError):
        llamacpp_vlm.parse_verdict_answers(
            '["是","否","是","否', 4, verdict_format="json", finish_reason="length", early_stop=True
        )


def test_vlm_opt_a_image_encoding_bmp_jpeg_png_and_mime():
    import base64
    import io

    import llamacpp_vlm
    import numpy as np

    # _detect_image_mime recognizes BM -> image/bmp, PNG, JPEG.
    assert llamacpp_vlm._detect_image_mime(b"BM\x00\x00") == "image/bmp"
    assert llamacpp_vlm._detect_image_mime(b"\x89PNG\r\n\x1a\nrest") == "image/png"
    assert llamacpp_vlm._detect_image_mime(b"\xff\xd8\xffrest") == "image/jpeg"

    img = Image.new("RGB", (448, 448), (12, 34, 56))
    # Default is high-quality JPEG (q=98).
    default_jpg_url = llamacpp_vlm.encode_image_data_url(img)
    assert default_jpg_url.startswith("data:image/jpeg;base64,")
    default_jpg_bytes = base64.b64decode(default_jpg_url.split(",", 1)[1])
    assert default_jpg_bytes.startswith(b"\xff\xd8\xff")
    assert llamacpp_vlm._detect_image_mime(default_jpg_bytes) == "image/jpeg"

    # Explicit lossless BMP (pixel-identical round-trip).
    bmp_url = llamacpp_vlm.encode_image_data_url(img, image_format="bmp")
    assert bmp_url.startswith("data:image/bmp;base64,")
    bmp_bytes = base64.b64decode(bmp_url.split(",", 1)[1])
    assert bmp_bytes.startswith(b"BM")
    assert llamacpp_vlm._detect_image_mime(bmp_bytes) == "image/bmp"
    decoded_bmp = Image.open(io.BytesIO(bmp_bytes)).convert("RGB")
    np.testing.assert_array_equal(np.asarray(decoded_bmp), np.asarray(img))

    # JPEG with explicit quality.
    jpg_url = llamacpp_vlm.encode_image_data_url(img, image_format="jpeg", jpeg_quality=98)
    assert jpg_url == default_jpg_url
    jpg_q95_url = llamacpp_vlm.encode_image_data_url(img, image_format="jpeg", jpeg_quality=95)
    assert jpg_q95_url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(jpg_q95_url.split(",", 1)[1]).startswith(b"\xff\xd8\xff")

    # PNG compat mode.
    png_url = llamacpp_vlm.encode_image_data_url(img, image_format="png")
    assert png_url.startswith("data:image/png;base64,")
    png_bytes = base64.b64decode(png_url.split(",", 1)[1])
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # raw bytes passthrough.
    raw_url = llamacpp_vlm.encode_image_data_url(bmp_bytes, image_format="raw")
    assert raw_url == bmp_url

    with pytest.raises(ValueError, match="image_format"):
        llamacpp_vlm.encode_image_data_url(img, image_format="tiff")
    with pytest.raises(ValueError, match="jpeg_quality"):
        llamacpp_vlm.encode_image_data_url(img, image_format="jpeg", jpeg_quality=0)


def test_vlm_opt_a_http_ab_modes_and_payload_contract(monkeypatch):
    import config
    import llamacpp_vlm
    from vision import GROUP_PROMPT

    seen = []
    mode_resp = {"content": '["是","是","否","否', "finish": "length"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append(payload)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": mode_resp["content"]},
                            "finish_reason": mode_resp["finish"],
                        }
                    ],
                    "usage": {"prompt_tokens": 1021, "completion_tokens": 8},
                    "timings": {
                        "cache_n": 98,
                        "prompt_n": 923,
                        "prompt_ms": 20.0,
                        "predicted_n": 8,
                        "predicted_ms": 6.0,
                    },
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        items = _make_candidates(4)
        # 1) Default: prefill_compact_json + early_stop=True + jpeg q98 across count=1..4
        #    (covering both echoed and non-echoed server responses).
        cfg1 = config.load("4b")
        vlm1 = llamacpp_vlm.LlamaCppVLM(cfg1, base_url=f"http://127.0.0.1:{port}")
        try:
            assert vlm1.verdict_format == "prefill_compact_json"
            assert vlm1.early_stop is True
            assert vlm1.jpeg_quality == 98
            sample_ans = ["是", "否", "是", "否"]
            for count in (1, 2, 3, 4):
                joined = '","'.join(sample_ans[:count])
                mode_resp.update(content=f'["{joined}', finish="length")
                ans, timing = vlm1.predict(items[:count])
                assert ans == sample_ans[:count]
                assert timing["verdict_format"] == "prefill_compact_json"
                assert timing["image_format"] == "jpeg"
                assert timing["early_stopped"] is True
                req = seen[-1]
                assert req["max_tokens"] == 2 * count - 1
                assert len(req["messages"]) == 3
                assert req["messages"][0] == {"role": "system", "content": GROUP_PROMPT}
                assert req["messages"][1]["content"][0]["image_url"]["url"].startswith(
                    "data:image/jpeg;base64,"
                )
                assert req["messages"][2] == {"role": "assistant", "content": '["'}
                assert req["add_generation_prompt"] is False
                assert req["continue_final_message"] is True
                assert req["logit_bias"] == [
                    [487, False],
                    [1, False],
                    [11, False],
                    [328, False],
                    [3709, False],
                ]
                assert req["grammar"] == llamacpp_vlm.build_verdict_grammar(
                    count, "prefill_compact_json"
                )

            # Non-echoed prefill response also parses cleanly.
            mode_resp.update(content='是","否","是","否', finish="length")
            ans_no_echo, timing_ne = vlm1.predict(items)
            assert ans_no_echo == ["是", "否", "是", "否"]
            assert timing_ne["early_stopped"] is True
        finally:
            vlm1.close()

        # 1b) prefill_compact_json with early_stop=False uses full max_tokens and rejects length.
        monkeypatch.setenv("LLAMACPP_EARLY_STOP", "0")
        cfg_no_es = config.load("4b")
        vlm_no_es = llamacpp_vlm.LlamaCppVLM(
            cfg_no_es, base_url=f"http://127.0.0.1:{port}"
        )
        try:
            assert vlm_no_es.verdict_format == "prefill_compact_json"
            assert vlm_no_es.early_stop is False
            mode_resp.update(content='["是","否","是","否"]', finish="stop")
            ans, timing = vlm_no_es.predict(items)
            assert ans == ["是", "否", "是", "否"]
            assert timing["early_stopped"] is False
            assert seen[-1]["max_tokens"] == 32
            mode_resp.update(content='["是","否","是","否', finish="length")
            with pytest.raises(ValueError):
                vlm_no_es.predict(items)
        finally:
            vlm_no_es.close()
        monkeypatch.delenv("LLAMACPP_EARLY_STOP", raising=False)

        # 2) Explicit compact_json + bmp via env override defaults early_stop=True, no logit_bias/prefill.
        mode_resp.update(content='["是","是","否","否', finish="length")
        monkeypatch.setenv("LLAMACPP_VERDICT_FORMAT", "compact_json")
        monkeypatch.setenv("LLAMACPP_IMAGE_FORMAT", "bmp")
        monkeypatch.delenv("LLAMACPP_EARLY_STOP", raising=False)
        cfg_cj = config.load("4b")
        vlm_cj = llamacpp_vlm.LlamaCppVLM(cfg_cj, base_url=f"http://127.0.0.1:{port}")
        try:
            ans, timing = vlm_cj.predict(items)
            assert ans == ["是", "是", "否", "否"]
            assert vlm_cj.early_stop is True
            assert timing["verdict_format"] == "compact_json"
            assert timing["image_format"] == "bmp"
            assert timing["early_stopped"] is True
            req = seen[-1]
            assert req["max_tokens"] == 8
            assert len(req["messages"]) == 2
            assert req["messages"][0] == {"role": "system", "content": GROUP_PROMPT}
            assert req["messages"][1]["content"][0]["image_url"]["url"].startswith(
                "data:image/bmp;base64,"
            )
            assert '"," " "?' not in req["grammar"]
            assert "logit_bias" not in req
            assert "add_generation_prompt" not in req
            assert "continue_final_message" not in req
        finally:
            vlm_cj.close()

        # 3) Explicit compact_chars + jpeg via env override defaults early_stop=True, no logit_bias/prefill.
        mode_resp.update(content="是是否否", finish="stop")
        monkeypatch.setenv("LLAMACPP_VERDICT_FORMAT", "compact_chars")
        monkeypatch.setenv("LLAMACPP_IMAGE_FORMAT", "jpeg")
        monkeypatch.setenv("LLAMACPP_JPEG_QUALITY", "92")
        cfg2 = config.load("4b")
        vlm2 = llamacpp_vlm.LlamaCppVLM(cfg2, base_url=f"http://127.0.0.1:{port}")
        try:
            ans, timing = vlm2.predict(items)
            assert ans == ["是", "是", "否", "否"]
            assert vlm2.early_stop is True
            assert vlm2.jpeg_quality == 92
            assert timing["verdict_format"] == "compact_chars"
            assert timing["image_format"] == "jpeg"
            req = seen[-1]
            assert req["max_tokens"] == 4
            assert len(req["messages"]) == 2
            assert req["messages"][0]["content"] == llamacpp_vlm.COMPACT_CHARS_GROUP_PROMPT
            assert req["messages"][1]["content"][0]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
            assert req["grammar"] == 'root ::= item item item item\nitem ::= "是" | "否"\n'
            assert "logit_bias" not in req
            assert "add_generation_prompt" not in req
            assert "continue_final_message" not in req
        finally:
            vlm2.close()

        # 4) Explicit json + png compat mode, no logit_bias/prefill.
        mode_resp.update(content='["否", "是", "否", "是"]', finish="stop")
        monkeypatch.setenv("LLAMACPP_VERDICT_FORMAT", "json")
        monkeypatch.setenv("LLAMACPP_IMAGE_FORMAT", "png")
        cfg3 = config.load("4b")
        vlm3 = llamacpp_vlm.LlamaCppVLM(cfg3, base_url=f"http://127.0.0.1:{port}")
        try:
            ans, timing = vlm3.predict(items)
            assert ans == ["否", "是", "否", "是"]
            assert vlm3.early_stop is False
            assert timing["verdict_format"] == "json"
            assert timing["image_format"] == "png"
            req = seen[-1]
            assert req["max_tokens"] == 32
            assert len(req["messages"]) == 2
            assert '"," " "?' in req["grammar"]
            assert req["messages"][1]["content"][0]["image_url"]["url"].startswith(
                "data:image/png;base64,"
            )
            assert "logit_bias" not in req
            assert "add_generation_prompt" not in req
            assert "continue_final_message" not in req
        finally:
            vlm3.close()
    finally:
        server.shutdown()
        server.server_close()


def _build_direct_cpp_and_mocks(tmp_path):
    """Compile real cpp/vlm_llamacpp.cpp (-Wall -Wextra -Werror) + mock .so libs on host."""
    import struct as _struct

    src_dir = tmp_path / "mock_src"
    lib_dir = tmp_path / "mock_lib"
    src_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    # Compile production cpp/vlm_llamacpp.cpp standalone with -Wall -Wextra -Werror.
    direct_so = tmp_path / "libvlm_llamacpp_test.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(ROOT / "cpp/vlm_llamacpp.cpp"),
            "-ldl",
            "-o",
            str(direct_so),
        ],
        check=True,
    )

    # Create synthetic GGUF file holding quantized token_embd.weight rows:
    # 256 tokens x n_embd=8 int8 values (dequantized by mock to_float: float(b) * 0.25f)
    # preceded by a 64-byte header offset.
    n_embd = 8
    n_vocab = 256
    data_offset = 64
    model_file = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    buf = bytearray(data_offset + n_vocab * n_embd)
    for tok in range(n_vocab):
        for dim in range(n_embd):
            buf[data_offset + tok * n_embd + dim] = (tok * 3 + dim * 7) & 0x7F
    model_file.write_bytes(bytes(buf))

    mmproj_file = tmp_path / "Qwen3.5-4B-mmproj-BF16.gguf"
    mmproj_file.write_bytes(b"MOCK-MMPROJ")

    abi_inc = str(ROOT / "cpp")

    # 1) libggml-base.so.1.3.0
    ggml_base_cpp = src_dir / "mock_ggml_base.cpp"
    ggml_base_cpp.write_text(
        textwrap.dedent(
            """\
            #include <cstdint>
            #include <cstring>
            #include "llamacpp_direct_abi.h"

            struct gguf_context { int64_t ne[4]; };

            static void mock_dequant_q8(const void* x, float* y, int64_t k) {
              const auto* src = static_cast<const uint8_t*>(x);
              for (int64_t i = 0; i < k; ++i) {
                y[i] = static_cast<float>(src[i]) * 0.25f;
              }
            }

            static const ggml_type_traits kTraitsQ8 = {
                "mock_q8", 1, 1, 1, true, mock_dequant_q8, nullptr
            };
            static const ggml_type_traits kTraitsF32 = {
                "f32", 1, 1, 4, false, nullptr, nullptr
            };

            extern "C" {
            const struct ggml_type_traits* ggml_get_type_traits(enum ggml_type t) {
              return (t == GGML_TYPE_F32) ? &kTraitsF32 : &kTraitsQ8;
            }
            size_t ggml_row_size(enum ggml_type t, int64_t ne) {
              return (t == GGML_TYPE_F32) ? static_cast<size_t>(ne * 4)
                                          : static_cast<size_t>(ne);
            }
            const char* ggml_type_name(enum ggml_type t) {
              return (t == GGML_TYPE_F32) ? "f32" : "mock_q8";
            }
            struct gguf_context* gguf_init_from_file(const char* fname,
                                                     struct gguf_init_params) {
              if (!fname || !*fname) return nullptr;
              auto* g = new gguf_context();
              g->ne[0] = 8;
              g->ne[1] = 256;
              g->ne[2] = 1;
              g->ne[3] = 1;
              return g;
            }
            void gguf_free(struct gguf_context* ctx) { delete ctx; }
            size_t gguf_get_data_offset(const struct gguf_context*) { return 32; }
            int64_t gguf_find_tensor(const struct gguf_context*, const char* name) {
              return (name && std::strcmp(name, "token_embd.weight") == 0) ? 0 : -1;
            }
            size_t gguf_get_tensor_offset(const struct gguf_context*, int64_t) { return 32; }
            const int64_t* gguf_get_tensor_ne(const struct gguf_context* ctx, int64_t) {
              return ctx->ne;
            }
            enum ggml_type gguf_get_tensor_type(const struct gguf_context*, int64_t) {
              return GGML_TYPE_Q8_0;
            }
            }
            """
        ),
        encoding="utf-8",
    )

    # 2) libggml.so.1.3.0
    ggml_cpp = src_dir / "mock_ggml.cpp"
    ggml_cpp.write_text(
        textwrap.dedent(
            """\
            #include <cstdio>
            #include <cstdlib>
            #include <string>

            static int g_load_all_calls = 0;
            static int g_load_plugin_calls = 0;
            static std::string g_last_plugin;
            static std::string g_last_dir;

            extern "C" {
            void ggml_backend_load_all_from_path(const char* dir) {
              ++g_load_all_calls;
              g_last_dir = dir ? dir : "";
            }
            void* ggml_backend_load(const char* path) {
              ++g_load_plugin_calls;
              g_last_plugin = path ? path : "";
              if (std::getenv("MOCK_FAIL_BACKEND_LOAD")) return nullptr;
              return reinterpret_cast<void*>(0x1234);
            }
            int mock_ggml_load_all_calls() { return g_load_all_calls; }
            int mock_ggml_load_plugin_calls() { return g_load_plugin_calls; }
            const char* mock_ggml_last_plugin() { return g_last_plugin.c_str(); }
            }
            """
        ),
        encoding="utf-8",
    )

    # 3) libllama.so.1.2.0
    llama_cpp = src_dir / "mock_llama.cpp"
    llama_cpp.write_text(
        textwrap.dedent(
            """\
            #include <cmath>
            #include <cstdio>
            #include <cstdlib>
            #include <cstring>
            #include <string>
            #include <vector>
            #include "llamacpp_direct_abi.h"

            static constexpr int kTokYes = 111;
            static constexpr int kTokNo  = 122;
            static constexpr int kTokSep = 133;
            static constexpr int kVocab  = 256;
            static constexpr int kEmbd   = 8;

            struct llama_vocab { int dummy = 1; };
            struct llama_model { llama_vocab vocab; };
            struct llama_memory_i { llama_pos pos_max = -1; };
            struct llama_batch_ext {
              int n_tokens = 0;
              int n_embds = 0;
              std::vector<llama_pos> img_pos_first;
              int last_logits_idx = -1;
            };
            struct llama_context {
              llama_memory_i mem;
              float logits[kVocab];
              int decode_step = 0;
            };

            static int g_backend_balance = 0;
            static int g_open_models = 0;
            static int g_open_ctxs = 0;
            static int g_open_batch_exts = 0;
            static int g_clear_calls = 0;
            static uint32_t g_last_snap_flags = 999;
            static uint32_t g_last_restore_flags = 999;
            static int g_prefill_2b_ok = 0;
            static int g_prefill_2a_ok = 0;
            static int g_d3_pair_calls = 0;
            static int g_d6_single_calls = 0;
            static int g_prefill_calls = 0;

            static void set_verdict_logits(llama_context* ctx, int slot) {
              for (int i = 0; i < kVocab; ++i) ctx->logits[i] = -5.0f;
              // Pattern by slot: 0->yes, 1->no, 2->yes, 3->no
              if (slot % 2 == 0) {
                ctx->logits[kTokYes] = 4.5f;
                ctx->logits[kTokNo]  = 1.0f;
              } else {
                ctx->logits[kTokYes] = 0.5f;
                ctx->logits[kTokNo]  = 3.0f;
              }
            }

            extern "C" {
            void llama_backend_init(void) { ++g_backend_balance; }
            void llama_backend_free(void) {
              --g_backend_balance;
              const char* fb = std::getenv("MOCK_FALLBACK_COUNT");
              int fallback = fb ? std::atoi(fb) : 0;
              std::fprintf(stderr,
                "[cv84x6-ggml-stats] graphs=%d llm_fused=%d vit_fused=%d fallback=%d bias_topk_rows=0 bias_mapped_rows=0\\n",
                g_prefill_calls + g_d3_pair_calls + g_d6_single_calls,
                g_prefill_calls + g_d3_pair_calls + g_d6_single_calls,
                g_prefill_calls * 4,
                fallback);
              std::fprintf(stderr,
                "[cv84x6-prof-vit] calls=%d | total_ms: plan=1.0 pre=2.0 npu=40.0 post=1.0\\n",
                g_prefill_calls * 4);
              std::fprintf(stderr,
                "[cv84x6-prof-pp] calls=%d | avg_us: meta=10.0 embd=20.0 rope=30.0 plan=40.0 npu=5000.0 post=5.0 head=100.0\\n",
                g_prefill_calls);
              std::fflush(stderr);
            }
            struct llama_model_params llama_model_default_params(void) {
              struct llama_model_params p {};
              return p;
            }
            struct llama_context_params llama_context_default_params(void) {
              struct llama_context_params p {};
              return p;
            }
            struct llama_model* llama_model_load_from_file(const char* path,
                                                           struct llama_model_params) {
              if (!path || !*path || std::getenv("MOCK_FAIL_MODEL")) return nullptr;
              ++g_open_models;
              return new llama_model();
            }
            void llama_model_free(struct llama_model* m) {
              if (m) { --g_open_models; delete m; }
            }
            const struct llama_vocab* llama_model_get_vocab(const struct llama_model* m) {
              return m ? &m->vocab : nullptr;
            }
            int32_t llama_model_n_embd_inp(const struct llama_model*) { return kEmbd; }
            struct llama_context* llama_init_from_model(struct llama_model*,
                                                        struct llama_context_params) {
              if (std::getenv("MOCK_FAIL_CTX")) return nullptr;
              ++g_open_ctxs;
              return new llama_context();
            }
            void llama_free(struct llama_context* ctx) {
              if (ctx) { --g_open_ctxs; delete ctx; }
            }
            llama_memory_t llama_get_memory(const struct llama_context* ctx) {
              return ctx ? const_cast<llama_memory_t>(&ctx->mem) : nullptr;
            }
            void llama_memory_clear(llama_memory_t mem, bool) {
              ++g_clear_calls;
              if (mem) mem->pos_max = -1;
            }
            llama_pos llama_memory_seq_pos_max(llama_memory_t mem, llama_seq_id) {
              return mem ? mem->pos_max : -1;
            }
            size_t llama_state_seq_get_size_ext(struct llama_context*, llama_seq_id,
                                                llama_state_seq_flags flags) {
              g_last_snap_flags = flags;
              return (flags == LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) ? 64 : 256;
            }
            size_t llama_state_seq_get_data_ext(struct llama_context* ctx, uint8_t* dst,
                                                size_t size, llama_seq_id,
                                                llama_state_seq_flags flags) {
              g_last_snap_flags = flags;
              size_t need = (flags == LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) ? 64 : 256;
              if (size < need) return 0;
              std::memset(dst, 0x5A, need);
              llama_pos pm = ctx->mem.pos_max;
              std::memcpy(dst, &pm, sizeof(pm));
              return need;
            }
            size_t llama_state_seq_set_data_ext(struct llama_context* ctx, const uint8_t* src,
                                                size_t size, llama_seq_id,
                                                llama_state_seq_flags flags) {
              g_last_restore_flags = flags;
              size_t need = (flags == LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) ? 64 : 256;
              if (size != need) return 0;
              llama_pos pm = -1;
              std::memcpy(&pm, src, sizeof(pm));
              ctx->mem.pos_max = pm;
              ctx->decode_step = 0;
              return size;
            }
            int32_t llama_tokenize(const struct llama_vocab*, const char* text,
                                   int32_t text_len, llama_token* tokens,
                                   int32_t n_tokens_max, bool, bool) {
              std::string s(text, static_cast<size_t>(text_len));
              std::vector<llama_token> out;
              if (s == "\\xe6\\x98\\xaf") {
                out.push_back(kTokYes);
              } else if (s == "\\xe5\\x90\\xa6") {
                out.push_back(kTokNo);
              } else if (s == "\\",\\"") {
                out.push_back(kTokSep);
              } else {
                // System prompt -> exact 98 tokens (matching Stage 45 cache_n=98).
                out.resize(98);
                for (int i = 0; i < 98; ++i) out[static_cast<size_t>(i)] = (i % 50) + 1;
              }
              if (!tokens || n_tokens_max < static_cast<int32_t>(out.size())) {
                return -static_cast<int32_t>(out.size());
              }
              std::memcpy(tokens, out.data(), out.size() * sizeof(llama_token));
              return static_cast<int32_t>(out.size());
            }
            int32_t llama_decode(struct llama_context* ctx, struct llama_batch batch) {
              if (!ctx || batch.n_tokens <= 0) return -1;
              if (batch.embd != nullptr) {
                // Path 2B prefill: verify dequantized text row 0, 4D M-RoPE [t,y,x,z] on image row 2,
                // and logits only on final token.
                const int N = batch.n_tokens;
                if (batch.token != nullptr) return -10;
                if (batch.logits[N - 1] != 1) return -11;
                for (int i = 0; i < N - 1; ++i) {
                  if (batch.logits[i] != 0) return -12;
                }
                // Text row 0 is token 5: check dequantized embd == ((5*3 + d*7) & 0x7F) * 0.25f
                for (int d = 0; d < kEmbd; ++d) {
                  float expect = static_cast<float>((5 * 3 + d * 7) & 0x7F) * 0.25f;
                  if (std::fabs(batch.embd[d] - expect) > 1e-5f) return -13;
                }
                // Text row 0 M-RoPE pos: [98, 98, 98, 0]
                if (batch.pos[0 * N + 0] != 98 || batch.pos[1 * N + 0] != 98 ||
                    batch.pos[2 * N + 0] != 98 || batch.pos[3 * N + 0] != 0) {
                  return -14;
                }
                // Image chunk 0 starts at row 2 (after 2 text tokens, pos_cur=100):
                // mock_mtmd returns rel={t=100, x=100+100+k, y=100+200+k, z=7}.
                // Section-major order MUST be [t, y, x, z]:
                // sec0=t=100, sec1=y=300, sec2=x=200, sec3=z=7!
                if (batch.pos[0 * N + 2] != 100 || batch.pos[1 * N + 2] != 300 ||
                    batch.pos[2 * N + 2] != 200 || batch.pos[3 * N + 2] != 7) {
                  return -15;
                }
                ++g_prefill_2b_ok;
                ++g_prefill_calls;
                ctx->decode_step = 0;
                set_verdict_logits(ctx, 0);
                ctx->mem.pos_max = 98 + N;
                return 0;
              }
              if (batch.n_tokens == 98) {
                ctx->mem.pos_max = 97;
                return 0;
              }
              if (batch.n_tokens == 2) {
                // D3 step: [prev_verdict, tok_sep], logits=[0, 1]
                if (batch.token[1] != kTokSep) return -20;
                if (batch.logits[0] != 0 || batch.logits[1] != 1) return -21;
                if (batch.pos[1] != batch.pos[0] + 1) return -22;
                ++g_d3_pair_calls;
                ctx->decode_step += 1;
                set_verdict_logits(ctx, ctx->decode_step);
                ctx->mem.pos_max = batch.pos[1];
                return 0;
              }
              if (batch.n_tokens == 1) {
                ++g_d6_single_calls;
                if (batch.token[0] == kTokSep && batch.logits[0] == 1) {
                  ctx->decode_step += 1;
                  set_verdict_logits(ctx, ctx->decode_step);
                }
                ctx->mem.pos_max = batch.pos[0];
                return 0;
              }
              return 0;
            }
            float* llama_get_logits_ith(struct llama_context* ctx, int32_t ith) {
              if (!ctx || ith != -1) return nullptr;
              return ctx->logits;
            }
            struct llama_batch_ext* llama_batch_ext_init(struct llama_context*) {
              ++g_open_batch_exts;
              return new llama_batch_ext();
            }
            void llama_batch_ext_free(struct llama_batch_ext* b) {
              if (b) { --g_open_batch_exts; delete b; }
            }
            void llama_batch_ext_clear(struct llama_batch_ext* b) {
              if (b) {
                b->n_tokens = 0;
                b->n_embds = 0;
                b->img_pos_first.clear();
                b->last_logits_idx = -1;
              }
            }
            int32_t llama_batch_ext_add_token(struct llama_batch_ext* b, llama_seq_id,
                                              llama_token) {
              return b->n_tokens++;
            }
            int32_t llama_batch_ext_add_embd(struct llama_batch_ext* b, llama_seq_id,
                                             struct llama_embd e) {
              if (e.n_embd != kEmbd) return -1;
              b->n_embds++;
              return b->n_tokens++;
            }
            bool llama_batch_ext_set_pos(struct llama_batch_ext* b, int32_t idx,
                                         const llama_pos* pos) {
              if (!b || !pos) return false;
              if (idx == 2) {
                b->img_pos_first.assign(pos, pos + 4);
              }
              return true;
            }
            bool llama_batch_ext_set_output_logits(struct llama_batch_ext* b,
                                                   int32_t idx, bool on) {
              if (!b) return false;
              if (on) b->last_logits_idx = idx;
              return true;
            }
            int32_t llama_process(struct llama_context* ctx,
                                  enum llama_process_type ptype,
                                  struct llama_batch_ext* b) {
              if (!ctx || !b || ptype != LLAMA_PROCESS_TYPE_DECODE) return -30;
              if (b->last_logits_idx != b->n_tokens - 1) return -31;
              if (b->img_pos_first.size() != 4 || b->img_pos_first[0] != 100 ||
                  b->img_pos_first[1] != 300 || b->img_pos_first[2] != 200 ||
                  b->img_pos_first[3] != 7) {
                return -32;
              }
              ++g_prefill_2a_ok;
              ++g_prefill_calls;
              ctx->decode_step = 0;
              set_verdict_logits(ctx, 0);
              return 0;
            }

            // Inspection hooks for tests
            int mock_llama_leaks() {
              return g_backend_balance + g_open_models + g_open_ctxs + g_open_batch_exts;
            }
            int mock_llama_clear_calls() { return g_clear_calls; }
            uint32_t mock_llama_last_snap_flags() { return g_last_snap_flags; }
            uint32_t mock_llama_last_restore_flags() { return g_last_restore_flags; }
            int mock_llama_prefill_2b_ok() { return g_prefill_2b_ok; }
            int mock_llama_prefill_2a_ok() { return g_prefill_2a_ok; }
            int mock_llama_d3_calls() { return g_d3_pair_calls; }
            int mock_llama_d6_calls() { return g_d6_single_calls; }
            }
            """
        ),
        encoding="utf-8",
    )

    # 4) libmtmd.so.1.2.0
    mtmd_cpp = src_dir / "mock_mtmd.cpp"
    mtmd_cpp.write_text(
        textwrap.dedent(
            """\
            #include <cstdint>
            #include <cstdlib>
            #include <cstring>
            #include <string>
            #include <vector>
            #include "llamacpp_direct_abi.h"

            static constexpr int kEmbd = 8;
            static constexpr size_t kImgTokens = 4;

            struct mtmd_context {
              bool warmup = false;
              int n_threads = 0;
              std::vector<float> last_embd;
            };
            struct mtmd_bitmap {
              uint32_t nx = 0;
              uint32_t ny = 0;
              uint8_t first_rgb[3] = {};
              uint8_t mid_byte = 0;
            };
            struct mtmd_image_tokens { int idx = 0; };
            struct mtmd_input_chunk {
              enum mtmd_input_chunk_type type = MTMD_INPUT_CHUNK_TYPE_TEXT;
              std::vector<llama_token> text_toks;
              mtmd_image_tokens img;
              uint8_t tag_byte = 0;
            };
            struct mtmd_input_chunks {
              std::vector<mtmd_input_chunk> items;
            };

            static int g_open_mtmd = 0;
            static int g_open_bitmaps = 0;
            static int g_open_chunks = 0;
            static int g_last_vit_threads = -1;
            static int g_last_warmup = -1;
            static std::string g_last_prompt;

            extern "C" {
            struct mtmd_context_params mtmd_context_params_default(void) {
              struct mtmd_context_params p {};
              p.warmup = true;
              return p;
            }
            const char* mtmd_default_marker(void) { return "<__media__>"; }
            struct mtmd_context* mtmd_init_from_file(const char* path,
                                                     const struct llama_model*,
                                                     struct mtmd_context_params p) {
              g_last_vit_threads = p.n_threads;
              g_last_warmup = p.warmup ? 1 : 0;
              if (!path || !*path || std::getenv("MOCK_FAIL_MTMD")) return nullptr;
              ++g_open_mtmd;
              auto* c = new mtmd_context();
              c->warmup = p.warmup;
              c->n_threads = p.n_threads;
              return c;
            }
            void mtmd_free(struct mtmd_context* c) {
              if (c) { --g_open_mtmd; delete c; }
            }
            bool mtmd_decode_use_mrope(const struct mtmd_context*) { return true; }
            struct mtmd_bitmap* mtmd_bitmap_init(uint32_t nx, uint32_t ny,
                                                 const unsigned char* data) {
              if (nx != 448 || ny != 448 || !data) return nullptr;
              ++g_open_bitmaps;
              auto* b = new mtmd_bitmap();
              b->nx = nx;
              b->ny = ny;
              b->first_rgb[0] = data[0];
              b->first_rgb[1] = data[1];
              b->first_rgb[2] = data[2];
              b->mid_byte = data[448 * 448 * 3 - 1];
              return b;
            }
            void mtmd_bitmap_free(struct mtmd_bitmap* b) {
              if (b) { --g_open_bitmaps; delete b; }
            }
            struct mtmd_input_chunks* mtmd_input_chunks_init(void) {
              ++g_open_chunks;
              return new mtmd_input_chunks();
            }
            size_t mtmd_input_chunks_size(const struct mtmd_input_chunks* cs) {
              return cs ? cs->items.size() : 0;
            }
            const struct mtmd_input_chunk* mtmd_input_chunks_get(
                const struct mtmd_input_chunks* cs, size_t idx) {
              return (cs && idx < cs->items.size()) ? &cs->items[idx] : nullptr;
            }
            void mtmd_input_chunks_free(struct mtmd_input_chunks* cs) {
              if (cs) { --g_open_chunks; delete cs; }
            }
            enum mtmd_input_chunk_type mtmd_input_chunk_get_type(
                const struct mtmd_input_chunk* c) {
              return c->type;
            }
            const llama_token* mtmd_input_chunk_get_tokens_text(
                const struct mtmd_input_chunk* c, size_t* n) {
              if (n) *n = c->text_toks.size();
              return c->text_toks.data();
            }
            const struct mtmd_image_tokens* mtmd_input_chunk_get_tokens_image(
                const struct mtmd_input_chunk* c) {
              return &c->img;
            }
            size_t mtmd_input_chunk_get_n_tokens(const struct mtmd_input_chunk* c) {
              return (c->type == MTMD_INPUT_CHUNK_TYPE_TEXT) ? c->text_toks.size()
                                                             : kImgTokens;
            }
            llama_pos mtmd_input_chunk_get_n_pos(const struct mtmd_input_chunk* c) {
              return (c->type == MTMD_INPUT_CHUNK_TYPE_TEXT)
                         ? static_cast<llama_pos>(c->text_toks.size())
                         : 14;
            }
            struct mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos(
                const struct mtmd_image_tokens*, llama_pos base, size_t k) {
              struct mtmd_decoder_pos p {};
              p.t = static_cast<uint32_t>(base);
              p.x = static_cast<uint32_t>(base + 100 + k);
              p.y = static_cast<uint32_t>(base + 200 + k);
              p.z = 7u;
              return p;
            }
            int32_t mtmd_tokenize(const struct mtmd_context*,
                                  struct mtmd_input_chunks* out,
                                  const struct mtmd_input_text* text,
                                  const struct mtmd_bitmap* const* bitmaps,
                                  size_t n_bitmaps) {
              if (!out || !text || !text->text || n_bitmaps == 0) return -1;
              g_last_prompt.assign(text->text, text->text_len);
              // Verify exact Stage 45 framing (trimmed user + assistant '["' prefix).
              const std::string prefix = "<|im_start|>user\\n";
              const std::string suffix = "<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n[\\"";
              if (g_last_prompt.rfind(prefix, 0) != 0) return -2;
              if (g_last_prompt.size() < suffix.size() ||
                  g_last_prompt.compare(g_last_prompt.size() - suffix.size(), suffix.size(), suffix) != 0) {
                return -3;
              }
              // Ensure no trailing newline right before <|im_end|>.
              const std::string before_end = g_last_prompt.substr(0, g_last_prompt.size() - suffix.size());
              if (!before_end.empty() && before_end.back() == '\\n') return -4;

              out->items.clear();
              // Leading 2 text tokens [5, 6]
              mtmd_input_chunk t0;
              t0.type = MTMD_INPUT_CHUNK_TYPE_TEXT;
              t0.text_toks = {5, 6};
              out->items.push_back(t0);
              for (size_t i = 0; i < n_bitmaps; ++i) {
                mtmd_input_chunk img;
                img.type = MTMD_INPUT_CHUNK_TYPE_IMAGE;
                img.img.idx = static_cast<int>(i);
                img.tag_byte = bitmaps[i]->first_rgb[0];
                out->items.push_back(img);
                mtmd_input_chunk sep;
                sep.type = MTMD_INPUT_CHUNK_TYPE_TEXT;
                sep.text_toks = {static_cast<llama_token>(10 + i), static_cast<llama_token>(20 + i)};
                out->items.push_back(sep);
              }
              return 0;
            }
            int32_t mtmd_encode_chunk(struct mtmd_context* c,
                                      const struct mtmd_input_chunk* ch) {
              if (!c || !ch) return -1;
              c->last_embd.assign(kImgTokens * kEmbd, static_cast<float>(ch->tag_byte) + 0.5f);
              return 0;
            }
            float* mtmd_get_output_embd(struct mtmd_context* c) {
              return c ? c->last_embd.data() : nullptr;
            }

            // Inspection hooks for tests
            int mock_mtmd_leaks() { return g_open_mtmd + g_open_bitmaps + g_open_chunks; }
            int mock_mtmd_last_vit_threads() { return g_last_vit_threads; }
            int mock_mtmd_last_warmup() { return g_last_warmup; }
            const char* mock_mtmd_last_prompt() { return g_last_prompt.c_str(); }
            }
            """
        ),
        encoding="utf-8",
    )

    for src_file, out_name in [
        (ggml_base_cpp, "libggml-base.so.1.3.0"),
        (ggml_cpp, "libggml.so.1.3.0"),
        (llama_cpp, "libllama.so.1.2.0"),
        (mtmd_cpp, "libmtmd.so.1.2.0"),
    ]:
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                f"-I{abi_inc}",
                str(src_file),
                "-o",
                str(lib_dir / out_name),
            ],
            check=True,
        )

    return direct_so, lib_dir, model_file, mmproj_file


def test_direct_cpp_host_compile_and_mock_so_e2e(tmp_path):
    """Compile real cpp/vlm_llamacpp.cpp (-Wall -Wextra -Werror) and verify all C++ Stage 45 contracts."""
    direct_so, lib_dir, model_file, mmproj_file = _build_direct_cpp_and_mocks(tmp_path)

    # Run inside a clean isolated child Python with GGML_BACKEND_PATH stripped to prove zero-env dlopen.
    driver = textwrap.dedent(
        """\
        import ctypes as C
        import os
        import sys
        from pathlib import Path

        sys.path.insert(0, sys.argv[1])
        from native import bind_llamacpp_direct
        from vision import GROUP_PROMPT

        direct_so = Path(sys.argv[2])
        lib_dir = Path(sys.argv[3])
        model_path = Path(sys.argv[4])
        mmproj_path = Path(sys.argv[5])

        assert "GGML_BACKEND_PATH" not in os.environ

        lib = bind_llamacpp_direct(C.CDLL(str(direct_so)), required=True)

        # 1) Invalid arg checks before dlopen / handle errors
        assert lib.llamacpp_vlm_open(
            os.fsencode(lib_dir), None, b"", os.fsencode(mmproj_path),
            GROUP_PROMPT.encode(), b"2b", b"d3", b"device",
            2048, 2048, 2048, 99, 8, 8, 0
        ) is None
        assert lib.refine_status() == -1
        assert b"model_path" in lib.refine_error()

        verdicts = (C.c_int32 * 4)()
        margins = (C.c_double * 4)()
        times = (C.c_double * 7)()
        counts = (C.c_int32 * 4)()
        assert lib.llamacpp_vlm_run(None, b"x", 1, b"<__media__>a", verdicts, margins, times, counts) == -1
        assert lib.refine_status() == -1

        # 2) Path 2B + D3 + ON_DEVICE (device) across count=1..4 with zero-env backend load
        h = lib.llamacpp_vlm_open(
            os.fsencode(lib_dir), None, os.fsencode(model_path), os.fsencode(mmproj_path),
            GROUP_PROMPT.encode(), b"2b", b"d3", b"device",
            2048, 2048, 2048, 99, 8, 8, 0
        )
        assert h, lib.refine_error().decode()

        ggml_lib = C.CDLL(str(lib_dir / "libggml.so.1.3.0"))
        llama_lib = C.CDLL(str(lib_dir / "libllama.so.1.2.0"))
        mtmd_lib = C.CDLL(str(lib_dir / "libmtmd.so.1.2.0"))
        ggml_lib.mock_ggml_last_plugin.restype = C.c_char_p
        mtmd_lib.mock_mtmd_last_prompt.restype = C.c_char_p

        assert ggml_lib.mock_ggml_load_all_calls() == 1
        assert ggml_lib.mock_ggml_load_plugin_calls() == 1
        assert ggml_lib.mock_ggml_last_plugin().decode() == str(lib_dir / "libggml-cv84x6.so")
        assert mtmd_lib.mock_mtmd_last_vit_threads() == 8
        assert mtmd_lib.mock_mtmd_last_warmup() == 0
        assert llama_lib.mock_llama_last_snap_flags() == 2  # LLAMA_STATE_SEQ_FLAGS_ON_DEVICE

        for count in (1, 2, 3, 4):
            rgb = b"".join(bytes([0, 10 + i, 20 + i]) * (448 * 448) for i in range(count))
            lines = [f"<__media__>图片{i+1}的指定类别：person，框坐标[10,20,100,120]。" for i in range(count)]
            user_text = ("\\n".join(lines) + "\\n").encode("utf-8")  # trailing \\n must be trimmed!
            rc = lib.llamacpp_vlm_run(h, rgb, count, user_text, verdicts, margins, times, counts)
            assert rc == count, lib.refine_error().decode()
            expected = [1 if i % 2 == 0 else 0 for i in range(count)]
            assert [verdicts[i] for i in range(count)] == expected
            assert counts[0] == 98  # cache_n
            assert counts[2] == count - 1  # D3 dec_calls
            assert counts[3] == count  # vit_calls
            assert all(times[i] >= 0.0 for i in range(7))

        assert llama_lib.mock_llama_prefill_2b_ok() == 4
        assert llama_lib.mock_llama_d3_calls() == 0 + 1 + 2 + 3
        assert llama_lib.mock_llama_clear_calls() == 0
        assert llama_lib.mock_llama_last_restore_flags() == 2

        # Invalid count=5 rejected cleanly without corrupting handle
        assert lib.llamacpp_vlm_run(h, b"x" * 10, 5, b"<__media__>a", verdicts, margins, times, counts) == -1
        assert lib.refine_status() == -1
        lib.llamacpp_vlm_close(h)
        assert llama_lib.mock_llama_leaks() == 0
        assert mtmd_lib.mock_mtmd_leaks() == 0

        # 3) Path 2A + D6 + clear restore + mtmd_warmup=1
        h2 = lib.llamacpp_vlm_open(
            os.fsencode(lib_dir), None, os.fsencode(model_path), os.fsencode(mmproj_path),
            GROUP_PROMPT.encode(), b"2a", b"d6", b"clear",
            2048, 2048, 2048, 99, 8, 6, 1
        )
        assert h2, lib.refine_error().decode()
        assert mtmd_lib.mock_mtmd_last_vit_threads() == 6
        assert mtmd_lib.mock_mtmd_last_warmup() == 1
        assert llama_lib.mock_llama_last_snap_flags() == 0  # host snapshot
        rgb4 = bytes([12, 34, 56]) * (448 * 448 * 4)
        user4 = "\\n".join(f"<__media__>图片{i+1}的指定类别：car，框坐标[1,2,30,40]。" for i in range(4)).encode()
        rc2 = lib.llamacpp_vlm_run(h2, rgb4, 4, user4, verdicts, margins, times, counts)
        assert rc2 == 4, lib.refine_error().decode()
        assert [verdicts[i] for i in range(4)] == [1, 0, 1, 0]
        assert counts[2] == 6  # D6 = 2 * (4 - 1)
        assert llama_lib.mock_llama_prefill_2a_ok() == 1
        assert llama_lib.mock_llama_d6_calls() == 6
        assert llama_lib.mock_llama_clear_calls() == 1
        lib.llamacpp_vlm_close(h2)
        assert llama_lib.mock_llama_leaks() == 0
        assert mtmd_lib.mock_mtmd_leaks() == 0

        # 4) Direct host restore (flags=0, no memory_clear)
        h3 = lib.llamacpp_vlm_open(
            os.fsencode(lib_dir), None, os.fsencode(model_path), os.fsencode(mmproj_path),
            GROUP_PROMPT.encode(), b"2b", b"d3", b"direct",
            2048, 2048, 2048, 99, 8, 8, 0
        )
        assert h3, lib.refine_error().decode()
        rc3 = lib.llamacpp_vlm_run(h3, rgb4, 4, user4, verdicts, margins, times, counts)
        assert rc3 == 4
        assert llama_lib.mock_llama_last_restore_flags() == 0
        assert llama_lib.mock_llama_clear_calls() == 1  # unchanged!
        lib.llamacpp_vlm_close(h3)
        assert llama_lib.mock_llama_leaks() == 0

        # 5) Mid-init failure (mtmd_init_from_file returns null) cleans up model + ctx + backend (0 leaks!)
        os.environ["MOCK_FAIL_MTMD"] = "1"
        h_fail = lib.llamacpp_vlm_open(
            os.fsencode(lib_dir), None, os.fsencode(model_path), os.fsencode(mmproj_path),
            GROUP_PROMPT.encode(), b"2b", b"d3", b"device",
            2048, 2048, 2048, 99, 8, 8, 0
        )
        assert h_fail is None
        assert lib.refine_status() == -5
        assert llama_lib.mock_llama_leaks() == 0
        assert mtmd_lib.mock_mtmd_leaks() == 0
        print("CPP_DIRECT_MOCK_OK")
        """
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GGML_BACKEND_PATH", "LD_LIBRARY_PATH")
    }
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            driver,
            str(ROOT / "python"),
            str(direct_so),
            str(lib_dir),
            str(model_file),
            str(mmproj_file),
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CPP_DIRECT_MOCK_OK" in res.stdout
    assert "[cv84x6-ggml-stats]" in res.stderr


def test_direct_so1_fallback_and_python_orchestration_e2e(tmp_path, monkeypatch):
    """Verify .so.1 fallback, config/env precedence, zero-JPEG spawn subprocess round-trip, and teardown."""
    import config
    import llamacpp_vlm
    import main

    direct_so, lib_dir, model_file, mmproj_file = _build_direct_cpp_and_mocks(tmp_path)

    # Create a .so.1-only directory to verify dlopen .so.1 fallback.
    so1_dir = tmp_path / "mock_lib_so1"
    so1_dir.mkdir()
    for src_name, dst_name in [
        ("libggml-base.so.1.3.0", "libggml-base.so.1"),
        ("libggml.so.1.3.0", "libggml.so.1"),
        ("libllama.so.1.2.0", "libllama.so.1"),
        ("libmtmd.so.1.2.0", "libmtmd.so.1"),
    ]:
        os.symlink(lib_dir / src_name, so1_dir / dst_name)

    for key in (
        "LLAMACPP_TRANSPORT",
        "LLAMACPP_URL",
        "LLAMACPP_PREFILL_MODE",
        "LLAMACPP_DECODE_MODE",
        "LLAMACPP_RESTORE_MODE",
        "LLAMACPP_VIT_THREADS",
        "LLAMACPP_MTMD_WARMUP",
        "LLAMACPP_BACKEND_LIB",
        "GGML_BACKEND_PATH",
        "CV84X6_CORE_LIST",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1) Validation of bad direct options
    base_cfg = config.load("4b")
    for bad_lcfg in (
        {"transport": "grpc"},
        {"prefill_mode": "3c"},
        {"decode_mode": "d9"},
        {"restore_mode": "invalid"},
        {"vit_threads": 0},
        {"mtmd_warmup": "no"},
    ):
        with pytest.raises(ValueError):
            config.validate("4b", dict(base_cfg, llamacpp=bad_lcfg))

    # 2) Hot-switch inheritance preserves direct transport tuning knobs
    cfg4 = config.load("4b")
    cfg4["llamacpp"].update(
        transport="direct",
        prefill_mode="2a",
        decode_mode="d6",
        restore_mode="direct",
        vit_threads=6,
        mtmd_warmup=True,
        direct_lib=str(direct_so),
    )
    cfg9 = config.load("9b")
    inherited = main._inherit_llamacpp_runtime(cfg4, cfg9)
    assert inherited["llamacpp"]["transport"] == "direct"
    assert inherited["llamacpp"]["prefill_mode"] == "2a"
    assert inherited["llamacpp"]["decode_mode"] == "d6"
    assert inherited["llamacpp"]["restore_mode"] == "direct"
    assert inherited["llamacpp"]["vit_threads"] == 6
    assert inherited["llamacpp"]["mtmd_warmup"] is True
    assert inherited["llamacpp"]["direct_lib"] == str(direct_so)

    # 3) Direct spawned subprocess E2E round-trip (using .so.1 fallback dir, zero JPEG/HTTP!)
    profile_out = tmp_path / "direct_profile.json"
    cfg_run = config.load("4b")
    cfg_run["model"] = str(model_file)
    cfg_run["mmproj"] = str(mmproj_file)
    cfg_run["llamacpp"].update(
        direct_lib=str(direct_so),
        lib_dir=str(so1_dir),
        profile_out=str(profile_out),
    )

    # Verify PIL Image.save (JPEG/PNG encoding) is NEVER called on direct transport!
    orig_save = Image.Image.save

    def forbid_save(*args, **kwargs):
        raise AssertionError("Direct transport must not encode JPEG/PNG via Image.save")

    monkeypatch.setattr(Image.Image, "save", forbid_save)
    try:
        vlm = llamacpp_vlm.LlamaCppVLM(cfg_run, require_zero_fallback=True)
        child_pid = vlm._proc.pid
        assert vlm.transport == "direct"
        assert vlm.prefill_mode == "2b"
        assert vlm.decode_mode == "d3"
        assert vlm.restore_mode == "device"
        assert vlm.vit_threads == 8
        assert vlm.mtmd_warmup is False
        assert vlm.server_env["CV84X6_CORE_LIST"] == "0"
        assert child_pid != os.getpid()

        items = _make_candidates(4)
        answers, timing = vlm.predict(items)
        assert answers == ["是", "否", "是", "否"]
        assert timing["transport"] == "direct"
        assert timing["vlm_backend"] == "llamacpp"
        assert timing["cache_n"] == 98
        assert timing["http_overhead_ms"] == 0.0
        assert timing["image_format"] == "raw_rgb888"
        assert timing["vit_ms_source"] == "direct_c_api"
        assert timing["dec_calls"] == 3
        assert timing["vit_calls"] == 4
        for key in (
            "restore_ms",
            "tokenize_ms",
            "vit_ms",
            "prefill_build_ms",
            "prefill_ms",
            "decode_ms",
            "prompt_plus_vit_ms",
        ):
            assert isinstance(timing[key], float) and timing[key] >= 0.0

        # Partial group count=2 also works cleanly
        ans2, t2 = vlm.predict(items[:2])
        assert ans2 == ["是", "否"]
        assert t2["dec_calls"] == 1
        assert t2["vit_calls"] == 2

        vlm.close()
        assert vlm._proc is None
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        assert vlm.profile_summary["transport"] == "direct"
        assert vlm.profile_summary["fallback_total"] == 0
        assert vlm.profile_summary["vit_calls"] == 8
        assert vlm.profile_summary["prof_pp"]["calls"] == 2
        dumped = json.loads(profile_out.read_text(encoding="utf-8"))
        assert dumped["transport"] == "direct"
        assert dumped["fallback_total"] == 0
    finally:
        monkeypatch.setattr(Image.Image, "save", orig_save)

    # 4) Env override precedence: LLAMACPP_PREFILL_MODE/DECODE_MODE/RESTORE_MODE/VIT_THREADS/MTMD_WARMUP
    monkeypatch.setenv("LLAMACPP_PREFILL_MODE", "2a")
    monkeypatch.setenv("LLAMACPP_DECODE_MODE", "d6")
    monkeypatch.setenv("LLAMACPP_RESTORE_MODE", "clear")
    monkeypatch.setenv("LLAMACPP_VIT_THREADS", "4")
    monkeypatch.setenv("LLAMACPP_MTMD_WARMUP", "1")
    vlm_env = llamacpp_vlm.LlamaCppVLM(cfg_run, require_zero_fallback=True)
    try:
        assert vlm_env.prefill_mode == "2a"
        assert vlm_env.decode_mode == "d6"
        assert vlm_env.restore_mode == "clear"
        assert vlm_env.vit_threads == 4
        assert vlm_env.mtmd_warmup is True
        ans_env, t_env = vlm_env.predict(_make_candidates(4))
        assert ans_env == ["是", "否", "是", "否"]
        assert t_env["dec_calls"] == 6
    finally:
        vlm_env.close()

    # 5) LLAMACPP_URL auto-falls back to transport="server" even when preset has transport="direct".
    class HealthHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setenv("LLAMACPP_URL", f"http://127.0.0.1:{srv.server_address[1]}")
        vlm_auto_srv = llamacpp_vlm.LlamaCppVLM(config.load("4b"))
        try:
            assert vlm_auto_srv.transport == "server"
            assert vlm_auto_srv.base_url == f"http://127.0.0.1:{srv.server_address[1]}"
        finally:
            vlm_auto_srv.close()

        # Explicit LLAMACPP_TRANSPORT=direct overrides LLAMACPP_URL auto-fallback.
        monkeypatch.setenv("LLAMACPP_TRANSPORT", "direct")
        vlm_force_dir = llamacpp_vlm.LlamaCppVLM(cfg_run)
        try:
            assert vlm_force_dir.transport == "direct"
        finally:
            vlm_force_dir.close()
    finally:
        srv.shutdown()
        srv.server_close()
