# CV_VLM_Refine Python 入口说明

本文档说明 `application/CV_VLM_Refine/python/` 各模块职责、配置文件、命令行参数、占空比与降波动选项、Web API 及单元测试用法。本层通过 `ctypes` 调用已编译的 `../cpp/build/librefine.so`，在独立子进程中以 `dlopen` 直链官方 `cv84x6-gguf-jit v1.0.0` 双 `.deb` 提供的 `libllama.so` + `libmtmd.so` + `libggml-cv84x6.so`（同时保留 `transport="server"` HTTP 回退开关）。整体介绍与 32 GB 实测数据见 [主 README](../README.md)，原生库编译与 C ABI 见 [cpp/README.md](../cpp/README.md)。

## 1. 环境准备

Python 侧**无需安装 `sophon-sail` 与 `tokenizers`**。在 `application/CV_VLM_Refine/` 目录下安装依赖：

```bash
python3 -m pip install -r python/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

依赖清单（`python/requirements.txt`）：`numpy`、`Pillow`、`Flask`、`pytest`。

> 运行前请确保已完成：
> 1. 原生库编译：`cmake -S cpp -B cpp/build -DTARGET_ARCH=soc && cmake --build cpp/build -j2`
> 2. 运行时与模型准备：`./scripts/download.sh llamacpp --install-deb`（安装 [cv84x6-gguf-jit v1.0.0](https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0) 官方双 `.deb`，安装后零手动环境变量）并执行 `./scripts/download.sh` 拉取 CV 模型与开箱测试集（标准压测另需 `./scripts/download.sh scenes`），将 4B/9B GGUF 权重置于 `models/CV84X6/gguf/` 或 `${LLAMA_CACHE:-/data/llama-data}/`
> 3. 32 GB 设备并发 64–80 路前执行 `ulimit -n 4096`（出厂 32 GB 分区可稳跑 64 路；80 路请按 [主 README 2.2 节](../README.md#22-32-gb-cv84x6-内存分区配置) 配置 `12 GiB NPU + 8 GiB VPP` 分区）

## 2. 模块说明

| 文件 | 说明 |
|---|---|
| `main.py` | 统一 CLI 入口，提供 `group` / `video` / `web` / `switch` / `benchmark` 五个子命令，支持 `--mode` / `--config` / `--dev_id` / `--threshold` / `--cv-slots` 与占空比/降波动参数 |
| `config.py` | 加载 `configs/cv84x6_{4b_1plus3,9b_2plus2}.json`（或 `--config` 自定义 JSON），统一校验 `model`/`mmproj`/`detector`/`llamacpp` 块、`dev_id`、`threshold`、`cv_slots`（`1..4`，`batch=8` 默认 `3`、`batch=1` 默认 `1`）及 VLM/CV 物理核零重叠、零空洞 |
| `native.py` | 强制 `BMRT_CORE_FIXED_NEURON=0`，通过 `ctypes` 封装 `librefine.so` 的 `Source`、多槽异步 `Detector`（`cv_open_slots` / `prepare_slot` / `infer_slot` / `postprocess_slot` / `read_slot` 及单槽兼容接口）与 `llamacpp_vlm_{open,run,close}` Direct C ABI，映射 `refine_status()` 错误码 |
| `llamacpp_vlm.py` | `llama.cpp` 后端实现：默认 **`transport="direct"`** 独立 `--direct-worker` 子进程模式（二进制管道直传内存 `448×448` RGB888 零 JPEG/HTTP，调用 `librefine.so` 内 `dlopen` 引擎执行 Path 2B 单批 Prefill + `ON_DEVICE flags=2` 98-token 状态快照 + `4× mtmd_encode_chunk` `vit_threads=8` `mtmd_warmup=false` + D3 2-Logit 解码，并捕获子进程 `stderr` 解析 `[cv84x6-*]` 剖析落盘）；同时保留 **`transport="server"`**（原 `llama-server` HTTP + `prefill_compact_json` 6 步 Decode + `jpeg q98`，设 `LLAMACPP_URL` 自动回退）、`LLAMA_CACHE` 权重回退与剥离环境插件兜底 |
| `vision.py` | 定义四图精筛提示词 `GROUP_PROMPT`、`ANSWERS`、`Candidate` 数据结构及严格判定数组解析（`parse` / `refine`） |
| `pipeline.py` | 每物理 CV 核独立 `spawn` 子进程 `CVProcess`（内部以 `free -> prepared -> completed -> free` 3 槽状态机重叠 VPP 预处理、专用单 SDK 线程 TPU 推理与 CPU 后处理，预处理完毕立即 `frame_free` 释放借用帧）+ 独立 VLM 执行者（`LlamaCppVLM`），`usage(dev_id)` 兼容 `bm-tpu` 与 `bm-sophon` 双 sysfs 路径，内置 `DutyPacer` 0%–100% 占空比控制、CV FPS 保护与 CPU 亲和/`nice` 调控，配合 `Manager` 实现零泄漏串行热切 |
| `benchmark.py` | 预热与固定窗口逐秒遥测采样（`metrics.csv`，含 `vlm_active`）及严格窗内汇总（`summary.json`，含 `cv_slots`、`cv_jitter`、`cv_active`、`cv_idle` 与 `vlm_profile`） |
| `webui.py` + `webui.html` | Flask 服务（含 `/favicon.ico` 204 零控制台报错、`/api/status` 与 `/api/mode`）与单页响应式 Web 监控界面 |
| `tests/test_refine.py` | 核心管线、3 槽异步 CV C ABI / 状态机 / 故障注入与 `bm-sophon` 遥测回退免设备单元测试（54 项） |
| `tests/test_llamacpp_vlm.py` | Direct C++（宿主机 `g++` 实编 + 4 mock `.so`）与 `server` 回退、0%–100% 占空比、抖动统计、热切回收与脚本免设备单元测试（17 项） |

## 3. 配置文件

`configs/cv84x6_4b_1plus3.json` 与 `configs/cv84x6_9b_2plus2.json` 统一采用 `llama.cpp` Direct 默认配置（`backend_lib` / `bin_dir` / `lib_dir` 默认留空，自动发现官方 `.deb` 路径 `/opt/sophon/cv84x6-llama-cpp/{bin,lib}`）：

```json
{
  "mode": "4b",
  "vlm_backend": "llamacpp",
  "dev_id": 0,
  "vlm_cores": [0],
  "cv_cores": [1, 2, 3],
  "batch": 8,
  "threshold": 0.5,
  "model": "models/CV84X6/gguf/Qwen3.5-4B-Q4_K_M.gguf",
  "mmproj": "models/CV84X6/gguf/Qwen3.5-4B-mmproj-BF16.gguf",
  "detector": "models/CV84X6/ppyoloe_m_int8_1core_b{batch}_u8in.bmodel",
  "llamacpp": {
    "transport": "direct",
    "prefill_mode": "2b",
    "decode_mode": "d3",
    "restore_mode": "device",
    "vit_threads": 8,
    "mtmd_warmup": false,
    "backend_lib": "",
    "bin_dir": "",
    "lib_dir": "",
    "ctx_size": 2048,
    "batch_size": 2048,
    "ubatch_size": 2048,
    "ngl": 99,
    "flash_attn": "on",
    "parallel": 1,
    "cache_ram": 0,
    "reasoning": "off",
    "verdict_format": "prefill_compact_json",
    "early_stop": true,
    "image_format": "jpeg",
    "jpeg_quality": 98,
    "host": "127.0.0.1",
    "port": 0,
    "startup_timeout_s": 180,
    "request_timeout_s": 120,
    "stop_timeout_s": 10,
    "max_retries": 1
  }
}
```

- `4b` 模式：`vlm_cores=[0]`（导出 `CV84X6_CORE_LIST=0`）、`cv_cores=[1, 2, 3]`；
- `9b` 模式：`vlm_cores=[0, 1]`（导出 `CV84X6_CORE_LIST=0,1`）、`cv_cores=[2, 3]`；
- `dev_id` 默认为 `0`，`threshold` 默认为 `0.5`，`batch` 支持 `8`（默认）或 `1`，`cv_slots` 可选 `1..4`（未显式设置时 `batch=8` 默认 `3` 槽异步重叠、`batch=1` 默认 `1` 槽），均可通过 CLI 覆盖；
- 路径与推理参数解析优先级（**环境变量优先于 JSON 同名项**）：
  - **后端插件与共享库**：`LLAMACPP_BACKEND_LIB` > JSON `llamacpp.backend_lib` > 环境已有 `GGML_BACKEND_PATH` > 官方 `.deb` 默认 `/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so`；共享库目录 `LLAMACPP_LIB_DIR` > JSON `lib_dir` > `/opt/sophon/cv84x6-llama-cpp/lib`；
  - **GGUF 权重**：优先配置路径，若不存在则自动回退 `${LLAMA_CACHE:-/data/llama-data}/<文件名>`；
  - **传输与直调参数**：默认 `transport="direct"`、`prefill_mode="2b"`（可选 `"2a"` `llama_batch_ext`）、`decode_mode="d3"`（可选 `"d6"`）、`restore_mode="device"`（可选 `"direct"`/`"clear"`）、`vit_threads=8`、`mtmd_warmup=false`（环境变量 `LLAMACPP_TRANSPORT` / `LLAMACPP_PREFILL_MODE` / `LLAMACPP_DECODE_MODE` / `LLAMACPP_RESTORE_MODE` / `LLAMACPP_VIT_THREADS` / `LLAMACPP_MTMD_WARMUP` 优先于 JSON；若显式设置 `LLAMACPP_URL` 则自动回退 `transport="server"`）；
  - **`server` 回退模式参数**：使用 `transport="server"` 时默认采用 `verdict_format="prefill_compact_json"` + `early_stop=true` + `image_format="jpeg"` + `jpeg_quality=98`（环境变量 `LLAMACPP_SERVER_BIN` / `LLAMACPP_BIN_DIR` / `LLAMACPP_VERDICT_FORMAT` / `LLAMACPP_EARLY_STOP` / `LLAMACPP_IMAGE_FORMAT` / `LLAMACPP_JPEG_QUALITY` 可覆盖，亦保留 `json`/`compact_json`/`compact_chars`/`bmp`/`png`/`raw` 对照开关）；
  - **辅助诊断环境变量**：`LLAMACPP_URL`（可选连接外部 `llama-server`）、`LLAMACPP_PROFILE_OUT`（原子落盘 `[cv84x6-*]` 剖析 JSON）、`LLAMACPP_LOG_FILE`、`CV84X6_GGML_STATS=1`、`CV84X6_GGML_PROFILE=1`。

## 4. 命令行用法与参数说明

统一入口支持两种等价启动方式：

```bash
# 方式 1（推荐）：通过包装脚本自动导出 BMRT_CORE_FIXED_NEURON=0 与默认插件路径，支持 --dry-run
./scripts/run.sh [--mode {4b,9b}] [--config PATH] [--dev_id INT] [--threshold FLOAT] <子命令> [参数]

# 方式 2：直接运行 Python 入口
BMRT_CORE_FIXED_NEURON=0 python3 python/main.py [--mode {4b,9b}] [--config PATH] [--dev_id INT] [--threshold FLOAT] <子命令> [参数]
```

### 4.1 公共参数

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--mode` | 运行拓扑：`4b`（1+3）或 `9b`（2+2） | 配置文件值或 `4b` |
| `--config` | 自定义 JSON 配置文件路径（覆盖内置拓扑预设） | 按 `--mode` 自动选择 |
| `--dev_id` | 目标 TPU 设备编号（非负整数） | 配置文件值 (`0`) |
| `--threshold` | CV 检测置信度阈值，取值范围 `(0, 1]` | 配置文件值 (`0.5`) |
| `--dry-run` | 仅 `scripts/run.sh` 支持：打印解析后的传输模式、环境变量与完整启动命令，不实际执行 | 关闭 |

### 4.2 `group`：单组图片精筛

```bash
./scripts/run.sh --mode 4b group datasets/1plus3_4b/manifest.json
./scripts/run.sh --mode 9b group datasets/2plus2_9b/manifest.json
```

`manifest.json` 需包含 `1–4` 个 `frames[]` 条目，每项提供 `vlm448_marked_png`（相对路径的 `448×448` 绿框图）、`label` 与 `vlm_xyxy_448x448`。默认以 `transport="direct"` 零 JPEG 原始 RGB888 单批 Prefill + D3 2-Logit 解码（天然支持 `count=1..4`），停机后一并输出 `vlm_profile`。

### 4.3 `video` 与 `benchmark`：多路视频分析 / 标准压测

```bash
# 60 秒多路分析
./scripts/run.sh --mode 4b video --input datasets/videos --streams 16 --seconds 60

# 60/360 秒标准联合压测（支持 --vlm-duty-pct 0..100）
./scripts/run.sh --mode 4b benchmark \
  --input datasets/16scenes \
  --streams 80 \
  --batch 8 \
  --warmup 10 \
  --seconds 60 \
  --vlm-duty-pct 50 \
  --output results/4b_duty50
```

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--input` | 视频文件、目录或 `rtsp://` 地址（可传入多个，自动扫描 `.mp4/.h264/.mkv/.ts`） | 必填 |
| `--streams` | 并发解码会话路数（`1–80`，超出文件数时循环复用为独立解码会话） | 输入源数量 |
| `--batch` | CV 检测批大小（`1` 或 `8`） | 配置文件值 (`8`) |
| `--cv-slots` | CV 异步流水线缓冲槽数（`1..4`；`video`/`web`/`benchmark` 均支持并在 Web 热切间继承） | `batch=8` 默认 `3`；`batch=1` 默认 `1` |
| `--warmup` | 预热时长（秒），预热期不计入统计 | `10` |
| `--seconds` | 有效采集窗口时长（秒） | `video`: `60`；`benchmark`: `360` |
| `--output` | `metrics.csv` 与 `summary.json` 输出目录 | `results/<mode>` |
| `--vlm-duty-pct` | VLM 宏占空比百分比，取值 `[0, 100]`（`0` 仅跑 CV 不启动 VLM，`100` 全速满载） | `100.0` |
| `--vlm-cv-guard-fps` | CV FPS 保护阈值：当 CV 瞬时速率低于该值时向 VLM 插入保护休眠（`0` 关闭） | `0.0` |
| `--vlm-cv-guard-sleep-ms` | 触发 `--vlm-cv-guard-fps` 保护时的单次休眠时长（ms） | `50.0` |
| `--cv-cpu-cores` | 可选 CV 子进程 Linux CPU 亲和核心列表（如 `0-5`） | 不绑定 |
| `--vlm-cpu-cores` | 可选 VLM 子进程 Linux CPU 亲和核心列表（如 `6-7`） | 不绑定 |
| `--vlm-nice` | VLM 子进程 `nice` 增量，取值 `[0, 19]` | `0` |

> 如需一次性运行单拓扑（`4b` 或 `9b`）的 4 图冒烟 + 360 s 峰值 + 0%–100% 11 档占空比 + 降波动 A/B 对照（共 19 项），请直接使用 `./scripts/run_llamacpp_duty_sweep.sh --profile 4b|9b [--set-work-mask] [--dry-run]`（`4b` 与 `9b` 默认 `work_mask=8706`，自动兼容 `soph_vpss` / `cv186x_vpss` 节点，可通过 `LLAMACPP_VPSS_WORK_MASK` 覆盖）。

输出字段说明：
- `metrics.csv`：每秒记录 `second`、`elapsed`、`decode_fps`、`cv_fps`、`vlm_active`（0/1）、`cpu_pct`、`temperature_mC`、`tpu0..tpu3`、`npu_bytes`、`vpp_bytes`（若当前用户无 debugfs 权限则对应列留空）。
- `summary.json`：记录 `mode`、`vlm_backend`、`cv_slots`、总解码 FPS、CV 全量抖动 `cv_jitter`（`mean / p5 / p50 / p95 / std / cv_pct`）及活跃/空闲分段 `cv_active` / `cv_idle`、`vlm_duty_target_pct` / `vlm_duty_actual_pct` / `vlm_active_seconds` / `vlm_guard_hits`、严格窗内 `images_per_min`、`malformed_groups`、逐组耗时数组 `groups`（`restore_ms` / `tokenize_ms` / `vit_ms` / `prefill_build_ms` / `prefill_ms` / `decode_ms` / `http_overhead_ms` / `cache_n`），以及停机剖析汇总 `vlm_profile`。

### 4.4 `web` 与 `switch`：Web UI 与热切换

```bash
./scripts/run.sh --mode 4b web --input datasets/16scenes --streams 64 --host 0.0.0.0 --port 18080
./scripts/run.sh --mode 9b switch --url http://127.0.0.1:18080
```

| 参数 / 接口 | 说明 | 默认值 |
|---|---|---|
| `--host` / `--port` | Web 服务监听地址与端口（板端 `:8080` 若被占用请改用 `--port 18080`） | `127.0.0.1` / `8080` |
| `switch --url` | 向运行中的 Web 服务发送热切请求 | `http://127.0.0.1:8080` |
| `GET /` | 响应式监控与切换页面 | — |
| `GET /favicon.ico` | 返回 `204 No Content`，保持浏览器控制台零报错 | — |
| `GET /api/status` | 返回当前拓扑、`vlm_backend`、`decode_fps`、`cv_fps`、4 核利用率、每核预览与最近一组精筛结果 | — |
| `POST /api/mode` | 请求体 `{"mode": "4b"}` 或 `{"mode": "9b"}`，自动沿用当前运行时参数，等待旧线程、解码器与子进程完整释放后切换并返回 `{"mode": ..., "vlm_backend": "llamacpp"}` | — |

## 5. 单元测试

在 `application/CV_VLM_Refine/` 目录执行（无需 CV84X6 硬件，共 **71 项**）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v -p no:cacheprovider python/tests
```

覆盖范围：
- **`test_refine.py`（54 项）**：双拓扑核心校验、`--config`/`--dev_id`/`--threshold`/`--cv-slots` CLI 解析与边界校验、`RefineStatus` 错误码映射与 32 GB 排查提示、C++ `cpp/source.cpp` 强符号 `refine_status`/`refine_error` 与多槽 ABI / 部分初始化回滚 / `-Wsign-compare -Werror` 编译 / `if_memset` 几何切换与 CSC 失败重置、Python 3 槽重叠状态机 / 预处理后立即 `frame_free` / 4 阶段故障注入无死锁、严格判定解析、`BMRT_CORE_FIXED_NEURON=0` 注入、`bm-tpu` / `bm-sophon` 双路径 TPU 遥测、`CVProcess` 进程隔离往返与启动异常清理、无泄漏热切与异常回滚、帧引用释放、`/favicon.ico` 204、无隐藏文件幂等 `download.sh`（含 `unzip` 与 `zipfile` 两条路径）及 `metrics.csv`/`summary.json` 汇总；
- **`test_llamacpp_vlm.py`（17 项）**：宿主机 `g++ -std=c++17 -O2 -Wall -Wextra -Werror` 实编 `cpp/vlm_llamacpp.cpp` + 4 个 mock `.so`（`libggml-base`/`libggml`/`libllama`/`libmtmd`）端到端测试（验证零环境变量 `ggml_backend_load`、`.so.1` 回退、Path 2B GGUF 反量化 + 4D M-RoPE `[t, y, x, z]`、Path 2A `llama_batch_ext`、`device`/`direct`/`clear` 快照、D3/D6 `count=1..4` 2-Logit 解码与零泄漏析构）、Python 独立 `--direct-worker` 子进程零 JPEG 往返与配置/环境变量优先级（含 `LLAMACPP_URL` 自动回退 `server`）、旧配置与已废弃参数拒绝校验、官方 `.deb` 路径发现、`LLAMA_CACHE` 回退、`CV84X6_CORE_LIST` 物理核重叠拦截、`server` 回退模式协议与传图格式、子进程 `SIGTERM`/`SIGKILL` 回收与 `[cv84x6-*]` 剖析落盘、`pipeline`/`webui` 热切回收、`DutyPacer` 占空比/分段抖动统计以及 `download.sh` / `run.sh` / `run_llamacpp_duty_sweep.sh`（默认 `work_mask=8706` 及覆盖）校验。
