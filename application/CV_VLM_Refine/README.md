# CV_VLM_Refine 例程

## 目录

- [CV_VLM_Refine 例程](#cv_vlm_refine-例程)
  - [目录](#目录)
  - [简介](#简介)
  - [特性](#特性)
  - [1. 工程目录](#1-工程目录)
  - [2. 运行环境准备](#2-运行环境准备)
    - [2.1 硬件、SDK 与依赖](#21-硬件sdk-与依赖)
    - [2.2 32 GB CV84X6 内存分区配置](#22-32-gb-cv84x6-内存分区配置)
  - [3. 准备模型与运行环境](#3-准备模型与运行环境)
    - [3.1 安装 `cv84x6-gguf-jit v1.0.0` 官方双 `.deb` 与准备 GGUF 权重](#31-安装-cv84x6-gguf-jit-v100-官方双-deb-与准备-gguf-权重)
    - [3.2 下载 CV 初筛模型与测试数据集](#32-下载-cv-初筛模型与测试数据集)
    - [3.3 可选：基于官方 TPU-MLIR 自行编译 CV 初筛模型](#33-可选基于官方-tpu-mlir-自行编译-cv-初筛模型)
  - [4. 编译与运行](#4-编译与运行)
    - [4.1 编译原生 C++ 共享库](#41-编译原生-c-共享库)
    - [4.2 单组四图精筛验证](#42-单组四图精筛验证)
    - [4.3 多路视频分析与 Web UI 在线切换](#43-多路视频分析与-web-ui-在线切换)
    - [4.4 多路联合性能压测与 0%–100% 占空比扫频](#44-多路联合性能压测与-0100-占空比扫频)
    - [4.5 免设备单元测试](#45-免设备单元测试)
  - [5. 性能测试结果](#5-性能测试结果)
    - [5.1 模型单组性能与 Web UI 双向热切验证](#51-模型单组性能与-web-ui-双向热切验证)
    - [5.2 32 GB 真机全栈实测（64 路 / 80 路 3 槽异步 CV + Direct VLM）](#52-32-gb-真机全栈实测64-路-80-路-3-槽异步-cv-direct-vlm)
    - [5.3 0%–100% VLM 占空比 11 档实测曲线](#53-0100-vlm-占空比-11-档实测曲线)
  - [6. FAQ](#6-faq)

## 简介

`CV_VLM_Refine` 是面向 **CV84X6 SoC（以 32 GB SE13-32 为主基线，兼容 64 GB SE13-64 / EVB）** 打造的「**多路 3 槽异步 CV 初筛 + `llama.cpp` C++ Direct 四图联合精筛**」完整应用例程。硬件解码器并行解码多路 H.264/H.265 视频流并输出 FBC 压缩帧，由 `PP-YOLOE-M`（INT8）进行高吞吐目标初筛；命中候选目标后在 `448×448` 绿框画幅上攒满 4 帧原始 RGB888 图像，送入 `Qwen3.5` 做二次语义复核，在保持高并发视频接入能力的同时大幅降低传统 CV 告警误报。

本例程采用 **「C++ 原生共享库（`cpp/build/librefine.so`）+ 官方 `cv84x6-gguf-jit v1.0.0` 双 `.deb` + Python 编排与 Web 服务（`python/`）」** 混合架构，内置两套物理核严格隔离的部署方案，支持通过 Web UI 或命令行在线零泄漏热切：

- **4B (`1+3`) 方案**：`Qwen3.5-4B-Q4_K_M` 独占 `core 0`（1 核），`PP-YOLOE-M` 独占 `core 1, 2, 3`（3 核），80 路满载实测 **CV `322.80 FPS`、VLM `64.00 张/分`**，优先保障更高 CV 吞吐；
- **9B (`2+2`) 方案**：`Qwen3.5-9B-Q4_K_M` 独占 `core 0, 1`（2 核），`PP-YOLOE-M` 独占 `core 2, 3`（2 核），80 路满载实测 **CV `217.07 FPS`、VLM `84.00 张/分`**（64 路达 **`88.00 张/分`**），兼顾更强复杂语义理解与更高精筛吞吐。

在 VLM 推理侧，本例程全面采用开源项目 [zfsopv/cv84x6-gguf-jit](https://github.com/zfsopv/cv84x6-gguf-jit)（Apache-2.0）发布的 **`v1.0.0` 官方双 `arm64` `.deb`**（`cv84x6-llama-cpp_1.0.0_arm64.deb` + `libggml-cv84x6_1.0.0_arm64.deb`，隔离安装于 `/opt/sophon/cv84x6-llama-cpp/{bin,lib}`，仓库内零预编译二进制携带），**免 VLM `tpu-mlir` 编译**，零手动环境变量直跑标准开源 `Qwen3.5-4B/9B-Q4_K_M.gguf` 与 `mmproj-BF16.gguf`。默认通过独立子进程内的 `cpp/vlm_llamacpp.cpp` 以零头文件 `dlopen` 直链官方 `.deb` 自带的 `libllama.so` + `libmtmd.so`（`transport="direct"`，同时保留 `transport="server"` 兼容回退），实现原始 RGB888 零 JPEG/零 HTTP 直传、Path 2B 单批 Prefill（`10 → 1` 次）、`ON_DEVICE` 98-token `system` KV+GDN 状态快照与 D3（`3 × 2-token`）2-Logit 直读解码，全程 `fallback_total=0`、`malformed=0`。

![CV_VLM_Refine 系统架构](./pics/architecture.png)

**第三方开源模型与运行时来源声明**：
- **CV 初筛模型（PP-YOLOE-M）**：基于百度飞桨 [PaddleDetection PP-YOLOE](https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.6/configs/ppyoloe)（`ppyoloe_crn_m_300e_coco`，Apache-2.0 License）。
- **VLM 精筛模型（Qwen3.5-4B / Qwen3.5-9B GGUF）**：基于阿里巴巴通义千问 [Qwen3.5](https://www.modelscope.cn/collections/Qwen/Qwen35) 及社区标准 GGUF 权重（[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)、[unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)，Apache-2.0 License）。
- **CV84X6 GGUF NPU 运行时**：基于 [zfsopv/cv84x6-gguf-jit `v1.0.0`](https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0) 官方双 `.deb`（上游未修改 `ggml-org/llama.cpp v1.2.0` MIT + `libggml-cv84x6` Apache-2.0）。

## 特性

- **全面 `llama.cpp` C++ Direct 引擎（免 VLM 模型编译，零 `.deb` 头文件依赖）**：`cpp/vlm_llamacpp.cpp` 通过最小 C ABI（`cpp/llamacpp_direct_abi.h`）运行时 `dlopen` 官方 `.deb` 的 `libllama.so` + `libmtmd.so` 并显式调用 `ggml_backend_load` 加载 CV84X6 NPU 插件，在独立子进程中以二进制管道直传原始 `448×448` RGB888 帧（零 JPEG/HTTP），实现 Path 2B 单批 Prefill、`ON_DEVICE` 98-token 状态快照与 D3 2-Logit 直读解码（并保留 `LLAMACPP_TRANSPORT=server` / `LLAMACPP_URL` 回退开关）
- **3 槽异步 CV 流水线（`cv_slots=3`）+ 四核物理与进程隔离**：每个物理 CV 核（`CVProcess`）内部以 3 槽独立输入/输出/FBD `scratch` 缓冲区（`free -> prepared -> completed -> free`，几何不变自动 `if_memset=0`，预处理完毕立即释放 `Frame*`）将 VPP 预处理、专用单 SDK 线程 TPU 推理与 CPU 后处理三段重叠，80 路满载 CV 核利用率拉满至 `95.9%–98.0%`；每核独立子进程结合 `RequestIsolatedDevice()` / `bm_set_core_affinity` 与 `CV84X6_CORE_LIST` 强排他物理绑核，根治 `SophonSDK 2.4` 同进程多 `bmrt` 上下文串扰与 `bm free gmem failed`
- **CV84X6 32 GB 主基线适配**：完整校验 32 GB 出厂默认分区（开箱稳跑 `≤ 64` 路）与 `memory_edit.sh` 推荐分区（`12G NPU / 8G VPP / ~10G OS`，充裕支撑 80 路 4B/9B，9B NPU ION 余量 `2.84 GiB`、`MemAvailable > 8.4 GiB`）；默认下载体积仅 `~126 MB`（`cv` + `datasets`）
- **双内核路径自动兼容**：同时兼容新旧 CV84X6 内核的 TPU 诊断路径（`/proc/bmtpu{dev_id}/kernel_info` 与 `/proc/bmtpu/kernel_info`）、TPU 利用率 sysfs（`/sys/class/bm-tpu` 与 `/sys/class/bm-sophon`）及 VPSS 掩码节点（`soph_vpss` 与 `cv186x_vpss`）
- **4B (`1+3`) / 9B (`2+2`) 零泄漏在线热切**：实测 16 路 Web UI 双向热切耗时 `12.91 / 10.97 s`，切档前完整关闭并回收旧进程与全部 ION 显存（`0 B` 泄漏、`mbox fails = 0`），支持 Web UI 一键切档与 CLI 远程切档
- **零 `sophon-sail` & 零 `tokenizers` 依赖**：C++ 原生库直连 `libbmrt.so`、`libbmlib.so`、`libbmcv.so`、Sophon FFmpeg（`output_format=101` FBC 压缩输出）与 `libdl`；Python 仅依赖 `numpy`、`Pillow`、`Flask`、`pytest`
- **0%–100% VLM 占空比控制与完整工程化工具链**：支持 `--vlm-duty-pct 0..100`、`--vlm-cv-guard-fps` / CPU 绑核 / `nice` 调控、逐秒遥测 `metrics.csv` + 严格窗内 `summary.json`、响应式中文 Web UI 及 **71 项**免设备单元测试（含宿主机 C++ 实编 + 4 mock `.so` 端到端测试）

## 1. 工程目录

```text
CV_VLM_Refine
├── README.md                          # 本例程主说明文档（32 GB 基线 + 3 槽异步 CV + llama.cpp Direct）
├── .gitignore
├── pics
│   ├── architecture.png               # 系统架构与 32 GB 内存布局总览图
│   └── webui_4b.png                   # CV84X6 32 GB 真机 Web UI 实时运行截图（4B 1+3 · llama.cpp Direct · 3 槽异步 CV）
├── configs
│   ├── cv84x6_4b_1plus3.json          # 4B (1+3) 默认配置（transport=direct, 2b+d3+device）
│   └── cv84x6_9b_2plus2.json          # 9B (2+2) 默认配置（transport=direct, 2b+d3+device）
├── cpp
│   ├── README.md                      # C++ 原生库编译、RefineStatus 错误码与 C ABI 说明
│   ├── CMakeLists.txt                 # CV84X6 SoC 原生 / 交叉编译配置（零 .deb 头文件依赖）
│   ├── status.h                       # 无 SDK 依赖的 RefineStatus、错误诊断与 Guard/Require 封装
│   ├── runtime.h                      # BMRT_CORE_FIXED_NEURON=0、/proc/bmtpu{dev_id} HWQ 独占与物理绑核封装
│   ├── box.h                          # PP-YOLOE-M 多尺度 DFL + Sigmoid 解码
│   ├── source.cpp                     # 多路 H.264/H.265 FBC 硬解、3 槽异步 VPSS 预处理（if_memset=0）与 CV 检测
│   ├── llamacpp_direct_abi.h          # 对齐 ggml-org/llama.cpp v1.2.0 的最小 C ABI 声明（零 .deb 头文件依赖）
│   └── vlm_llamacpp.cpp               # dlopen 直链官方 .deb libllama+libmtmd 引擎（Path 2B 单批 Prefill + D3 2-Logit）
├── python
│   ├── README.md                      # Python CLI 参数、配置项、Web API 与单测说明
│   ├── main.py                        # 统一命令行入口（group / video / web / switch / benchmark）
│   ├── config.py                      # 双拓扑配置加载、参数校验与核心排他检查
│   ├── native.py                      # ctypes 绑定 librefine.so（多槽 CV、Source 与 llamacpp_vlm_* 直调）
│   ├── llamacpp_vlm.py                # 独立子进程 Direct 直调（默认）+ server 回退、LLAMA_CACHE 发现与 [cv84x6-*] 解析
│   ├── vision.py                      # 四图精筛提示词、Candidate 结构与严格判定解析
│   ├── pipeline.py                    # 每核独立 CVProcess（3 槽异步重叠）/ VLM 隔离、bm-tpu/bm-sophon 遥测、DutyPacer 与热切
│   ├── benchmark.py                   # 固定时长遥测采样、0%–100% 占空比与分段抖动统计汇总
│   ├── webui.py                       # Flask Web 服务与 REST API
│   ├── webui.html                     # 响应式桌面/移动端监控与模式切换页面
│   ├── requirements.txt               # 精简 Python 依赖清单（numpy / Pillow / Flask / pytest）
│   └── tests
│       ├── test_refine.py             # 核心管线、3 槽异步 CV 与 C++ source.cpp 免设备单元测试（54 项）
│       └── test_llamacpp_vlm.py       # Direct C++ mock .so + server 回退、占空比与脚本免设备单元测试（17 项）
└── scripts
    ├── download.sh                    # DFSS 下载 CV 模型/测试集；llamacpp [--install-deb] 校验安装官方 v1.0.0 双 .deb
    ├── gen_cv_bmodel_mlir.sh          # 可选：官方 tpu-mlir 编译 PP-YOLOE-M INT8 BModel（支持 CALI_DATASET）
    ├── run.sh                         # 统一开箱运行封装（支持 --dry-run）
    ├── run_llamacpp_duty_sweep.sh     # 单拓扑 360 s 峰值 + 0%–100% 11 档占空比扫频脚本
    └── cali
        └── ppyoloe_m.cali             # PP-YOLOE-M INT8 预设量化标定表
```

## 2. 运行环境准备

### 2.1 硬件、SDK 与依赖

本例程面向 **CV84X6 SoC 平台（以 32 GB SE13-32 为主基线，兼容 64 GB SE13-64 / EVB）**，依赖如下：

- **SophonSDK**：`SophonSDK(CV84X6) 2.4`（`libsophon >= 0.4.16`，需包含 `bm_set_core_affinity` 接口，内核 `soph_vc_drv` 需支持目标并发解码路数）、`sophon-ffmpeg`、`bmcv`
- **CV84X6 GGUF 运行时**：开源项目 [zfsopv/cv84x6-gguf-jit `v1.0.0`](https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0) 官方双 `arm64` `.deb` 安装包（见 [3.1 节](#31-安装-cv84x6-gguf-jit-v100-官方双-deb-与准备-gguf-权重)），安装后零手动环境变量即可运行
- **编译工具**：`cmake >= 3.13`、`g++`（支持 C++17）
- **Python**：Python 3.10 及以上（**无需安装 `sophon-sail` 与 `tokenizers`**）

SDK 基础环境搭建可参考 [环境安装指南](../../docs/Environment_Install_Guide.md)。在 `application/CV_VLM_Refine/` 目录安装 Python 依赖：

```bash
python3 -m pip install -r python/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

多路视频并发运行时（64–80 路 + Web UI），请先放宽单进程文件描述符上限：

```bash
ulimit -n 4096
```

### 2.2 32 GB CV84X6 内存分区配置

32 GB CV84X6（SE13-32，`cv84x6_se13v1_32G.dts`，总 DDR `32,768 MiB`）支持两种内存布局，请按目标并发路数选择：

| 布局 | 配置方式 | NPU ION 上限 | VPP ION 上限 | Linux OS 可用 RAM | 适用场景 |
|---|---|---:|---:|---:|---|
| **32 GB 出厂默认布局** | 无需修改（`cv84x6_se13v1_32G.dts`） | `24,320 MiB` (`23.75 GiB`) | `4,094 MiB` (`4.00 GiB`) | 约 `2.6–3.2 GiB` | **开箱稳跑 `≤ 64` 路** 4B / 9B（得益于 `v1.0.0` 流式加载，64 路实测 VPP `~3.0 GiB`、`MemAvailable > 720 MiB`） |
| **32 GB 推荐布局** | `memory_edit.sh -c -npu 12288 -vpu 0 -vpp 8190` | `12,288 MiB` (`12.00 GiB`) | `8,190 MiB` (`8.00 GiB`) | 约 `10,035–10,565 MiB` (`~10 GiB`) | **80 路高并发满载 4B / 9B**（4B NPU `6.48 GiB` 余 `+5.52 GiB`，9B NPU `9.16 GiB` 余 `+2.84 GiB`，VPP 余 `+4.24 GiB`，`MemAvailable > 8.4 GiB`） |

如需在 32 GB 设备上稳定运行 **80 路高并发**，请使用板端 `/opt/sophon/memory_edit/memory_edit.sh`（v2.12.3）调整分区并重启生效：

```bash
cd /opt/sophon/memory_edit
./memory_edit.sh -p                                 # 查看当前内存分区
sudo cp /boot/boot.itb /data/boot.itb.bak.stock32g  # 建议先备份原启动镜像
sudo ./memory_edit.sh -c -npu 12288 -vpu 0 -vpp 8190
sudo cp /opt/sophon/memory_edit/boot.itb /boot/boot.itb && sync
sudo reboot
```

> **注意**：
> 1. `-vpu 0` 为 `memory_edit.sh v2.12.3` 的必填参数（7 参数形式），缺省会触发参数校验报错；修改前请备份原 `/boot/boot.itb`。
> 2. 64 GB CV84X6 设备（SE13-64 / 64 GB EVB）无需调整分区，开箱即可全模式运行。
> 3. 更多内存分区工具说明可参考 [SoC 内存修改工具文档](https://doc.sophgo.com/sdk-docs/v24.04.01/docs_latest_release/docs/SophonSDK_doc/zh/html/appendix/2_mem_edit_tools.html#)。

## 3. 准备模型与运行环境

### 3.1 安装 `cv84x6-gguf-jit v1.0.0` 官方双 `.deb` 与准备 GGUF 权重

本例程 VLM 推理**无需执行 `tpu-mlir` 编译，且无需从源码编译 `llama.cpp`**，直接在 CV84X6 开发板安装开源项目 [zfsopv/cv84x6-gguf-jit `v1.0.0`](https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0) 发布的双 `arm64` `.deb` 安装包即可：

| 官方 Release 资产 | 字节数 | SHA-256 | 说明 |
|---|---:|---|---|
| `cv84x6-llama-cpp_1.0.0_arm64.deb` | `8,494,720` | `296caeb090e7ad12a84812dec2ac1393b1105ebbdc628efb3f0c4d1ae1f43f26` | 零改动上游 `llama.cpp v1.2.0` 工具链与私有共享库（`libllama.so` / `libmtmd.so` / `libggml*.so`，`$ORIGIN` `RUNPATH`） |
| `libggml-cv84x6_1.0.0_arm64.deb` | `672,228` | `19e9db00adee83f47bcd4098c11f03a7afb02a6abca0cfb7724773a9ece85e28` | 原生 CV84X6 4 核 NPU 外置 GGML 动态插件（仅链 `libggml-base.so.1` 与 `libbmlib.so.0`，0 `libbmrt.so`） |

1. **一键校验并安装官方双 `.deb`**（在 CV84X6 开发板执行）：

```bash
chmod +x scripts/*.sh
# 方式 A：通过脚本自动拉取官方 Release、校验 SHA256SUMS 与固定摘要并 apt 安装
./scripts/download.sh llamacpp --install-deb

# 方式 B：手动下载安装
BASE="https://github.com/zfsopv/cv84x6-gguf-jit/releases/download/v1.0.0"
curl -fSLO "${BASE}/SHA256SUMS"
curl -fSLO "${BASE}/cv84x6-llama-cpp_1.0.0_arm64.deb"
curl -fSLO "${BASE}/libggml-cv84x6_1.0.0_arm64.deb"
sha256sum -c SHA256SUMS
sudo apt-get install -y ./cv84x6-llama-cpp_1.0.0_arm64.deb ./libggml-cv84x6_1.0.0_arm64.deb

# 生效全局环境并零手动环境变量验证 CV84X6 NPU 识别
source /etc/profile
llama-cli --list-devices
```

双包全部隔离安装在 `/opt/sophon/cv84x6-llama-cpp/{bin,lib}`，不写入 `/usr/bin` 或 `/usr/lib`，并通过 `/etc/profile.d/` 与 `/etc/environment.d/` 自动导出 `PATH`、`GGML_BACKEND_PATH` 与 `LLAMA_CACHE=/data/llama-data`（在 `sudo` 或剥离环境的非登录 shell 下，`cpp/vlm_llamacpp.cpp` 也会自动发现默认目录并显式调用 `ggml_backend_load` 加载 NPU 插件）。

2. **放置标准开源 GGUF 权重**：
   - 从 HuggingFace（或 ModelScope 镜像）下载 `Qwen3.5-4B-Q4_K_M.gguf`、`Qwen3.5-4B-mmproj-BF16.gguf`（及 9B 对应文件），放置于 `models/CV84X6/gguf/` **或** `${LLAMA_CACHE:-/data/llama-data}/`（运行时按文件名自动回退查找）；
   - 运行 `./scripts/download.sh llamacpp` 一键核验双 `.deb`、`libggml-cv84x6.so` 与四份 GGUF 权重是否齐全。

### 3.2 下载 CV 初筛模型与测试数据集

在 `application/CV_VLM_Refine/` 目录执行（默认仅拉取 CV 模型与开箱数据集，约 `126 MB`）：

```bash
# 一键下载 CV 初筛模型 + 开箱测试集，并自动核验官方双 .deb 与 GGUF 权重状态
./scripts/download.sh

# 也可按需下载指定子包：
./scripts/download.sh cv                      # PP-YOLOE-M INT8 1-core (batch 8 与 batch 1，约 46 MB)
./scripts/download.sh datasets                # 4B/9B 单组四图样例与 4 条代表测试视频（约 80 MB）
./scripts/download.sh scenes                  # 16 场景 1080p 2-4 Mbps 标准压测源（约 219 MB）
./scripts/download.sh llamacpp                # 检测官方 v1.0.0 双 .deb 安装状态与本地/LLAMA_CACHE GGUF 权重
./scripts/download.sh llamacpp --install-deb  # 下载、校验 SHA-256 并 apt 安装官方 v1.0.0 双 .deb
```

> `download.sh` 通过核验真实产物文件实现幂等跳过，不生成额外隐藏标记文件；如未安装 `unzip`，脚本会自动回退使用 `python3 -m zipfile` 解压。执行标准 64/80 路压测前请额外运行 `./scripts/download.sh scenes`。

下载完成后的 `models/` 与 `datasets/` 目录结构如下：

```text
├── models
│   └── CV84X6
│       ├── ppyoloe_m_int8_1core_b8_u8in.bmodel  # PP-YOLOE-M INT8 1-core (batch=8, 主力)
│       ├── ppyoloe_m_int8_1core_b1_u8in.bmodel  # PP-YOLOE-M INT8 1-core (batch=1, 兜底)
│       └── gguf                                 # GGUF 本地目录（亦自动回退查找 LLAMA_CACHE=/data/llama-data）
│           ├── Qwen3.5-4B-Q4_K_M.gguf
│           ├── Qwen3.5-4B-mmproj-BF16.gguf
│           ├── Qwen3.5-9B-Q4_K_M.gguf
│           └── Qwen3.5-9B-mmproj-BF16.gguf
└── datasets
    ├── 1plus3_4b/manifest.json                  # 4B 单组四图精筛标准样例 (4b_g13)
    ├── 2plus2_9b/manifest.json                  # 9B 单组四图精筛标准样例 (9b_g27)
    ├── videos/                                  # 4 条代表性 1080p 测试视频
    └── 16scenes/                                # 16 场景 1080p 2-4 Mbps 压测视频（scenes 子包）
```

DFSS 公共目录 `open@sophgo.com:sophon-demo/application/CV_VLM_Refine/` 下的资产清单：

| 文件名 | 用途 | 字节数 | SHA-256 |
|---|---|---:|---|
| `CV84X6_cv.zip` | PP-YOLOE-M INT8 1-core（`b8` 与 `b1`） | `46,256,289` | `85e25a06dd836a27763cc0e9e0dd48ee80309171eef48b2b79ff3a69d52cc2e4` |
| `datasets.zip` | 单组样例（`1plus3_4b` / `2plus2_9b`）与 4 条代表视频 | `80,340,203` | `f1d84e5b45d2bc158465d0a3607899d7db6d23e6eb990d09052c8484007e5726` |
| `datasets_16scenes_3mbps.zip` | 16 场景 1080p 2–4 Mbps 标准压测源 | `219,100,743` | `6c9a275f8c84b03dd79dd3757a9a5bf13c03e934b6926bfd4738a4da9faafdba` |

### 3.3 可选：基于官方 TPU-MLIR 自行编译 CV 初筛模型

VLM 权重直接采用开源 GGUF，**无需编译**；仅当需要自定义重编 CV 初筛模型 `PP-YOLOE-M` INT8 BModel 时，可在 x86 主机 Docker 环境（参考 [TPU-MLIR 环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建) 与 [量化标定指南](../../docs/Calibration_Guide.md)）导出 `ppyoloe_crn_m_300e_coco` ONNX 后执行：

```bash
# 方式 A：使用内置标定表编译 INT8 1-core（同时生成 batch=8 与 batch=1）
./scripts/gen_cv_bmodel_mlir.sh /path/to/ppyoloe_m.onnx scripts/cali/ppyoloe_m.cali models/CV84X6

# 方式 B：基于自定义标定图像目录重新标定并编译
CALI_DATASET=/path/to/cali_images ./scripts/gen_cv_bmodel_mlir.sh /path/to/ppyoloe_m.onnx
```

## 4. 编译与运行

本例程为 **C++ 原生库 + Python 编排** 协同架构：先在板端编译 `cpp/build/librefine.so`（同时承担多路硬件 FBC 解码、3 槽异步 PP-YOLOE-M 初筛，以及 `dlopen` 直链官方 `.deb` 的 Direct VLM 引擎，**编译本身零 `.deb` 头文件依赖**），再由 `scripts/run.sh`（或直接调用 `python3 python/main.py`）统一启动。详细 C++ 接口与 Python 参数可分别查阅 [cpp/README.md](./cpp/README.md) 与 [python/README.md](./python/README.md)。以下命令均在 `application/CV_VLM_Refine/` 根目录执行。

### 4.1 编译原生 C++ 共享库

```bash
cmake -S cpp -B cpp/build -DTARGET_ARCH=soc
cmake --build cpp/build -j2
```

> 若板端运行时镜像将 FFmpeg 头文件置于非默认路径，可传入 `-DFFMPEG_INCLUDE_DIR=/path/to/ffmpeg/include`，详见 [cpp/README.md](./cpp/README.md)。

### 4.2 单组四图精筛验证

```bash
# 安装官方 v1.0.0 双 .deb 后零手动环境变量直接开箱运行（默认 transport=direct）
./scripts/run.sh --mode 4b group datasets/1plus3_4b/manifest.json
./scripts/run.sh --mode 9b group datasets/2plus2_9b/manifest.json

# 亦支持显式指定配置文件、设备号与置信度阈值：
BMRT_CORE_FIXED_NEURON=0 python3 python/main.py \
  --config configs/cv84x6_4b_1plus3.json --dev_id 0 --threshold 0.5 \
  group datasets/1plus3_4b/manifest.json
```

实测输出示例（4B/9B 均 `4/4` 精确匹配 `["是","是","是","否"]` 与 `["是","是","否","是"]`；原始 RGB888 直传 + Path 2B 单批 Prefill + D3 3 步 2-Logit 解码，`http_overhead_ms = 0.0`）：

```json
{"answers": ["是", "是", "是", "否"], "elapsed_ms": 2776.1, "vit_ms": 1006.5, "prefill_ms": 1489.1, "decode_ms": 243.3, "http_overhead_ms": 0.0}
{"answers": ["是", "是", "否", "是"], "elapsed_ms": 2509.1, "vit_ms": 850.2, "prefill_ms": 1397.2, "decode_ms": 219.6, "http_overhead_ms": 0.0}
```

> 停机排空 `[cv84x6-ggml-stats]` / `[cv84x6-prof-vit]` / `[cv84x6-prof-pp]` 后随结果附加 `vlm_profile` 统计，确认 `fallback_total=0` 及真实各阶段耗时。如需回退 `llama-server` HTTP 模式对照或连接外部服务，可设置 `LLAMACPP_TRANSPORT=server` 或 `LLAMACPP_URL=http://...`。

### 4.3 多路视频分析与 Web UI 在线切换

```bash
# 1. 命令行 60 秒多路分析（32 GB 出厂默认布局推荐 ≤ 64 路；12G/8G 推荐布局可设为 80 路）
./scripts/run.sh --mode 4b video --input datasets/videos --streams 16 --seconds 60

# 2. 启动 Web UI（若板端 8080 被占用请指定 --port 18080）
./scripts/run.sh --mode 4b web --input datasets/16scenes --streams 64 --host 0.0.0.0 --port 18080

# 3. 在另一终端一键在线热切（等待旧进程与 ION 精确归零后拉起目标拓扑）
./scripts/run.sh --mode 9b switch --url http://127.0.0.1:18080
./scripts/run.sh --mode 4b switch --url http://127.0.0.1:18080
```

浏览器访问 `http://<设备IP>:18080` 可实时查看总解码 FPS、CV 检测 FPS、4 核 TPU 利用率、各 CV 核实时检测框预览、最近一组四图精筛结论，并点击右上角按钮在线热切 `4B · 1+3` / `9B · 2+2`：

![CV_VLM_Refine Web UI 实拍效果（4B 1+3 · 16 路 · llama.cpp Direct · 3 槽异步 CV）](./pics/webui_4b.png)

### 4.4 多路联合性能压测与 0%–100% 占空比扫频

拉取标准 16 场景 3 Mbps 源（`./scripts/download.sh scenes`）并停止 Web 服务后执行（32 GB 出厂默认布局建议 `--streams 64`，配置 `12G NPU / 8G VPP` 推荐布局后可设为 `--streams 80`）：

```bash
# 1. 60/360 秒满载联合压测（默认 cv_slots=3 + transport=direct）
for mode in 4b 9b; do
  ./scripts/run.sh --mode "$mode" benchmark \
    --input datasets/16scenes --streams 80 --batch 8 --warmup 10 --seconds 60 \
    --output "results/$mode"
done

# 2. 指定 VLM 占空比压测（--vlm-duty-pct 0..100，0 仅跑 CV，100 满载）
./scripts/run.sh --mode 4b benchmark \
  --input datasets/16scenes --streams 80 --batch 8 \
  --warmup 10 --seconds 60 --vlm-duty-pct 50 \
  --output results/4b_duty50

# 3. 单拓扑一键全套扫频（4 图冒烟 + 360 s 峰值 + 0%-100% 11 档占空比 + 降波动 A/B）
#    先加 --dry-run 预览 19 项执行计划；--set-work-mask 默认为 4b/9b 统一配置 work_mask=8706 并在退出时恢复 4095
./scripts/run_llamacpp_duty_sweep.sh --profile 4b --streams 80 --set-work-mask --dry-run
```

输出产物：`results/<mode>/metrics.csv`（逐秒解码/CV FPS、`vlm_active` 标志、4 核 TPU、CPU、NPU/VPP ION、SoC 温度）与 `results/<mode>/summary.json`（严格窗内吞吐、活跃/空闲分段 CV 抖动 `cv_jitter` / `cv_active` / `cv_idle`、逐组 VLM 耗时与 `vlm_profile`）。

### 4.5 免设备单元测试

在任意开发机或板端均可在无硬件依赖下运行 **71 项**单元测试（含 `test_refine.py` 54 项 + `test_llamacpp_vlm.py` 17 项，涵盖宿主机 `g++ -Wall -Wextra -Werror` 实编 `cpp/vlm_llamacpp.cpp` + 4 个 mock `.so` 端到端测试）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider python/tests
```

## 5. 性能测试结果

以下全部实测均直接采自 **32 GB CV84X6 EVB**（`SophonSDK(CV84X6) 2.4` / `libsophon 0.4.16`，安装官方 `cv84x6-llama-cpp_1.0.0_arm64.deb` 与 `libggml-cv84x6_1.0.0_arm64.deb`，标准 16 场景 `1080p@25fps 2–4 Mbps` H.264，FBC ON，4B 与 9B 统一 `work_mask=8706`）。TPU 利用率、设备内存与 CPU 查看方法可参考 [常用指标查看方法](../../docs/Check_Statis.md)。

### 5.1 模型单组性能与 Web UI 双向热切验证

| 模型 / 测试项 | 芯片与核数 | Device Mem | 实测耗时 | 理论吞吐 / 验证结论 |
|---|---|---:|---:|---|
| `ppyoloe_m_int8_1core_b1_u8in.bmodel` | CV84X6 `1-core` | `30.36 MiB` | `6.70 ms / img` | **`149.21 FPS`**（`bmrt_test` PASS） |
| `ppyoloe_m_int8_1core_b8_u8in.bmodel` | CV84X6 `1-core` | `66.92 MiB` | `51.72 ms / batch` (`6.47 ms/img`) | **`154.67 FPS`**（`bmrt_test` PASS） |
| `Qwen3.5-4B-Q4_K_M` Direct 1-core 稳态 (`2b+d3+device`) | CV84X6 `1-core` | `5.82 GiB` peak | **`2,561.2 ms`**（`ViT 900 / PF 1,405 / Dec 229 / HTTP 0`） | 单批 Prefill + 3 步 D3，8 组真值 **`29/30`** + `4b_g13` **`4/4`**，`fallback=0, cache_n=98` |
| `Qwen3.5-9B-Q4_K_M` Direct 2-core 稳态 (`2b+d3+device`) | CV84X6 `2-core` | `8.65 GiB` peak | **`2,104.7 ms`**（`ViT 613 / PF 1,251 / Dec 212 / HTTP 0`） | 单批 Prefill + 3 步 D3，8 组真值 **`29/30`** + `9b_g27` **`4/4`**，`fallback=0, cache_n=98` |
| Web UI 热切（16 路，Direct + 3 槽 CV，`4B → 9B → 4B`） | CV84X6 `4-core` | — | 切档 **`12.91 / 10.97 s`**，单组精筛 **`3.17 / 2.36 s`** | 4 核 TPU 实时显示 `86%/100%×2/98%` 与 `94%×2/98%/96%`，`malformed=0`，停机 **`0 B` 泄漏**，`mbox fails=0` |

### 5.2 32 GB 真机全栈实测（64 路 / 80 路 3 槽异步 CV + Direct VLM）

默认开箱配置（零手动环境变量，`cv_slots=3`、`transport="direct"`、`prefill_mode="2b"`、`decode_mode="d3"`、`restore_mode="device"`、`vit_threads=8`、`mtmd_warmup=false`，`60 s`，全组 `malformed=0`、`fallback=0`、`cache_n=98` 100%、`http=0.0 ms`、退出后 ION 精确归 `0 B`）：

| 32 GB 布局与拓扑 | 路数 / `cv_slots` / 占空比 | 总解码 FPS | CV 均值 FPS（`P5 / P95`） | 4 核 TPU 利用率 (%) | VLM 吞吐（单组 E2E / PF / Dec） | NPU / VPP 峰值 (MiB) | `MemAvailable` 最低 |
|---|---|---:|---|---|---|---:|---:|
| **推荐 `12G/8G`** · **4B `1+3`** | `64` / `3` / `100%` | `1,595.48` | **`333.20`**（`295.5 / 352.6`） | `91.7 / 97.4 / 97.8 / 97.4` | **`68.00 张/分`**（`3,381 / 1,702 / 290 ms`） | `6,596.8 / 3,102.8` | `8,793.5 MiB` |
| **推荐 `12G/8G`** · **9B `2+2`** | `64` / `3` / `100%` | `1,595.16` | **`223.07`**（`191.6 / 240.4`） | `89.0 / 88.9 / 96.6 / 96.2` | **`88.00 张/分`**（`2,592 / 1,492 / 298 ms`） | `9,273.4 / 3,211.7` | `8,745.2 MiB` |
| **推荐 `12G/8G`** · **4B `1+3`** | `80` / `3` / `100%` | `1,993.80` | **`322.80`**（`280.0 / 344.0`） | **`91.8 / 97.4 / 98.0 / 97.4`** | **`64.00 张/分`**（`3,496 / 1,745 / 295 ms`） | `6,638.8 / 3,846.7` | `8,651.9 MiB` |
| **推荐 `12G/8G`** · **9B `2+2`** | `80` / `3` / `100%` | `1,993.37` | **`217.07`**（`183.6 / 240.0`） | **`87.7 / 87.8 / 95.9 / 96.3`** | **`84.00 张/分`**（`2,668 / 1,533 / 303 ms`） | `9,378.8 / 3,825.2` | `8,636.6 MiB` |
| **单变量对照** · **4B `1+3`** | `80` / **`1`** / `100%`（`server` 单槽基线） | `1,994.43` | `168.80` | `87.4 / 49.1 / 48.8 / 49.7` | `52.00 张/分` | `4,992.1 / 3,837.6` | `8,399.1 MiB` |
| **出厂 32G** (`2.6G OS / 4G VPP`) · **4B / 9B** | `64` / `1` / `100%`（`server` 基线） | `1,595.9 / 1,595.8` | `180.67 / 111.87` | `~80 / ~49` | `48.00 / 52.00 张/分` | `4,987 / 7,925`（VPP `~3,070`） | `724 / 782 MiB` |

> **关键设计收益**：
> - **3 槽异步 CV 流水线（`cv_slots=3`）**：将 80 路 CV 核利用率由单槽 `~49%` 拉满至 **`95.9%–98.0%`**（4B `322.80 FPS`、9B `217.07 FPS`），纯 NPU ION 增量仅约 `+280 MiB`（`+93 MiB/CV 核`），VPP 与 OS 内存零增长；
> - **C++ Direct 直调引擎（Path 2B + `ON_DEVICE` 快照 + D3 2-Logit + 零 JPEG/HTTP + `mtmd_warmup=false`）**：彻底消除 `llama-server` 10 段 Prefill 权重重复搬运与 HTTP/JPEG 开销，将 Prefill 压至 **1 次 `llama_decode`**、Decode 压至 **3 次 `2-token`**（`290–303 ms`），80 路 4B/9B 分别达 **`64.00` / `84.00 张/分`**，且在 32 GB `12 GiB` NPU 分区下 4B 仍有 **`+5.52 GiB`**、9B 仍有 **`+2.84 GiB`** 充裕显存余量。

### 5.3 0%–100% VLM 占空比 11 档实测曲线

以下给出 32 GB `12G/8G` 80 路 `work_mask=8706` 下 0%–100% VLM 占空比 11 档弹性调节特性（`120 s`/档，`100%` 为 `360 s` 长稳窗口；全档位 `malformed=0`、`fallback=0`、`cache_n=98` 100%）：

| VLM 目标占空比 | 4B `1+3` CV 均值 FPS | 4B `1+3` VLM 吞吐（张/分） | 9B `2+2` CV 均值 FPS | 9B `2+2` VLM 吞吐（张/分） |
|---:|---:|---:|---:|---:|
| `0%`（仅 CV） | `376.41` | `0.00` | `271.91` | `0.00` |
| `10%` | `373.39` | `2.67` | `266.31` | `2.67` |
| `20%` | `365.27` | `8.00` | `256.53` | `10.67` |
| `30%` | `355.08` | `13.33` | `248.71` | `16.00` |
| `40%` | `347.61` | `16.00` | `240.94` | `21.33` |
| `50%` | `340.66` | `21.33` | `232.71` | `24.00` |
| `60%` | `331.44` | `24.00` | `224.44` | `29.33` |
| `70%` | `322.94` | `29.33` | `216.62` | `37.33` |
| `80%` | `314.93` | `32.00` | `209.47` | `42.67` |
| `90%` | `308.87` | `37.33` | `201.51` | `45.33` |
| `100%`（满载） | **`302.11`** | **`43.33`** | **`192.84`** | **`52.67`** |

> **说明**：上表 11 档扫频基于 `transport="server"` 长稳基线测得，展示了 CV 吞吐随 VLM 占空比严格单调平滑过渡的能力；切换至最新默认 `transport="direct"` 后，80 路 100% 满载进一步跃升至 5.2 节的 **4B `322.80 FPS / 64.00 张/分`** 与 **9B `217.07 FPS / 84.00 张/分`**。性能受输入视频码率、目标密度与散热影响存在正常波动；VLM 吞吐按严格窗内口径统计，仅计入起止时间均落在统计窗口内的完整四图组。

## 6. FAQ

1. **在 32 GB 设备上加载模型或开启 80 路时报内存不足（`RefineStatus -5/-6`）怎么办？**

   32 GB 出厂默认布局（VPP ION `4,094 MiB`）可开箱稳跑 `≤ 64` 路；如需跑 80 路高并发，请按 [2.2 节](#22-32-gb-cv84x6-内存分区配置) 执行 `sudo ./memory_edit.sh -c -npu 12288 -vpu 0 -vpp 8190` 调整至 `12 GiB NPU + 8 GiB VPP` 后重启。

2. **如何安装/升级 `cv84x6-gguf-jit` 官方双 `.deb` 或指定自定义路径？**

   直接运行 `./scripts/download.sh llamacpp --install-deb`（或从 [zfsopv/cv84x6-gguf-jit Releases](https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0) 手动下载安装）即可部署至 `/opt/sophon/cv84x6-llama-cpp/{bin,lib}` 并自动配置全局环境；如需测试自定义源码构建版本，可通过 `LLAMACPP_LIB_DIR`、`LLAMACPP_BACKEND_LIB` 与 `LLAMACPP_SERVER_BIN` 运行时覆盖（环境变量优先于 JSON 配置）。

3. **为什么默认采用 C++ `dlopen` 直调（`transport="direct"`），并保留 `transport="server"` 回退？**

   - 上游 `llama-server` 在因果多模态模型下按图文边界与 GDN 尾部 4-token checkpoint 将一组 4 图拆为 `10` 次独立 `llama_decode`（搬运 10 遍权重）且引入 `~115 ms` HTTP/JPEG 开销。默认 `transport="direct"` 在独立子进程中通过 `cpp/vlm_llamacpp.cpp` 零头文件 `dlopen` 直链官方 `.deb` 的 `libllama.so` + `libmtmd.so`（零改动 `.deb`），以 `mtmd_bitmap_init` 直吃原始 `448×448` RGB888、Path 2B 连续 `batch.embd`（只读 `mmap` GGUF `token_embd.weight` + 4D M-RoPE `[t, y, x, z]`）将 Prefill **`10 → 1` 次**、`ON_DEVICE (flags=2)` 10 ms 恢复 98-token `system` KV+GDN 状态快照、D3（`3 × 2-token`）直读 `logits[id("是")]` vs `logits[id("否")]` 将 Decode 压至 **3 次（`290–303 ms`）**，且关闭 `mtmd_warmup` 再省 `128–219 MiB` NPU ION，使 80 路 4B/9B 分别达 **`64.00` / `84.00 张/分`**、`fallback=0`、`malformed=0`；
   - 如需对接外部 `llama-server` 实例或做 HTTP 对照，设置 `LLAMACPP_TRANSPORT=server` 或 `LLAMACPP_URL=http://...` 即可无缝切换；
   - 在 32 GB 真机 80 路 9B 满载实测中，单核 `work_mask=2` 会触发 `BMCV bm_send_frame fail ret(3)`，统一使用 `work_mask=8706` 后 4B/9B 均长时间零错误满载运行，脚本退出时自动恢复 `4095`（可通过 `LLAMACPP_VPSS_WORK_MASK` 覆盖）。

4. **为什么每个 CV 核与 VLM 都运行在独立子进程中？**

   `SophonSDK 2.4` 的 `libbmrt.so` 在同进程内多个 `bmrt_create` 上下文并发推理时会发生全局状态串扰（导致多核 CV 检测框异常及退出报 `bm free gmem failed`），同时 `libggml-cv84x6.so` 通过 `CV84X6_CORE_LIST` 绑定独立物理核。采用每 CV 物理核独占 `CVProcess` + VLM 独占 `--direct-worker` 子进程可彻底隔离上下文并消除 Python GIL 争抢，退出后 ION 精确归 `0 B`。

5. **运行 64–80 路时报 `Too many open files` 或 Web UI 提示 `:8080` 端口被占用怎么办？**

   分别执行 `ulimit -n 4096` 放宽文件描述符上限，并在启动 Web 服务时传入空闲端口（如 `--port 18080`，`switch` 时配套 `--url http://127.0.0.1:18080`）。另注意若原厂 `soph_vc_drv.ko` 为 64 通道位图版本，循环播放 64 路 MP4 切流瞬间可能短暂申请第 65 个解码句柄，建议实际业务路数留出余量或使用支持 `≥128` 路的驱动版本。

6. **如何查看设备 TPU 利用率、显存占用及排查其他通用问题？**

   请参考 [常用指标查看方法](../../docs/Check_Statis.md) 与 [sophon-demo FAQ](../../docs/FAQ.md)。本例程代码已自动兼容 `/proc/bmtpu{dev_id}/` 与 `/proc/bmtpu/`、`/sys/class/bm-tpu/` 与 `/sys/class/bm-sophon/` 双内核路径。
