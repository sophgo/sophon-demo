# CV_VLM_Refine C++ 原生库说明

本文档介绍 `application/CV_VLM_Refine/cpp/` 原生共享库 `librefine.so` 的环境准备、编译方法、错误码体系与 C ABI 导出接口。本库作为 Python 编排层（`python/`）的底层加速引擎协同工作，完整应用说明见 [主 README](../README.md)，Python 入口见 [python/README.md](../python/README.md)。

> **引擎架构说明**：`librefine.so` 由两套职责清晰、物理核与进程严格隔离的原生模块组成——`source.cpp` 承担多路 H.264/H.265 硬件 FBC 解码、3 槽异步 VPSS 预处理与 `PP-YOLOE-M` INT8 目标初筛；`vlm_llamacpp.cpp` 在独立 VLM 子进程中以零头文件 `dlopen` 直链安装自 [zfsopv/cv84x6-gguf-jit `v1.0.0`](https://github.com/zfsopv/cv84x6-gguf-jit/releases/tag/v1.0.0) 官方双 `.deb` 的 `/opt/sophon/cv84x6-llama-cpp/lib/{libllama.so,libmtmd.so,libggml*.so,libggml-cv84x6.so}`（仅依赖 `libbmlib.so.0`，无 `libbmrt.so` 依赖；**编译 `librefine.so` 本身完全不依赖 `.deb` 头文件或共享库**），并通过 `CV84X6_CORE_LIST` 与 CV 物理核强排他隔离。

## 1. 环境准备

`librefine.so` 直接调用 CV84X6 SoC 原生运行时库，**不依赖 `sophon-sail`**，编译期仅依赖以下组件：

- `libsophon`（`SophonSDK(CV84X6) 2.4` / `libsophon >= 0.4.16`，需包含 `libbmrt.so`、`libbmlib.so`、`libbmcv.so` 及 `bm_set_core_affinity` 接口）
- `sophon-ffmpeg`（`libavformat`、`libavcodec`、`libavutil`，支持 `h264_bm` / `hevc_bm` 与 FBC `output_format=101`）
- `cmake >= 3.13`、`g++`（C++17）

运行期需在板端安装官方 `cv84x6-gguf-jit v1.0.0` 双 `.deb`（见 [主 README 3.1 节](../README.md#31-安装-cv84x6-gguf-jit-v100-官方双-deb-与准备-gguf-权重)）。SDK 基础安装请参考 [环境安装指南](../../../docs/Environment_Install_Guide.md)；**32 GB CV84X6（SE13-32）内存分区要求**请参见 [主 README 2.2 节](../README.md#22-32-gb-cv84x6-内存分区配置)。

> **平台说明**：本原生库依赖 CV84X6 SoC 硬件 VDEC FBC 压缩帧（`output_format=101`）与逐句柄物理绑核接口，仅支持 `TARGET_ARCH=soc`（CV84X6 SoC），不支持 PCIe 目标编译。

## 2. 源码结构

| 文件 | 职责 |
|---|---|
| `CMakeLists.txt` | 从 `source.cpp` 与 `vlm_llamacpp.cpp` 构建共享库 `librefine.so`（支持 SoC 原生编译与 x86→AArch64 交叉编译，链接 `${CMAKE_DL_LIBS}` 与 `-Wl,--no-undefined`，零 `.deb` 头文件依赖） |
| `status.h` | 定义无 Sophon SDK 依赖的统一 `RefineStatus`（`0..-10`）、线程局部诊断信息及 `Guard` / `Require` 封装，供 `runtime.h` 与 `vlm_llamacpp.cpp` 共用 |
| `runtime.h` | 强制 `BMRT_CORE_FIXED_NEURON=0`、`RequestIsolatedDevice(out, dev_id)` 优先读取 `/proc/bmtpu{dev_id}/kernel_info` 并回退 `/proc/bmtpu/kernel_info` 独占 HWQ、`bm_set_core_affinity` 逐句柄物理绑核与 RAII ION 释放 |
| `box.h` | PP-YOLOE-M 3 尺度 FPN（20×20 / 40×40 / 80×80）DFL + Sigmoid 解码与最高分候选框提取 |
| `source.cpp` | 多路 H.264/H.265 硬件解码（FBC `output_format=101`、`zero_copy=1`）、`1..4` 槽独立输入/输出/映射与 FBD `scratch` 缓冲区、初始化清零 + 几何不变 `if_memset=0` 安全加速、三段异步 CV 原语、PP-YOLOE-M INT8 推理以及强符号 `refine_status()` / `refine_error()` 导出 |
| `llamacpp_direct_abi.h` | 对齐 `ggml-org/llama.cpp v1.2.0` 的最小 C ABI 结构体与枚举声明，确保无需 `.deb` 头文件即可 `dlopen`/`dlsym` |
| `vlm_llamacpp.cpp` | VLM 直调引擎（`llamacpp_vlm_open`/`run`/`close`）：运行时 `dlopen` 官方 `.deb` 共享库并显式 `ggml_backend_load` CV84X6 插件，实现 Path 2B 连续 `batch.embd`（只读 `mmap` GGUF `token_embd.weight` + 4D M-RoPE `[t, y, x, z]`）单批 Prefill、`ON_DEVICE` 98-token KV+GDN 快照、`4× mtmd_encode_chunk` 零 JPEG 原始 RGB 与 D3（`3×2-token`）2-Logit 解码；弱符号 `refine_status`/`refine_error` 回退支持宿主机无 SDK 独立单测编译 |

> **多进程上下文隔离约定**：由于 `SophonSDK 2.4` 的 `libbmrt.so` 在同进程内并发使用多个 `bmrt_create` 上下文会发生全局状态串扰，调用方应确保每个 CV 物理核运行在独立子进程（`CVProcess`），VLM 直调引擎运行在独立子进程（`--direct-worker`，通过 `CV84X6_CORE_LIST` 严格绑定 VLM 物理核）。

## 3. 程序编译

以下命令均在 `application/CV_VLM_Refine/` 根目录执行。

### 3.1 CV84X6 SoC 原生编译（推荐）

```bash
cmake -S cpp -B cpp/build -DTARGET_ARCH=soc
cmake --build cpp/build -j2
```

若设备上的 FFmpeg 开发头文件位于自定义目录（例如板端精简运行时镜像将头文件独立存放），通过 `-DFFMPEG_INCLUDE_DIR` 传入即可：

```bash
cmake -S cpp -B cpp/build \
  -DTARGET_ARCH=soc \
  -DSDK=/opt/sophon/libsophon-current \
  -DFFMPEG=/opt/sophon/sophon-ffmpeg-latest \
  -DFFMPEG_INCLUDE_DIR=/path/to/ffmpeg/include
cmake --build cpp/build -j2
```

编译产物位于 `cpp/build/librefine.so`（`-Wall -Wextra` 零编译告警）。

### 3.2 x86 宿主机交叉编译（AArch64）

在安装有 `aarch64-linux-gnu-g++` 与目标 SoC SDK 根目录的 x86 主机上，`CMakeLists.txt` 会自动检测非 ARM64 宿主机并启用 `aarch64-linux-gnu-g++`：

```bash
cmake -S cpp -B cpp/build \
  -DTARGET_ARCH=soc \
  -DSDK=/path/to/soc-sdk/libsophon \
  -DFFMPEG=/path/to/soc-sdk/sophon-ffmpeg
cmake --build cpp/build --clean-first -j2
```

交叉编译完成后将 `cpp/build/librefine.so` 部署至板端对应 `cpp/build/` 目录即可。

> **注意**：若目标板上已安装更新版本的 `libsophon` 头文件与符号（含 `bm_set_core_affinity`），建议直接在目标板执行原生编译，避免交叉工具链与板端 `glibc`/SDK 版本差异。

## 4. C ABI 导出接口与状态码

`python/native.py` 通过 `ctypes` 加载 `cpp/build/librefine.so`，全部接口在 C++ 侧捕获异常，并通过线程局部 `refine_status()` 与 `refine_error()` 返回结构化错误码和诊断信息（涉及 ION 分配失败时自动附带 32 GB 内存布局提示）：

### 4.1 统一状态码（`enum RefineStatus`）

| 值 | 枚举名 | 含义 |
|---:|---|---|
| `0` | `kOk` | 成功 |
| `-1` | `kErrArg` | 参数越界或为空（如非法核心范围、空输入） |
| `-2` | `kErrSource` | 视频源打开失败、无硬件解码器或解封装错误 |
| `-3` | `kErrDevice` | TPU 设备句柄申请或核亲和性绑定失败（如无效 `--dev_id`） |
| `-4` | `kErrRuntime` | 运行时上下文初始化或 `dlopen`/后端插件加载失败 |
| `-5` | `kErrModel` | 模型加载、权重校验或分词契约失败（附 32 GB NPU/VPP 分区排查提示） |
| `-6` | `kErrMemory` | 设备 ION 显存分配或主机/设备拷贝失败（附 32 GB 分区或降路数排查提示） |
| `-7` | `kErrPreprocess` | VPSS FBC 解压或 BMCV letterbox / CSC 失败 |
| `-8` | `kErrInfer` | TPU 推理执行或 `llama_decode` 失败 |
| `-9` | `kErrDecode` | 硬解码帧异常或帧数据提取失败 |
| `-10` | `kErrUnknown` | 未知内部异常 |

### 4.2 导出函数清单

| 导出函数 | 说明 |
|---|---|
| `refine_status()` / `refine_error()` | 返回当前线程最近一次调用的 `RefineStatus` 错误码与可读诊断信息 |
| `source_open(url, fps)` / `source_next(handle, out)` / `source_close(handle)` / `frame_free(frame)` | 打开 H.264/H.265 硬件解码会话（强制 FBC `output_format=101`），拉取压缩帧并按需释放 |
| `cv_open_slots(path, core, batch, dev_id, slots)` / `cv_prepare_slot(det, slot_id, frames, n)` / `cv_infer_slot(det, slot_id)` / `cv_postprocess_slot(det, slot_id, n, threshold, boxes)` / `cv_read_slot(det, slot_id, batch_idx, rgb)` / `cv_close(det)` | 在指定设备 `dev_id` 与物理核（`core 1..3`）创建 `slots`（`1..4`，`batch=8` 默认 `3` 槽）组独立输入/输出/FBD `scratch` 缓冲区，支持 VPP 预处理（几何不变自动 `if_memset=0`）、专用单 SDK 线程 TPU 推理与 CPU 后处理/按需 `640×640` RGB 读回三段异步重叠；析构逆序 unmap 并由 `Runtime` 释放全部 ION（部分初始化失败自动回滚，`0 B` 泄漏） |
| `cv_open(path, core, batch, dev_id)` / `cv_run(det, frames, n, threshold, boxes)` / `cv_read(det, slot, rgb)` | 单槽（槽 0）向后兼容同步入口，内部直接委托上述多槽原语 |
| `llamacpp_vlm_open(...)` / `llamacpp_vlm_run(...)` / `llamacpp_vlm_close(handle)` | 在独立 VLM 子进程内运行时 `dlopen` 官方 `cv84x6-gguf-jit v1.0.0` `.deb` 共享库，接收原始 `448×448` RGB888 帧（`count=1..4`），执行 98-token `ON_DEVICE` 状态恢复、4 图 ViT、Path 2B/2A 单批 Prefill 与 D3/D6 2-Logit 解码并返回逐阶段耗时与判定；析构完整释放 `mtmd`/`llama`/GGUF `mmap` 确保 `0 B` ION 泄漏 |

## 5. 推理测试

`librefine.so` 由 Python 主程序统一编排调用，验证编译与运行请执行：

```bash
# 单组四图精筛（安装官方 v1.0.0 双 .deb 后零手动环境变量开箱运行）
./scripts/run.sh --mode 4b group datasets/1plus3_4b/manifest.json
./scripts/run.sh --mode 9b group datasets/2plus2_9b/manifest.json

# 多路视频联合分析（支持 --config / --dev_id / --threshold / --cv-slots）
./scripts/run.sh --mode 4b --dev_id 0 --threshold 0.5 \
  video --input datasets/videos --streams 16 --seconds 60
```

更多测试命令与参数说明请见 [主 README](../README.md) 与 [python/README.md](../python/README.md)。
