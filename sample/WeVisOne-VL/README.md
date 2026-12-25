# WeVisOne-VL

## 目录

- [1. 简介与特性](#1-简介与特性)
- [2. 运行环境准备](#2-运行环境准备)
- [3. 模型准备](#3-模型准备)
  - [3.1 使用提供的模型](#31-使用提供的模型)
  - [3.2 自行编译](#32-自行编译)
- [4. 例程测试](#4-例程测试)
- [5. 精度测试](#5-精度测试)
- [6. 性能测试](#6-性能测试)
  - [6.1 语言主干性能](#61-语言主干性能)
  - [6.2 程序运行性能](#62-程序运行性能)
- [7. FAQ](#7-faq)

## 1. 简介与特性

本例程使用 WeVisOne-VL 的 4B / 2B 权重，根据单张 RGB 图像和目标描述输出定位框，并在抠图模式下为每个实例生成与原图同尺寸的 alpha 掩码。支持 CV84X6（BM1684X2）、BM1684X、BM1688 和 CV186X（CV186AH）芯片上的推理，通过 Python 和 libsophon BMRT 运行。源码与权重见[腾讯参考实现](https://github.com/Tencent/WeVisOne-VL/tree/80ecbdddb9526727c312f2c837d97e0ddf04e01f)与[原始权重](https://huggingface.co/tencent/WeVisOne-VL-4B/tree/6b44a45873b4bbc7dca383922504430dc60eca23)。

- 支持平台与模型：CV84X6 / BM1684X / BM1688 支持 4B 模型；BM1688 与 CV186X（SE9-8，4 GB DDR）支持 2B 模型（CV186X 不支持 4B，2B 主干使用 `--embedding_disk`，需 `--sequential` 顺序加载主干/解码器）
- 推理规格：单图输入、batch 1、贪心解码，上下文上限为 256 token。
- 模型精度：主干采用 W4BF16 语言层、BF16 视觉编码器及 LM head；像素解码器采用 F16（BM1684X 为 BF16）。2B 主干使用 g32 量化组。
- 任务输出：`referring` 输出文本结果与归一化 xyxy 定位框；`matting` 在此基础上额外输出浮点 alpha 数组和灰度 PNG 掩码。

本例程采用 BSD-2-Clause 许可；腾讯参考实现与原始权重（4B / 2B）采用 Apache-2.0 许可，权重内的第三方组件遵循各自许可（详见[例程许可](LICENSE)与[上游许可](licenses/)）。

## 2. 运行环境准备

宿主机需具备 Linux、Bash、Python 3 和 DFSS 环境。板端实测环境：CV84X6 SoC（Python 3.10.12、libsophon 0.4.16、系统内存 2.6 GiB、NPU 堆 24,320 MB）；BM1684X / BM1688 / CV186X SoC 的 SDK、NPU/VPP 堆与内存布局、板端 Python 依赖见 [Python 例程](python/README.md#1-环境准备)。

请从 sophon-demo 仓库根目录或本例发布源码包的解压根目录进入例程目录，后续宿主机命令均在此目录执行：

```bash
cd sample/WeVisOne-VL
python3 -m venv .venv-dfss && source .venv-dfss/bin/activate && python3 -m pip install dfss==1.11.1 "Pillow>=9.1"
```

## 3. 模型准备

### 3.1 使用提供的模型

下载前请按需预留磁盘空间（单平台约 5 GB，`all` 约 20 GB）。脚本从 DFSS（`/open/sophon-demo/WeVisOne-VL/`）按整文件下载并校验完整性，重复执行时会自动复用已校验通过的文件：

```bash
./scripts/download_bmodel.sh all            # 或 cv84x6_4b | bm1684x_4b | bm1688_4b | bm1688_2b | cv186x_2b
sha256sum -c --ignore-missing scripts/bmodels.sha256
```

`bmodels.sha256` 列出全部平台的 bmodel（config 与支持包由 `download_bmodel.sh` 按内置 SHA-256 单独下载并校验），`--ignore-missing` 只校验已下载的条目。各平台说明：

| 参数 | 平台 | 下载内容 |
| --- | --- | --- |
| `cv84x6_4b` | CV84X6 (BM1684X2) 4B | 4 核 W4BF16 主干 + F16 像素解码器 |
| `bm1684x_4b` | BM1684X (SE7) 4B | 1 核 W4BF16 主干 + **BF16** 像素解码器（该芯片 F16 解码器输出 NaN） |
| `bm1688_4b` | BM1688 (SE9-16) 4B | 2 核 W4BF16 主干 + F16 像素解码器 |
| `bm1688_2b` | BM1688 2B | 2 核 W4BF16（g32）主干 + F16 像素解码器 + `python/config_2b/` |
| `cv186x_2b` | CV186AH / CV186X (SE9-8) 2B | 1 核 W4BF16（g32、`--embedding_disk`）主干 + F16 像素解码器 + `python/config_2b/`（CV186X 的 4B 主干显存超出 4 GB，仅支持 2B） |

注意：2B 模型必须使用 g32 量化的 bmodel（g64 在 matting 任务中不会输出 `<OBJ>`）；CV186X 的 2B 主干使用 `--embedding_disk`，需要 `config_2b/embedding.bin` 在 CPU 侧查表。2B 的配置（`hidden_size=2048`）与 4B（`hidden_size=2560`）不同，请通过 `--config python/config_2b` 指定，不能混用。

所有平台共用同一份支持包 `wevisone-vl-4b-cv84x6-support-v0.1.1.tar.gz`（4B 的 config、`wevisone_vl/` 提示词代码、测试图 `parasol.png`）。下载后的目录结构如下：

```text
├── models/
│   ├── CV84X6/         # cv84x6_4b
│   ├── BM1684X/        # bm1684x_4b
│   ├── BM1688/         # bm1688_4b、bm1688_2b
│   └── CV186X/         # cv186x_2b
├── datasets/parasol.png
└── python/
    ├── config/         # 4B 分词器、对话模板和模型配置
    ├── config_2b/      # 2B 配置（含 embedding.bin）
    ├── wevisone_vl/    # 腾讯提示词等配套代码
    └── inference.py
```

### 3.2 自行编译

在 x86 Linux 宿主机上用 TPU-MLIR（v1.31）编译主干和像素解码器。原始权重用 `bash scripts/download.sh "$WORK"`（4B，约 9.7 GB）或 `bash scripts/download.sh "$WORK" 2b`（2B，约 5 GB）下载，校验清单分别为 `scripts/weights.sha256` 与 `scripts/weights_2b.sha256`。工具链版本、各平台转换命令及支持的精度见[编译说明](docs/compilation.md)。

## 4. 例程测试

完成 [Python 环境准备](python/README.md#1-环境准备) 并在板端进入例程根目录后，即可执行单图推理。以下命令以图中下方中央的红伞为目标执行抠图，定位坐标写入 `results/matting/result.json`，第一个实例的透明度结果保存为 `alpha-0.npy` 和 `alpha-0.png`。若仅需目标定位，可将任务参数改为 `referring` 并指定独立输出目录，详见[参数及定位示例](python/README.md#2-单图推理)。

```bash
.venv/bin/python python/inference.py --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting
```

## 5. 精度测试

### 5.1 测试方法

在板端按 batch 1 运行[两项测试](python/README.md#3-运行两项测试)，保存定位和抠图结果。在宿主机上用同一张 256 × 256 的 `datasets/parasol.png` 和同一段描述 `the red umbrella in the lower center` [生成腾讯 FP32 参考](docs/evaluation.md#生成官方-fp32-参考)，再取回结果并[比对板端输出](docs/evaluation.md#对比板端输出)。

### 5.2 测试结果

板端和 FP32 参考均检出一把红伞。下表为该单图的精度。`encoder_bmodel` 是视觉语言主干，抠图还需像素解码器 `decoder_bmodel`。计算 `mask IoU` 时取前景阈值 0.5，`alpha MAE` 衡量匹配实例的像素透明度平均绝对误差。

| 测试平台 | 模型 | 测试程序 | encoder_bmodel | decoder_bmodel | box IoU | mask IoU | alpha MAE |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| CV84X6 | 4B | inference.py --task referring | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | — | 0.990559 | — | — |
| CV84X6 | 4B | inference.py --task matting | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | wevisone_vl_4b_mask_f16_bm1684x2.bmodel | 0.990559 | 0.996010 | 0.001286 |
| BM1684X (SE7) | 4B | inference.py --task referring | weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel | — | 0.990559 | — | — |
| BM1684X (SE7) | 4B | inference.py --task matting | weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel | wevisone_vl_4b_mask_bf16_bm1684x.bmodel | 0.992263 | 0.995410 | 0.001601 |
| BM1688 (SE9-16) | 4B | inference.py --task referring | weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel | — | 0.992490 | — | — |
| BM1688 (SE9-16) | 4B | inference.py --task matting | weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel | wevisone_vl_4b_mask_f16_bm1688.bmodel | 0.992490 | 0.996672 | 0.001125 |
| BM1688 (SE9-16) | 2B | inference.py --task referring | weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel | — | 0.988687 | — | — |
| BM1688 (SE9-16) | 2B | inference.py --task matting | weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel | wevisone_vl_2b_mask_f16_bm1688.bmodel | 0.983207 | 0.996766 | 0.001374 |
| CV186X (SE9-8) | 2B | inference.py --task referring --sequential | weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel | — | 0.986988 | — | — |
| CV186X (SE9-8) | 2B | inference.py --task matting --sequential | weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel | wevisone_vl_2b_mask_f16_cv186x.bmodel | 0.983207 | 0.996706 | 0.001341 |

注：2B 模型的参考为腾讯 `WeVisOne-VL-2B` 的 FP32 输出（与 4B 参考不同）；BM1688 4B 抠图精度为 SE9-16 使用发布版 `--opt 1` 解码器复测结果。

## 6. 性能测试

### 6.1 语言主干性能

在板端例程根目录执行 `.venv/bin/python scripts/benchmark.py referring --chip <平台> [--model 2b]`（平台：`CV84X6`/`BM1684X`/`BM1688`/`CV186X`，默认 `CV84X6 4b`；CV186X 自动使用 `--sequential`，每次推理重新加载主干/解码器，加载耗时另计在 `load_time`）复测语言主干性能。测试采用与上节相同的单图输入及 batch 1 配置，加载模型后预热 1 次、连续计时 3 次并取算术平均值。其中，首 token 延迟（`first token latency`，单位 s）包含视觉编码与预填充耗时；生成速度（`token per second`，单位 tokens/s）按后续 KV 解码步数（含生成 EOS 的一步）除以该阶段耗时计算。

| 测试平台 | 测试模型 | first token latency(s) | token per second(tokens/s) |
| --- | --- | ---: | ---: |
| CV84X6 | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | 0.274 | 10.745 |
| BM1684X (SE7) | weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel | 0.495 | 8.114 |
| BM1688 (SE9-16) | weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel | 1.858 | 4.025 |
| BM1688 (SE9-16) | weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel | 0.953 | 7.494 |
| CV186X (SE9-8) | weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel | 1.003 | 7.30（单次） |

### 6.2 程序运行性能

在板端例程根目录执行 `.venv/bin/python scripts/benchmark.py matting --chip <平台> [--model 2b]` 复测抠图（CV186X 用 `--chip CV186X`，脚本自动启用顺序加载）。两项任务均使用上述单图，batch 1，预热 1 次后取 3 次均值，单位为 ms/图。计时从打开图像到返回结果数组。抠图的 `inference_time` 包含主干和像素解码器调用。详见[计时范围与复测方法](docs/evaluation.md#计时)。

| 测试平台 | 测试程序 | 测试模型 | decode_time | preprocess_time | inference_time | postprocess_time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CV84X6 | benchmark.py referring | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel | 4.97 | 7.04 | 1717.25 | 0.24 |
| CV84X6 | benchmark.py matting | weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel<br>wevisone_vl_4b_mask_f16_bm1684x2.bmodel | 5.00 | 5.81 | 1755.17 | 153.63 |
| BM1684X (SE7) | benchmark.py referring --chip BM1684X | weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel | 5.34 | 7.45 | 2344.21 | 0.26 |
| BM1684X (SE7) | benchmark.py matting --chip BM1684X | weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel<br>wevisone_vl_4b_mask_bf16_bm1684x.bmodel | 5.43 | 7.24 | 2888.13 | 211.51 |
| BM1688 (SE9-16) | benchmark.py referring --chip BM1688 | weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel | 7.23 | 9.46 | 5584.68 | 0.35 |
| BM1688 (SE9-16) | benchmark.py matting --chip BM1688 | weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel<br>wevisone_vl_4b_mask_f16_bm1688.bmodel | 7.38 | 9.38 | 7048.35 | 254.79 |
| BM1688 (SE9-16) | benchmark.py referring --chip BM1688 --model 2b | weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel | 7.26 | 9.39 | 2954.38 | 0.36 |
| BM1688 (SE9-16) | benchmark.py matting --chip BM1688 --model 2b | weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel<br>wevisone_vl_2b_mask_f16_bm1688.bmodel | 7.38 | 9.52 | 4087.99 | 254.95 |
| CV186X (SE9-8) | inference.py --task referring --sequential | weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel<br>wevisone_vl_2b_mask_f16_cv186x.bmodel | — | — | 29417.00（端到端，含每次主干加载） | — |
| CV186X (SE9-8) | inference.py --task matting --sequential | weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel<br>wevisone_vl_2b_mask_f16_cv186x.bmodel | — | — | 31563.00（端到端，含每次主干加载） | — |

> 说明：表中数值为预热 1 次后连续 3 次测量的平均值（单位 ms）。CV186X 因 NPU 堆限制需使用 `--sequential`（`benchmark.py --chip CV186X` 会自动启用），四段耗时不含模型加载，每次推理的主干/解码器加载时间单独记录在 `load_time`；6.1 表中 CV186X 的 FTL 不含主干加载。

## 7. FAQ

1. **下载模型失败或下载到旧目录？** 执行 `./scripts/download_bmodel.sh <平台>` 会从 DFSS `/open/sophon-demo/WeVisOne-VL/` 下载并逐个做 SHA-256 校验；旧目录 `/open/sophon-demo/WeVisOne-VL-4B/` 作为兜底。可用 `sha256sum -c --ignore-missing scripts/bmodels.sha256` 核对已下载文件。
2. **自行编译报 `incompatible TPU-MLIR compiler source` 或 `patch failed`？** 旧版 `compile_backbone.py` 对 converter 源码做 SHA256 硬校验，已移除；现在要求 TPU-MLIR v1.31（`tools/premerge.patch` 按 1.31 源码编写），`--chip` 使用 `cv84x6/bm1684x/bm1688/cv186x`，详见[编译说明](docs/compilation.md)。
3. **BM1684X 上抠图输出 NaN？** 该芯片的 F16 像素解码器存在数值问题，请使用 BF16 解码器（`wevisone_vl_4b_mask_bf16_bm1684x.bmodel`，`gen_decoder.sh bm1684x` 默认 BF16）。
4. **2B 模型 matting 报 `missing <OBJ> after box`？** 2B 的 `-g 64` 量化版本会丢失 `<OBJ>` 输出，请使用 `-g 32` 版本（`scripts/bmodels.sha256` 中的 2B 模型均为 g32）。
5. **CV186X 加载报 `bm_alloc_gmem failed`？** SE9-8 的 NPU 堆仅 768 MB，4B 模型（device mem 4.47 GB）不可用；2B 需 `--embedding_disk` 版本，并加 `--sequential` 让主干与解码器分时加载（`inference.py` 自动读取 `config_2b/embedding.bin`）。
6. **2B 运行报维度不匹配？** 2B 的 `hidden_size=2048`，必须传 `--config python/config_2b`，不能与 4B 的 `python/config` 混用。
7. **SE7 (Python 3.8) 安装 requirements 失败？** `tokenizers==0.22.2`、`Pillow==11.3.0`、`pybind11==3.1.0` 与 `MarkupSafe==3.0.2` 均需 Python ≥3.9；SE7 请安装 `tokenizers==0.20.3`、`pybind11==2.11.1` 的 cp38 轮子并使用系统 Pillow、MarkupSafe，见 [Python 例程](python/README.md#1-环境准备)。
8. **更多常见问题** 见 [FAQ](../../docs/FAQ.md) 与 [环境安装指南](../../docs/Environment_Install_Guide.md)。
