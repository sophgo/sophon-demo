# Qwen3-ASR

## 目录

- [Qwen3-ASR](#qwen3-asr)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
  - [3. 运行环境准备](#3-运行环境准备)
  - [4. 准备模型](#4-准备模型)
    - [4.1 使用提供的模型](#41-使用提供的模型)
    - [4.2 自行编译模型](#42-自行编译模型)
  - [5. 例程测试](#5-例程测试)
  - [6. 程序性能测试](#6-程序性能测试)
  - [7. 常见问题](#7-常见问题)

## 1. 简介

Qwen3-ASR 是通义千问推出的语音识别模型，支持中、英、粤等 30 种语言，以及方言和歌词识别。本例程参考 [LLM-TPU](https://github.com/sophgo/LLM-TPU/tree/main/models/Qwen3_ASR) 中的 Qwen3-ASR 部署方案，把其中的推理部分改写为 sophon-sail 的 Python 接口，可以在不编译 C++ 扩展的情况下直接运行。

## 2. 特性

* 支持CV84X6(SoC)
* 支持BF16模型编译和推理
* 支持基于SAIL推理的Python例程
* 支持自动检测语言，或强制指定识别语言
* 输入音频会自动重采样到 16 kHz，不足整秒的部分补静音

## 3. 运行环境准备

CV84X6 SoC 设备使用出厂预装的 libsophon 即可（实测环境：libsophon-0.4.16、sophon-sail 3.11.2、Python 3.10.12）。

安装依赖：

```bash
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
python3 -m dfss --install sail
pip3 install -r python/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意：**
> 1. `transformers==5.7.0` 要求 Python 3.10 及以上。
> 2. `jinja2` 需要 3.1.0 及以上。部分设备的系统自带版本较旧，运行时会提示 `apply_chat_template requires jinja2>=3.1.0`，按上面的命令安装即可。

## 4. 准备模型

该模型目前支持在CV84X6上运行，已提供编译好的bmodel。

### 4.1 使用提供的模型

本例程在`scripts`目录下提供了下载脚本`download.sh`

```bash
chmod -R +x scripts/
./scripts/download.sh all   # 下载 0.6B 和 1.7B，也可以只下载 cv84x6_06b 或 cv84x6_1.7b
```

执行下载脚本后，当前目录下的文件如下：

```bash
├── python
│   ├── config                      # 分词器与音频前处理配置
│   ├── qwen3_asr.py                # 使用 SAIL 推理的 Python 例程
│   ├── asr_utils.py                # 提示词、音频分块、注意力掩码、文本解码
│   ├── qwen_asr_processor          # Qwen3-ASR 的前处理代码（取自 qwen_asr 0.0.6，Apache-2.0）
│   ├── tests                       # asr_utils 的单元测试
│   └── requirements.txt
├── datasets
│   ├── asr_zh.wav                  # 中文测试音频，4 秒
│   └── asr_en.wav                  # 英文测试音频，15 秒，48 kHz / 24 位
├── models
│   └── CV84X6
│       ├── qwen3-asr-0.6b_bf16_seq512_cv84x6_1core_static_*.bmodel   # 0.6B，单次输入上限 256 token
│       └── qwen3-asr-1.7b_bf16_seq512_cv84x6_1core_static_*.bmodel   # 1.7B，单次输入上限 256 token
├── scripts
│   └── download.sh
└── README.md
```

> **注意：**
> 1. 下载BModel之前，应该保证存储空间大于6G。
> 2. 两个 bmodel 的单次输入上限都是 256 个 token，其中音频约占 13 token/秒，因此单段音频不宜超过约 17 秒。更长的音频需要用更大的 `--max_input_length` 重新编译。
> 3. 本例程验证的是静态（文件名带 `static`）的 bmodel，动态 bmodel 未做测试。
> 4. `python/qwen_asr_processor` 是 `qwen_asr` 包中前处理代码的原样副本。`qwen_asr` 包要求 `transformers==4.57.6`，与 `transformers==5.7.0` 无法同时安装，而 bmodel 推理只用到其中的前处理部分，因此这里不再依赖 `qwen_asr` 包。
> 5. CV84X6的20261221版本模型由新版TPU-MLIR编译，内置的固件包含多进程并行支持，多个进程可以同时运行（已在CV84X6上实测两个ASR进程及ASR与CAM++进程同时运行）；进程不绑定TPU核运行时需要配套的新版bmtpu驱动，旧版驱动下请将各进程绑定到不同的TPU核。

### 4.2 自行编译模型

请参考 [LLM-TPU 中的编译说明](https://github.com/sophgo/LLM-TPU/tree/main/models/Qwen3_ASR)。

## 5. 例程测试

在`python`目录下运行。

识别单个音频文件：

```bash
python3 qwen3_asr.py -m ../models/CV84X6/qwen3-asr-0.6b_bf16_seq512_cv84x6_1core_static_20261221_151455.bmodel -c config -a ../datasets/asr_zh.wav
```

输出如下：

```
language Chinese
甚至出现交易几乎停滞的情况。

FTL: 0.141 s
TPS: 23.980 token/s
```

交互模式（不带 `-a`）时，输入 `@<音频路径>` 开始识别，输入 `/exit` 退出：

```
Context: @../datasets/asr_en.wav
```

强制指定识别语言：

```bash
python3 qwen3_asr.py -m <bmodel> -c config -l Chinese -a ../datasets/asr_zh.wav
```

**参数说明：**

| 参数 | 说明 | 默认值 |
| ---- | ---------------- | ------ |
| -m | bmodel 路径 | 必填 |
| -c | 分词器与音频前处理配置的目录 | config |
| -d | 使用的设备编号 | 0 |
| -l | 强制识别语言，如 Chinese、English；不指定时由模型自动判断 | 无 |
| -a | 待识别的音频文件；不指定时进入交互模式 | 无 |
| --context | 识别的背景提示，例如说话场景 | 空 |
| -ll | 日志级别 | INFO |

在代码中调用（`voice_assistant` 等应用使用的接口）：

```python
import argparse
from qwen3_asr import Qwen3_ASR

args = argparse.Namespace(model_path="<bmodel>", config_path="config", devid=0,
                          language=None, log_level="INFO")
asr = Qwen3_ASR(args)
text = asr.transcribe("../datasets/asr_zh.wav")
```

运行单元测试（不需要连接设备）：

```bash
python3 -m unittest discover -s tests -v
```

**测试结果：**

| 测试平台 | 测试模型 | 测试音频 | 识别结果 |
| -------- | -------- | -------- | -------- |
| CV84X6 | 0.6B | asr_zh.wav | 甚至出现交易几乎停滞的情况。 |
| CV84X6 | 0.6B | asr_en.wav | Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. |
| CV84X6 | 1.7B | asr_zh.wav | 甚至出现交易几乎停滞的情况。 |
| CV84X6 | 1.7B | asr_en.wav | Um. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. |

> **注意：**
> 1. `asr_en.wav` 为 48 kHz / 24 位，例程会自动重采样到 16 kHz。
> 2. 上游的 C++ 例程 `python_demo` 依赖 `qwen_asr` 包与 `transformers==4.57.6`，与 `transformers==5.7.0` 无法在同一个环境中使用。本例程不需要它们。

## 6. 程序性能测试

* FTL：从开始推理到输出第一个 token 的耗时。
* TPS：输出后续 token 的平均速度。

| 测试平台 | 测试模型 | 测试音频 | 音频时长 | FTL | TPS |
| -------- | -------- | -------- | -------- | --- | --- |
| CV84X6 | qwen3-asr-0.6b_bf16_seq512_cv84x6_1core_static | asr_zh.wav | 4 s | 0.14 | 24.0 |
| CV84X6 | qwen3-asr-0.6b_bf16_seq512_cv84x6_1core_static | asr_en.wav | 15 s | 0.26 | 24.1 |
| CV84X6 | qwen3-asr-1.7b_bf16_seq512_cv84x6_1core_static | asr_zh.wav | 4 s | 0.35 | 7.7 |
| CV84X6 | qwen3-asr-1.7b_bf16_seq512_cv84x6_1core_static | asr_en.wav | 15 s | 0.56 | 7.7 |

> **注意：**
> 1. 性能测试结果具有一定的波动性，建议多次测试取平均值。
> 2. 测试环境的 SDK 版本：libsophon-0.4.16、sophon-sail 3.11.2。

## 7. 常见问题

**提示“音频过长”**

```
Error: 音频过长：需要 405 个 token，模型上限 256（约 17.8 秒音频）
```

音频对应的 token 数超过了模型的单次输入上限。可以截短音频，或者用更大的 `--max_input_length` 重新编译模型。

**提示“音频为空”**

音频文件里没有可识别的采样点。正常的短音频（不足 1 秒）可以识别，例程会把音频补齐到整秒再送入模型。
