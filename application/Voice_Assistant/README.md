# Voice_Assistant 例程

## 目录

- [Voice_Assistant 例程](#voice_assistant-例程)
  - [目录](#目录)
  - [简介](#简介)
  - [特性](#特性)
  - [1. 工程目录](#1-工程目录)
  - [2. 运行环境准备](#2-运行环境准备)
  - [3. 准备模型](#3-准备模型)
  - [4. 运行](#4-运行)
  - [5. 更换或新增插件](#5-更换或新增插件)
  - [6. 测试结果](#6-测试结果)
  - [7. FAQ](#7-faq)

## 简介

Voice_Assistant 是一个语音助手框架，把语音识别（ASR）、大语言模型（LLM）和语音合成（TTS）三个阶段串成一条链路：输入一段音频，输出对它的回答以及回答的语音。三个阶段各自是可替换的插件，首个组合为 Qwen3-ASR + Qwen3.5 + VITS_CHINESE，三个模型的推理代码都直接引用 `sample/` 下已有的例程。

本版本只包含离线链路（音频文件 → 文字 → 回答 → wav 文件），麦克风、打断、流式合成等实时功能不在本版本范围内。

## 特性

* 支持CV84X6(SoC)
* 支持基于SAIL推理的Python例程
* ASR、LLM、TTS 三个阶段可以分别启用、关闭或替换
* 三个模型运行在同一个进程中
* 每个阶段可以单独运行，便于调试
* 支持多轮对话

## 1. 工程目录

```bash
Voice_Assistant
├── configs
│   └── cv84x6.json              # 各阶段使用的插件、模型路径和系统提示词
├── datasets                     # 测试音频（下载脚本复制自 sample/Qwen3_ASR）
├── models                       # Qwen3.5 与 VITS 的 bmodel（由下载脚本获取）
├── python
│   ├── voice_assistant.py       # 命令行入口
│   ├── pipeline.py              # 主流程：识别 → 回答 → 合成
│   ├── registry.py              # 插件注册表
│   ├── base.py                  # ASR / LLM / TTS 的统一接口
│   ├── config.py                # 配置加载
│   ├── text_utils.py            # 送去合成前的文字处理
│   ├── wav_io.py                # 写 wav 文件
│   ├── engines                  # 插件
│   │   ├── asr_qwen3_asr.py     #   语音识别：Qwen3-ASR
│   │   ├── llm_qwen3_5.py       #   语言模型：Qwen3.5
│   │   └── tts_vits_chinese.py  #   语音合成：VITS_CHINESE
│   ├── tests                    # 单元测试（不需要设备）
│   └── requirements.txt
└── scripts
    └── download.sh              # 下载模型与测试数据
```

本例程依赖同仓库中的三个例程，请保留 `application/` 与 `sample/` 的相对位置：

| 阶段 | 引用的例程代码 |
| ---- | -------------- |
| ASR  | `sample/Qwen3_ASR/python/qwen3_asr.py` |
| LLM  | `sample/Qwen3_5/python/qwen3_5.py` |
| TTS  | `sample/VITS_CHINESE/python/vits_infer_sail.py` |

## 2. 运行环境准备

CV84X6 SoC 设备使用出厂预装的 libsophon 即可（实测环境：libsophon-0.4.16、sophon-sail 3.11.2、Python 3.10.12）。

```bash
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
python3 -m dfss --install sail
pip3 install -r python/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意：** `transformers==5.7.0` 要求 Python 3.10 及以上，`jinja2` 需要 3.1.0 及以上，详见 [Qwen3-ASR 例程](../../sample/Qwen3_ASR/README.md) 的运行环境准备。

## 3. 准备模型

```bash
chmod -R +x scripts/
./scripts/download.sh
```

下载脚本会依次获取 Qwen3-ASR 的 0.6B bmodel 与分词器配置（通过 `sample/Qwen3_ASR` 的下载脚本）、Qwen3.5-4B 的 bmodel 与分词器配置、VITS_CHINESE 的 bmodel，以及测试音频。下载前请保证存储空间大于 6G。

## 4. 运行

以下命令都在 `python` 目录下执行。三个阶段使用的插件和模型路径由 `../configs/cv84x6.json` 决定，命令行参数可以覆盖。

**完整链路：音频 → 识别 → 回答 → 语音**

```bash
python3 voice_assistant.py -a ../datasets/asr_zh.wav -o ../output.wav
```

输出如下：

```
加载语音识别模型 ...
加载语言模型 ...
加载语音合成模型 ...

============================================================

识别结果（0.59 s）：甚至出现交易几乎停滞的情况。
确实，市场有时会因为恐慌或突发消息导致交易几乎完全停止，流动性瞬间枯竭。
回答耗时 1.77 s，首 token 0.85 s
语音合成 0.25 s，音频时长 8.86 s，已保存到 ../output.wav
```

**多轮对话**

`-a` 和 `--text` 可以重复指定，按顺序作为多轮对话依次处理；输出文件自动加序号（`output_1.wav`、`output_2.wav` …）。

```bash
python3 voice_assistant.py -a ../datasets/asr_zh.wav --text "请再解释得通俗一点" -o ../output.wav
```

**跳过识别，直接输入文字**

```bash
python3 voice_assistant.py --text "今天天气怎么样" -o ../output.wav
```

**单独运行某个阶段**

把不需要的阶段设为 `none`：

```bash
# 只做语音识别
python3 voice_assistant.py --llm none --tts none -a ../datasets/asr_zh.wav

# 只用语言模型生成文字
python3 voice_assistant.py --asr none --tts none --text "用一句话介绍一下你自己"

# 只把文字合成为语音
python3 voice_assistant.py --asr none --llm none --text "你好，今天天气怎么样" -o ../output.wav
```

**参数说明：**

| 参数 | 说明 | 默认值 |
| ---- | ---- | ------ |
| --config | 配置文件 | ../configs/cv84x6.json |
| -a | 待识别的音频文件，可重复指定 | 无 |
| --text | 直接输入的文字，可重复指定 | 无 |
| -o | 输出 wav 的路径 | output.wav |
| --asr | 语音识别插件，`none` 表示不启用 | 配置文件中的名称 |
| --llm | 语言模型插件，`none` 表示不启用 | 配置文件中的名称 |
| --tts | 语音合成插件，`none` 表示不启用 | 配置文件中的名称 |
| -d | 使用的设备编号 | 0 |

**单元测试**（不需要设备）：

```bash
python3 -m unittest discover -s tests -v
```

## 5. 更换或新增插件

每个插件是 `python/engines/` 下实现 `base.py` 中接口的一个类，用 `register` 登记，并在 `configs/cv84x6.json` 中写上名称即可使用：

| 阶段 | 接口 | 说明 |
| ---- | ---- | ---- |
| ASR  | `transcribe(audio_path, language=None) -> str` | 返回识别出的文字 |
| LLM  | `generate(text) -> Iterator[str]`，`reset()` | 逐段返回回答的文字；`reset` 清空对话历史 |
| TTS  | `synthesize(text) -> (音频数组, 采样率)` | 返回 float32 单声道音频 |

新增一个语音合成插件的例子：

```python
import argparse
import numpy as np

from registry import register
from base import TTS


@register("tts", "my_tts")
class MyTTS(TTS):
    defaults = {}

    def __init__(self, opts, dev_id):
        super().__init__(opts, dev_id)
        # 在这里加载模型，模型路径来自配置文件的 "model" 字段
        self.model_path = opts["model"]

    def synthesize(self, text):
        audio = np.zeros(16000, dtype=np.float32)   # 替换为真正的推理结果
        return audio, 16000
```

然后在 `engines/__init__.py` 中导入这个模块，运行时加上 `--tts my_tts`，或在配置文件的 `tts` 小节把 `name` 改为 `my_tts`。

## 6. 测试结果

测试平台：CV84X6（libsophon-0.4.16、sophon-sail 3.11.2）。模型：Qwen3-ASR 0.6B、Qwen3.5-4B（2 core）、VITS_CHINESE。

同一进程中连续进行三轮对话：

| 轮次 | 输入 | 识别结果 | 回答 | 识别 | 回答 | 首个文字 | 合成 | 音频时长 |
| ---- | ---- | -------- | ---- | ---- | ---- | -------- | ---- | -------- |
| 1 | asr_zh.wav | 甚至出现交易几乎停滞的情况。 | 确实，市场有时会因为恐慌或突发消息导致交易几乎完全停止，流动性瞬间枯竭。 | 0.59 s | 1.77 s | 0.85 s | 0.25 s | 8.86 s |
| 2 | asr_en.wav | （一段 15 秒的英文对话） | 嗯，确实，他刚出道时名气不大，个人专辑也没太火，但一旦开始为别人写歌，成绩就特别好了。 | 2.50 s | 2.54 s | 1.09 s | 0.24 s | 9.18 s |
| 3 | 文字：请把刚才的意思总结成一句话 | — | 他早期个人发展平平，但一旦开始为别人写歌就取得了巨大成功。 | — | 2.10 s | 1.22 s | 0.24 s | 6.50 s |

> **注意：**
> 1. 性能测试结果具有一定的波动性，建议多次测试取平均值。
> 2. 表中的时间不包含加载模型的时间。模型加载后各进行了一次预热，因此第一轮的耗时不含首次推理上传内核的开销。
> 3. 回答默认使用中文（见配置文件中的 `system_prompt`），因此英文语音的回答也是中文。
> 4. 第 3 轮是对前文的追问，回答引用了第 2 轮的内容。

## 7. FAQ

**加载 Qwen3.5 之后没有输出，再次运行报 `bmdev send api failed` 或 `_kernel_modules[core_id]`**

TPU 已经挂死，需要重启设备。Qwen3.5 的 bmodel 需要与设备的 SDK 和驱动版本匹配：在 libsophon-0.4.16 的设备上，2026 年 11 月编译的 Qwen3.5-4B bmodel 会出现这个问题。本例程的下载脚本获取的是 2026 年 12 月编译的版本，在 libsophon-0.4.16 上实测正常；如果更换了其他版本的 bmodel，请在 `configs/cv84x6.json` 中修改 `llm` 的 `model` 路径。

**程序退出时出现多行 `bm free gmem failed`**

同一进程中的多个模型在退出时释放显存的顺序问题。实测不影响识别、回答和合成的结果，也不影响之后再次运行。
