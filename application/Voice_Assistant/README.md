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
  - [6. 实时模式](#6-实时模式)
  - [7. 网页界面](#7-网页界面)
  - [8. 测试结果](#8-测试结果)
  - [9. FAQ](#9-faq)

## 简介

Voice_Assistant 是一个语音助手框架，把语音识别（ASR）、大语言模型（LLM）和语音合成（TTS）三个阶段串成一条链路：输入一段音频，输出对它的回答以及回答的语音。三个阶段各自是可替换的插件，首个组合为 Qwen3-ASR + Qwen3.5 + VITS_CHINESE，三个模型的推理代码都直接引用 `sample/` 下已有的例程。

本版本包含离线链路（音频文件 → 文字 → 回答 → wav 文件）、实时半双工模式和网页界面；打断不在本版本范围内。

## 特性

* 支持CV84X6(SoC)
* 支持基于SAIL推理的Python例程
* ASR、LLM、TTS 三个阶段可以分别启用、关闭或替换
* 三个模型运行在同一个进程中
* 每个阶段可以单独运行，便于调试
* 支持多轮对话
* 支持实时模式：语音活动检测，回答按句合成播放
* 提供网页界面：上传音频、浏览器录音或输入文字，页面内播放回答

## 1. 工程目录

```bash
Voice_Assistant
├── configs
│   └── cv84x6.json              # 各阶段使用的插件、模型路径和系统提示词
├── datasets                     # 测试音频（下载脚本复制自 sample/Qwen3_ASR）
├── models                       # Qwen3.5 与 VITS 的 bmodel（由下载脚本获取）
├── python
│   ├── voice_assistant.py       # 离线命令行入口
│   ├── realtime_assistant.py    # 实时模式命令行入口
│   ├── webui.py + webui.html    # 网页界面
│   ├── vad.py                   # 语音活动检测
│   ├── audio_io.py              # 音频输入输出（文件 / 麦克风 / 喇叭）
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

下载脚本会依次获取 Qwen3-ASR 的 0.6B bmodel 与分词器配置（通过 `sample/Qwen3_ASR` 的下载脚本）、Qwen3.5-4B 的 history 版 bmodel（多轮对话复用历史 KV）与分词器配置、VITS_CHINESE 的 bmodel，以及测试音频。下载前请保证存储空间大于 6G。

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

识别结果（0.61 s）：甚至出现交易几乎停滞的情况。
确实，市场有时会因为恐慌或突发消息导致交易几乎停摆，流动性瞬间枯竭，买卖价差会拉得非常大，这时候普通投资者很难正常进出。
回答耗时 1.98 s，首 token 0.54 s
语音合成 0.26 s，音频时长 14.40 s，已保存到 ../output.wav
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

配置文件中 `llm` 小节的 `max_new_tokens` 限制单轮最多生成的 token 数（防止偶发长回答拖尾，默认配置为 128，不设置则不限制）。`system_prompt` 要求模型用一两句话简短回答，用于控制尾延迟。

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

## 6. 实时模式

除了上面的离线链路，还提供实时模式：持续采集声音，检测到一句话说完后识别、生成回答，回答按句合成并立即播放。

```bash
# 麦克风输入，喇叭播放（按 Ctrl-C 退出）
python3 realtime_assistant.py --input mic --output speaker

# 没有声卡时用 wav 文件模拟麦克风输入，回答存成 wav
python3 realtime_assistant.py --input wav --input-file ../datasets/asr_zh.wav \
    --output wav --output-dir ../realtime_out
```

输出示例：

```
加载语音识别、语言模型、语音合成模型 ...
开始处理输入音频 ...
[检测到语音] 时长 3.87 s
识别结果（0.60 s）：甚至出现交易几乎停滞的情况。
回答：确实，（合成 0.25 s）
回答：市场波动剧烈时交易几乎会停滞。（合成 0.24 s）
```

**工作方式：**

1. 输入按 30 ms 分帧，每帧计算音量（RMS）。连续 3 帧超过阈值判为开始说话（保留之前 300 ms 的音频），连续 600 ms 没有声音判为说完。
2. 识别完成后，语言模型的输出每凑齐一句（遇到 `。！？；` 等立即切分；第一句在第一个逗号等停顿标点处就切分，之后的句子逗号在 8 个字以上时切分）就交给后台合成线程立即合成并播放，不用等整段回答生成完，语音合成与后续解码重叠进行。切句长度可在 `realtime` 配置中通过 `split_max_chars` / `split_comma_chars` / `split_first_comma_chars` 调整。
3. 不足 300 ms 的声音（如咳嗽、噪声）会被丢弃；超过 15 秒的语音会在 15 秒处强制截断处理。

**参数说明：**

| 参数 | 说明 | 默认值 |
| ---- | ---- | ------ |
| --input | 输入方式：`mic` 麦克风，`wav` 用文件模拟 | mic |
| --input-file | `--input wav` 时的音频文件 | 无 |
| --output | 输出方式：`speaker` 喇叭，`wav` 存成文件 | speaker |
| --output-dir | `--output wav` 时保存的目录 | ../realtime_out |
| --device-in | 输入设备编号 | 系统默认 |
| --device-out | 输出设备编号 | 系统默认 |
| -d | TPU 设备编号 | 0 |

麦克风和喇叭通过 `sounddevice` 访问，需要安装 `libportaudio2`（`sudo apt install libportaudio2`）和 `sounddevice`（已在 `requirements.txt` 中）。说话音量阈值等参数在配置文件的 `realtime` 小节中调整：

| 配置项 | 说明 | 默认值 |
| ---- | ---- | ------ |
| frame_ms | 每帧时长（毫秒） | 30 |
| energy_threshold | 判断有声的音量阈值（RMS，满幅为 1.0） | 0.005 |
| silence_ms | 连续静音多久判为说完 | 600 |
| min_speech_ms | 短于该时长的语音丢弃 | 300 |
| max_speech_ms | 单句话最长时长，超过则截断处理 | 15000 |
| pre_roll_ms | 说话开始前保留的音频时长 | 300 |
| split_max_chars | 一段文字超过该长度仍没有标点时强制切句 | 60 |
| split_comma_chars | 遇到逗号等停顿标点时，已累积文字达到该长度才切句 | 8 |
| split_first_comma_chars | 第一句遇到逗号等停顿标点时，已累积文字达到该长度就切句 | 2 |

> **注意：**
> 1. 本版本为半双工：播放回答时不做语音检测，也不支持打断。
> 2. 使用的 CV84X6 测试设备上声卡为 dummy codec，无法起流，实时模式在该设备上是用 `--input wav --output wav` 验证的；麦克风与喇叭的采集播放需要声卡可用的设备，`--device-in` / `--device-out` 可通过 `python3 -c "import sounddevice; print(sounddevice.query_devices())"` 查看。
> 3. 如果环境噪声较大导致误触发，可以调高 `energy_threshold`；说话声音较小识别不全时，可以调低。

## 7. 网页界面

```bash
python3 webui.py --config ../configs/cv84x6.json --port 8000
```

启动后在浏览器打开 `http://<设备IP>:8000`，可以：

- 输入文字发送
- 选择音频文件上传识别
- 点击“开始录音/停止录音”用浏览器麦克风说话
- 页面边生成边显示识别文字和回答文字，完成后自动播放回答语音并显示耗时（通过 `/api/chat/stream` 的 SSE 流式返回；`/api/chat` 仍保留整段 JSON 返回）
- 点击“新对话”清空多轮对话历史

> **注意：**
> 1. 浏览器只允许在 `https` 或 `localhost` 页面中使用麦克风录音。直接访问 `http://<设备IP>:8000` 时可以用文字和上传音频，要录音可以先用 SSH 端口转发：`ssh -L 8000:localhost:8000 linaro@<设备IP>`，再访问 `http://localhost:8000`。
> 2. 每次请求依次占用三个模型，同一时间只处理一个请求；回答语音保存在 `--output-dir`（默认 `../web_outputs`）中，页面通过 `/outputs/<文件名>` 访问。
> 3. 需要安装 `flask`（已在 `requirements.txt` 中）。

## 8. 测试结果

测试平台：CV84X6（libsophon-0.4.16、sophon-sail 3.11.2）。模型：Qwen3-ASR 0.6B、Qwen3.5-4B（4 core）、VITS_CHINESE。

同一进程中连续进行三轮对话（Qwen3.5-4B 使用 history 版 bmodel，第 2 轮起复用历史 KV）：

| 轮次 | 输入 | 识别结果 | 回答 | 识别 | 回答 | 首个文字 | 合成 | 音频时长 |
| ---- | ---- | -------- | ---- | ---- | ---- | -------- | ---- | -------- |
| 1 | asr_zh.wav | 甚至出现交易几乎停滞的情况。 | 确实，市场波动剧烈时交易几乎会停滞。 | 0.60 s | 1.01 s | 0.55 s | 0.24 s | 4.03 s |
| 2 | asr_en.wav | （一段 15 秒的英文对话） | 没错，他早期 solo 成绩一般，但为别人写歌时非常成功。 | 2.38 s | 1.05 s | 0.30 s | 0.24 s | 5.18 s |
| 3 | 文字：请把刚才的意思总结成一句话 | — | 他早期 solo 成绩平平，但为别人写歌时却非常成功。 | — | 0.98 s | 0.28 s | 0.24 s | 4.99 s |

实时模式（`--input wav --output wav`，音频模拟输入）：

| 输入 | 检测时长 | 识别结果 | 识别 | 回答句数 | 每句合成 | 退出报错 |
| ---- | -------- | -------- | ---- | -------- | -------- | -------- |
| asr_zh.wav | 3.87 s | 甚至出现交易几乎停滞的情况。 | 0.60 s | 2 | 0.24–0.25 s | 0 |
| asr_en.wav | 14.85 s | （一段 15 秒的英文对话） | 2.29 s | 2 | 0.24–0.25 s | 0 |

实时模式延迟（从识别结束起算，同一进程预热后多轮平均，回答为中文 2 句）：

| 配置 | 第一句可播放 | 全部输出结束 |
| ---- | ------------ | ------------ |
| 第一句不在逗号处切分、`silence_ms=800`、旧系统提示词 | 1.11 s | 2.58 s |
| 第一句在第一个逗号处切分（`split_first_comma_chars=2`） | 0.58 s | 2.81 s |
| 加上简短系统提示词（一两句话）与 `max_new_tokens=128` | 0.58 s | 1.19 s |

> **注意：**
> 1. 性能测试结果具有一定的波动性，建议多次测试取平均值。
> 2. 表中的时间不包含加载模型的时间。模型加载后各进行了一次预热，因此第一轮的耗时不含首次推理上传内核的开销。
> 3. 回答默认使用中文（见配置文件中的 `system_prompt`），因此英文语音的回答也是中文。
> 4. 第 3 轮是对前文的追问，回答引用了第 2 轮的内容。
5. `silence_ms=600` 在测试音频 `asr_zh.wav` / `asr_en.wav` 上与 800 ms 的切分结果一致（英文最长停顿 0.51 s）；调到 500 ms 会把 `asr_en.wav` 切成两段，因此默认取 600 ms。真实麦克风下的误切率需要在有声卡的设备上验证。

## 9. FAQ

**加载 Qwen3.5 之后没有输出，再次运行报 `bmdev send api failed` 或 `_kernel_modules[core_id]`**

TPU 已经挂死，需要重启设备。Qwen3.5 的 bmodel 需要与设备的 SDK 和驱动版本匹配：在 libsophon-0.4.16 的设备上，2026 年 11 月编译的 2 core 版本会出现这个问题。本例程的下载脚本获取的是 4 core history 版本（20260914），在 libsophon-0.4.16 与新驱动下实测正常；如果更换了其他版本的 bmodel，请在 `configs/cv84x6.json` 中修改 `llm` 的 `model` 路径。
