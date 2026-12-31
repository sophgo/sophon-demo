# SeACoParaformer 语音识别

## 目录

- [SeACoParaformer 语音识别](#seacoparaformer-语音识别)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
  - [3. 准备模型与数据](#3-准备模型与数据)
  - [4. 模型编译](#4-模型编译)
  - [5. 例程测试](#5-例程测试)
  - [6. 精度测试](#6-精度测试)
    - [6.1 测试方法](#61-测试方法)
    - [6.2 测试结果](#62-测试结果)
  - [7. 性能测试](#7-性能测试)
    - [7.1 bmrt\_test](#71-bmrt_test)
    - [7.2 程序运行性能](#72-程序运行性能)
  - [8. FAQ](#8-faq)

## 1. 简介
SeACoParaformer（Semantic-Augmented Contextual Paraformer）是一种非自回归（non-autoregressive）语音识别模型，支持灵活有效的热词（hotword）自定义能力。该模型基于[SAN-M](https://arxiv.org/abs/2210.08424)编码器架构，使用CIF（Continuous Integrate-and-Fire）机制进行长度预测，在保证高精度的同时大幅提升了推理速度。

本例程将SeACoParaformer的预训练模型导出为bmodel，使其能在SOPHON BM1684X上进行推理。模型支持基于sail的纯Python推理，无需FunASR框架依赖。

参考论文：[SeACo-Paraformer: A Non-Autoregressive ASR System with Flexible and Effective Hotword Customization Ability](https://arxiv.org/abs/2308.03266)

## 2. 特性
* 支持BM1684X(x86 PCIe, SoC)、CV84X6(SoC)
* 支持FP32模型编译和推理（BM1684X）
* 支持BF16模型编译和推理（CV84X6）
* 支持基于sophon.sail的Python推理
* 支持WAV音频文件的中文语音识别
* 支持热词自定义（hotword customization）
* 支持词级别时间戳输出
* 同时支持VAD（语音端点检测）、PUNC（标点恢复）、SPK（说话人识别）等辅助模型

## 3. 准备模型与数据

建议使用TPU-MLIR编译BModel。原始PyTorch模型需要先导出为ONNX格式，具体可参考[SeACoParaformer模型导出](./docs/Export_Guide.md)。

通过运行如下脚本，可以下载本例程所需的模型和配置文件。

```bash
bash scripts/download.sh
```

下载的模型包括：
```
./models/BM1684X
├── encoder_fp32_10b.bmodel          # 编码器，batch=10, FP32
├── decoder_fp32_10b.bmodel          # 解码器，batch=10, FP32
├── predictor_fp32_10b.bmodel        # CIF预测器V3，batch=10, FP32
├── config.yaml                      # 模型配置文件
├── tokens.json                      # 词表（8404 tokens）
├── am.mvn                           # CMVN均值/方差文件
└── seg_dict                         # 分词词典

./models/CV84X6                    # SE13-64
├── encoder_bf16_1b.bmodel           # 编码器，batch=1, 动态shape, BF16
├── decoder_bf16_1b.bmodel           # 解码器，batch=1, 动态shape, BF16
├── predictor_bf16_1b.bmodel         # CIF预测器V3，batch=1, 静态(1,1100,512), BF16
└── （config.yaml/tokens.json/am.mvn/seg_dict 与BM1684X共用，见model/目录）
```

## 4. 模型编译

导出的ONNX模型需要编译成BModel才能在SOPHON TPU上运行，如果使用下载好的BModel可跳过本节。建议使用TPU-MLIR编译BModel。

模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录。使用TPU-MLIR将onnx模型编译为BModel，具体方法可参考《TPU-MLIR快速入门手册》的"3. 编译ONNX模型"(请从[算能官网](https://developer.sophgo.com/site/index.html?categoryActive=material)相应版本的SDK中获取)。

CV84X6（SE13-64）使用`scripts/gen_fp16bmodel_mlir.sh cv84x6`编译（BF16），注意：
- predictor必须编译为**静态**shape模型：`--dynamic`下的大序列LSTM codegen会挂死cv84x6 TPU驱动（见`tools/export_onnx.py`，导出时已去掉pad-mask使静态编译可行）；推理时将enc_out补零到1100帧后再送入，并把us_alphas切片回3T；
- encoder/decoder为`--dynamic`编译，需`--disable_layer_group`；
- CV84X6当前固件codegen不支持FP32，使用BF16。
- 使用 TPU-MLIR `1.30b0.post20261216` 编译时，decoder 的 MLIR 仿真结果与 onnxruntime 参考的对比有 95/224 个切片低于 0.99 的相似度阈值，脚本在 `model_transform` 中加入 `--not_inference` 跳过该对比，编译出的模型请在板端用例程验证；
- 导出 ONNX 时，ModelScope 上的模型目录名为 `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`；torch 2.11 默认使用的新导出器依赖 onnxscript（需要 NumPy 2），在 NumPy 1.x 环境中需改用旧导出器（`torch.onnx.export(..., dynamo=False)`）。

## 5. 例程测试

### Python例程

运行前需要安装依赖：
```bash
pip install sophon-sail numpy torch torchaudio soundfile scipy
```

运行推理：
```bash
cd python
python3 seaco_paraformer.py --model_dir ../models/BM1684X --input ../model/example/asr_example.wav
```

参数说明：
- `--model_dir`: 模型目录路径，包含bmodel文件和配置文件
- `--input`: 输入WAV文件路径（16kHz单声道）
- `--dev_id`: TPU设备ID（默认0）

输出示例：
```
[   1320][   1800]  你
[   1800][   2400]  好
[   2400][   3100]  欢
[   3100][   3700]  迎
[   3700][   4600]  使
[   4600][   5300]  用
```

推理结果会保存到 `./results/` 目录下的JSON文件中。

## 6. 精度测试

### 6.1 测试方法

与FunASR框架的PyTorch推理结果进行对比，测试WER（词错误率）和CER（字符错误率）。

### 6.2 测试结果

在SeACoParaformer的FunASR源码模型上，精度测试结果如下：
|   测试平台  |    测试程序               |              测试模型              | CER | WER |
| ---------- | ----------------------- | --------------------------------- | --- | --- |
| x86 PCIE   | eval_accuracy.py         | encoder/decoder/predictor FP32     | 0.00% | 0.00% |
| SE7-32     | seaco_paraformer.py     | encoder/decoder/predictor FP32     | TBD | TBD |
| SE13-64    | seaco_paraformer.py     | encoder/decoder/predictor BF16     | 见测试说明6 | 见测试说明6 |
| SE13-64    | seaco_paraformer_bmrt.soc | encoder/decoder/predictor BF16   | 见测试说明6 | 见测试说明6 |

> **测试说明**：
> 1. CER/WER使用FunASR PyTorch模型在CPU上的推理结果作为参考（ground truth）；
> 2. x86 PCIE测试使用4个WAV音频样本（含短句和长句），TPU bmodel识别结果与PyTorch参考完全一致，CER=0.00%, WER=0.00%；
> 3. 完整测试集（如AISHELL-1 test，7176条音频）的评估可在下载AISHELL-1数据集后运行 `python3 eval_accuracy.py --model_dir ../models/BM1684X --test_manifest <manifest_path> --audio_base <aishell_path>` 进行；
> 4. FP32精度应与PyTorch参考模型完全一致；
> 5. SE13-64（CV84X6）当前固件codegen不支持FP32，使用BF16模型；
> 6. SE13-64板端实测（asr_example.wav，4.52s）：python识别"欢迎大家来到么哒社区进行体验"，C++识别"欢迎大家来到moda社区进行体验"，与PyTorch参考仅"么哒/moda"一处差异（BF16数值漂移导致encoder的token_num 16 vs 15），其余token及词级时间戳一致（±20ms内）；热词测试wav（6.52s，"国务院发展研究中心市场经济研究所副所长邓玉松认为"）python与C++识别结果完全一致；
> 7. 2026-12-30 使用 TPU-MLIR `1.30b0.post20261216` 重编了 CV84X6 的 BF16 模型（上传至 `models_261230/CV84X6.zip`，顶层目录为 `CV84X6/`），onnx 由 `tools/export_onnx.py` 从 ModelScope 模型重新导出。新模型在 SE13-64 上用 `seaco_paraformer.py` 处理 asr_example.wav，识别结果为"欢迎大家来到么哒社区进行体验"，带词级时间戳，与第 6 条的 Python 例程结果一致。此前发布的 CV84X6 predictor 带有 `enc_len` 输入，与当前例程的调用方式不一致，已随本次更新替换。

## 7. 性能测试

### 7.1 bmrt_test
使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径和devid参数
bmrt_test --bmodel models/BM1684X/encoder_fp32_10b.bmodel
bmrt_test --bmodel models/BM1684X/decoder_fp32_10b.bmodel
bmrt_test --bmodel models/BM1684X/predictor_fp32_10b.bmodel

# CV84X6 (SE13-64)
bmrt_test --bmodel models/CV84X6/encoder_bf16_1b.bmodel
bmrt_test --bmodel models/CV84X6/decoder_bf16_1b.bmodel
bmrt_test --bmodel models/CV84X6/predictor_bf16_1b.bmodel
```

### 7.2 程序运行性能

|    测试平台  |     测试程序               |             测试模型                     | preprocess(s) | encoder(s) | decoder(s) | total(s) | RTF   |
| ----------- | ------------------------- | --------------------------------------- | ------------- | ---------- | ---------- | -------- | ----- |
|   SE7-32    | seaco_paraformer.py       | encoder/decoder/predictor FP32        |  4.046       |  0.113     |  0.051     |  4.234   | 0.937 |
|   SE7-32    | seaco_paraformer_bmrt.soc | encoder/decoder/predictor FP32        |  5.338       |  0.136     |  0.058     |  5.562   | 1.230 |
|   x86 PCIE  | seaco_paraformer.py       | encoder/decoder/predictor FP32        |  1.307       |  0.106     |  0.031     |  1.462   | 0.323 |
|   SE13-64   | seaco_paraformer.py       | encoder/decoder/predictor BF16        |  6.886       |  0.105     |  0.029     |  8.325   | 1.841 |
|   SE13-64   | seaco_paraformer_bmrt.soc | encoder/decoder/predictor BF16        |  6.505       |  0.105     |  0.028     |  8.025   | 1.774 |

> **测试说明**：
> 1. RTF = total_time / audio_duration，值越小代表加速比越高；
> 2. 性能测试结果具有一定的波动性，建议多次测试取平均值；
> 3. SE7-32平台预处理（FBANK特征提取）耗时较长，是ARM AARCH64 CPU性能限制所致，编码器/解码器推理均在TPU上高效完成；x86 PCIE平台CPU性能更强，预处理速度明显更快；
> 4. C++预处理使用纯Armadillo实现，耗时较Python（torchaudio后端）更长，但TPU推理部分性能相当；
> 5. 测试音频：4.52秒，16kHz单声道WAV；
> 6. SE13-64（CV84X6）的decoder耗时列含decoder+predictor（1.386s predictor为静态1100帧输入，板端单次bmrt_test约1.39s）；预处理（FBANK+CMVN）占大头，为ARM CPU耗时；
> 7. SE13-64上C++例程必须以"sail-SYSIO风格"启动**所有**网络（含静态net）：每次推理用`bm_malloc_device_byte`按实际shape分配输入、`bmrt_launch_tensor_ex(..., user_mem=false, ...)`让runtime分配输出、`bm_thread_sync`后读回并`bmrt_free_device`释放输出——该固件下静态net加载时的stage mem是伪地址（如0x400000000000），任何对它的s2d/d2s/mmap都会触发`bm_device_mem_range_valid ... out of range`并静默失败（拿到垃圾数据甚至段错误），详见cpp/seaco_paraformer_bmrt/seaco_paraformer.cpp注释；

## 8. FAQ

1. **模型加载失败**: 请确认bmodel的SDK版本与当前系统的libsophon版本一致，bmodel不兼容会导致`BMRT_ASSERT`错误。

2. **推理结果为空**: 可能是CIF模型没有触发任何token，检查音频是否包含有效语音，以及CMVN文件是否正确加载。

3. **中文输出乱码**: 请确认`tokens.json`文件与模型匹配，且编码为UTF-8。

其他常见问题请参考[SOPHON-DEMO FAQ](../../docs/FAQ.md)。