# Recognize-Anything

## 目录

- [Recognize-Anything](#recognize-anything)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
    - [2.1 目录结构说明](#21-目录结构说明)
    - [2.2 SDK特性](#22-sdk特性)
  - [3. 数据准备与模型编译](#3-数据准备与模型编译)
    - [3.1 数据准备](#31-数据准备)
    - [3.2 模型编译](#32-模型编译)
  - [4. 例程测试](#4-例程测试)
  - [5. 精度测试](#5-精度测试)
  - [6. 性能测试](#6-性能测试)
    - [6.1 bmrt\_test](#61-bmrt_test)
    - [6.2 程序运行性能](#62-程序运行性能)
  - [8. FAQ](#8-faq)
  
## 1. 简介
本例程适配[recognize-anything官方开源仓库](https://github.com/xinyu1205/recognize-anything)中的算法，支持在SOPHON BM1684X/CV84X6上进行推理测试。

## 2. 特性

### 2.1 目录结构说明
```bash
├── docs                  # 存放本例程专用文档，如ONNX导出、移植常见问题等
├── pics                  # 存放README等说明文档中用到的图片
├── python                # 存放Python例程及其README
|   ├──README.md
|   ├──ram_pillow.py      # Python例程
├── README.md             # 本例程的中文指南
├── scripts               # 存放模型编译、数据下载、自动测试等shell脚本
└── tools                 # 存放性能比对、模型导出等python脚本
```

### 2.2 SDK特性
* 支持BM1684X(x86 PCIe、SoC)
* 支持CV84X6(SE13-64 SoC)
* 支持FP32、FP16、INT8模型编译和推理(CV84X6支持FP16、INT8)
* 支持batch_size=1
* 支持Python推理
* 支持图片测试

## 3. 数据准备与模型编译

### 3.1 数据准备

​本例程在`scripts`目录下提供了相关模型和数据的下载脚本`download.sh`，**如果您希望自己准备模型和数据集，可以跳过本小节，参考[3.2 模型编译](#32-模型编译)进行模型转换。**

```bash
chmod -R +x scripts/
./scripts/download.sh --all 
```

`download.sh`默认只下载`datasets`，`models`可以通过指定参数分平台下载，参数如下：
```bash
--all     # 下载所有模型
--BM1684X # 下载BM1684X的bmodel
--CV84X6 # 下载CV84X6的bmodel
--onnx    # 下载onnx
```

下载的模型包括：
```bash
models/
├── BM1684X # 在BM1684X上运行的模型
│   ├── ram_fp16_1b.bmodel
│   ├── ram_fp32_1b.bmodel
│   ├── ram_int8_1b.bmodel
├── CV84X6 # 在CV84X6上运行的模型
│   ├── ram_fp16_1b.bmodel
│   ├── ram_int8_1b.bmodel
├── onnx
    ├── ram.onnx
```
下载的数据包括：
```bash
./datasets
├── ram_tag_list.txt                    # 英文标签集
├── ram_tag_list_chinese.txt            # 中文标签集
├── ram_tag_list_threshold.txt          # 每个标签对应的阈值集
└── test                                # 测试数据集
```

### 3.2 模型编译

**如果您不编译模型，只想直接使用下载的数据集和模型，可以跳过本小节。**

源模型需要编译成BModel才能在SOPHON TPU上运行，源模型在编译前要导出成onnx模型，如果您使用的TPU-MLIR版本>=v1.3.0（即官网v23.07.01），也可以直接使用torchscript模型。具体可参考[模型导出](./docs/RAM_Export_Guide.md)。​同时，您需要准备用于测试的数据集，如果量化模型，还要准备用于量化的数据集。

建议使用TPU-MLIR编译BModel，模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录，并使用本例程提供的脚本将onnx模型编译为BModel。脚本中命令的详细说明可参考《TPU-MLIR开发手册》(请从[算能官网](https://developer.sophgo.com/site/index.html?categoryActive=material)相应版本的SDK中获取)。

- 生成FP32 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP32 BModel的脚本，请注意修改`gen_fp32bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X**），如：

```bash
./scripts/gen_fp32bmodel_mlir.sh bm1684x
```

​执行上述命令会在`models/BM1684X`等文件夹下生成转换好的FP32 BModel。

- 生成FP16 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP16 BModel的脚本，请注意修改`gen_fp16bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X**），如：

```bash
./scripts/gen_fp16bmodel_mlir.sh bm1684x
# CV84X6上请使用：
./scripts/gen_fp16bmodel_mlir.sh cv84x6
```

​执行上述命令会在`models/BM1684X`、`models/CV84X6`等文件夹下生成转换好的FP16 BModel。

- 生成INT8 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译INT8 BModel的脚本，请注意修改`gen_int8bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X**），如：

```bash
./scripts/gen_int8bmodel_mlir.sh bm1684x
# CV84X6上请使用：
./scripts/gen_int8bmodel_mlir.sh cv84x6
```

​执行上述命令会在`models/BM1684X`、`models/CV84X6`等文件夹下生成转换好的INT8 BModel。

## 4. 例程测试
- [C++例程](./cpp/README.md)
- [Python例程](./python/README.md)

## 5. 精度测试

暂不支持精度测试，敬请期待

## 6. 性能测试
### 6.1 bmrt_test
使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径和devid参数
bmrt_test --bmodel models/BM1684X/ram_fp32_1b.bmodel
# CV84X6上请测试FP16/INT8模型，例如：
bmrt_test --bmodel models/CV84X6/ram_fp16_1b.bmodel
```
测试结果中的`calculate time`就是模型推理的时间，多batch size模型应当除以相应的batch size才是每张图片的理论推理时间。
测试各个模型的理论推理时间，结果如下：

|    测试平台  |              测试模型           | calculate time(ms) |
| ----------- | -------------------------------| ----------------- |
|   SE7-32    | BM1684X/ram_fp32_1b.bmodel         |         588.41  |
|   SE7-32    | BM1684X/ram_fp16_1b.bmodel         |          72.64  |
|   SE7-32    | BM1684X/ram_int8_1b.bmodel         |          45.43  |
|   SE13-64   | CV84X6/ram_fp16_1b.bmodel        |         115.69  |
|   SE13-64   | CV84X6/ram_int8_1b.bmodel        |         60.57   |

> **测试说明**：
1. 性能测试结果具有一定的波动性；
2. `calculate time`已折算为平均每张图片的推理时间；
3. SoC和PCIe的测试结果基本一致。


### 6.2 程序运行性能
参考[Python例程](python/README.md)运行程序，并查看统计的解码时间、预处理时间、推理时间、后处理时间。打印的时间已经折算为单张图片的处理时间。

在不同的测试平台上，使用不同的例程、模型测试`datasets/test`，性能测试结果如下：
|    测试平台  |     测试程序      |        测试模型                    |decode_time     |preprocess_time|inference_time|postprocess_time| 
| ----------- | ---------------- | ----------------------             | --------        | ---------      | --------- | --------- |
|   SE7-32    |   ram_pillow.py   |        ram_fp32_1b.bmodel         |      7.39       |     290.23      |     591.03      |      0.76       |
|   SE7-32    |   ram_pillow.py   |        ram_fp16_1b.bmodel         |      3.87       |     285.66      |      75.17      |      0.77       |
|   SE7-32    |   ram_pillow.py   |        ram_int8_1b.bmodel         |      5.64       |     286.11      |      46.20      |      0.78       |
|   SE13-64   |   ram_pillow.py   |        ram_fp16_1b.bmodel         |     10.13       |     345.88      |     110.67      |      0.88       |
|   SE13-64   |   ram_pillow.py   |        ram_int8_1b.bmodel         |     11.45       |     350.46      |     55.03       |      0.83       |

> **测试说明**：
> 1. 时间单位均为毫秒(ms)，统计的时间均为平均每张图片处理的时间；
> 2. 性能测试结果具有一定的波动性，建议多次测试取平均值；
> 3. SE5-16/SE7-32的主控处理器均为8核CA53@2.3GHz，SE9-16为8核CA53@1.6GHz，PCIe上的性能由于处理器的不同可能存在较大差异；
> 4. 图片分辨率对解码时间影响较大，推理结果对后处理时间影响较大，不同的测试图片可能存在较大差异，不同的阈值对后处理时间影响较大；
> 5. SE13系列对应CV84X6。 
> 6. 2026-12-30 使用 TPU-MLIR `1.30b0.post20261216` 重编了 CV84X6 的 FP16/INT8 模型（上传至 `models_261230/CV84X6.tar.gz`）。重编前后两个模型在 SE13-64 上用 `ram_pillow.py` 处理 4 张测试图，FP16 识别出的标签完全相同；INT8 每张图的标签数相差不超过 1 个（阈值附近的标签差异）。

## 8. FAQ
请参考[FAQ](../../docs/FAQ.md)查看一些常见的问题与解答。