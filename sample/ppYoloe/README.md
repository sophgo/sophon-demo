# ppYoloe

## 目录

- [ppYoloe](#ppyoloe)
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
ppyoloe是百度提出的基于PP-YOLOv2的卓越的单阶段Anchor-free模型，超越了多种流行的YOLO模型。

**论文地址** (https://arxiv.org/pdf/2203.16250.pdf)

**官方源码地址** (https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.6/configs/ppyoloe)

## 2. 特性
* 支持BM1688/CV186X(SoC)、BM1684X(x86 PCIe、SoC、riscv PCIe)、CV84X6(SoC)和BM1684(x86 PCIe、SoC、arm PCIe)
* 支持FP32、FP16、INT8(BM1684X/BM1688/CV186X)模型编译和推理
* 支持基于BMCV、sail预处理的C++推理
* 支持基于OpenCV和BMCV预处理的Python推理
* 支持单batch和多batch模型推理
* 支持图片和视频测试

## 3. 准备模型与数据
推荐您使用新版编译工具链TPU-MLIR编译BModel，目前直接支持的框架有ONNX、Caffe和TFLite，其他框架的模型需要转换成onnx模型。如何将其他深度学习架构的网络模型转换成onnx, 可以参考onnx官网: https://github.com/onnx/tutorials ；ppyoloe模型导出为onnx的方法可参考PaddleDetection官方说明：https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.6/deploy/EXPORT_ONNX_MODEL.md 和 https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.6/deploy/end2end_ppyoloe/README.md

本demo使用的模型为官方的[ppyoloe_crn_s_400e_coco](https://paddledet.bj.bcebos.com/models/ppyoloe_crn_s_400e_coco.pdparams)，由于模型的后处理较复杂，使用TPU-MLIR将该模型编译为BModel时，指定了模型的输出为模型中间有关目标框的两个输出，p2o.Div.1, p2o.Concat.29，后处理部分则在部署程序中实现。若在转换Bmodel模型要添加参考输入以判断转换的正确性，可以参考[多输入模型npz验证文件制作](./docs/prepare_npz.md)文档。

旧版编译工具链TPU-NNTC更新维护较慢，不推荐您编译使用。

同时，您需要准备用于测试的数据集，如果量化模型，还要准备用于量化的数据集。

本例程在`scripts`目录下提供了相关模型和数据集的下载脚本`download.sh`，您也可以自己准备模型和数据集，并参考[4. 模型编译](#4-模型编译)进行模型转换。

```bash
# 安装unzip，若已安装请跳过，非ubuntu系统视情况使用yum或其他方式安装
sudo apt install unzip
chmod -R +x scripts/
./scripts/download.sh
```

下载的模型包括
```
./models
├── BM1684
│   └── ppyoloe_fp32_1b.bmodel   # 使用TPU-MLIR编译，用于BM1684的FP32 BModel，batch_size=1
├── BM1684X
│   ├── ppyoloe_fp32_1b.bmodel   # 使用TPU-MLIR编译，用于BM1684X的FP32 BModel，batch_size=1
│   ├── ppyoloe_fp16_1b.bmodel   # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，batch_size=1
│   └── ppyoloe_int8_1b.bmodel   # 使用TPU-MLIR编译，用于BM1684X的INT8 BModel，batch_size=1
├── BM1688
│   ├── ppyoloe_fp32_1b.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，batch_size=1
│   ├── ppyoloe_fp16_1b.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，batch_size=1
│   ├── ppyoloe_int8_1b.bmodel        # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，batch_size=1
│   ├── ppyoloe_fp32_1b_2core.bmodel  # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，batch_size=1, num_core=2
│   ├── ppyoloe_fp16_1b_2core.bmodel  # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，batch_size=1, num_core=2
│   └── ppyoloe_int8_1b_2core.bmodel  # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，batch_size=1, num_core=2
├── CV186X
│   ├── ppyoloe_fp32_1b.bmodel        # 使用TPU-MLIR编译，用于CV186X的FP32 BModel，batch_size=1
│   ├── ppyoloe_fp16_1b.bmodel        # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   └── ppyoloe_int8_1b.bmodel        # 使用TPU-MLIR编译，用于CV186X的INT8 BModel，batch_size=1
├── CV84X6
│   ├── ppyoloe_fp32_1b.bmodel        # 使用TPU-MLIR编译，用于CV84X6的FP32 BModel，batch_size=1
│   ├── ppyoloe_fp16_1b.bmodel        # 使用TPU-MLIR编译，用于CV84X6的FP16 BModel，batch_size=1
│   └── ppyoloe_int8_1b.bmodel        # 使用TPU-MLIR编译，用于CV84X6的INT8 BModel，batch_size=1
└── onnx
    └── ppyoloe.onnx             # 导出的onnx动态模型
```

下载的数据包括：
```
./datasets
├── test                                      # 测试图片
├── test_car_person_1080P.mp4                 # 测试视频
├── coco.names                                # coco类别名文件
├── coco128                                   # coco128数据集，用于模型量化
└── coco                                      
    ├── val2017_1000                          # coco val2017_1000数据集：coco val2017中随机抽取的1000张样本
    └── instances_val2017_1000.json           # coco val2017_1000数据集标签文件，用于计算精度评价指标  
```

## 4. 模型编译
导出的模型需要编译成BModel才能在SOPHON TPU上运行，如果使用下载好的BModel可跳过本节。建议使用TPU-MLIR编译BModel。

模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md##1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录。使用TPU-MLIR将onnx模型编译为BModel，具体方法可参考《TPU-MLIR快速入门手册》的“3. 编译ONNX模型”(请从[算能官网](https://developer.sophgo.com/site/index.html?categoryActive=material)相应版本的SDK中获取)。

- 生成FP32 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP32 BModel的脚本，请注意修改`gen_fp32bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684/BM1684X/BM1688/CV186X**），如：

```bash
./scripts/gen_fp32bmodel_mlir.sh bm1684 #bm1684x/bm1688/cv186x/cv84x6
```

​执行上述命令会在`models/BM1684`等文件夹下生成`ppyoloe_fp32_1b.bmodel`文件，即转换好的FP32 BModel。

- 生成FP16 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP16 BModel的脚本，请注意修改`gen_fp16bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X/BM1688/CV186X**），如：

```bash
./scripts/gen_fp16bmodel_mlir.sh bm1684x #bm1688/cv186x/cv84x6
```

​执行上述命令会在`models/BM1684X/`等文件夹下生成`ppyoloe_fp16_1b.bmodel`文件，即转换好的FP16 BModel。指定`cv84x6`时产物输出到`models/CV84X6/`。

> 注：CV84X6（cv184x SoC）编译命令为 `--chip cv84x6`。ppYoloe 为纯卷积网络，CV84X6 上 FP32/FP16/INT8 均可用。

- 生成INT8 BModel
​本例程在`scripts`目录下提供了TPU-MLIR编译INT8 BModel的脚本，请注意修改`gen_int8bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X**），如：

```bash
./scripts/gen_int8bmodel_mlir.sh bm1684x #bm1688/cv186x/cv84x6
```

​执行上述命令会在`models/BM1684X/`文件夹下生成`ppyoloe_int8_1b.bmodel`文件，即转换好的INT8 BModel。指定`cv84x6`时产物输出到`models/CV84X6/`。

## 5. 例程测试
- [C++例程](./cpp/README.md)
- [Python例程](./python/README.md)

## 6. 精度测试
### 6.1 测试方法

首先，参考[C++例程](cpp/README.md#32-测试图片)或[Python例程](python/README.md#22-测试图片)推理要测试的数据集，生成预测的json文件，注意修改数据集(datasets/coco/val2017_1000)和相关参数(conf_thresh=0.4、nms_thresh=0.6)。  
然后，使用`tools`目录下的`eval_coco.py`脚本，将测试生成的json文件与测试集标签json文件进行对比，计算出目标检测的评价指标，命令如下：

```bash
# 安装pycocotools，若已安装请跳过
pip3 install pycocotools
# 请根据实际情况修改程序路径和json文件路径
python3 tools/eval_coco.py --gt_path datasets/coco/instances_val2017_1000.json --result_json results/ppyoloe_fp32_1b.bmodel_val2017_1000_bmcv_python_result.json
```

### 6.2 测试结果

在`datasets/coco/val2017_1000`数据集上，精度测试结果如下：

|   测试平台    |      测试程序     |        测试模型        | AP@IoU=0.5:0.95 | AP@IoU=0.5 |
| ------------ | ---------------- | ---------------------- | --------------- | ---------- |
| SE5-16       | ppyoloe_opencv.py  | ppyoloe_fp32_1b.bmodel       |    0.377 |    0.508 |
| SE5-16       | ppyoloe_bmcv.py    | ppyoloe_fp32_1b.bmodel       |    0.381 |    0.513 |
| SE5-16       | ppyoloe_bmcv.soc   | ppyoloe_fp32_1b.bmodel       |    0.378 |    0.510 |
|   SE7-32    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       | 0.380 | 0.513 |
|   SE7-32    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       | 0.379 | 0.510 |
|   SE7-32    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       | 0.380 | 0.513 |
|   SE7-32    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       | 0.378 | 0.510 |
|   SE7-32    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       | 0.374 | 0.505 |
|   SE7-32    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       | 0.372 | 0.502 |
|   SE9-16    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       | 0.381 | 0.513 |
|   SE9-16    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       | 0.379 | 0.510 |
|   SE9-16    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       | 0.380 | 0.514 |
|   SE9-16    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       | 0.378 | 0.510 |
|   SE9-16    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       | 0.375 | 0.507 |
|   SE9-16    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       | 0.375 | 0.505 |
|    SE9-8    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       | 0.381 | 0.513 |
|    SE9-8    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       | 0.379 | 0.510 |
|    SE9-8    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       | 0.380 | 0.514 |
|    SE9-8    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       | 0.378 | 0.510 |
|    SE9-8    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       | 0.375 | 0.507 |
|    SE9-8    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       | 0.375 | 0.505 |
|   SE13-64    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       | 0.380 | 0.513 |
|   SE13-64    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       | 0.378 | 0.510 |
|   SE13-64    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       | 0.380 | 0.513 |
|   SE13-64    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       | 0.378 | 0.510 |
|   SE13-64    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       | 0.374 | 0.505 |
|   SE13-64    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       | 0.372 | 0.502 |
| SRM1-20      | ppyoloe_opencv.py  | ppyoloe_fp32_1b.bmodel       |    0.377 |    0.508 |
| SRM1-20      | ppyoloe_opencv.py  | ppyoloe_fp16_1b.bmodel       |    0.377 |    0.508 |
| SRM1-20      | ppyoloe_bmcv.py    | ppyoloe_fp32_1b.bmodel       |    0.380 |    0.513 |
| SRM1-20      | ppyoloe_bmcv.py    | ppyoloe_fp16_1b.bmodel       |    0.380 |    0.513 |
| SRM1-20      | ppyoloe_bmcv.pcie  | ppyoloe_fp32_1b.bmodel       |    0.379 |    0.510 |
| SRM1-20      | ppyoloe_bmcv.pcie  | ppyoloe_fp16_1b.bmodel       |    0.378 |    0.510 |

> **测试说明**：
> 1. 由于sdk版本之间可能存在差异，实际运行结果与本表有<0.01的精度误差是正常的；
> 2. AP@IoU=0.5:0.95为area=all对应的指标；
> 3. 在搭载了相同TPU和SOPHONSDK的PCIe或SoC平台上，相同程序的精度一致，SE5系列对应BM1684，SE7系列对应BM1684X，SE9系列中，SE9-16对应BM1688，SE9-8对应CV186X，SE13-64对应CV84X6；
> 4. CV84X6 TPU 架构与 BM1684X 一致，FP32/FP16/INT8 精度与 SE7-32 相同（ppYoloe 为纯卷积网络，CV84X6 上 FP32 可用）。
> 5. 2026-12-30 使用 TPU-MLIR `1.30b0.post20261216` 重编了 CV84X6 的 FP32/FP16/INT8 模型（上传至 `models_261230/CV84X6.tar.gz`）。重编后的模型在 SE13-64 上用 `ppyoloe_bmcv.py` 跑 val2017 的 1000 张图，FP32 和 FP16 均为 0.380 / 0.513，INT8 为 0.373 / 0.504，与上表一致；此前发布的 FP16 模型在同一块板、同一脚本下为 0.361 / 0.498，低于 FP32。

## 7. 性能测试
### 7.1 bmrt_test
使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径和devid参数
bmrt_test --bmodel models/BM1684/ppyoloe_fp32_1b.bmodel
```
测试结果中的`calculate time()`就是模型推理的时间，多batch size模型应当除以相应的batch size才是每张图片的理论推理时间。
测试各个模型的理论推理时间，结果如下：

|    测试平台  | 测试模型                       | calculate time(ms) |
| ----------- | -------------------                |  -------------- |
|   SE5-16    | BM1684/ppyoloe_fp32_1b.bmodel      |          30.77  |
| SE7-32          | BM1684X/ppyoloe_fp32_1b.bmodel     |          27.47  |
| SE7-32          | BM1684X/ppyoloe_fp16_1b.bmodel     |           6.92  |
| SE7-32          | BM1684X/ppyoloe_int8_1b.bmodel     |           3.79  |
| SE9-16          | BM1688/ppyoloe_fp32_1b.bmodel      |         119.55  |
| SE9-16          | BM1688/ppyoloe_fp16_1b.bmodel      |          31.60  |
| SE9-16          | BM1688/ppyoloe_int8_1b.bmodel      |           7.31  |
| SE9-16          | BM1688/ppyoloe_int8_1b_2core.bmodel|           5.70  |
| SE9-8           | CV186X/ppyoloe_fp32_1b.bmodel      |         119.66  |
| SE9-8           | CV186X/ppyoloe_fp16_1b.bmodel      |          32.51  |
| SE9-8           | CV186X/ppyoloe_int8_1b.bmodel      |           7.20  |
| SE13-64          | CV84X6/ppyoloe_fp32_1b.bmodel      |          49.05  |
| SE13-64          | CV84X6/ppyoloe_fp16_1b.bmodel      |           7.26  |
| SE13-64          | CV84X6/ppyoloe_int8_1b.bmodel      |           4.12  |

> **测试说明**：  
> 1. 性能测试结果具有一定的波动性；
> 2. `calculate time`已折算为平均每张图片的推理时间；
> 3. SoC和PCIe的测试结果基本一致。

### 7.2 程序运行性能
参考[C++例程](cpp/README.md)或[Python例程](python/README.md)运行程序，并查看统计的解码时间、预处理时间、推理时间、后处理时间。C++和Python例程打印的时间已经折算为单张图片的处理时间。


在不同的测试平台上，使用不同的例程、模型测试`datasets/coco/val2017_1000`，conf_thresh=0.4，nms_thresh=0.6，性能测试结果如下：
|    测试平台  |     测试程序      |     测试模型          |decode_time|preprocess_time|inference_time|postprocess_time|
| ----------- | ---------------- | ---------------------- | -------- | -------------- | ---------     | --------- |
|   SE5-16    | ppyoloe_opencv.py |      ppyoloe_fp32_1b.bmodel       |      15.02      |      43.29      |      45.16      |      12.46      |
|   SE5-16    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       |      3.76       |      3.63       |      34.07      |      12.64      |
|   SE5-16    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       |      4.84       |      1.08       |      30.71      |      8.57       |
|   SE7-32    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       |      3.09       |      2.51       |      30.25      |      13.39      |
|   SE7-32    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       |      4.37       |      1.00       |      27.37      |      8.99       |
|   SE7-32    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       |      2.89       |      2.50       |      9.67       |      13.50      |
|   SE7-32    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       |      4.41       |      0.98       |      6.82       |      9.02       |
|   SE7-32    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       |      2.89       |      2.50       |      6.54       |      13.67      |
|   SE7-32    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       |      4.38       |      0.98       |      3.72       |      9.00       |
|   SE9-16    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       |      4.04       |      4.60       |     123.36      |      18.40      |
|   SE9-16    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       |      5.68       |      2.20       |     119.48      |      12.25      |
|   SE9-16    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       |      4.04       |      4.61       |      35.33      |      18.19      |
|   SE9-16    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       |      5.66       |      2.19       |      31.52      |      12.24      |
|   SE9-16    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       |      4.01       |      4.61       |      10.94      |      18.39      |
|   SE9-16    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       |      5.70       |      2.20       |      7.12       |      12.28      |
|   SE9-16    |  ppyoloe_bmcv.py  |   ppyoloe_int8_1b_2core.bmodel    |      4.01       |      4.60       |      9.30       |      18.40      |
|   SE9-16    | ppyoloe_bmcv.soc  |   ppyoloe_int8_1b_2core.bmodel    |      5.68       |      2.20       |      5.51       |      12.28      |
|    SE9-8    |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       |      9.12       |      9.64       |     130.23      |      20.94      |
|    SE9-8    | ppyoloe_bmcv.soc  |      ppyoloe_fp32_1b.bmodel       |      6.38       |      7.70       |     122.91      |      13.45      |
|    SE9-8    |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       |      4.34       |      7.24       |      40.24      |      20.68      |
|    SE9-8    | ppyoloe_bmcv.soc  |      ppyoloe_fp16_1b.bmodel       |      6.39       |      4.43       |      33.66      |      13.73      |
|    SE9-8    |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       |      4.25       |      6.82       |      13.71      |      19.94      |
|    SE9-8    | ppyoloe_bmcv.soc  |      ppyoloe_int8_1b.bmodel       |      6.29       |      3.09       |      7.99       |      13.30      |
|   SRM1-20   | ppyoloe_opencv.py |      ppyoloe_fp32_1b.bmodel       |      13.23      |      66.43      |     109.16      |      8.64       |
|   SRM1-20   | ppyoloe_opencv.py |      ppyoloe_fp16_1b.bmodel       |      13.39      |      66.59      |      83.91      |      8.74       |
|   SRM1-20   |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       |      23.82      |      4.43       |      86.33      |      9.52       |
|   SRM1-20   |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       |      23.78      |      4.46       |      61.68      |      9.14       |
|   SRM1-20   | ppyoloe_bmcv.pcie |      ppyoloe_fp32_1b.bmodel       |      22.13      |      1.98       |      32.41      |      53.15      |
|   SRM1-20   | ppyoloe_bmcv.pcie |      ppyoloe_fp16_1b.bmodel       |      12.04      |      1.80       |      8.02       |      23.27      |
|   SRM1-20   | ppyoloe_sail.pcie |      ppyoloe_fp32_1b.bmodel       |      13.72      |      2.84       |      51.68      |      4.50       |
|   SRM1-20   | ppyoloe_sail.pcie |      ppyoloe_fp16_1b.bmodel       |      23.50      |      3.40       |      56.11      |      4.91       |
|   SE13-64   | ppyoloe_opencv.py |      ppyoloe_fp32_1b.bmodel       |      3.13       |      57.76      |      75.20      |      13.78      |
|   SE13-64   | ppyoloe_opencv.py |      ppyoloe_fp16_1b.bmodel       |      3.00       |      51.68      |      15.11      |      13.45      |
|   SE13-64   | ppyoloe_opencv.py |      ppyoloe_int8_1b.bmodel       |      3.14       |      57.79      |      12.44      |      13.67      |
|   SE13-64   |  ppyoloe_bmcv.py  |      ppyoloe_fp32_1b.bmodel       |      2.66       |      2.36       |      49.37      |      13.41      |
|   SE13-64   |  ppyoloe_bmcv.py  |      ppyoloe_fp16_1b.bmodel       |      2.64       |      2.34       |      8.07      |      13.68      |
|   SE13-64   |  ppyoloe_bmcv.py  |      ppyoloe_int8_1b.bmodel       |      2.59       |      2.32       |      5.11       |      14.30      |

> **测试说明**：  
> 1. 时间单位均为毫秒(ms)，统计的时间均为平均每张图片处理的时间；
> 2. 性能测试结果具有一定的波动性，建议多次测试取平均值；
> 3. SE5-16/SE7-32的主控处理器均为8核CA53@2.3GHz，SE9-16为8核CA53@1.6GHz，SE9-8为6核CA53@1.6GHz，PCIe上的性能由于处理器的不同可能存在较大差异；
> 4. 图片分辨率对解码时间影响较大，推理结果对后处理时间影响较大，不同的测试图片可能存在较大差异，不同的阈值对后处理时间影响较大。 
> 5. python opencv程序的解码和前处理部分均使用cpu，可能会因为opencv的版本改动或者环境因素有较大波动，是正常的。
> 6. SE13-64 对应 CV84X6，TPU 与 SE7-32（BM1684X）架构相同但板端主频/带宽不同，上表 SE13-64 行为板端实测值。

## 8. FAQ
[常见问题解答](../../docs/FAQ.md)

- 若使用 TPU-MLIR v1.21 转换 ppyoloe 模型时出现 `tpuc-opt` 相关报错，可尝试回退到 `tpu_mlir==1.19` 后再转换（`pip3 install tpu_mlir==1.19`）。
