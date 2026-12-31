# DeepSORT

## 目录

- [DeepSORT](#deepsort)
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
​本例程使用[YOLOv5](../YOLOv5/README.md)中的目标检测模型，并对[Deep Sort with PyTorch](https://github.com/ZQPei/deep_sort_pytorch)的特征提取模型和算法进行移植，使之能在SOPHON BM1684/BM1684X/BM1688上进行推理测试。

## 2. 特性
* 支持BM1688(SoC)/CV186X(SoC)/BM1684X(x86 PCIe、SoC、riscv PCIe)/CV84X6(SoC)/BM1684(x86 PCIe、SoC、arm PCIe)
* 支持FP32、FP16(BM1688/BM1684X/CV84X6/CV186X)、INT8模型编译和推理
* 支持基于BMCV预处理的C++推理
* 支持基于OpenCV预处理的Python推理
* 支持单batch和多batch模型推理
* 支持MOT格式数据集(即图片文件夹)和单视频测试
 
## 3. 准备模型与数据
本例程需要准备**目标检测模型**和**特征提取模型**，目标检测模型请参考[YOLOv5](../YOLOv5/README.md#3-数据准备与模型编译)，下面主要介绍特征提取模型。

建议使用TPU-MLIR编译BModel，Pytorch模型在编译前要导出成onnx模型。`tools/extractor_transform.py`是针对[Deep Sort with PyTorch](https://github.com/ZQPei/deep_sort_pytorch)中模型的转换脚本，可以一次性导出torchscript和onnx模型。**请您根据需要修改代码**。

```
python3 tools/extractor_transform.py --pth_path <your .pth weights>
```

​同时，您需要准备用于测试的数据集或视频，如果量化模型，还要准备用于量化的数据集。

​本例程在`scripts`目录下提供了相关模型和数据的下载脚本`download.sh`，您也可以自己准备模型和数据集，并参考[4. 模型编译](#4-模型编译)进行模型转换。

```bash
# 安装unzip，若已安装请跳过
sudo apt install unzip
chmod -R +x scripts/
./scripts/download.sh
```

下载的模型包括：
```bash
./models
├── BM1684
│   ├── extractor_fp32_1b.bmodel              # 使用TPU-MLIR编译，用于BM1684的FP32 BModel，batch_size=1
│   ├── extractor_fp32_4b.bmodel              # 使用TPU-MLIR编译，用于BM1684的FP32 BModel，batch_size=4
│   ├── extractor_int8_1b.bmodel              # 使用TPU-MLIR编译，用于BM1684的INT8 BModel，batch_size=1
│   ├── extractor_int8_4b.bmodel              # 使用TPU-MLIR编译，用于BM1684的INT8 BModel，batch_size=4
│   ├── yolov5s_v6.1_3output_fp32_1b.bmodel   # 从YOLOv5例程中获取，用于BM1684的FP32 BModel，batch_size=1
│   ├── yolov5s_v6.1_3output_int8_1b.bmodel   # 从YOLOv5例程中获取，用于BM1684的INT8 BModel，batch_size=1
│   └── yolov5s_v6.1_3output_int8_4b.bmodel   # 从YOLOv5例程中获取，用于BM1684的INT8 BModel，batch_size=4
├── BM1684X
│   ├── extractor_fp16_1b.bmodel              # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，batch_size=1
│   ├── extractor_fp16_4b.bmodel              # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，batch_size=4
│   ├── extractor_fp32_1b.bmodel              # 使用TPU-MLIR编译，用于BM1684X的FP32 BModel，batch_size=1
│   ├── extractor_fp32_4b.bmodel              # 使用TPU-MLIR编译，用于BM1684X的FP32 BModel，batch_size=4
│   ├── extractor_int8_1b.bmodel              # 使用TPU-MLIR编译，用于BM1684X的INT8 BModel，batch_size=1
│   ├── extractor_int8_4b.bmodel              # 使用TPU-MLIR编译，用于BM1684X的INT8 BModel，batch_size=4
│   ├── yolov5s_v6.1_3output_fp16_1b.bmodel   # 从YOLOv5例程中获取，用于BM1684X的FP16 BModel，batch_size=1
│   ├── yolov5s_v6.1_3output_fp32_1b.bmodel   # 从YOLOv5例程中获取，用于BM1684X的FP32 BModel，batch_size=1
│   ├── yolov5s_v6.1_3output_int8_1b.bmodel   # 从YOLOv5例程中获取，用于BM1684X的INT8 BModel，batch_size=1
│   └── yolov5s_v6.1_3output_int8_4b.bmodel   # 从YOLOv5例程中获取，用于BM1684X的INT8 BModel，batch_size=4
├── CV84X6
│   ├── extractor_fp16_1b.bmodel              # 使用TPU-MLIR编译，用于CV84X6的FP16 BModel，batch_size=1
│   ├── extractor_fp16_4b.bmodel              # 使用TPU-MLIR编译，用于CV84X6的FP16 BModel，batch_size=4
│   ├── extractor_int8_1b.bmodel              # 使用TPU-MLIR编译，用于CV84X6的INT8 BModel，batch_size=1
│   ├── extractor_int8_4b.bmodel              # 使用TPU-MLIR编译，用于CV84X6的INT8 BModel，batch_size=4
│   ├── yolov5s_v6.1_3output_fp16_1b.bmodel   # 从YOLOv5例程中获取，用于CV84X6的FP16 BModel，batch_size=1
│   ├── yolov5s_v6.1_3output_int8_1b.bmodel   # 从YOLOv5例程中获取，用于CV84X6的INT8 BModel，batch_size=1
│   └── yolov5s_v6.1_3output_int8_4b.bmodel   # 从YOLOv5例程中获取，用于CV84X6的INT8 BModel，batch_size=4
├── BM1688
│   ├── extractor_fp16_1b.bmodel              # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，batch_size=1，num_core=1
│   ├── extractor_fp16_4b.bmodel              # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，batch_size=4，num_core=1
│   ├── extractor_fp32_1b.bmodel              # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，batch_size=1，num_core=1
│   ├── extractor_fp32_4b.bmodel              # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，batch_size=4，num_core=1
│   ├── extractor_int8_1b.bmodel              # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，batch_size=1，num_core=1
│   ├── extractor_int8_4b.bmodel              # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，batch_size=4，num_core=1
│   ├── extractor_fp16_1b_2core.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，batch_size=1，num_core=2
│   ├── extractor_fp16_4b_2core.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，batch_size=4，num_core=2
│   ├── extractor_fp32_1b_2core.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，batch_size=1，num_core=2
│   ├── extractor_fp32_4b_2core.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，batch_size=4，num_core=2
│   ├── extractor_int8_1b_2core.bmodel        # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，batch_size=1，num_core=2
│   ├── extractor_int8_4b_2core.bmodel        # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，batch_size=4，num_core=2
│   └── yolov5s_v6.1_3output_int8_1b.bmodel   # 从YOLOv5例程中获取，用于BM1688的INT8 BModel，batch_size=1
├── CV186X
│   ├── extractor_fp16_1b.bmodel               # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   ├── extractor_fp16_4b.bmodel               # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   ├── extractor_fp32_1b.bmodel               # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   ├── extractor_fp32_4b.bmodel               # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   ├── extractor_int8_1b.bmodel               # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   ├── extractor_int8_4b.bmodel               # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，batch_size=1
│   └── yolov5s_v6.1_3output_int8_1b.bmodel    # 从YOLOv5例程中获取，用于CV186X的INT8 BModel，batch_size=1
├── onnx
│   └── extractor.onnx                        # 由ckpt.t7导出的onnx模型
└── torch
    └── extractor.pt                          # 由ckpt.t7导出的torchscript模型
```
下载的数据包括：
```
./datasets
├── cali_set                                  # 量化数据集
├── test_car_person_1080P.mp4                 # 测试视频
└── mot15_trainset                            # MOT15的训练集，这里用于评价指标测试。 
```

## 4. 模型编译
导出的模型需要编译成BModel才能在SOPHON TPU上运行，如果使用下载好的BModel可跳过本节。建议使用TPU-MLIR编译BModel。

模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录。使用TPU-MLIR将onnx模型编译为BModel，具体方法可参考《TPU-MLIR快速入门手册》的“3. 编译ONNX模型”(请从[算能官网](https://developer.sophgo.com/site/index.html?categoryActive=material)相应版本的SDK中获取)。

- 生成FP32 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP32 BModel的脚本，请注意修改`gen_fp32bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684/BM1684X/BM1688**），如：

```bash
./scripts/gen_fp32bmodel_mlir.sh bm1684 #bm1684x/bm1688/cv186x（CV84X6当前固件codegen不支持FP32，请改用FP16/INT8）
```

​执行上述命令会在`models/BM1684`等文件夹下生成`extractor_fp32_1b.bmodel`文件，即转换好的FP32 BModel。

- 生成FP16 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP16 BModel的脚本，请注意修改`gen_fp16bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X/CV84X6/BM1688**），如：

```bash
./scripts/gen_fp16bmodel_mlir.sh bm1684x #cv84x6/bm1688/cv186x
```

​执行上述命令会在`models/BM1684X/`等文件夹下生成`extractor_fp16_1b.bmodel`文件，即转换好的FP16 BModel。

- 生成INT8 BModel

​本例程在`scripts`目录下提供了量化INT8 BModel的脚本，请注意修改`gen_int8bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，在执行时输入BModel的目标平台（**支持BM1684/BM1684X/CV84X6/BM1688**），如：

```shell
./scripts/gen_int8bmodel_mlir.sh bm1684 #bm1684x/cv84x6/bm1688/cv186x
```

​上述脚本会在`models/BM1684`等文件夹下生成`extractor_int8_1b.bmodel`等文件，即转换好的INT8 BModel。



## 5. 例程测试
- [C++例程](./cpp/README.md)
- [Python例程](./python/README.md)

## 6. 精度测试
### 6.1 测试方法

首先，参考[C++例程](cpp/README.md#32-测试MOT数据集)或[Python例程](python/README.md#22-测试MOT数据集)推理要测试的数据集，生成包含目标追踪结果的txt文件，注意修改数据集(datasets/mot15_trainset/ADL-Rundle-6/img1)。  
然后，使用`tools`目录下的`eval_mot15.py`脚本，将测试生成的txt文件与测试集标签txt文件进行对比，计算出目标追踪的一系列评价指标，命令如下：
```bash
# 安装motmetrics，若已安装请跳过
pip3 install motmetrics
# 请根据实际情况修改程序路径和txt文件路径
python3 tools/eval_mot15.py --gt_file datasets/mot15_trainset/ADL-Rundle-6/gt/gt.txt --ts_file python/results/mot_eval/ADL-Rundle-6_extractor_fp32_1b.bmodel.txt
```
运行结果：
```bash
MOTA = 0.43801157915751643
     num_frames      IDF1       IDP       IDR      Rcll      Prcn    GT  MT  PT  ML    FP    FN  IDsw  FM      MOTA      MOTP
acc         525  0.524889  0.544908  0.506289  0.687163  0.739579  5009  10  12   2  1212  1567    36  79  0.438012  0.218005
```
### 6.2 测试结果
这里使用目标检测模型`yolov5s_v6.1_3output_int8_1b.bmodel`，使用数据集ADL-Rundle-6，记录MOTA作为精度指标，精度测试结果如下：
|   测试平台    |      测试程序     |           测试模型         | MOTA |
| ------------ | ---------------- | -------------------------- | ---- |
|    SE5-16    | deepsort_opencv.py | extractor_fp32_1b.bmodel | 0.457 |
|    SE5-16    | deepsort_opencv.py | extractor_int8_1b.bmodel | 0.459 |
|    SE5-16    | deepsort_bmcv.pcie | extractor_fp32_1b.bmodel | 0.450 |
|    SE5-16    | deepsort_bmcv.pcie | extractor_int8_1b.bmodel | 0.452 |
|    SE7-32    | deepsort_opencv.py | extractor_fp32_1b.bmodel | 0.439 |
|    SE7-32    | deepsort_opencv.py | extractor_fp16_1b.bmodel | 0.439 |
|    SE7-32    | deepsort_opencv.py | extractor_int8_1b.bmodel | 0.436 |
|    SE7-32    | deepsort_bmcv.pcie | extractor_fp32_1b.bmodel | 0.442 |
|    SE7-32    | deepsort_bmcv.pcie | extractor_fp16_1b.bmodel | 0.442 |
|    SE7-32    | deepsort_bmcv.pcie | extractor_int8_1b.bmodel | 0.437 |
|    SE9-16    | deepsort_opencv.py | extractor_fp32_1b.bmodel | 0.441 |
|    SE9-16    | deepsort_opencv.py | extractor_fp16_1b.bmodel | 0.441 |
|    SE9-16    | deepsort_opencv.py | extractor_int8_1b.bmodel | 0.440 |
|    SE9-16    | deepsort_bmcv.soc  | extractor_fp32_1b.bmodel | 0.435 |
|    SE9-16    | deepsort_bmcv.soc  | extractor_fp16_1b.bmodel | 0.435 |
|    SE9-16    | deepsort_bmcv.soc  | extractor_int8_1b.bmodel | 0.436 |
|    SE9-8     | deepsort_opencv.py | extractor_fp32_1b.bmodel | 0.441 |
|    SE9-8     | deepsort_opencv.py | extractor_fp16_1b.bmodel | 0.441 |
|    SE9-8     | deepsort_opencv.py | extractor_int8_1b.bmodel | 0.440 |
|    SE9-8     | deepsort_bmcv.soc  | extractor_fp32_1b.bmodel | 0.435 |
|    SE9-8     | deepsort_bmcv.soc  | extractor_fp16_1b.bmodel | 0.435 |
|    SE9-8     | deepsort_bmcv.soc  | extractor_int8_1b.bmodel | 0.436 |
|    SRM1-20   | deepsort_opencv.py | extractor_fp32_1b.bmodel | 0.438 |
|    SRM1-20   | deepsort_opencv.py | extractor_fp32_4b.bmodel | 0.438 |
|    SRM1-20   | deepsort_opencv.py | extractor_fp16_1b.bmodel | 0.438 |
|    SRM1-20   | deepsort_opencv.py | extractor_fp16_4b.bmodel | 0.438 |
|    SRM1-20   | deepsort_opencv.py | extractor_int8_1b.bmodel | 0.432 |
|    SRM1-20   | deepsort_opencv.py | extractor_int8_4b.bmodel | 0.432 |
|    SRM1-20   | deepsort_bmcv.pcie | extractor_fp32_1b.bmodel | 0.443 |
|    SRM1-20   | deepsort_bmcv.pcie | extractor_fp32_4b.bmodel | 0.443 |
|    SRM1-20   | deepsort_bmcv.pcie | extractor_fp16_1b.bmodel | 0.443 |
|    SRM1-20   | deepsort_bmcv.pcie | extractor_fp16_4b.bmodel | 0.443 |
|    SRM1-20   | deepsort_bmcv.pcie | extractor_int8_1b.bmodel | 0.437 |
|    SRM1-20   | deepsort_bmcv.pcie | extractor_int8_4b.bmodel | 0.437 |
|    SE13-64   | deepsort_opencv.py | extractor_fp16_1b.bmodel | 0.447 |
|    SE13-64   | deepsort_opencv.py | extractor_fp16_4b.bmodel | 0.447 |
|    SE13-64   | deepsort_opencv.py | extractor_int8_1b.bmodel | 0.446 |
|    SE13-64   | deepsort_opencv.py | extractor_int8_4b.bmodel | 0.446 |
|    SE13-64   | deepsort_bmcv.soc  | extractor_fp16_1b.bmodel | 0.448 |
|    SE13-64   | deepsort_bmcv.soc  | extractor_fp16_4b.bmodel | 0.448 |
|    SE13-64   | deepsort_bmcv.soc  | extractor_int8_1b.bmodel | 0.447 |
|    SE13-64   | deepsort_bmcv.soc  | extractor_int8_4b.bmodel | 0.447 |

> **测试说明**：  
> 1. batch_size=4和batch_size=1的模型精度一致；
> 2. 由于sdk版本之间可能存在差异，实际运行结果与本表有<1%的精度误差是正常的；
> 3. BM1688 num_core=2的模型与num_core=1的模型精度基本一致。
> 4. 在搭载了相同TPU和SOPHONSDK的PCIe或SoC平台上，相同程序的精度一致，SE5系列对应BM1684，SE7系列对应BM1684X，SE9系列中，SE9-16对应BM1688，SE9-8对应CV186X，SE13系列对应CV84X6；CV84X6的BModel已于20261230用TPU-MLIR `1.30b0.post20261216`重新编译，上表中`deepsort_opencv.py`的SE13-64四行为新模型实测值（MOTA，ADL-Rundle-6，检测模型为yolov5s_v6.1_3output_int8_1b.bmodel）；

## 7. 性能测试
### 7.1 bmrt_test
使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径和devid参数
bmrt_test --bmodel models/BM1684X/extractor_fp32_1b.bmodel
```
测试结果中的`calculate time`就是模型推理的时间，多batch size模型应当除以相应的batch size才是每张图片的理论推理时间。
测试各个模型的理论推理时间，结果如下：

|   测试平台  |           测试模型                    | calculate time(ms) |
| -----------| -----------------------------         | ----------------- |
|   SE5-16   | BM1684/extractor_fp32_1b.bmodel       |   2.26        |
|   SE5-16   | BM1684/extractor_fp32_4b.bmodel       |   1.25        |
|   SE5-16   | BM1684/extractor_int8_1b.bmodel       |   0.99        |
|   SE5-16   | BM1684/extractor_int8_4b.bmodel       |   0.25        |
|   SE7-32   | BM1684X/extractor_fp32_1b.bmodel      |   2.08        |
|   SE7-32   | BM1684X/extractor_fp32_4b.bmodel      |   1.88        |
|   SE7-32   | BM1684X/extractor_fp16_1b.bmodel      |   0.56        |
|   SE7-32   | BM1684X/extractor_fp16_4b.bmodel      |   0.24        |
|   SE7-32   | BM1684X/extractor_int8_1b.bmodel      |   0.33        |
|   SE7-32   | BM1684X/extractor_int8_4b.bmodel      |   0.14        |
|   SE9-16   | BM1688/extractor_fp32_1b.bmodel    |          12.38  |
|   SE9-16   | BM1688/extractor_fp32_4b.bmodel    |          10.99  |
|   SE9-16   | BM1688/extractor_fp16_1b.bmodel    |           2.21  |
|   SE9-16   | BM1688/extractor_fp16_4b.bmodel    |           1.57  |
|   SE9-16   | BM1688/extractor_int8_1b.bmodel    |           0.93  |
|   SE9-16   | BM1688/extractor_int8_4b.bmodel    |           0.58  |
|   SE9-16   | BM1688/extractor_fp32_1b_2core.bmodel|          12.38  |
|   SE9-16   | BM1688/extractor_fp32_4b_2core.bmodel|           6.11  |
|   SE9-16   | BM1688/extractor_fp16_1b_2core.bmodel|           2.22  |
|   SE9-16   | BM1688/extractor_fp16_4b_2core.bmodel|           1.04  |
|   SE9-16   | BM1688/extractor_int8_1b_2core.bmodel|           0.93  |
|   SE9-16   | BM1688/extractor_int8_4b_2core.bmodel|           0.51  |
|   SE9-8   | CV186X/extractor_fp32_1b.bmodel       |   11.13       |
|   SE9-8   | CV186X/extractor_fp32_4b.bmodel       |   10.78       |
|   SE9-8   | CV186X/extractor_fp16_1b.bmodel       |    2.57       |
|   SE9-8   | CV186X/extractor_fp16_4b.bmodel       |    1.48       |
|   SE9-8   | CV186X/extractor_int8_1b.bmodel       |    1.20       |
|   SE9-8   | CV186X/extractor_int8_4b.bmodel       |    0.55       |
|   SE13-64   | CV84X6/extractor_fp16_1b.bmodel     |    0.96       |
|   SE13-64   | CV84X6/extractor_fp16_4b.bmodel     |    0.42       |
|   SE13-64   | CV84X6/extractor_int8_1b.bmodel     |    0.59       |
|   SE13-64   | CV84X6/extractor_int8_4b.bmodel     |    0.26       |

> **测试说明**：  
1. 性能测试结果具有一定的波动性；
2. `calculate time`已折算为平均每张图片的推理时间。
3. SoC和PCIe的测试结果基本一致。

### 7.2 程序运行性能
参考[C++例程](cpp/README.md)或[Python例程](python/README.md)运行程序，并查看统计的解码时间、预处理时间、推理时间、后处理时间。这里**只统计特征提取模型的时间**，解码、目标检测模型的时间请参考[YOLOV5](../YOLOv5/README.md#62-程序运行性能)。

这里使用目标检测模型`yolov5s_v6.1_3output_int8_1b.bmodel`，在不同的测试平台上，使用不同的例程、模型测试`datasets/mot15_trainset/ADL-Rundle-6/img1`，性能测试结果如下：
|  测试平台   |      测试程序      |              测试模型             | preprocess_time | inference_time  |postprocess_time |
|-------------|-------------------|-----------------------------------|-----------------|-----------------|-----------------|
|   SE7-32    |deepsort_opencv.py |     extractor_fp32_1b.bmodel      |      2.19       |      3.11       |      94.35      |
|   SE7-32    |deepsort_opencv.py |     extractor_fp32_4b.bmodel      |      2.19       |      2.66       |     148.60      |
|   SE7-32    |deepsort_opencv.py |     extractor_fp16_1b.bmodel      |      2.21       |      1.48       |      75.69      |
|   SE7-32    |deepsort_opencv.py |     extractor_fp16_4b.bmodel      |      2.15       |      0.76       |      66.93      |
|   SE7-32    |deepsort_opencv.py |     extractor_int8_1b.bmodel      |      2.17       |      1.27       |      64.47      |
|   SE7-32    |deepsort_opencv.py |     extractor_int8_4b.bmodel      |      2.14       |      0.65       |      75.33      |
|   SE7-32    | deepsort_bmcv.soc |     extractor_fp32_1b.bmodel      |      0.14       |      2.11       |      4.93       |
|   SE7-32    | deepsort_bmcv.soc |     extractor_fp32_4b.bmodel      |      0.36       |      7.29       |      5.54       |
|   SE7-32    | deepsort_bmcv.soc |     extractor_fp16_1b.bmodel      |      0.13       |      0.51       |      5.25       |
|   SE7-32    | deepsort_bmcv.soc |     extractor_fp16_4b.bmodel      |      0.35       |      0.93       |      5.48       |
|   SE7-32    | deepsort_bmcv.soc |     extractor_int8_1b.bmodel      |      0.13       |      0.28       |      5.82       |
|   SE7-32    | deepsort_bmcv.soc |     extractor_int8_4b.bmodel      |      0.35       |      0.54       |      5.74       |
|   SE9-16    |deepsort_opencv.py |     extractor_fp32_1b.bmodel      |      3.02       |      13.54      |      54.66      |
|   SE9-16    |deepsort_opencv.py |     extractor_fp32_4b.bmodel      |      2.96       |      13.52      |      60.08      |
|   SE9-16    |deepsort_opencv.py |     extractor_fp16_1b.bmodel      |      3.02       |      3.34       |      61.51      |
|   SE9-16    |deepsort_opencv.py |     extractor_fp16_4b.bmodel      |      2.98       |      2.43       |      57.30      |
|   SE9-16    |deepsort_opencv.py |     extractor_int8_1b.bmodel      |      3.01       |      2.07       |      68.20      |
|   SE9-16    |deepsort_opencv.py |     extractor_int8_4b.bmodel      |      2.96       |      1.19       |      56.78      |
|   SE9-16    | deepsort_bmcv.soc |     extractor_fp32_1b.bmodel      |      0.24       |      12.25      |      6.97       |
|   SE9-16    | deepsort_bmcv.soc |     extractor_fp32_4b.bmodel      |      0.78       |      43.83      |      7.02       |
|   SE9-16    | deepsort_bmcv.soc |     extractor_fp16_1b.bmodel      |      0.23       |      2.08       |      6.95       |
|   SE9-16    | deepsort_bmcv.soc |     extractor_fp16_4b.bmodel      |      0.80       |      6.17       |      6.91       |
|   SE9-16    | deepsort_bmcv.soc |     extractor_int8_1b.bmodel      |      0.23       |      0.81       |      6.97       |
|   SE9-16    | deepsort_bmcv.soc |     extractor_int8_4b.bmodel      |      0.75       |      1.94       |      7.24       |
|   SE9-16    |deepsort_opencv.py |  extractor_fp32_1b_2core.bmodel   |      3.01       |      13.52      |      62.80      |
|   SE9-16    |deepsort_opencv.py |  extractor_fp32_4b_2core.bmodel   |      2.97       |      7.79       |      57.01      |
|   SE9-16    |deepsort_opencv.py |  extractor_fp16_1b_2core.bmodel   |      3.04       |      3.33       |      62.86      |
|   SE9-16    |deepsort_opencv.py |  extractor_fp16_4b_2core.bmodel   |      3.01       |      1.81       |      59.16      |
|   SE9-16    |deepsort_opencv.py |  extractor_int8_1b_2core.bmodel   |      3.01       |      2.05       |      62.97      |
|   SE9-16    |deepsort_opencv.py |  extractor_int8_4b_2core.bmodel   |      2.97       |      1.18       |      59.85      |
|   SE9-16    | deepsort_bmcv.soc |  extractor_fp32_1b_2core.bmodel   |      0.23       |      12.26      |      7.24       |
|   SE9-16    | deepsort_bmcv.soc |  extractor_fp32_4b_2core.bmodel   |      0.78       |      24.32      |      7.44       |
|   SE9-16    | deepsort_bmcv.soc |  extractor_fp16_1b_2core.bmodel   |      0.23       |      2.08       |      7.38       |
|   SE9-16    | deepsort_bmcv.soc |  extractor_fp16_4b_2core.bmodel   |      0.76       |      4.04       |      7.34       |
|   SE9-16    | deepsort_bmcv.soc |  extractor_int8_1b_2core.bmodel   |      0.24       |      0.81       |      6.97       |
|   SE9-16    | deepsort_bmcv.soc |  extractor_int8_4b_2core.bmodel   |      0.77       |      1.92       |      7.00       |
|    SE9-8    |deepsort_opencv.py |     extractor_fp32_1b.bmodel      |      3.04       |      12.31      |      66.21      |
|    SE9-8    |deepsort_opencv.py |     extractor_fp32_4b.bmodel      |      3.00       |      13.30      |      54.83      |
|    SE9-8    |deepsort_opencv.py |     extractor_fp16_1b.bmodel      |      3.03       |      3.74       |      49.22      |
|    SE9-8    |deepsort_opencv.py |     extractor_fp16_4b.bmodel      |      3.01       |      2.34       |      48.79      |
|    SE9-8    |deepsort_opencv.py |     extractor_int8_1b.bmodel      |      3.10       |      2.39       |      47.86      |
|    SE9-8    |deepsort_opencv.py |     extractor_int8_4b.bmodel      |      3.00       |      1.25       |      49.77      |
|    SE9-8    | deepsort_bmcv.soc |     extractor_fp32_1b.bmodel      |      0.24       |      10.96      |      7.28       |
|    SE9-8    | deepsort_bmcv.soc |     extractor_fp32_4b.bmodel      |      0.78       |      42.97      |      7.23       |
|    SE9-8    | deepsort_bmcv.soc |     extractor_fp16_1b.bmodel      |      0.23       |      2.41       |      7.14       |
|    SE9-8    | deepsort_bmcv.soc |     extractor_fp16_4b.bmodel      |      0.78       |      5.79       |      7.00       |
|    SE9-8    | deepsort_bmcv.soc |     extractor_int8_1b.bmodel      |      0.23       |      1.06       |      7.02       |
|    SE9-8    | deepsort_bmcv.soc |     extractor_int8_4b.bmodel      |      0.78       |      2.06       |      6.97       |
|   SRM1-20   |deepsort_opencv.py |     extractor_fp32_1b.bmodel      |      3.24       |      4.52       |      32.86      |
|   SRM1-20   |deepsort_opencv.py |     extractor_fp32_4b.bmodel      |      4.19       |      4.43       |      51.63      |
|   SRM1-20   |deepsort_opencv.py |     extractor_fp16_1b.bmodel      |      3.22       |      2.40       |      30.45      |
|   SRM1-20   |deepsort_opencv.py |     extractor_fp16_4b.bmodel      |      4.07       |      2.17       |      46.48      |
|   SRM1-20   |deepsort_opencv.py |     extractor_int8_1b.bmodel      |      4.37       |      4.90       |      53.13      |
|   SRM1-20   |deepsort_opencv.py |     extractor_int8_4b.bmodel      |      4.03       |      2.05       |      47.48      |
|   SRM1-20   |deepsort_bmcv.pcie |     extractor_fp32_1b.bmodel      |      0.39       |      2.60       |      3.88       |
|   SRM1-20   |deepsort_bmcv.pcie |     extractor_fp32_4b.bmodel      |      0.64       |      8.74       |      3.84       |
|   SRM1-20   |deepsort_bmcv.pcie |     extractor_fp16_1b.bmodel      |      0.40       |      0.69       |      4.00       |
|   SRM1-20   |deepsort_bmcv.pcie |     extractor_fp16_4b.bmodel      |      0.64       |      1.18       |      3.88       |
|   SRM1-20   |deepsort_bmcv.pcie |     extractor_int8_1b.bmodel      |      0.39       |      0.43       |      4.17       |
|   SRM1-20   |deepsort_bmcv.pcie |     extractor_int8_4b.bmodel      |      0.64       |      0.72       |      4.18       |
|   SE13-64    |deepsort_opencv.py |     extractor_fp16_1b.bmodel      |      3.01       |      1.39       |      26.51      |
|   SE13-64    |deepsort_opencv.py |     extractor_fp16_4b.bmodel      |      3.06       |      0.87       |      27.22      |
|   SE13-64    |deepsort_opencv.py |     extractor_int8_1b.bmodel      |      3.01       |      1.02       |      27.08      |
|   SE13-64    |deepsort_opencv.py |     extractor_int8_4b.bmodel      |      3.04       |      0.63       |      26.14      |
|   SE13-64    | deepsort_bmcv.soc |     extractor_fp16_1b.bmodel      |      0.20       |      0.90       |      5.11       |
|   SE13-64    | deepsort_bmcv.soc |     extractor_fp16_4b.bmodel      |      0.57       |      2.04       |      5.29       |
|   SE13-64    | deepsort_bmcv.soc |     extractor_int8_1b.bmodel      |      0.19       |      0.53       |      5.09       |
|   SE13-64    | deepsort_bmcv.soc |     extractor_int8_4b.bmodel      |      0.55       |      1.22       |      5.15       |

> **测试说明**：  
1. 时间单位均为毫秒(ms)，preprocess_time、inference_time是特征提取模型平均每个crop的处理时间，postprocess_time是deepsort算法平均每帧的后处理时间；
2. 性能测试结果具有一定的波动性，建议多次测试取平均值；
3. SE5-16/SE7-32的主控处理器均为8核CA53@2.3GHz，SE9-16为8核CA53@1.6GHz，SE9-8为6核CA53@1.6GHz，PCIe上的性能由于处理器的不同可能存在较大差异，SE13-64为8核CA55@2.0GHz；

## 8. FAQ
请参考[FAQ](../../docs/FAQ.md)查看一些常见的问题与解答。