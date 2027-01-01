# SuperGlue

- [SuperGlue](#superglue)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
  - [3. 准备模型、数据、依赖库](#3-准备模型数据依赖库)
  - [4. 模型编译](#4-模型编译)
  - [5. 例程测试](#5-例程测试)
  - [6. 精度测试](#6-精度测试)
    - [6.1 测试方法](#61-测试方法)
    - [6.2 测试结果](#62-测试结果)
  - [7. 性能测试](#7-性能测试)
    - [7.1 bmrt\_test](#71-bmrt_test)
    - [7.2 程序运行性能](#72-程序运行性能)
  - [8. FAQ](#8-faq)

## 目录

## 1. 简介

SuperGlue是Magic Leap完成的CVPR 2020研究项目。SuperGlue网络是一个图神经网络，结合了一个最优匹配层，该层经过训练，可以对两组稀疏图像特征执行匹配。本例程对[SuperGlue官方开源仓库](https://github.com/magicleap/SuperGluePretrainedNetwork)的模型和算法进行移植，使之能在SOPHON BM1684X/CV84X6/BM1688/CV186X上进行推理测试。

## 2. 特性

* 支持BM1688/CV186X/CV84X6(SoC)、BM1684X(x86 PCIe、SoC)
* 支持FP32、FP16(BM1684X/BM1688/CV186X/CV84X6)模型编译和推理，superglue的FP32模型不支持在CV84X6上编译
* 支持基于OpenCV解码、BMCV预处理、BMRT推理、LIBTORCH后处理的C++推理
* 支持单batch模型

## 3. 准备模型、数据、依赖库

​本例程在`scripts`目录下提供了本例程所需的相关模型、数据、依赖库的下载脚本`download.sh`，您也可以自己准备模型和数据集。
转int8 superglue的cali_tabel和需要设置为FP32的层文件qtable已经准备好，可以直接使用下述脚本下载。

```bash
chmod -R +x scripts/
./scripts/download.sh
```
下载的模型包括：

```bash
./models
├── BM1684X
│   ├── superglue_fp16_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于BM1684X的superglue FP16 BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superglue_fp32_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于BM1684X的superglue FP32 BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superpoint_fp16_1b.bmodel            # 使用TPU-MLIR编译，用于BM1684X的superpoint FP16 BModel，batch_size=1
│   └── superpoint_fp32_1b.bmodel            # 使用TPU-MLIR编译，用于BM1684X的superpoint FP32 BModel，batch_size=1
├── CV84X6
│   ├── superglue_fp16_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于CV84X6的superglue FP16 BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superpoint_fp16_1b.bmodel            # 使用TPU-MLIR编译，用于CV84X6的superpoint FP16 BModel，batch_size=1
│   └── superpoint_fp32_1b.bmodel            # 使用TPU-MLIR编译，用于CV84X6的superpoint FP32 BModel，batch_size=1
├── BM1688
│   ├── 2core_fp16
│   │   ├── superglue_fp16_1b_iter20_1024_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的superglue FP16 2core BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   │   ├── superglue_fp16_qtable_2core       # superpoint编译fp16 2core bmodel所需的敏感层
│   │   └── superpoint_fp16_1b_2core.bmodel  # 使用TPU-MLIR编译，用于BM1688的superpoint FP16 2core BModel，batch_size=1 
|   ├── int8
|   │   ├── qtable_superglue                # 使用TPU-MLIR编译，用于编译BM1688的superglue INT8 bmodel所需的敏感层
|   │   ├── qtable_superpoint               # 使用TPU-MLIR编译，用于编译BM1688的superpoint INT8 bmodel所需的敏感层
|   │   ├── superglue_cali_table            # 使用TPU-MLIR编译，用于编译BM1688的superglue INT8 bmodel所需的校准表 cali_table 
|   │   ├── superglue_int8_1b_iter20_1024_2core.bmodel  #  使用TPU-MLIR编译， 用于BM1688的superglue 2core INT8 bmodel
|   │   ├── superglue_int8_1b_iter20_1024.bmodel  #  使用TPU-MLIR编译， 用于BM1688的superglue  INT8 bmodel
|   │   ├── superpoint_cali_table           # 使用TPU-MLIR编译，用于编译BM1688的superpoint INT8 bmodel所需的校准表 cali_table 
|   │   ├── superpoint_int8_1b_2core.bmodel #  使用TPU-MLIR编译， 用于BM1688的superpoint 2core INT8 bmodel
|   │   └── superpoint_int8_1b.bmodel        #  使用TPU-MLIR编译， 用于BM1688的superpoint  INT8 bmodel
│   ├── superglue_fp16_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于BM1688的superglue FP16 2core BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superglue_fp32_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于BM1688的superglue FP32 BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superpoint_fp16_1b.bmodel            # 使用TPU-MLIR编译，用于BM1688的superpoint FP16 BModel，batch_size=1
│   └── superpoint_fp32_1b.bmodel            # 使用TPU-MLIR编译，用于BM1688的superpoint FP32 BModel，batch_size=1
├── CV186X
│   ├── superglue_fp16_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于CV186X的superglue FP16 BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superglue_fp32_1b_iter20_1024.bmodel # 使用TPU-MLIR编译，用于CV186X的superglue FP32 BModel，batch_size=1，sinkhorn_iterations=20，max_keypoint_size=1024
│   ├── superpoint_fp16_1b.bmodel            # 使用TPU-MLIR编译，用于CV186X的superpoint FP16 BModel，batch_size=1
│   └── superpoint_fp32_1b.bmodel            # 使用TPU-MLIR编译，用于CV186X的superpoint FP32 BModel，batch_size=1
├── onnx
│   ├── superglue_indoor_iter20_1024.onnx    # superglue的onnx模型
│   ├── superpoint_fp16_qtable               # superpoint编译fp16精度bmodel所需的敏感层
│   └── superpoint_to_nms.onnx               # superpoint的onnx模型
└── weights                                  # 源仓库的权重
    ├── superglue_indoor.pth
    ├── superglue_outdoor.pth
    └── superpoint_v1.pth
```

下载的数据包括：

```bash
./datasets
├── scannet_sample_images               #测试数据集
├── scannet_sample_pairs_with_gt.txt    #测试数据集标签文件
├── superglue_test_input                #superglue的测试输入，供mlir模型编译精度对齐使用
└── superpoint_test_input               #superpoint的测试输入，供mlir模型编译精度对齐使用
```

下载的依赖库包括：

```bash
./cpp/
├── aarch64_lib                         # 交叉编译依赖库，包含aarch64的libtorch以及其他第三方库
└── libtorch                            # x86的libtorch依赖库
```
## 4. 模型编译

Pytorch模型在编译前要导出成onnx模型，如果您希望自己导出模型，可参考[SuperGlue模型导出](./docs/SuperGlue_Export_Guide.md)。

模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录。使用TPU-MLIR将onnx模型编译为BModel，具体方法可参考《TPU-MLIR快速入门手册》的“3. 编译ONNX模型”(请从[算能官网](https://developer.sophgo.com/site/index/material/all/all.html)相应版本的SDK中获取)。

- 生成FP32 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP32 BModel的脚本，请注意修改`gen_fp32bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X/BM1688/CV186X/CV84X6**），如：

```bash
./scripts/gen_fp32bmodel_mlir.sh bm1684x #bm1688/cv186x; CV84X6仅支持编译superpoint_fp32_1b.bmodel，superglue的FP32不支持
```

​执行上述命令会在`models/BM1684X`等文件夹下生成`superpoint_fp32_1b.bmodel`和`superglue_fp32_1b_iter20_1024.bmodel`文件，即转换好的FP32 BModel。CV84X6上仅生成`superpoint_fp32_1b.bmodel`（superglue的FP32 matmul当前固件不支持）。

- 生成FP16 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP16 BModel的脚本，请注意修改`gen_fp16bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X/BM1688/CV186X/CV84X6**），如：

```bash
./scripts/gen_fp16bmodel_mlir.sh bm1684x #bm1688/cv186x/cv84x6
```

​执行上述命令会在`models/BM1684X/`等文件夹下生成`superpoint_fp16_1b.bmodel`和`superglue_fp16_1b_iter20_1024.bmodel`文件，即转换好的FP16 BModel。

注：如果您希望编译双核模型，请参考[BM1688双核模型编译方法](docs/BM1688_2core_bmodels.md)。

## 5. 例程测试
- [C++例程](./cpp/README.md)

## 6. 精度测试
### 6.1 测试方法

首先，参考[C++例程](cpp/README.md#32-测试图片)推理要测试的数据集(scannet_sample_images)，生成预测的json文件。  
然后，使用`tools`目录下的`eval.py`脚本，将测试生成的json文件与测试集标签文件进行对比，计算出superglue的MScore评价指标，命令如下：
```bash
# 安装opencv，若已安装请跳过
pip3 install opencv-python-headless matplotlib
# 请根据实际情况修改程序路径和json文件路径
cd tools
python3 eval.py --input_pairs ../datasets/scannet_sample_pairs_with_gt.txt --result_json ../cpp/superglue_bmcv/results/result.json
```

### 6.2 测试结果

| 测试平台      |  测试程序        |  superpoint模型  |   superglue模型  |MScore|
| ------------ | ---------------- | ----------------| ---------------  | ----- |
| SE7-32       | superglue_bmcv.soc | superpoint_fp32_1b.bmodel | superglue_fp32_1b_iter20_1024.bmodel |    16.90 |
| SE7-32       | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.69 |
| SE9-16       | superglue_bmcv.soc | superpoint_fp32_1b.bmodel | superglue_fp32_1b_iter20_1024.bmodel |    16.90 |
| SE9-16       | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.71 |
| SE9-16       | superglue_bmcv.soc | superpoint_fp16_1b_2core.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.93 |
| SE9-16       | superglue_bmcv.soc | superpoint_int8_1b.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.22 |
| SE9-16       | superglue_bmcv.soc | superpoint_int8_1b_2core.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.22 |
| SE9-16       | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_fp16_1b_iter20_1024_2core.bmodel |    16.68 |
| SE9-16       | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_int8_1b_iter20_1024.bmodel |    16.28 |
| SE9-16       | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_int8_1b_iter20_1024_2core.bmodel |    16.28 |
| SE9-8        | superglue_bmcv.soc | superpoint_fp32_1b.bmodel | superglue_fp32_1b_iter20_1024.bmodel |    16.90 |
| SE9-8        | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.71 |
| SE13-64      | superglue_bmcv.soc | superpoint_fp32_1b.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.92 |
| SE13-64      | superglue_bmcv.soc | superpoint_fp16_1b.bmodel | superglue_fp16_1b_iter20_1024.bmodel |    16.89 |

> **测试说明**：  
> 1. 由于sdk版本之间可能存在差异，实际运行结果与本表有<0.01的精度误差是正常的；
> 2. 在搭载了相同TPU和SOPHONSDK的PCIe或SoC平台上，相同程序的精度一致，SE5系列对应BM1684，SE7系列对应BM1684X，SE9系列中，SE9-16对应BM1688，SE9-8对应CV186X，SE13系列对应CV84X6；
> 3. 2026-12-30 使用 TPU-MLIR `1.30b0.post20261216` 重编了 CV84X6 的 superpoint FP32/FP16 和 superglue FP16 模型（上传至 `models_261230/CV84X6.tar.gz`）。重编前后三个模型在 SE13-64 上输入相同的测试数据（`datasets/superpoint_test_input/1160sat.npy`、`datasets/superglue_test_input/1160fli_1160sat.npz`），输出完全一致，精度表不变。

## 7. 性能测试
### 7.1 bmrt_test

使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径和devid参数
bmrt_test --bmodel models/BM1684X/superpoint_fp32_1b.bmodel
```
测试结果中的`calculate time`就是模型推理的时间，多batch size模型应当除以相应的batch size才是每张图片的理论推理时间。
测试各个模型的理论推理时间，结果如下：

| 测试平台  |                  测试模型                         | calculate time(ms) |
| ----------- | -------------------------------------------       | ----------------- |
|   SE7-32    | BM1684X/superpoint_fp32_1b.bmodel            |          51.46  |
|   SE7-32    | BM1684X/superpoint_fp16_1b.bmodel            |          10.76  |
|   SE7-32    | BM1684X/superglue_fp32_1b_iter20_1024.bmodel |         289.65  |
|   SE7-32    | BM1684X/superglue_fp16_1b_iter20_1024.bmodel |          75.51  |
|   SE9-16    | BM1688/superpoint_fp32_1b.bmodel   |         224.76  |
|   SE9-16    | BM1688/superpoint_fp16_1b.bmodel   |          41.47  |
|   SE9-16    | BM1688/superpoint_fp16_1b_2core.bmodel   |          28.29    |
|   SE9-16    | BM1688/superpoint_int8_1b.bmodel   |         23.28  |
|   SE9-16    | BM1688/superpoint_int8_1b_2core.bmodel   |          19.58  |
|   SE9-16    | BM1688/superglue_fp32_1b_iter20_1024.bmodel|         670.28  |
|   SE9-16    | BM1688/superglue_fp16_1b_iter20_1024.bmodel|         182.35  |
|   SE9-16    | BM1688/superglue_fp16_1b_iter20_1024_2core.bmodel|   145.20  |
|   SE9-16    | BM1688/superglue_int8_1b_iter20_1024.bmodel|        135.31   |
|   SE9-16    | BM1688/superglue_int8_1b_iter20_1024_2core.bmodel|        107.10   |
|   SE9-8    | CV186X/superpoint_fp32_1b.bmodel   |         224.76  |
|   SE9-8    | CV186X/superpoint_fp16_1b.bmodel   |          41.51  |
|   SE9-8    | CV186X/superglue_fp32_1b_iter20_1024.bmodel|         667.09  |
|   SE9-8    | CV186X/superglue_fp16_1b_iter20_1024.bmodel|         179.36  |
|   SE13-64    | CV84X6/superpoint_fp32_1b.bmodel  |         97.24  |
|   SE13-64    | CV84X6/superpoint_fp16_1b.bmodel  |          10.46  |
|   SE13-64    | CV84X6/superglue_fp16_1b_iter20_1024.bmodel|    43.19  |

> **测试说明**：  
> 1. 性能测试结果具有一定的波动性；
> 2. SoC和PCIe的测试结果基本一致。

### 7.2 程序运行性能

参考[C++例程](cpp/README.md)运行程序，并查看统计的性能信息。

|    测试平台  |     测试程序     | superpoint模型            |   superglue模型                    | decode_time    |superpoint_time  |superglue_time   | 
| ----------- | ---------------- | ---------------          | ----------------                   | --------       | ---------       | ---------     |
|   SE7-32    |superglue_bmcv.soc |superpoint_fp32_1b.bmodel|superglue_fp32_1b_iter20_1024.bmodel|      4.16       |      83.09      |     300.97      |
|   SE7-32    |superglue_bmcv.soc |superpoint_fp16_1b.bmodel|superglue_fp16_1b_iter20_1024.bmodel|      4.18       |      52.52      |      86.55      |
|   SE9-16    |superglue_bmcv.soc |superpoint_fp32_1b.bmodel|superglue_fp32_1b_iter20_1024.bmodel|      5.70       |     263.51      |     686.38      |
|   SE9-16    |superglue_bmcv.soc |superpoint_fp16_1b.bmodel|superglue_fp16_1b_iter20_1024.bmodel|      5.62       |      89.39      |     198.20      |
|    SE9-8    |superglue_bmcv.soc |superpoint_fp32_1b.bmodel|superglue_fp32_1b_iter20_1024.bmodel|      5.45       |     269.53      |     686.53      |
|    SE9-8    |superglue_bmcv.soc |superpoint_fp16_1b.bmodel|superglue_fp16_1b_iter20_1024.bmodel|      5.78       |      84.62      |     200.16      |
|   SE13-64    |superglue_bmcv.soc |superpoint_fp32_1b.bmodel|superglue_fp16_1b_iter20_1024.bmodel|      3.60       |     161.70      |      71.91      |
|   SE13-64    |superglue_bmcv.soc |superpoint_fp16_1b.bmodel|superglue_fp16_1b_iter20_1024.bmodel|      3.70       |      40.35      |      71.24      |

> **测试说明**：  
> 1. 时间单位均为毫秒(ms)，统计的时间均为平均每张图片处理的时间；
> 2. 性能测试结果具有一定的波动性，建议多次测试取平均值；
> 3. SE5-16/SE7-32的主控处理器均为8核CA53@2.3GHz，SE9-16为8核CA53@1.6GHz，SE9-8为6核CA53@1.6GHz，SE13-64为8核CA55@2.0GHz，PCIe上的性能由于处理器的不同可能存在较大差异；
> 4. 图片分辨率对解码时间影响较大，推理结果对后处理时间影响较大，不同的测试图片可能存在较大差异，不同的阈值对后处理时间影响较大。

## 8. FAQ

请参考[FAQ](../../docs/FAQ.md)查看一些常见的问题与解答。

- 当前例程适配的是 SuperGlue。如需运行 LightGlue，可参考 SuperGlue 的模型导出与编译流程替换对应模型，由于模型输入输出不完全相同，需要同步调整前后处理与后处理代码。

### 8.1 修改输入分辨率或 FP16 出现 NaN/匹配失败怎么办？

- SuperPoint/SuperGlue 的输入尺寸（默认 360x640）需要同时修改 SuperPoint 导出尺寸、SuperGlue 导出脚本 `normalize_keypoints_onnx` 中的 `[height, width]` 以及前后处理代码，仅改编译脚本 `--input_shapes` 不够。
- 使用 512x512 等新尺寸重新导出 SuperPoint 时，归一化层名可能变化（例如出现 `/ReduceL2_output_0_ReduceL2`），需要将该层加入 `superpoint_fp16_qtable` 设为 F32，否则 FP16 descriptor 可能溢出为 NaN 或极大值。可参考 `docs/SuperGlue_Export_Guide.md` 重新导出并先用 ONNX Runtime 验证。
- `--compare_all` 比对时 GatherElements/Where 等索引相关层可能因 FP16 数值微小差异导致索引不同，可适当放宽 tolerance。
