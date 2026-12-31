# SAM2

## 目录

- [SAM2](#sam2)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
    - [2.1 目录结构说明](#21-目录结构说明)
    - [2.2 SDK特性](#22-sdk特性)
  - [3. 数据准备与模型编译](#3-数据准备与模型编译)
    - [3.1 数据准备](#31-数据准备)
    - [3.2 模型编译](#32-模型编译)
      - [3.2.1 图像分割模型编译](#321-图像分割模型编译)
      - [3.2.2 视频分割模型编译](#322-视频分割模型编译)
  - [4. 例程测试](#4-例程测试)
    - [Python例程](#python例程)
  - [5. 精度测试](#5-精度测试)
    - [5.1 测试方法](#51-测试方法)
    - [5.2 测试结果](#52-测试结果)
  - [6. 性能测试](#6-性能测试)
    - [6.1 bmrt\_test](#61-bmrt_test)
    - [6.2 程序运行性能](#62-程序运行性能)
  
## 1. 简介

​SAM2是Meta基于SAM提出的一种实时图像和视频分割模型。SAM2适用于图像和视频。而SAM的先前版本是专门为图像使用而构建的。本例程对[​SAM2官方开源仓库](https://github.com/facebookresearch/segment-anything-2)的模型和算法进行移植，使之能在SOPHON BM1684X/CV84X6/BM1688上进行推理测试。

## 2. 特性
### 2.1 目录结构说明
```
./SAM2
├── docs
│   └── export_bmodel.md                              # 本例程中bmodel编译中的算子问题说明文档
├── pics
├── python                                             # 存放Python例程及其README
│   ├── sam2_image_opencv.py                           # 基于sail和OpenCV实现的SAM2图像分割推理Python例程
│   ├── sam2_video_opencv.py                           # 基于sail和OpenCV实现的SAM2视频分割推理Python例程
│   ├── sam2_video_base.py                             # SAM2视频分割基类
│   ├── datasets.py                                    # 支持进行分割测试的数据集类
│   ├── utils.py                                       # SAM2图像分割推理流程中所用的工具类函数
│   ├── video_utils.py                                 # SAM2视频分割推理流程中所用的工具类函数
│   └── README.md                                      # SAM2 Python例程的说明文件
├── README.md                                          # 本例程的中文指南
├── scripts
│   ├── auto_test.sh                                   # 自动化测试脚本
│   ├── download.sh                                    # 模型和数据集下载脚本
│   ├── gen_bmodel_image.sh                            # 图像分割bmodel编译脚本
│   └── gen_bmodel_video.sh                            # 视频分割bmodel编译脚本
└── tools
    └──eval.py                                         # 精度测试例程，目前只支持coco数据集
    └──compare_statis.py                               # 性能对比例程
```

### 2.2 SDK特性
* 支持BM1684X(x86 PCIe、SoC、riscv PCIe)、CV84X6(SoC)、BM1688(SoC)
* 图像编码器（Image Encoder）部分支持FP16、FP32的模型编译和推理，支持1core和2core(BM1688)；CV84X6支持FP16的模型编译和推理
* 图像解码器（Image Decoder）部分支持FP16、FP32的模型编译和推理，支持1core和2core(BM1688)；CV84X6支持FP16的模型编译和推理
* Memory attention部分支持FP16的模型编译和推理
* Memory Encoder部分支持FP16的模型编译和推理
* 支持基于OpenCV的Python推理
* 支持单点和box输入的模型推理，并输出满足阈值的mask
* 支持图片测试和COCO数据集测试
* 支持视频分割


**注意：
本repo中图像分割分为Image Encoder和Image Decoder两个bmodel运行；视频分割分为Image Encoder、Image Decoder、Memory Attention和Memory Encoder四个bmodel运行

## 3. 数据准备与模型编译

### 3.1 数据准备

​本例程在`scripts`目录下提供了相关模型和数据的下载脚本`download.sh`，您也可以自己准备模型和数据集，并参考3.2进行模型转换。

```bash
# 安装unzip，若已安装请跳过，非ubuntu系统视情况使用yum或其他方式安装
sudo apt install unzip
chmod -R +x scripts/
./scripts/download.sh
```

下载的模型包括：
```
./models
├── BM1684X
│   ├── image_decoder
│   │   ├── sam2_decoder_int8_1b.bmodel                    # decoder部分int8 bmodel
│   │   ├── sam2_decoder_f16_1b.bmodel                     # decoder部分fp16 bmodel
│   │   └── sam2_decoder_f32_1b.bmodel                     # decoder部分fp32 bmodel
│   ├── image_encoder
│   │   ├── sam2_encoder_int8_1b.bmodel                    # encoder部分int8 bmodel
│   │   ├── sam2_encoder_f16_1b.bmodel                     # encoder部分fp16 bmodel
│   │   └── sam2_encoder_f32_1b.bmodel                     # encoder部分fp32 bmodel
│   └── video
│       |── sam2_image_encoder_no_pos.bmodel               # encoder部分fp16 bmodel
│       ├── sam2_image_decoder.bmodel                      # decoder部分fp16 bmodel
│       ├── sam2_memory_attention_nomatmul.bmodel          # encoder部分fp16 bmodel
│       ├── sam2_memory_encoder.bmodel                     # encoder部分fp16 bmodel
│       ├── pos.npz                                        # image encoder中的position encoding参数
|       └── maskmem_pos_enc.npz                            # memory encoder中的position encoding参数
├── CV84X6
|   ├── image_decoder
|   |   └── sam2_decoder_f16_1b.bmodel                     # decoder部分fp16 bmodel
|   ├── image_encoder
|   |   └── sam2_encoder_f16_1b.bmodel                     # encoder部分fp16 bmodel
|   └── video
│       |── sam2_image_encoder_no_pos.bmodel               # encoder部分fp16 bmodel
│       ├── sam2_image_decoder.bmodel                      # decoder部分fp16 bmodel
│       ├── sam2_memory_attention_nomatmul.bmodel          # encoder部分fp16 bmodel
│       ├── sam2_memory_encoder.bmodel                     # encoder部分fp16 bmodel
│       ├── pos.npz                                        # image encoder中的position encoding参数
|       └── maskmem_pos_enc.npz                            # memory encoder中的position encoding参数
├── BM1688
|   ├── image_decoder
|   |   ├── sam2_decoder_int8_1b_1core.bmodel              # decoder部分int8 1core bmodel
|   |   ├── sam2_decoder_int8_1b_2core.bmodel              # decoder部分int8 2core bmodel
|   |   ├── sam2_decoder_f16_1b_1core.bmodel               # decoder部分fp16 1core bmodel
|   |   ├── sam2_decoder_f16_1b_2core.bmodel               # decoder部分fp16 2core bmodel
|   |   ├── sam2_decoder_f32_1b_1core.bmodel               # decoder部分fp32 1core bmodel
|   |   └── sam2_decoder_f32_1b_2core.bmodel               # decoder部分fp32 2core bmodel
|   ├── image_encoder
│   │   |── sam2_encoder_int8_1b_1core.bmodel              # encoder部分int8 1core bmodel
│   │   |── sam2_encoder_int8_1b_2core.bmodel              # encoder部分int8 2core bmodel
│   │   |── sam2_encoder_f16_1b_1core.bmodel               # encoder部分fp16 1core bmodel
│   │   ├── sam2_encoder_f16_1b_2core.bmodel               # encoder部分fp16 2core bmodel
│   │   ├── sam2_encoder_f32_1b_1core.bmodel               # encoder部分fp32 1core bmodel
|   │   └── sam2_encoder_f32_1b_2core.bmodel               # encoder部分fp32 2core bmodel
│   └── video
│       |── sam2_image_encoder_no_pos.bmodel               # encoder部分fp16 1core bmodel
│       ├── sam2_image_decoder.bmodel                      # decoder部分fp16 1core bmodel
│       ├── sam2_memory_attention_nomatmul.bmodel          # encoder部分fp16 1core bmodel
│       ├── sam2_memory_encoder.bmodel                     # encoder部分fp16 1core bmodel
│       ├── pos.npz                                        # image encoder中的position encoding参数
|       └── maskmem_pos_enc.npz                            # memory encoder中的position encoding参数
├── onnx
|   ├── image
│   |   ├── sam2_hiera_tiny_decoder.onnx                   # 由原模型导出的，decoder部分onnx模型，输出置信度前三的mask 
│   |   └── sam2_hiera_tiny_encoder.onnx                   # 由原模型导出的, encoder部分onnx模型
|   └── video
|       ├── sam2_image_encoder_no_pos.onnx                 # 由原模型导出，去除原始image encoder中的position encoding部分
|       ├── sam2_image_decoder.onnx                        # 由原模型导出，forward_sam_head部分
|       ├── sam2_memory_attention_nomatmul.onnx            # 由原模型导出，memory_attention部分
|       └── sam2_memory_encoder.onnx                       # 由原模型导出，memory_encoder部分
└── torch
    └── sam2_hiera_tiny.pt                                 # 原torch模型

```
下载的数据包括：
```
./datasets
├── cali_npz_encoder                                   # image encoder 校准数据
├── cali_npz_decoder                                   # image decoder 校准数据
├── video                                              # 测试视频图像帧
├── video                                              # 测试视频图像帧
└── image
    ├── val2017                                        # 测试集图像
    ├── instances_val2017.json                         # 测试集标注信息
    └── truck.jpg                                      # 测试图片        
```

### 3.2 模型编译

导出的模型需要编译成BModel才能在SOPHON TPU上运行，如果使用下载好的BModel可跳过本节。建议使用TPU-MLIR编译BModel。

模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录。使用TPU-MLIR将onnx模型编译为BModel，具体方法可参考《TPU-MLIR快速入门手册》的“3. 编译ONNX模型”(请从[算能官网](https://developer.sophgo.com/site/index.html?categoryActive=material)相应版本的SDK中获取)。

直接使用官方的torch模型文件进行导出和编译，会出现算子不兼容的问题，修改方法可参考[bmodel导出](docs/export_bmodel.md)

#### 3.2.1 图像分割模型编译
- 生成FP32/FP16 BModel

​本例程在`scripts`目录下提供了使用TPU-MLIR编译FP32/FP16/INT8 BModel的脚本，请注意修改`gen_bmodel_image.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台和量化方式，如：

```bash
./scripts/gen_bmodel_image.sh --chip bm1688 --mode f32
```

​执行上述命令会在`models/BM1688/image_encoder`下生成`sam2_encoder_f32_1b_1core.bmodel`和`sam2_encoder_f32_1b_2core.bmodel`,在`models/BM1688/image_decoder`下生成`sam2_decoder_f32_1b_1core.bmodel`及`sam2_decoder_f32_1b_2core.bmodel`文件，即BM1688平台转换好的图像编码和解码的单双核FP32 BModel。

CV84X6平台请使用：
```bash
./scripts/gen_bmodel_image.sh --chip cv84x6 --mode f16
```

执行上述命令会在`models/CV84X6/image_encoder`下生成`sam2_encoder_f16_1b.bmodel`，在`models/CV84X6/image_decoder`下生成`sam2_decoder_f16_1b.bmodel`文件，即CV84X6平台转换好的图像编码和解码的FP16 BModel。
**注意：CV84X6当前固件codegen不支持FP32（含matmul的模型编译时tpuc-opt断言失败），且INT8量化校准时TPU-MLIR解释器需同时驻留全部中间激活（峰值约28GB主机内存），常规环境会OOM被杀，CV84X6请使用FP16 BModel。**

#### 3.2.2 视频分割模型编译

```bash
./scripts/gen_bmodel_video.sh --chip bm1688
```

​执行上述命令会在`models/BM1688/video`下生成sam2_image_encoder_no_pos.bmodel、sam2_image_decoder.bmodel、sam2_memory_attention_nomatmul.bmodel和sam2_memory_encoder.bmodel。

CV84X6平台请使用：
```bash
./scripts/gen_bmodel_video.sh --chip cv84x6 --mode f16
```

执行上述命令会在`models/CV84X6/video`下生成sam2_image_encoder_no_pos.bmodel、sam2_image_decoder.bmodel、sam2_memory_attention_nomatmul.bmodel和sam2_memory_encoder.bmodel。视频分割推理还需要pos.npz和maskmem_pos_enc.npz两个常量文件（下载脚本会一并下载到`models/CV84X6/video`下）。

## 4. 例程测试
### [Python例程](./python/README.md)

## 5. 精度测试

### 5.1 测试方法
参考Python例程，选择推理要测试的数据集（目前仅支持COCO数据集），生成预测的json文件，json文件会自动保存在results目录下。然后，使用tools目录下的eval.py脚本，将测试生成的json文件与测试集标签json文件进行对比，计算出目标检测的评价指标。以BM1688平台、FP16模型为例，命令如下：

```bash
python3 python/sam2_image_opencv.py --mode dataset --img_path datasets/images/val2017  --detect_num 200 --encoder_bmodel models/BM1688/image_encoder/sam2_encoder_f16_1b_2core.bmodel --decoder_bmodel models/BM1688/image_decoder/sam2_decoder_f16_1b_2core.bmodel
python3 tools/eval.py --gt_path datasets/images/instances_val2017.json --res_path results/sam2_encoder_f16_1b_2core_COCODataset_opencv_python_result.json
```
### 5.2 测试结果
本实例的测试方式为将COCO数据集内目标的bbox中心点作为SAM2输入的points prompt。在COCO数据集中测试选择的图像越多，mIoU的指标越高，下图中测试图像为200张。

|   测试平台    |       测试程序      |          encoder_bmodel         |           decoder_bmodel        |   mIoU   |
|  ----------- |------------------- |--------------------------------- |-------------------------------- |-------- |
| SE7-32       | sam2_image_opencv.py     | sam2_encoder_f32_1b.bmodel       | sam2_decoder_f32_1b.bmodel      |    0.44|
| SE7-32       | sam2_image_opencv.py     | sam2_encoder_f16_1b.bmodel       | sam2_decoder_f16_1b.bmodel      |    0.44|
| SE7-32       | sam2_image_opencv.py     | sam2_encoder_int8_1b.bmodel      | sam2_decoder_int8_1b.bmodel     |    0.44|
| SE9-16       | sam2_image_opencv.py     | sam2_encoder_f32_1b_1core.bmodel | sam2_decoder_f32_1b_1core.bmodel|    0.44|
| SE9-16       | sam2_image_opencv.py     | sam2_encoder_f32_1b_2core.bmodel | sam2_decoder_f32_1b_2core.bmodel|    0.44|
| SE9-16       | sam2_image_opencv.py     | sam2_encoder_f16_1b_1core.bmodel | sam2_decoder_f16_1b_1core.bmodel|    0.44|
| SE9-16       | sam2_image_opencv.py     | sam2_encoder_f16_1b_2core.bmodel | sam2_decoder_f16_1b_2core.bmodel|    0.44|
| SE9-16       | sam2_image_opencv.py     | sam2_encoder_int8_1b_1core.bmodel| sam2_decoder_int8_1b_1core.bmodel|    0.44|
| SE9-16       | sam2_image_opencv.py     | sam2_encoder_int8_1b_2core.bmodel| sam2_decoder_int8_1b_2core.bmodel|    0.44|
| SRM1-20      | sam2_image_opencv.py     | sam2_encoder_f32_1b.bmodel       | sam2_decoder_f32_1b.bmodel      |    0.44|
| SRM1-20      | sam2_image_opencv.py     | sam2_encoder_f16_1b.bmodel       | sam2_decoder_f16_1b.bmodel      |    0.44|
| SE13-64      | sam2_image_opencv.py     | sam2_encoder_f16_1b.bmodel       | sam2_decoder_f16_1b.bmodel      |    0.45|

## 6. 性能测试
**以下性能测试仅针对图像分割进行测试**
### 6.1 bmrt_test
使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径
bmrt_test --bmodel models/BM1688/image_encoder/sam2_encoder_f16_1b_2core.bmodel
```
测试结果中的`calculate time`就是模型推理的时间，多batch size模型应当除以相应的batch size才是每张图片的理论推理时间。

测试各个模型的理论推理时间，结果如下：

|    测试平台   | 测试模型                                                   | calculate time(ms) |
| -----------   | -----------------------------------------------------------|  ----------------- |
|   SE7-32      | BM1684X/image_encoder/sam2_encoder_int8_1b.bmodel          |          69.10     |
|   SE7-32      | BM1684X/image_encoder/sam2_encoder_f16_1b.bmodel           |         100.25     |
|   SE7-32      | BM1684X/image_encoder/sam2_encoder_f32_1b.bmodel           |         793.43     |
|   SE7-32      | BM1684X/image_decoder/sam2_decoder_int8_1b.bmodel          |           3.22     |
|   SE7-32      | BM1684X/image_decoder/sam2_decoder_f16_1b.bmodel           |           4.28     |
|   SE7-32      | BM1684X/image_decoder/sam2_decoder_f32_1b.bmodel           |          25.37     |
|   SE7-32      | BM1684X/video/sam2_image_encoder_no_pos.bmodel             |          99.77     |
|   SE7-32      | BM1684X/video/sam2_image_decoder.bmodel                    |           6.00     |
|   SE7-32      | BM1684X/video/sam2_memory_attention_nomatmul.bmodel        |         761.08     |
|   SE7-32      | BM1684X/video/sam2_memory_encoder.bmodel                   |           8.74     |
|   SE9-16      | BM1688/image_encoder/sam2_encoder_int8_1b_1core.bmodel     |         186.33     |
|   SE9-16      | BM1688/image_encoder/sam2_encoder_int8_1b_2core.bmodel     |         131.86     |
|   SE9-16      | BM1688/image_encoder/sam2_encoder_f16_1b_1core.bmodel      |         373.71     |
|   SE9-16      | BM1688/image_encoder/sam2_encoder_f16_1b_2core.bmodel      |         225.64     |
|   SE9-16      | BM1688/image_encoder/sam2_encoder_f32_1b_1core.bmodel      |        2248.32     |
|   SE9-16      | BM1688/image_encoder/sam2_encoder_f32_1b_2core.bmodel      |        1319.28     |
|   SE9-16      | BM1688/image_decoder/sam2_decoder_int8_1b_1core.bmodel     |           6.99     |
|   SE9-16      | BM1688/image_decoder/sam2_decoder_int8_1b_2core.bmodel     |           5.11     |
|   SE9-16      | BM1688/image_decoder/sam2_decoder_f16_1b_1core.bmodel      |          11.72     |
|   SE9-16      | BM1688/image_decoder/sam2_decoder_f16_1b_2core.bmodel      |           8.73     |
|   SE9-16      | BM1688/image_decoder/sam2_decoder_f32_1b_1core.bmodel      |          47.90     |
|   SE9-16      | BM1688/image_decoder/sam2_decoder_f32_1b_2core.bmodel      |          31.55     |
|   SE9-16      | BM1688/video/sam2_image_encoder_no_pos.bmodel              |         383.29     |
|   SE9-16      | BM1688/video/sam2_image_decoder.bmodel                     |          16.59     |
|   SE9-16      | BM1688/video/sam2_memory_attention_nomatmul.bmodel         |        2468.28     |
|   SE9-16      | BM1688/video/sam2_memory_encoder.bmodel                    |          26.29     |
|   SE13-64     | CV84X6/image_encoder/sam2_encoder_f16_1b.bmodel          |         119.72     |
|   SE13-64     | CV84X6/image_decoder/sam2_decoder_f16_1b.bmodel          |           5.15     |
|   SE13-64     | CV84X6/video/sam2_image_encoder_no_pos.bmodel            |         119.40     |
|   SE13-64     | CV84X6/video/sam2_image_decoder.bmodel                   |          11.12     |
|   SE13-64     | CV84X6/video/sam2_memory_attention_nomatmul.bmodel       |        1849.31     |
|   SE13-64     | CV84X6/video/sam2_memory_encoder.bmodel                  |          10.11     |

> **测试说明**：  
> 1. 性能测试结果具有一定的波动性；
> 2. `calculate time`已折算为平均每张图片的推理时间；

### 6.2 程序运行性能
参考[Python例程](python/README.md)运行程序，并查看统计的解码时间、预处理时间、推理时间、后处理时间。目前SAM2仅支持1 batch的fp32和fp16模型。前处理部分包含对图像、points和bbox等的处理操作，后处理部分仅对包含mask的简单处理。

测试`datasets/truck.jpg`单张图片性能测试结果如下（时间单位为ms），测试结果有一定波动性：

|  测试平台   |      测试程序       |          encoder_bmodel           |          decoder_bmodel           | preprocess_time |  encoder_time   |  decoder_time  | postprocess_time |
|----------|----------|----------|----------|----------|----------|----------|----------|
|   SE7-32    |  sam2_image_opencv.py   |    sam2_encoder_f32_1b.bmodel     |    sam2_decoder_f32_1b.bmodel     |      74.79      |     847.89      |      40.83      |      1.61       |
|   SE7-32    |  sam2_image_opencv.py   |    sam2_encoder_f16_1b.bmodel     |    sam2_decoder_f16_1b.bmodel     |      69.86      |     149.04      |      20.79      |      1.54       |
|   SE7-32    |  sam2_image_opencv.py   |    sam2_encoder_int8_1b.bmodel    |    sam2_decoder_int8_1b.bmodel    |      68.27      |     115.02      |      14.62      |      1.18       |
|   SE9-16    |  sam2_image_opencv.py   | sam2_encoder_f32_1b_1core.bmodel  | sam2_decoder_f32_1b_1core.bmodel  |      95.91      |     2394.54     |      74.43      |      1.07       |
|   SE9-16    |  sam2_image_opencv.py   | sam2_encoder_f32_1b_2core.bmodel  | sam2_decoder_f32_1b_2core.bmodel  |      99.32      |     1472.30     |      58.43      |      1.14       |
|   SE9-16    |  sam2_image_opencv.py   | sam2_encoder_f16_1b_1core.bmodel  | sam2_decoder_f16_1b_1core.bmodel  |      96.10      |     457.77      |      37.05      |      2.77       |
|   SE9-16    |  sam2_image_opencv.py   | sam2_encoder_f16_1b_2core.bmodel  | sam2_decoder_f16_1b_2core.bmodel  |     100.79      |     311.52      |      34.60      |      1.11       |
|   SE9-16    |  sam2_image_opencv.py   | sam2_encoder_int8_1b_1core.bmodel  | sam2_decoder_int8_1b_1core.bmodel  |     88.03     |     242.67      |      21.45      |      1.38       |
|   SE9-16    |  sam2_image_opencv.py   | sam2_encoder_int8_1b_2core.bmodel  | sam2_decoder_int8_1b_2core.bmodel  |     88.34     |     188.08      |      19.73      |      1.35       |
|   SRM1-20   |  sam2_image_opencv.py   |    sam2_encoder_f32_1b.bmodel     |    sam2_decoder_f32_1b.bmodel     |      240.09     |     1299.50     |      116.50     |      5.19       |
|   SRM1-20   |  sam2_image_opencv.py   |    sam2_encoder_f16_1b.bmodel     |    sam2_decoder_f16_1b.bmodel     |      251.30     |     473.61      |      91.98      |      4.19       |
|   SE13-64   |  sam2_image_opencv.py   |    sam2_encoder_f16_1b.bmodel     |    sam2_decoder_f16_1b.bmodel     |      99.06      |     176.18      |      10.63      |      6.05       |

> **测试说明**：  
> 1. 时间单位均为毫秒(ms)，统计的时间均为平均每张图片处理的时间；
> 2. 图片分辨率对解码时间影响较大，推理结果对后处理时间影响较大，不同的测试图片可能存在较大差异，不同的阈值对后处理时间影响较大。
> 3. SE13系列为CV84X6平台，目前仅提供fp16 bmodel（fp32/int8编译受限，见3.2节说明）。
> 4. 2026-12-30 使用 TPU-MLIR `1.30b0.post20261216` 重编了 CV84X6 的 FP16 模型（上传至 `models_261230/CV84X6.tar.gz`）。重编前后的模型在 SE13-64 上对比：图像分割用 `sam2_image_opencv.py` 跑 val2017 的 1000 张图，两者输出的 mask 完全相同的图片占 46.8%，逐图计算的交并比平均为 0.979；视频分割用 `sam2_video_opencv.py` 跑 100 帧，输出图片的差异像素占比均小于 0.5%。
