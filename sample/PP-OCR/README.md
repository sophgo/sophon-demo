# PP-OCR

## 目录

- [PP-OCR](#pp-ocr)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
  - [3. 准备模型与数据](#3-准备模型与数据)
  - [4. 模型编译](#4-模型编译)
  - [5. 推理测试](#5-推理测试)
  - [6. 精度测试](#6-精度测试)
    - [6.1 测试方法](#61-测试方法)
    - [6.2 测试结果](#62-测试结果)
  - [7. 性能测试](#7-性能测试)
    - [7.1 bmrt\_test](#71-bmrt_test)
    - [7.2 程序运行性能](#72-程序运行性能)
    
## 1. 简介

PP-OCRv4，是百度飞桨团队开源的超轻量OCR系列模型，包含文本检测、文本分类、文本识别模型，是PaddleOCR工具库的重要组成之一。支持中英文数字组合识别、竖排文本识别、长文本识别，其性能及精度较之前的PP-OCR版本均有明显提升。本例程对[PaddleOCR-release-2.8](https://github.com/PaddlePaddle/PaddleOCR/tree/release/2.8)的`ch_PP-OCRv4_xx`系列模型和算法进行移植，使之能在SOPHON BM1684/BM1684X/BM1688/CV186X/CV84X6上进行推理测试。

## 2. 特性
* 支持BM1688/CV186X(SoC)、BM1684X(x86 PCIe、SoC、riscv PCIe)、BM1684(x86 PCIe、SoC、arm PCIe)、CV84X6(SoC)
* 支持FP32、FP16、INT8(BM1684X/BM1688/CV186X)模型编译和推理；CV84X6支持FP16
* 支持基于BMCV预处理的C++推理
* 支持基于OpenCV的Python推理
* 支持单batch、多batch、组合batch模型推理
* 支持图片数据集测试

## 3. 准备模型与数据

> **注意：** 请根据实际运行设备的芯片型号选择对应目录下的 bmodel，不同平台的 bmodel 不能混用。SE5/BM1684 使用 `models/BM1684/`，SE7/BM1684X 使用 `models/BM1684X/`，SE9-16/BM1688 使用 `models/BM1688/`，SE9-8/CV186X 使用 `models/CV186X/`，SE13/CV84X6 使用 `models/CV84X6/`。在 BM1684 设备上加载 BM1684X 的 bmodel 可能导致加载失败或 Segmentation fault。

建议使用TPU-MLIR编译BModel，Paddle模型在编译前要导出成onnx模型，您可以从[model_list](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/model_list.md)获取相关模型的推理版本。

然后运行类似如下命令导出onnx模型：
```bash
pip3 install paddlepaddle paddle2onnx
paddle2onnx --model_dir {official_inference_model} --params_filename inference.pdiparams --model_filename inference.json --save_file {official_inference_model}.onnx
```

同时，您需要准备用于测试的数据集，如果量化模型，还要准备用于量化的数据集。

本例程使用[ICDAR-2019数据集](https://aistudio.baidu.com/aistudio/datasetdetail/177210)进行测试。
PP-OCR开源仓库提供提供的更多公开数据集：https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.6/doc/doc_ch/dataset/datasets.md

​本例程在`scripts`目录下提供了相关模型和数据的下载脚本`download.sh`，您也可以自己准备模型和数据集，并参考[4. 模型编译](#4-模型编译)进行模型转换。

```bash
# 安装unzip，若已安装请跳过，非ubuntu系统视情况使用yum或其他方式安装
chmod -R +x scripts/
./scripts/download.sh
```

下载的模型包括：
```bash
├── BM1684
│   ├── ch_PP-OCRv4_det_fp32.bmodel       # 使用TPU-MLIR编译，用于BM1684的FP32 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_rec_fp32.bmodel       # 使用TPU-MLIR编译，用于BM1684的FP32 BModel，由batch_size=1和batch_size=4的模型combine得到。
├── BM1684X      
│   ├── ch_PP-OCRv4_det_int8.bmodel       # 使用TPU-MLIR编译，用于BM1684X的INT8 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp16.bmodel       # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp32.bmodel       # 使用TPU-MLIR编译，用于BM1684X的FP32 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_rec_int8.bmodel       # 使用TPU-MLIR编译，用于BM1684X的INT8 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_rec_fp16.bmodel       # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   └── ch_PP-OCRv4_rec_fp32.bmodel       # 使用TPU-MLIR编译，用于BM1684X的FP32 BModel，由batch_size=1和batch_size=4的模型combine得到。
├── BM1688      
│   ├── ch_PP-OCRv4_det_int8.bmodel       # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp16.bmodel       # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp32.bmodel       # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv4_rec_int8.bmodel       # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv4_rec_fp16.bmodel       # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv4_rec_fp32.bmodel       # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv4_det_int8_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp16_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp32_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
│   ├── ch_PP-OCRv4_rec_int8_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的INT8 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
│   ├── ch_PP-OCRv4_rec_fp16_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
│   └── ch_PP-OCRv4_rec_fp32_2core.bmodel # 使用TPU-MLIR编译，用于BM1688的FP32 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
├── CV186X      
│   ├── ch_PP-OCRv4_det_int8.bmodel       # 使用TPU-MLIR编译，用于CV186X的INT8 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp16.bmodel       # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_det_fp32.bmodel       # 使用TPU-MLIR编译，用于CV186X的FP32 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_rec_int8.bmodel       # 使用TPU-MLIR编译，用于CV186X的INT8 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv4_rec_fp16.bmodel       # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   └── ch_PP-OCRv4_rec_fp32.bmodel       # 使用TPU-MLIR编译，用于CV186X的FP32 BModel，由batch_size=1和batch_size=4的模型combine得到。
├── CV84X6      
│   ├── ch_PP-OCRv4_det_fp16.bmodel       # 使用TPU-MLIR编译，用于CV84X6的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到；由于CV84X6 FP16 Conv算子在检测模型尾部若干层存在数值精度问题，编译时通过quantize_table将最后7个Conv层设置为F32（混合精度），数值结果与FP32一致。
│   └── ch_PP-OCRv4_rec_fp16.bmodel       # 使用TPU-MLIR编译，用于CV84X6的FP16 BModel，由batch_size=1和batch_size=4（含width=320和width=640）的模型combine得到。
├── onnx # 原始模型的onnx版本
└── paddle # 原始模型的paddlepaddle版本
```

下载的数据包括：
```bash
├── cali_npz_det # 检测模型量化用的数据集
├── cali_npz_rec320 # 分类、识别模型量化用的数据集
├── cali_npz_rec640 # 分类、识别模型量化用的数据集
├── fonts # 字体
├── ppocr_keys_v1.txt # 汉字集合
├── train_full_images_0 # ICDAR-2019训练集
└── train_full_images_0.json # ICDAR-2019 ground truth文件
```

您可以通过这个脚本下载ppocrv5相关数据。
```bash
./scripts/download_v5.sh 
```

下载的模型和数据包括：
```bash
datasets
├── ppocrv5_dict.txt # ppocrv5汉字集合
models
│   BM1688      
│   ├── ch_PP-OCRv5_det_fp16.bmodel       # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv5_rec_fp16.bmodel       # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv5_det_fp16_2core.bmodel # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
│   ├── ch_PP-OCRv5_rec_fp16_2core.bmodel # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，由batch_size=1和batch_size=4且num_core=2的模型combine得到。
├── CV186X      
│   ├── ch_PP-OCRv5_det_fp16.bmodel       # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到。
│   ├── ch_PP-OCRv5_rec_fp16.bmodel       # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，由batch_size=1和batch_size=4的模型combine得到。
```

您可以通过这个脚本下载ppocrv6相关数据。PP-OCRv6提供tiny、small、medium三档模型，分别面向端侧/IoT、移动端/桌面端、服务端场景，其中small/medium单一模型统一支持50种语言。
```bash
./scripts/download_v6.sh
```

下载的模型和数据包括：
```bash
datasets
├── ppocrv6_dict.txt       # ppocrv6 small/medium汉字集合
├── ppocrv6_tiny_dict.txt  # ppocrv6 tiny汉字集合
models
│   BM1688
│   ├── ch_PP-OCRv6_tiny_det_fp16.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，由batch_size=1和batch_size=4且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv6_tiny_rec_fp16.bmodel        # 使用TPU-MLIR编译，用于BM1688的FP16 BModel，由batch_size=1和batch_size=4、width=320和width=640且num_core=1的模型combine得到。
│   ├── ch_PP-OCRv6_small_det_fp16.bmodel       # 同上，small尺寸检测模型
│   ├── ch_PP-OCRv6_small_rec_fp16.bmodel       # 同上，small尺寸识别模型
│   ├── ch_PP-OCRv6_medium_det_fp16.bmodel      # 同上，medium尺寸检测模型
│   ├── ch_PP-OCRv6_medium_rec_fp16.bmodel      # 同上，medium尺寸识别模型
│   ├── ch_PP-OCRv6_tiny_det_fp16_2core.bmodel  # 同上，num_core=2版本
│   ├── ch_PP-OCRv6_tiny_rec_fp16_2core.bmodel
│   ├── ch_PP-OCRv6_small_det_fp16_2core.bmodel
│   ├── ch_PP-OCRv6_small_rec_fp16_2core.bmodel
│   ├── ch_PP-OCRv6_medium_det_fp16_2core.bmodel
│   └── ch_PP-OCRv6_medium_rec_fp16_2core.bmodel
├── CV186X
│   ├── ch_PP-OCRv6_tiny_det_fp16.bmodel        # 使用TPU-MLIR编译，用于CV186X的FP16 BModel，combine方式同上
│   ├── ch_PP-OCRv6_tiny_rec_fp16.bmodel
│   ├── ch_PP-OCRv6_small_det_fp16.bmodel
│   ├── ch_PP-OCRv6_small_rec_fp16.bmodel
│   ├── ch_PP-OCRv6_medium_det_fp16.bmodel
│   └── ch_PP-OCRv6_medium_rec_fp16.bmodel
├── BM1684X
│   ├── ch_PP-OCRv6_tiny_det_fp16.bmodel        # 使用TPU-MLIR编译，用于BM1684X的FP16 BModel，combine方式同上
│   ├── ch_PP-OCRv6_tiny_rec_fp16.bmodel
│   ├── ch_PP-OCRv6_small_det_fp16.bmodel
│   ├── ch_PP-OCRv6_small_rec_fp16.bmodel
│   ├── ch_PP-OCRv6_medium_det_fp16.bmodel
│   └── ch_PP-OCRv6_medium_rec_fp16.bmodel
└── CV84X6
    ├── ch_PP-OCRv6_tiny_det_fp16.bmodel        # 使用TPU-MLIR编译，用于CV84X6的FP16 BModel，combine方式同上
    ├── ch_PP-OCRv6_tiny_rec_fp16.bmodel
    ├── ch_PP-OCRv6_small_det_fp16.bmodel
    ├── ch_PP-OCRv6_small_rec_fp16.bmodel
    ├── ch_PP-OCRv6_medium_det_fp16.bmodel
    └── ch_PP-OCRv6_medium_rec_fp16.bmodel
```

## 4. 模型编译
导出的模型需要编译成BModel才能在SOPHON TPU上运行，如果使用下载好的BModel可跳过本节。建议使用TPU-MLIR编译BModel。

模型编译前需要安装TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)。安装好后需在TPU-MLIR环境中进入例程目录。使用TPU-MLIR将onnx模型编译为BModel，具体方法可参考《TPU-MLIR快速入门手册》的“3. 编译ONNX模型”(请从[算能官网](https://developer.sophgo.com/site/index.html?categoryActive=material)相应版本的SDK中获取)。

- 生成FP32 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP32 BModel的脚本，请注意修改`gen_fp32bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684/BM1684X/BM1688/CV186X**），如：

```bash
./scripts/gen_fp32bmodel_mlir.sh bm1684 #bm1684x/bm1688/cv186x
```

​执行上述命令会在`models/BM1684`等文件夹下生成`ch_PP-OCRv4_det_fp32.bmodel`等文件，即转换好的FP32 BModel。

- 生成FP16 BModel

​本例程在`scripts`目录下提供了TPU-MLIR编译FP16 BModel的脚本，请注意修改`gen_fp16bmodel_mlir.sh`中的onnx模型路径、生成模型目录和输入大小shapes等参数，并在执行时指定BModel运行的目标平台（**支持BM1684X/BM1688/CV186X/CV84X6**），如：

```bash
./scripts/gen_fp16bmodel_mlir.sh bm1684x #bm1684x/bm1688/cv186x/cv84x6
```

​执行上述命令会在`models/BM1684X/`等文件夹下生成`ch_PP-OCRv4_det_fp16.bmodel`等文件，即转换好的FP16 BModel。

> **CV84X6 编译说明**：CV84X6 平台编译 det 模型时，由于该平台 FP16 Conv 算子在检测模型尾部 7 层存在数值精度问题（会导致输出概率图严重失真），`gen_fp16bmodel_mlir.sh cv84x6` 在编译 det 时会通过 `--quantize_table scripts/ch_PP-OCRv4_det_qtable_84x6` 将这 7 个 Conv 层强制设为 F32（混合精度），其余层保持 F16。混合精度 det 的数值结果与纯 FP32 完全一致，模型体积与纯 FP16 几乎相同。rec 模型在 CV84X6 上 FP16 正常，无需 qtable。

- 本例程暂时不支持量化。

## 5. 推理测试
* [C++例程](cpp/README.md)
* [Python例程](python/README.md)


## 6. 精度测试
### 6.1 测试方法
当你运行了[C++推理](cpp/README.md#3-推理测试)或[Python推理](python/README.md#24-全流程推理测试)，生成了结果文件之后，你可以使用本例程的精度测试脚本`tools/eval_icdar.py`和Ground-truth文件`datasets/train_full_images_0.json`来计算结果文件的`F-score/precision/recall`，测试命令如下：

```bash
pip3 install -r python/requirements.txt #如果已经装好不必再装。
python3 tools/eval_icdar.py --gt_path datasets/train_full_images_0.json --result_json python/results/ppocr_system_results_b4.json
```
输出如下：
```
F-score: 0.57488, Precision: 0.80639, Recall: 0.44665
```

### 6.2 测试结果
在ICDAR-2019数据集上，精度测试结果如下：
|   测试平台    |      测试程序           |   模型精度   | F-score |
|------------- | ----------------------- | -----------  | ------ |
| SE7-32       | ppocr_system_opencv.py    | fp32       |    0.608 |
| SE7-32       | ppocr_system_opencv.py    | fp16       |    0.608 |
| SE7-32       | ppocr_system_opencv.py    | int8       |    0.596 |
| SE7-32       | ppocr_bmcv.soc            | fp32       |    0.604 |
| SE7-32       | ppocr_bmcv.soc            | fp16       |    0.604 |
| SE7-32       | ppocr_bmcv.soc            | int8       |    0.580 |
| SE9-16       | ppocr_system_opencv.py    | fp32       |    0.608 |
| SE9-16       | ppocr_system_opencv.py    | fp16       |    0.608 |
| SE9-16       | ppocr_system_opencv.py    | int8       |    0.597 |
| SE9-16       | ppocr_bmcv.soc            | fp32       |    0.604 |
| SE9-16       | ppocr_bmcv.soc            | fp16       |    0.604 |
| SE9-16       | ppocr_bmcv.soc            | int8       |    0.597 |
| SE9-8        | ppocr_system_opencv.py    | fp32       |    0.608 |
| SE9-8        | ppocr_system_opencv.py    | fp16       |    0.608 |
| SE9-8        | ppocr_bmcv.soc            | fp32       |    0.605 |
| SE9-8        | ppocr_bmcv.soc            | fp16       |    0.604 |
| SRM1-20      | ppocr_system_opencv.py    | fp32       |    0.608 |
| SRM1-20      | ppocr_system_opencv.py    | fp16       |    0.608 |
| SRM1-20      | ppocr_bmcv.pcie           | fp32       |    0.606 |
| SRM1-20      | ppocr_bmcv.pcie           | fp16       |    0.606 |
| SE13-64      | ppocr_system_opencv.py    | fp16       |    0.351 |
| SE13-64      | ppocr_system_opencv.py    | v6_tiny fp16  |    0.562 |
| SE13-64      | ppocr_system_opencv.py    | v6_small fp16 |    0.622 |
| SE13-64      | ppocr_system_opencv.py    | v6_medium fp16|    0.689 |

> **测试说明**：
> 1. 模型精度为fp32(fp16)，即代表检测模型和识别模型都是fp32(fp16)的精度；
> 2. 由于sdk版本之间可能存在差异，实际运行结果与本表有<0.01的精度误差是正常的；
> 3. 在搭载了相同TPU和SOPHONSDK的PCIe或SoC平台上，相同程序的精度一致，SE5系列对应BM1684，SE7系列对应BM1684X，SE9系列中，SE9-16对应BM1688，SE9-8对应CV186X，SE13系列对应CV84X6；
> 4. BM1688 num_core=2的模型与num_core=1的模型精度基本一致；
> 5. SE13-64(CV84X6) 上 det 模型为 FP16+7层F32 混合精度（见[§4](#4-模型编译)），其输出概率图与纯 FP32 逐图对齐（max、>0.6像素数一致）；该平台 F-score 低于 SE7-32 主要因 Recall 偏低，经对比 det 纯 FP32 在同板同脚本下 F-score 一致（0.351），排除 det 模型精度问题，疑为板端 OpenCV 图像解码/缩放与 SE7-32(sophon-opencv) 的差异所致，OCR 文本识别结果正常。
> 6. SE13-64 的 v6_tiny/v6_small/v6_medium 行为 PP-OCRv6 三档模型（det+rec 均为纯 FP16，CV84X6 上 v6 未命中 v4 的 FP16 Conv 数值问题，无需 qtable），在全量 2350 张 ICDAR-2019 测试集上实测；tiny 使用 ppocrv6_tiny_dict.txt，small/medium 使用 ppocrv6_dict.txt。
> 7. 2026-12-30 使用 TPU-MLIR `1.30b0.post20261216` 重编了 CV84X6 的 PP-OCRv4 FP16 模型（det 仍为 FP16+7 层 F32 混合精度，见[§4](#4-模型编译)），已上传至 `models_v4_261230/CV84X6.tar.gz`。重编前后两个模型在同一块 SE13-64 上用 `ppocr_system_opencv.py` 跑全量 2350 张测试集，F-score 均为 0.608（板端 OpenCV 为 pip 安装的 opencv-python），与上表的 0.351 不同，差异与模型版本无关。

## 7. 性能测试
### 7.1 bmrt_test
使用bmrt_test测试模型的理论性能：
```bash
# 请根据实际情况修改要测试的bmodel路径和devid参数
bmrt_test --bmodel models/BM1684X/ch_PP-OCRv4_det_fp32.bmodel
```
测试各个模型的理论推理时间，结果如下：

|    测试平台  |                  测试模型                  |stage| calculate time(ms) |
| ----------- | ----------------------------------        |  ---| ----------------- |
|   SE7-32    | BM1684X/ch_PP-OCRv4_det_fp32.bmodel      |       0 |          15.50  |
|   SE7-32    | ^                                        |       1 |          60.75  |
|   SE7-32    | BM1684X/ch_PP-OCRv4_rec_fp32.bmodel      |       0 |           1.62  |
|   SE7-32    | ^                                        |       1 |           2.88  |
|   SE7-32    | ^                                        |       2 |           5.37  |
|   SE7-32    | ^                                        |       3 |          10.78  |
|   SE7-32    | BM1684X/ch_PP-OCRv4_det_fp16.bmodel      |       0 |           3.80  |
|   SE7-32    | ^                                        |       1 |          14.38  |
|   SE7-32    | BM1684X/ch_PP-OCRv4_rec_fp16.bmodel      |       0 |           0.60  |
|   SE7-32    | ^                                        |       1 |           0.87  |
|   SE7-32    | ^                                        |       2 |           1.61  |
|   SE7-32    | ^                                        |       3 |           2.99  |
|   SE7-32    | BM1684X/ch_PP-OCRv4_det_int8.bmodel      |       0 |           2.86  |
|   SE7-32    | ^                                        |       1 |          10.89  |
|   SE7-32    | BM1684X/ch_PP-OCRv4_rec_int8.bmodel      |       0 |           0.53  |
|   SE7-32    | ^                                        |       1 |           0.91  |
|   SE7-32    | ^                                        |       2 |           1.75  |
|   SE7-32    | ^                                        |       3 |           3.36  |
|   SE9-16    | BM1688/ch_PP-OCRv4_det_fp32.bmodel       |       0 |          48.66  |
|   SE9-16    | ^                                        |       1 |         196.37  |
|   SE9-16    | BM1688/ch_PP-OCRv4_rec_fp32.bmodel       |       0 |           8.20  |
|   SE9-16    | ^                                        |       1 |          16.48  |
|   SE9-16    | ^                                        |       2 |          31.11  |
|   SE9-16    | ^                                        |       3 |          62.05  |
|   SE9-16    | BM1688/ch_PP-OCRv4_det_fp16.bmodel       |       0 |          12.12  |
|   SE9-16    | ^                                        |       1 |          48.61  |
|   SE9-16    | BM1688/ch_PP-OCRv4_rec_fp16.bmodel       |       0 |           2.07  |
|   SE9-16    | ^                                        |       1 |           3.86  |
|   SE9-16    | ^                                        |       2 |           6.95  |
|   SE9-16    | ^                                        |       3 |          14.39  |
|   SE9-16    | BM1688/ch_PP-OCRv4_det_int8.bmodel       |       0 |           5.70  |
|   SE9-16    | ^                                        |       1 |          22.88  |
|   SE9-16    | BM1688/ch_PP-OCRv4_rec_int8.bmodel       |       0 |           1.61  |
|   SE9-16    | ^                                        |       1 |           2.75  |
|   SE9-16    | ^                                        |       2 |           5.78  |
|   SE9-16    | ^                                        |       3 |          10.59  |
|   SE9-16    | BM1688/ch_PP-OCRv4_det_fp32_2core.bmodel |       0 |          29.91  |
|   SE9-16    | ^                                        |       1 |         106.49  |
|   SE9-16    | BM1688/ch_PP-OCRv4_rec_fp32_2core.bmodel |       0 |           5.83  |
|   SE9-16    | ^                                        |       1 |          10.06  |
|   SE9-16    | ^                                        |       2 |          17.63  |
|   SE9-16    | ^                                        |       3 |          34.48  |
|   SE9-16    | BM1688/ch_PP-OCRv4_det_fp16_2core.bmodel |       0 |           8.22  |
|   SE9-16    | ^                                        |       1 |          31.43  |
|   SE9-16    | BM1688/ch_PP-OCRv4_rec_fp16_2core.bmodel |       0 |           2.07  |
|   SE9-16    | ^                                        |       1 |           3.23  |
|   SE9-16    | ^                                        |       2 |           4.46  |
|   SE9-16    | ^                                        |       3 |           9.41  |
|   SE9-16    | BM1688/ch_PP-OCRv4_det_int8_2core.bmodel |       0 |           3.86  |
|   SE9-16    | ^                                        |       1 |          13.90  |
|   SE9-16    | BM1688/ch_PP-OCRv4_rec_int8_2core.bmodel |       0 |           1.57  |
|   SE9-16    | ^                                        |       1 |           2.66  |
|   SE9-16    | ^                                        |       2 |           3.42  |
|   SE9-16    | ^                                        |       3 |           6.29  |
|   SE9-8    | CV186X/ch_PP-OCRv4_det_fp32.bmodel       |       0 |          48.58  |
|   SE9-8    | ^                                        |       1 |         196.22  |
|   SE9-8    | CV186X/ch_PP-OCRv4_rec_fp32.bmodel       |       0 |           8.12  |
|   SE9-8    | ^                                        |       1 |          16.48  |
|   SE9-8    | ^                                        |       2 |          31.10  |
|   SE9-8    | ^                                        |       3 |          61.96  |
|   SE9-8    | CV186X/ch_PP-OCRv4_det_fp16.bmodel       |       0 |          12.04  |
|   SE9-8    | ^                                        |       1 |          48.46  |
|   SE9-8    | CV186X/ch_PP-OCRv4_rec_fp16.bmodel       |       0 |           2.00  |
|   SE9-8    | ^                                        |       1 |           3.85  |
|   SE9-8    | ^                                        |       2 |           6.96  |
|   SE9-8    | ^                                        |       3 |          14.42  |
|   SE13-64  | CV84X6/ch_PP-OCRv4_det_fp16.bmodel       |       0 |          12.86  |
|   SE13-64  | ^                                        |       1 |          39.27  |
|   SE13-64  | CV84X6/ch_PP-OCRv4_rec_fp16.bmodel       |       0 |           1.08  |
|   SE13-64  | ^                                        |       1 |           1.26  |
|   SE13-64  | ^                                        |       2 |           2.01  |
|   SE13-64  | ^                                        |       3 |           4.19  |
|   SE13-64  | CV84X6/ch_PP-OCRv6_tiny_det_fp16.bmodel  |       0 |           5.26  |
|   SE13-64  | ^                                        |       1 |          19.20  |
|   SE13-64  | CV84X6/ch_PP-OCRv6_tiny_rec_fp16.bmodel  |       0 |           0.82  |
|   SE13-64  | ^                                        |       1 |           1.19  |
|   SE13-64  | ^                                        |       2 |           1.94  |
|   SE13-64  | ^                                        |       3 |           3.86  |
|   SE13-64  | CV84X6/ch_PP-OCRv6_small_det_fp16.bmodel |       0 |          10.16  |
|   SE13-64  | ^                                        |       1 |          38.59  |
|   SE13-64  | CV84X6/ch_PP-OCRv6_small_rec_fp16.bmodel |       0 |           2.33  |
|   SE13-64  | ^                                        |       1 |           3.77  |
|   SE13-64  | ^                                        |       2 |           7.18  |
|   SE13-64  | ^                                        |       3 |          13.86  |
|   SE13-64  | CV84X6/ch_PP-OCRv6_medium_det_fp16.bmodel|       0 |          33.91  |
|   SE13-64  | ^                                        |       1 |         148.99  |
|   SE13-64  | CV84X6/ch_PP-OCRv6_medium_rec_fp16.bmodel|       0 |           6.92  |
|   SE13-64  | ^                                        |       1 |          10.72  |
|   SE13-64  | ^                                        |       2 |          22.50  |
|   SE13-64  | ^                                        |       3 |          38.38  |

> **测试说明**：  
> 1. 性能测试结果具有一定的波动性；
> 2. SoC和PCIe的测试结果基本一致。
> 3. `^`符号表示"同上"。

### 7.2 程序运行性能
参考[C++例程](cpp/README.md)或[Python例程](python/README.md)运行程序，并查看其打印的时间信息。
在不同的测试平台上，使用不同的例程、模型测试`datasets/train_full_images_0`，性能测试结果如下：
|    测试平台  |     测试程序             |            测试模型               |decode_time/crop_time|    preprocess_time  |inference_time      |  postprocess_time    | 
| ----------- | ----------------        |     --------------------------    |  --------           | ---------           | ---------           |  ---------          |
|   SE7-32    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp32.bmodel    |        22.98        |        25.63        |        26.76        |        13.62        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        1.59         |        0.56         |        3.20         |        1.55         |
|   SE7-32    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp16.bmodel    |        23.00        |        25.62        |        15.20        |        13.55        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        1.60         |        0.56         |        2.07         |        1.55         |
|   SE7-32    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_int8.bmodel    |        13.95        |        27.48        |        14.65        |        13.94        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_int8.bmodel    |        1.57         |        0.55         |        2.01         |        1.55         |
|   SE7-32    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_fp32.bmodel    |        14.34        |        1.26         |        15.19        |        3.48         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        0.68         |        0.18         |        1.81         |        2.91         |
|   SE7-32    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_fp16.bmodel    |        14.44        |        1.26         |        3.60         |        3.56         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        0.68         |        0.18         |        0.56         |        2.91         |
|   SE7-32    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_int8.bmodel    |         5.58        |        1.26         |        2.74         |        3.37         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_int8.bmodel    |        0.81         |        0.18         |        0.60         |        2.89         |
|   SE9-16    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp32.bmodel    |        27.23        |        33.41        |        65.26        |        19.00        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        2.25         |        0.77         |        11.30        |        1.86         |
|   SE9-16    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp16.bmodel    |        26.85        |        33.61        |        27.85        |        18.78        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        2.24         |        0.77         |        4.16         |        1.87         |
|   SE9-16    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_int8.bmodel    |        24.39        |        33.33        |        15.99        |        20.16        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_int8.bmodel    |        2.19         |        0.72         |        3.98         |        2.03         |
|   SE9-16    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_fp32.bmodel    |        14.42        |        3.10         |        49.08        |        4.46         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        0.85         |        0.41         |        10.14        |        4.07         |
|   SE9-16    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_fp16.bmodel    |        14.90        |        3.10         |        12.14        |        4.36         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        0.84         |        0.41         |        2.34         |        4.08         |
|   SE9-16    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_int8.bmodel    |        18.18        |        3.10         |         5.74        |        4.53         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_int8.bmodel    |        0.91         |        0.39         |        1.88         |        4.12         |
|   SE9-16    | ppocr_system_opencv.py  | ch_PP-OCRv4_det_fp32_2core.bmodel |        27.24        |        33.46        |        42.42        |        18.77        |
|      ^      |            ^            | ch_PP-OCRv4_rec_fp32_2core.bmodel |        2.24         |        0.76         |        7.39         |        1.86         |
|   SE9-16    | ppocr_system_opencv.py  | ch_PP-OCRv4_det_fp16_2core.bmodel |        27.26        |        33.49        |        23.29        |        18.76        |
|      ^      |            ^            | ch_PP-OCRv4_rec_fp16_2core.bmodel |        2.25         |        0.76         |        3.50         |        1.86         |
|   SE9-16    | ppocr_system_opencv.py  | ch_PP-OCRv4_det_int8_2core.bmodel |        22.93        |        33.56        |        14.52        |        20.01        |
|      ^      |            ^            | ch_PP-OCRv4_rec_int8_2core.bmodel |        2.19         |        0.72         |        3.61         |        2.03         |
|   SE9-16    |     ppocr_bmcv.soc      | ch_PP-OCRv4_det_fp32_2core.bmodel |        14.56        |        3.10         |        26.65        |        4.39         |
|      ^      |            ^            | ch_PP-OCRv4_rec_fp32_2core.bmodel |        0.85         |        0.41         |        6.08         |        4.07         |
|   SE9-16    |     ppocr_bmcv.soc      | ch_PP-OCRv4_det_fp16_2core.bmodel |        15.04        |        3.10         |        7.85         |        4.43         |
|      ^      |            ^            | ch_PP-OCRv4_rec_fp16_2core.bmodel |        0.84         |        0.41         |        1.79         |        4.08         |
|   SE9-16    |     ppocr_bmcv.soc      | ch_PP-OCRv4_det_int8_2core.bmodel |        15.41        |        3.10         |        3.50         |        4.62         |
|      ^      |            ^            | ch_PP-OCRv4_rec_int8_2core.bmodel |        0.91         |        0.39         |        1.45         |        4.13         |
|    SE9-8    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp32.bmodel    |        27.23        |        34.28        |        64.38        |        19.04        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        2.22         |        0.78         |        11.33        |        1.89         |
|    SE9-8    | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp16.bmodel    |        27.17        |        34.08        |        27.46        |        18.98        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        2.21         |        0.77         |        4.18         |        1.89         |
|    SE9-8    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_fp32.bmodel    |        14.18        |        3.09         |        49.05        |        4.60         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        0.85         |        0.40         |        10.15        |        4.05         |
|    SE9-8    |     ppocr_bmcv.soc      |    ch_PP-OCRv4_det_fp16.bmodel    |        14.21        |        3.09         |        12.12        |        4.66         |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        0.84         |        0.40         |        2.34         |        4.06         |
|   SRM1-20   | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp32.bmodel    |        26.60        |        34.00        |        41.57        |        17.32        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        2.65         |        0.63         |        7.67         |        1.36         |
|   SRM1-20   | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp16.bmodel    |        26.45        |        35.01        |        27.88        |        17.00        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        2.64         |        0.63         |        5.55         |        1.34         |
|   SRM1-20   |     ppocr_bmcv.pcie     |    ch_PP-OCRv4_det_fp32.bmodel    |        12.16        |        1.57         |        17.73        |        16.27        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp32.bmodel    |        0.82         |        0.65         |        2.14         |        6.00         |
|   SRM1-20   |     ppocr_bmcv.pcie     |    ch_PP-OCRv4_det_fp16.bmodel    |        10.16        |        1.54         |        4.10         |        14.55        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        0.79         |        0.62         |        0.67         |        5.28         |
|   SE13-64   | ppocr_system_opencv.py  |    ch_PP-OCRv4_det_fp16.bmodel    |        11.01        |        18.30        |        14.51        |        11.09        |
|      ^      |            ^            |    ch_PP-OCRv4_rec_fp16.bmodel    |        0.41         |        0.40         |        1.20         |        0.82         |
|   SE13-64   | ppocr_system_opencv.py  |  ch_PP-OCRv6_tiny_det_fp16.bmodel  |        11.54        |        18.75        |         8.82        |        11.59        |
|      ^      |            ^            |  ch_PP-OCRv6_tiny_rec_fp16.bmodel  |        0.56         |        0.49         |        1.26         |        1.00         |
|   SE13-64   | ppocr_system_opencv.py  | ch_PP-OCRv6_small_det_fp16.bmodel  |        14.82        |        20.76        |        15.16        |        12.00        |
|      ^      |            ^            | ch_PP-OCRv6_small_rec_fp16.bmodel  |        0.50         |        0.53         |        3.78         |        2.28         |
|   SE13-64   | ppocr_system_opencv.py  | ch_PP-OCRv6_medium_det_fp16.bmodel |        11.61        |        19.56        |        42.88        |        11.00        |
|      ^      |            ^            | ch_PP-OCRv6_medium_rec_fp16.bmodel |        0.37         |        0.51         |        8.22         |        2.00         |

> **测试说明**：  
> 1. 时间单位均为毫秒(ms)，统计的时间均为平均每张图片处理的时间；
> 2. 性能测试结果具有一定的波动性，建议多次测试取平均值；
> 3. SE5-16/SE7-32的主控处理器均为8核CA53@2.3GHz，SE9-16为8核CA53@1.6GHz，SE9-8为6核CA53@1.6GHz，SE13-64为8核CA55@2.0GHz，PCIe上的性能由于处理器的不同可能存在较大差异；
> 4. 图片分辨率对解码时间影响较大，推理结果对后处理时间影响较大，不同的测试图片可能存在较大差异，不同的阈值对后处理时间影响较大。 
> 5. 测试程序串联运行`det`和`rec`模型，`det`模型对应decode_time，`rec`模型对应crop_time。
