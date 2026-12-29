# Python例程

## 目录

- [Python例程](#python例程)
  - [目录](#目录)
  - [1. 环境准备](#1-环境准备)
    - [1.1 x86/arm/riscv PCIe平台](#11-x86armriscv-pcie平台)
    - [1.2 SoC平台](#12-soc平台)
  - [2. 推理测试](#2-推理测试)
  - [2.1 文本检测推理测试：](#21-文本检测推理测试)
  - [2.2 文本识别推理测试：](#22-文本识别推理测试)
  - [2.3 全流程推理测试：](#23-全流程推理测试)
  - [3. 执行录屏](#3-执行录屏)
    - [3.1 SE7录屏](#31-se7录屏)

python目录下提供了一系列Python例程，具体情况如下：

| 序号   | Python例程              | 说明                                    | 功能 |
| ----   | ----------------       | ---------------------------             |-    |
| 1      | ppocr_det_opencv.py    | 使用OpenCV解码、OpenCV前处理、SAIL推理   |文本检测|
| 2      | ppocr_cls_opencv.py    | 使用OpenCV解码、OpenCV前处理、SAIL推理   |文本方向分类|
| 3      | ppocr_rec_opencv.py    | 使用OpenCV解码、OpenCV前处理、SAIL推理   |文本识别|
| 4      | ppocr_system_opencv.py | 使用OpenCV解码、OpenCV前处理、SAIL推理   |全流程测试|

## 1. 环境准备
### 1.1 x86/arm/riscv PCIe平台

如果您在x86/arm/riscv平台安装了PCIe加速卡（如SC系列加速卡），并使用它测试本例程，您需要安装libsophon、sophon-opencv、sophon-ffmpeg和sophon-sail，具体请参考[x86-pcie平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#3-x86-pcie平台的开发和运行环境搭建)或[arm-pcie平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#5-arm-pcie平台的开发和运行环境搭建)或[riscv-pcie平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#6-riscv-pcie平台的开发和运行环境搭建)。

需要执行以下命令安装所需的python库:
```bash
pip3 install -r requirements.txt
```

如果在运行python例程的过程中遇到 "`No module named '_ctypes'`"的问题需要
```bash
apt-get install libffi-dev
# 进入python安装路径内重新编译安装python
cd python<version>
make && make install
```
### 1.2 SoC平台

如果您使用SoC平台（如SE、SM系列边缘设备），并使用它测试本例程，刷机后在`/opt/sophon/`下已经预装了相应的libsophon、sophon-opencv和sophon-ffmpeg运行库包。您还需要交叉编译安装sophon-sail，具体可参考[交叉编译安装sophon-sail](../../../docs/Environment_Install_Guide.md#42-交叉编译安装sophon-sail)。

需要执行以下命令安装所需的python库:
```bash
pip3 install -r requirements.txt
```

如果在运行python例程的过程中遇到 "`No module named '_ctypes'`"的问题需要
```bash
apt-get install libffi-dev
# 进入python安装路径内重新编译安装python
cd python<version>
make && make install
```

> **注:**
>
> 上述命令安装的opencv是公版opencv，如果您希望使用sophon-opencv，可以设置如下环境变量：
> ```bash
> export PYTHONPATH=$PYTHONPATH:/opt/sophon/sophon-opencv-latest/opencv-python/
> ```
> **若使用sophon-opencv需要保证python版本小于等于3.8。**

## 2. 推理测试
python例程不需要编译，可以直接运行，PCIe平台和SoC平台的测试参数和运行方式是相同的。

> **注意：** 请确保 `--bmodel_*` 指定的 bmodel 与设备芯片平台匹配（例如 SE5/BM1684 使用 `models/BM1684/`，SE7/BM1684X 使用 `models/BM1684X/`，SE9-16/BM1688 使用 `models/BM1688/`，SE9-8/CV186X 使用 `models/CV186X/`，SE13/CV84X6 使用 `models/CV84X6/`）。平台不匹配可能导致加载失败或 Segmentation fault。当前下载脚本不包含方向分类（cls）模型，如需使用 `ppocr_cls_opencv.py` 请自行准备与设备平台匹配的 cls bmodel。

## 2.1 文本检测推理测试：
ppocr_det_opencv.py参数说明如下：
```bash
usage: ppocr_det_opencv.py [-h] [--dev_id DEV_ID] [--input INPUT] [--bmodel_det BMODEL_DET]

optional arguments:
  -h, --help            show this help message and exit
  --dev_id DEV_ID       tpu card id
  --input INPUT         input image directory path
  --bmodel_det BMODEL_DET
                        bmodel path
```

文本检测测试实例如下：
```bash
# 程序会自动根据文件夹中的图片数量来选择1batch或者4batch，优先选择4batch推理。
python3 ppocr_det_opencv.py --input ../datasets/cali_set_det --bmodel_det ../models/BM1684X/ch_PP-OCRv4_det_fp32.bmodel --dev_id 0
```
执行完成后，会将预测图片保存在`results/det_results`文件夹下。

## 2.2 文本识别推理测试：
ppocr_rec_opencv.py参数说明如下：
```bash
usage: ppocr_rec_opencv.py [-h] [--dev_id DEV_ID] [--input INPUT] [--bmodel_rec BMODEL_REC] [--img_size IMG_SIZE] [--char_dict_path CHAR_DICT_PATH] [--use_space_char USE_SPACE_CHAR] [--use_beam_search]
                           [--beam_size {1~40}]

optional arguments:
  -h, --help            show this help message and exit
  --dev_id DEV_ID       tpu card id
  --input INPUT         input image directory path
  --bmodel_rec BMODEL_REC
                        recognizer bmodel path
  --img_size IMG_SIZE   You should set inference size [width,height] manually if using multi-stage bmodel.
  --char_dict_path CHAR_DICT_PATH
  --use_space_char USE_SPACE_CHAR
  --use_beam_search     Enable beam search
  --beam_size {1~40}    Only valid when using beam search, valid range 1~40
```

文本识别测试实例如下：
```bash
# 程序会自动根据文件夹中的图片数量来选择1batch或者4batch，优先选择4batch推理。
python3 ppocr_rec_opencv.py --input ../datasets/cali_set_rec --bmodel_rec ../models/BM1684X/ch_PP-OCRv4_rec_fp32.bmodel --dev_id 0 --img_size [[640,48],[320,48]] --char_dict_path ../datasets/ppocr_keys_v1.txt
```

## 2.3 全流程推理测试：
ppocr_system_opencv.py参数说明如下：
```bash
usage: ppocr_system_opencv.py [-h] [--input INPUT] [--dev_id DEV_ID] [--batch_size BATCH_SIZE] [--bmodel_det BMODEL_DET] [--det_limit_side_len DET_LIMIT_SIDE_LEN] [--bmodel_rec BMODEL_REC] [--img_size IMG_SIZE]
                              [--char_dict_path CHAR_DICT_PATH] [--use_space_char USE_SPACE_CHAR] [--use_beam_search]
                              [--beam_size {1~40}] [--rec_thresh REC_THRESH] [--use_angle_cls]
                              [--bmodel_cls BMODEL_CLS] [--label_list LABEL_LIST] [--cls_thresh CLS_THRESH]

optional arguments:
  -h, --help            show this help message and exit
  --input INPUT         input image directory path
  --dev_id DEV_ID       tpu card id
  --batch_size BATCH_SIZE
                        img num for a ppocr system process launch.
  --bmodel_det BMODEL_DET
                        detector bmodel path
  --det_limit_side_len DET_LIMIT_SIDE_LEN
  --bmodel_rec BMODEL_REC
                        recognizer bmodel path
  --img_size IMG_SIZE   You should set inference size [width,height] manually if using multi-stage bmodel.
  --char_dict_path CHAR_DICT_PATH
  --use_space_char USE_SPACE_CHAR
  --use_beam_search     Enable beam search
  --beam_size {1~40}    Only valid when using beam search, valid range 1~40
  --rec_thresh REC_THRESH
  --use_angle_cls
  --bmodel_cls BMODEL_CLS
                        classifier bmodel path
  --label_list LABEL_LIST
  --cls_thresh CLS_THRESH
```

测试实例如下：
```bash
python3 ppocr_system_opencv.py --input=../datasets/train_full_images_0 \
                           --batch_size=4 \
                           --bmodel_det=../models/BM1684X/ch_PP-OCRv4_det_fp32.bmodel \
                           --bmodel_rec=../models/BM1684X/ch_PP-OCRv4_rec_fp32.bmodel \
                           --dev_id=0 \
                           --img_size [[640,48],[320,48]] \
                           --char_dict_path ../datasets/ppocr_keys_v1.txt
```

执行完成后，会打印预测的字段，同时会将预测的可视化结果保存在`results/inference_results`文件夹下，推理结果会保存在`results/ppocr_system_results_b4.json`下。

## 3. 执行录屏

我们提供了执行该sample时的录屏

### 3.1 SE7录屏

https://github.com/user-attachments/assets/03717799-7309-4ca3-8d9f-3874d731ff2b
