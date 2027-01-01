# Python例程
* [1. 环境准备](#1-环境准备)
    * [1.1 x86/arm/riscv PCIe平台](#11-x86armriscv-pcie平台)
    * [1.2 SoC平台](#12-soc平台)
* [2. 推理测试](#2-推理测试)
    * [2.1 参数说明](#21-参数说明)
    * [2.2 测试图片](#22-测试图片)
    * [2.3 测试视频](#23-测试视频)

python目录下提供了一系列Python例程，具体情况如下：

| 序号 |  Python例程      | 说明                                |
| ---- | ---------------- | -----------------------------------  |
| 1    | yolov8_opencv.py | 使用OpenCV解码、OpenCV前处理、SAIL推理 |
| 2    | yolov8_bmcv.py   | 使用SAIL解码、BMCV前处理、SAIL推理 |

## 1. 环境准备
### 1.1 x86/arm/riscv PCIe平台

如果您在x86/arm/riscv平台安装了PCIe加速卡（如SC系列加速卡），并使用它测试本例程，您需要安装libsophon、sophon-opencv、sophon-ffmpeg和sophon-sail，具体请参考[x86-pcie平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#3-x86-pcie平台的开发和运行环境搭建)。或[arm-pcie平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#5-arm-pcie平台的开发和运行环境搭建)或[riscv-pcie平台的开发和运行环境搭建](../../../docs/Environment_Install_Guide.md#6-riscv-pcie平台的开发和运行环境搭建)。

此外您可能还需要安装其他第三方库：
```bash
pip3 install opencv-python-headless
```

### 1.2 SoC平台

如果您使用SoC平台（如SE、SM系列边缘设备），并使用它测试本例程，刷机后在`/opt/sophon/`下已经预装了相应的libsophon、sophon-opencv和sophon-ffmpeg运行库包。您还需要交叉编译安装sophon-sail，具体可参考[交叉编译安装sophon-sail](../../../docs/Environment_Install_Guide.md#42-交叉编译安装sophon-sail)。

此外您可能还需要安装其他第三方库：
```bash
pip3 install opencv-python-headless
```

## 2. 推理测试
python例程不需要编译，可以直接运行，PCIe平台和SoC平台的测试参数和运行方式是相同的。
### 2.1 参数说明
yolov8_opencv.py和yolov8_bmcv.py的参数一致，以yolov8_opencv.py为例：
```bash
usage: yolov8_opencv.py [--input INPUT_PATH] [--bmodel BMODEL] [--dev_id DEV_ID]
                        [--conf_thresh CONF_THRESH] [--nms_thresh NMS_THRESH]
--input: 测试数据路径，可输入整个图片文件夹的路径或者视频路径；
--bmodel: 用于推理的bmodel路径，默认使用stage 0的网络进行推理；
--dev_id: 用于推理的tpu设备id；
--conf_thresh: 置信度阈值；
--nms_thresh: nms阈值。
```
### 2.2 测试图片
图片测试实例如下，支持对整个图片文件夹进行测试。
```bash
python3 python/yolov8_opencv.py --input datasets/test --bmodel models/BM1684/yolov8s-pose_fp32_1b.bmodel --dev_id 0 --conf_thresh 0.25 --nms_thresh 0.7
```
测试结束后，会将预测的图片保存在`results/images`下，预测的结果保存在`results/yolov8s-pose_fp32_1b.bmodel_test_opencv_python_result.json`下，同时会打印预测结果、推理时间等信息。

### 2.3 测试视频
视频测试实例如下，支持对视频流进行测试。
```bash
python3 python/yolov8_opencv.py --input datasets/dance_1080P.mp4 --bmodel models/BM1684/yolov8s-pose_fp32_1b.bmodel --dev_id 0 --conf_thresh 0.25 --nms_thresh 0.7
```
测试结束后，`yolov8_opencv.py`会将预测的结果画在`results/dance_1080P.avi`中，同时会打印预测结果、推理时间等信息。`yolov8_bmcv.py`会将预测结果画在图片上并保存在`results/images`中。

## 3. 多线程/RTSP 推理注意事项

参考本目录 `yolov8_bmcv.py` 改写成多线程或 RTSP 流推理时，需要注意：

1. **不要复用同一个 `sail.BMImage` 对象跨线程传递**：`decoder.read(handle, img)` 会直接写入传入的 `BMImage`，如果循环里复用同一个 `img` 对象并把它放入队列，后续 `read` 会覆盖之前帧的内容，导致部分帧推理无检测结果。应每帧新建 `sail.BMImage()`，或立即通过 `asnumpy().copy()`/拷贝后再传递。
2. **不要无锁共享模型实例**：`YOLOv8` 实例内部共享 `sail.Engine`、`sail.Handle`、`sail.Bmcv` 以及输入/输出 tensor，多线程同时调用会出现竞争、结果不稳定。建议每个推理线程使用独立实例，或对推理过程加锁。
3. **处理解码失败帧**：检查 `decoder.read()` 返回值，RTSP 流断开时调用 `decoder.reconnect()`，不要把解码失败的帧送入模型。

