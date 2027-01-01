[简体中文](./FAQ.md) | [English](./FAQ_EN.md)

# FAQ

## Directory

* [1 Environment installation related Problems](#1-environment-installation-related-problems)
* [2 Model derived Problems](#2-model-derived-related-problems)
* [3 Issues related to Model compilation and Quantization](#3-issues-related-to-model-compilation-and-quantization)
* [4 Algorithm migration related problems](#4-algorithm-migration-related-problems)
* [5 Accuracy test related Problems](#5-accuracy-test-related-issues)
* [6 Performance Test Related Issues](#6-performance-test-related-issues)
* [7 Other questions](#7-other-questions)

We have listed some common problems that users and developers will encounter during the development process and corresponding solutions. If you find any problems, please feel free to contact us or create a related issue. Any questions or solutions you put forward are very welcomed.


## 1 Environment installation related problems
### 1.1 The installation of development and running environments of sophon-demo can be found in [related documentation](./Environment_Install_Guide_EN.md).

### 1.2 How Do I Use an SD Card to update Firmware in SoC Mode
Download and decompress SophonSDK after v22.09.02, find sdcard swiping package in sophon-img folder, refer to [relative document](https://doc.sophgo.com/docs/3.0.0/docs_latest_release/faq/html/devices/SOC/soc_firmware_update.html#id6) to refresh the firmware.

### 1.3 Install python3.10 for SE7
Since the new version of the transformer requires Python 3.10, and the default Python version on SE7 is 3.8, here we provide a method for installing Python 3.10 on SE7 for users' reference:
```bash
sudo apt update
sudo apt install build-essential checkinstall zlib1g-dev libncurses5-dev libncursesw5-dev libsqlite3-dev liblzma-dev tk-dev uuid-dev libgdbm-dev libnss3-dev libssl-dev libreadline-dev libffi-dev libbz2-dev wget curl -y
wget https://www.python.org/ftp/python/3.10.12/Python-3.10.12.tgz 
tar -xaf Python-3.10.12.tgz
cd Python-3.10.12/
ls
./configure --enable-optimizations --enable-shared --prefix=/usr 
make -j4
sudo make altinstall
cd /data
python3.10 -m venv py310env
source py310env/bin/activate
```

### 1.4 Installing sail via dfss failed (e.g. `Binary for architecture ... ret: 65280`, `Failed to install package sail`)

Possible causes and troubleshooting:
1. Check the device version information first. The sail installation script selects the wheel path based on chip, SDK, libsophon and Python version:
   ```bash
   bm_version
   readlink /opt/sophon/libsophon-current
   readlink /opt/sophon/sophon-ffmpeg-latest
   python3 --version
   ```
2. Upgrade dfss and retry:
   ```bash
   pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
   python3 -m dfss --install sail
   ```
3. If the log shows `stat ... failed: stat failed (errno 2)` or `Cannot download ... from open@sophgo.com`, the sail wheel for that SDK/Python combination does not exist on the server. Old SDK versions (such as `v23.09_LTS_SP3`) may no longer provide the wheel; upgrade to a supported SDK version or contact support to confirm the available wheel.
4. `Binary for architecture ... ret: 65280` usually means the installation script returned non-zero (commonly because downloading the sail wheel failed); check the preceding download/install error in the log.

## 2 Model derived related problems
### 2.1 How to jit.trace the Pytorch Model
**You should use the torch vision of`1.8.0+cpu`to avoid model compilation failures due to the pytorch version.** Some open source repositories provide scripts for model exports. If not provided, you need to learn from   [relative document](./torch.jit.trace_Guide_EN.md) or [Pytorch official document](https://pytorch.org/docs/stable/jit.html) and write 'jit.trace' script. 'jit.trace' is usually done in torch environment and does not require a SophonSDK installation.
- 'jit.trace' method of YOLOv5 model is available in [related documentation](../sample/YOLOv5/docs/YOLOv5_Export_Guide_EN.md)

## 3 Issues related to model compilation and quantization
### 3.1 Problems related to quantization using TPU-NNTC
For details, see [documentation](./Calibration_Guide_EN.md).

### 3.2 Long time to compile large models (such as resnet260) using TPU-NNTC
It is possible that the resnet260 compilation took so long because the second search took too long. When compiling and optimizing, we conducted a group search on the results after the initial layergroup. This search result did not bring much benefit to the network performance like resnet, but would increase the time of compiling and optimizing. In order to solve such model problems, we increase the upper limit of secondary search and control the upper limit of secondary search through the following environment variables:

```bash
export BMCOMPILER_GROUP_SEARCH_COUNT=1
```

### 3.3 How to compile a BModel with dynamic input (e.g., dynamic sequence length T)
TPU-MLIR supports dynamic shape compilation. When exporting ONNX, set `dynamic_axes` on the dynamic dimensions. For example, an ASR encoder with `speech` of shape `(batch, T, 560)` and `speech_lengths` of shape `(batch,)`:

```python
torch.onnx.export(
    model,
    (dummy_speech, dummy_speech_lengths),
    "encoder.onnx",
    input_names=["speech", "speech_lengths"],
    output_names=["encoder_out", "encoder_out_lens"],
    dynamic_axes={
        "speech": {0: "batch", 1: "T"},
        "speech_lengths": {0: "batch"},
        "encoder_out": {0: "batch", 1: "T"},
        "encoder_out_lens": {0: "batch"},
    },
    opset_version=14,
)
```

During compilation, `--input_shapes` of `model_transform.py` should use the **maximum shape** used for compilation (for example `[[1,1100,560],[1]]`), and specify the input containing the dynamic dimension (T) with `--dynamic_shape_input_names`. Use `--shape_influencing_input_names` for inputs that affect the shapes of other tensors (such as `speech_lengths`). When a reference input is needed, also provide `--test_input`:

```bash
model_transform.py \
    --model_name encoder \
    --model_def encoder.onnx \
    --input_shapes [[1,1100,560],[1]] \
    --test_input encoder_input.npz \
    --test_result encoder_top_results.npz \
    --dynamic_shape_input_names speech \
    --shape_influencing_input_names speech_lengths \
    --mlir encoder.mlir

model_deploy.py \
    --mlir encoder.mlir \
    --quantize F16 \
    --chip bm1684x \
    --dynamic \
    --disable_layer_group \
    --model encoder_f16_1b.bmodel
```

Notes:
1. `--dynamic_shape_input_names` only lists inputs that have dynamic dimensions (`speech` in the example). One-dimensional length inputs such as `speech_lengths` should be specified with `--shape_influencing_input_names`, which requires `--test_input`.
2. The compiled dynamic BModel supports shapes not larger than the maximum shape in `--input_shapes`; pass the actual input with the corresponding T at inference time.
3. For models containing LSTM/large-sequence operators under `--dynamic`, `--disable_layer_group` may be required. Refer to the compile scripts of samples such as [SAM2](../sample/SAM2/README.md) and [SeAcoParaformer](../sample/SeAcoParaformer/README.md).
4. If the ONNX model has no dynamic dimensions, you can also use `--dynamic` directly so that TPU-MLIR automatically detects dynamic inputs. See the [Seamless compile script](../sample/Seamless/scripts/gen_m4t_s2t_bmodel.sh) for an example.

### 3.4 Conversion/quantization failure when YOLOv11 etc. export ONNX with NMS

If `nms=True` is set during ultralytics export or NMS is manually added to the model, the NMS operator may fail to convert or INT8 calibration may fail, for example:
```
ValueError: operands could not be broadcast together with shapes (0,) (54,)
```
NMS output shape is dynamic and may be an empty tensor for some samples, so KLD calibration cannot compute cosine similarity. Recommendations:
1. Keep `nms=False` (the ultralytics default) when exporting ONNX and perform NMS in CPU post-processing, as in the YOLOv8_plus_det/YOLOv11_det demos in `sophon-demo`;
2. If NMS must be inside the bmodel, verify compilation with F16/F32 first, then use mixed precision for NMS-related nodes (set F16/F32 in qtable) or exclude NMS from INT8 calibration; other calibration methods can also be tried.

See the [YOLOv8/YOLOv11 model export guide](../sample/YOLOv8_plus_det/docs/YOLOv8_Export_Guide.md).

## 4 Algorithm migration related problems
### 4.1 Relationship between Sophon OpenCV and native OpenCV and BMCV
Sophon OpenCV inherits and optimizes native OpenCV, modifies native mat, increases device memory, and adds hardware acceleration support for some interfaces (such as imread, videocapture, videowriter, resize, convert, etc.), keeping the interface consistent with native OpenCV operations. The specific information of modifying please see the [relevant documentation](https://doc.sophgo.com/sdk-docs/v22.12.01/docs_latest_release/docs/sophon-mw/guide/html/1_guide.html).

BMCV is a set of acceleration library provided by us, based on hardware VPP and TPU for image processing and some mathematical operations. It is a library of C interface. At the bottom of our modified Sophon OpenCV, hardware-accelerated operations use the interface of BMCV as well.

Compared with native OpenCV, Sophon OpenCV adopts different upsample algorithms for decoding using hardware-accelerated units in TPU. The decoding and pre-processing methods of Sophon OpenCV are different from those of native OpenCV to some degree, which may affect the final prediction results, but usually does not have a significant impact on robust models.

### 4.2 How do OpenCV-based Python demos call Sophon OpenCV for acceleration
Using SophonSDK after v22.09.02, whether in PCIe or SoC mode, Python demos based on OpenCV use the installed native OpenCV by default. Sophon OpenCV can be used by setting environment variables:
```bash
export PYTHONPATH=$PYTHONPATH:/opt/sophon/sophon-opencv-latest/opencv-python/
```
Note that the use of sophon-opencv may lead to differences in reasoning results.

### 4.3 OpenCV-based C++ demos using Sophon OpenCV or native OpenCV
The OpenCV-based C++ demo sets the OpenCV_DIR path in CMakeLists.txt, linking Sophon OpenCV's relevant headers and library files. To invoke native OpenCV, install native OpenCV and modify the link path.

### 4.4 The C++ demo decoding video using ff_decode displays "vid reset unlock flock failed", but normal operation is not affected
This is because the cache is not cleared in time, and the inference result is not affected. To solve the problem, run the following command:
```bash
sudo rm /tmp/vid_*
```
### 4.5 bm_free_device failed
May be caused by:
1. This device_mem has not been allocated memory, or has been freed.

2. If the memory of a bm_image is attached, it is better to call only the detach function, not to call the bm_image_free_contiguous_mem to release it, otherwise the subsequent device_mem will fail to be released.

### 4.6 How to convert a native OpenCV cv::Mat to bm_image
If you are using Sophon OpenCV, you can directly call `cv::bmcv::toBMI`:

```cpp
cv::Mat mat = cv::imread("test.jpg", cv::IMREAD_COLOR, dev_id);
bm_image bmimg;
cv::bmcv::toBMI(mat, &bmimg);
```

If you are using native OpenCV, you can create a bm_image and copy the data with libsophon APIs:

```cpp
#include <opencv2/opencv.hpp>
#include "bmlib_runtime.h"
#include "bmcv_api_ext.h"

bm_handle_t handle;
bm_dev_request(&handle, dev_id);
cv::Mat mat = cv::imread("test.jpg", cv::IMREAD_COLOR);
if (!mat.isContinuous()) {
    mat = mat.clone();
}
bm_image bmimg;
bm_image_create(handle, mat.rows, mat.cols, FORMAT_BGR_PACKED, DATA_TYPE_EXT_1N_BYTE, &bmimg);
bm_image_alloc_dev_mem(bmimg, BMCV_HEAP1_ID);
void* buffers[1] = {mat.data};
bm_image_copy_host_to_device(bmimg, buffers);
// use bmimg for inference or BMCV processing
bm_image_destroy(bmimg);
bm_dev_free(handle);
```

> **Note**: When using `bm_image_copy_host_to_device`, make sure the cv::Mat memory is continuous and its pixel format matches the created bm_image format (`FORMAT_BGR_PACKED` in the example above).

### 4.7 How to rotate images when old SDK has no `bmcv_image_rotate` API

Old SDK versions such as v23.09 LTS (libsophon 0.4.9) do not provide `bmcv_image_rotate`. If upgrading the SDK is not possible for now, you can:
1. Convert `bm_image` to `cv::Mat`, rotate on CPU with OpenCV `cv::rotate`/`cv::warpAffine`, then convert back to `bm_image`;
2. If `bmcv_image_transpose` is available in your SDK, combine it with flip operations to implement 90/180/270-degree rotation.

For the hardware rotation API, upgrade to an SDK version that includes `bmcv_image_rotate` (such as v24.04.01 or later); see section 1.2 for upgrade instructions.

## 5 Accuracy test related issues
### 5.1 The inference result of FP32 BModel is inconsistent with that of the original model
Under the premise that the pre and post processing is aligned with the original algorithm, the maximum error between the accuracy of FP32 BModel and the original model is usually less than 0.001, which will not affect the final prediction results. Refer to [related documentation](./FP32BModel_Precise_Alignment_EN.md) for precision alignment of the FP32BModel.

## 6 Performance test related issues
### 6.1 Part of FP32 BModel BM1684X performance is lower than BM1684
The local memory of the BM1684X is half of that of the BM1684. The model with a large number of parameters may not be able to fit, which results in a large increase in the number of accessing ddr by gdma.

### 6.2 Inference time of int8bmodel demo based on opencv-python is not faster than fp32bmodel
The input data type of int8bmodel is int8 with a scale factor that is not equal to 1. The opencv-python demo based on numpy.array as input needs to perform a multiplication operation with the scale factor inside the inference interface. On the other hand, the scale factor of the input layer of fp32bmodel is 1, and there is no need to perform multiplication with the scale factor inside the inference interface. This part of the time may offset the time saved by model inference optimization. You can add `sail.set_print_flag(1)` in the code to print the specific inference time of the interface.

If you want to use the opencv-python demo for deployment, it is recommended to keep the input and output layers of int8bmodel as floating-point calculations.

### 6.3 Can sophon-demo be used for performance testing?
It is not recommended. Sophon-demo provides a series of transplant demos for mainstream algorithms, and users can perform model algorithm transplantation and accuracy testing based on sophon-demo. However, the preprocessing/inference/post-processing of sophon-demo is serial, and even if multiple processes are opened, it is difficult to fully utilize the performance of TPU.
[sophon-stream](https://github.com/sophgo/sophon-stream) is a framework which supports concurrent processing of multiple video streams, it can fully utilize the decoding/encoding/inference capabilities that SOPHON hardware provide, so that it will achieve higher performance. We recommend you use sophon-stream to do performance stress testing.
是一套支持多路数据流并发处理的流水线框架，可以充分发挥算丰硬件的编解码能力及深度学习算法的推理能力，从而获得较高的性能。因此建议使用sophon-stream进行性能压测。

### 6.4 Performance testing results are lower than README
If the performance drops more than 10% compared to the README, you need to confirm the product model. The sophon-demo demos are all based on standard products (such as SE-16) for testing. If you are using a low-end product (such as SE5-8), performance degradation is normal. The int8 computing power of SE5-16 is 17.6 TOPS, while that of SE5-8 is 10.6 TOPS, so there may be a loss of 2/5 of the performance.

If you are also using a standard product and encounter performance degradation issues, you can report the issue to the Sophon team or create an issue on GitHub.

### 6.5 What does the performance test table do?
The performance test table provided by sophon-demo generally includes four parts: decode\preprocess\inference\postprocess. This is how algorithm deployment is mostly divided in the industry. For Sophgo AI processors, these four parts can all be concurrent because they each rely on different devices. For example, decode relies on VPU, preprocess relies on VPP, inference relies on TPU, and postprocess relies on the central processor. These components can work concurrently without being affected individually. The performance test table provided by sophon-demo lists this information and can intuitively analyze the bottlenecks of the current algorithm and the theoretical maximum number of processing times per second it can achieve.


## 7 Other questions
### 7.1 `Unkown CMake command "add_compile_definitions".` when compiling C++ programs.
This is because your cmake do not have `add_compile_definitions` function, you can change it to `add_definitions` or upgrade your cmake to 3.12 or higher.

### 7.2 Some images have data overlapped, some have no data on the frame, and some images have no frame
It is normal for there to be a small number of missed and false detections in the image and video test results. Our samples only needs to ensure that the accuracy of the transplanted model and the source model can be aligned, and the accuracy index test should prevail to judge the model effect.

### 7.3 `bm_ion_alloc failed` occured during program running.
First, check if there is any device memory leak, such as alloc a piece of device memory but do not release after its life cycle.
If you can confirm no device memory leak happened, then this issue is probably because a device memory heap being too small, use these commands to see each heap's memory usage.
```bash
#on SE5/SE7 series use:
sudo cat /sys/kernel/debug/ion/bm_vpu_heap_dump/summary
sudo cat /sys/kernel/debug/ion/bm_vpp_heap_dump/summary
sudo cat /sys/kernel/debug/ion/bm_npu_heap_dump/summary
#on SE5/SE7 series use:
sudo cat /sys/kernel/debug/ion/cvi_vpp_heap_dump/summary
sudo cat /sys/kernel/debug/ion/cvi_npu_heap_dump/summary
#such command will print
Summary:
[1] vpp heap size:4294967296 bytes, used:144646144 bytes
usage rate:4%, memory usage peak 144646144 bytes #memory usage peak is the highest usage since startup
```
if a heap's `memory usage peak` is very closed to its `heap size`, you can use this tool to manually set each heap's size: [sophon memedit tool](https://doc.sophgo.com/sdk-docs/v23.07.01/docs_latest_release/docs/SophonSDK_doc/zh/html/appendix/2_mem_edit_tools.html).

> **Note**: If the error is `bm_alloc_gmem failed` / `bm_image_alloc_dev_mem_heap_mask` / `sail.Encoder: alloc vpu-heap device mem failed` (for example `size = 0x2f7600`, which is exactly 1920×1080×1.5 bytes for a 1080P NV12 frame), the encoder failed to allocate VPU heap memory when writing the output video. Check `used`/`memory usage peak` in `bm_vpu_heap_dump` to see if other processes occupy or leak VPU memory; enlarge the VPU heap with the memory modification tool if needed, or reduce the output video resolution. Restarting the device and running only this demo also helps rule out other processes.


### 7.4 The first time a function is executed slowly (such as decoding) just after booting, restart the process and run the program again, the time is normal

It may be that the file has not been cached in memory, which is slow at first.
You can do a verification, if you don't restart it can be reproduced, it means that the program is slow to run just now, and the file has not been cached, the steps are as follows:
    
1. Execute the program after powering on, the first execution is slow, and the second execution is normal.

2. Then go to the root user to clear the cache and run the command `echo 3 > /proc/sys/vm/drop_caches`.
    
3. If the program is slow to run again, it can be determined that it is caused by cache.

### 7.5 `scripts/download.sh` failed

May be caused by:

1. The network environment is not good or there is a firewall.

2. If the dfss installation fails on a non-ubuntu system, an error like `ERROR: Failed building wheel for cff` may be printed in the middle, which is due to the lack of libffi-devel dependency, which can be installed with the following command:

    ```bash
    sudo yum install libffi-devel
    #then re-execute script/download.sh
    ```
3. If `No available server found` appears or download speed is very slow, upgrade dfss and retry:
   ```bash
   pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
   python3 -m dfss --probe
   ```
   Also make sure the network/firewall allows sftp port 32022. For large files, `aria2c` can be used for multi-threaded sftp download (use the `sftp://...` address shown in the dfss log).
    
### 7.6 pip install pycocotools failed，error contains `RequiredDependencyException: jpeg`

This problem may occurs on Risc-V arch marchine, like SG2042, it can be solved by:
```bash
sudo dnf install libjpeg-turbo-devel #fedora
sudo apt install libjpeg-dev #ubuntu
```

### 7.7 Error occurs when the number of decoding channels exceeds a certain number, but the device memory is not full

It is likely that the problem of insufficient number of fds is solved, use `ulimit -n 65536` to solve it, if it is still not enough, you can adjust it to a larger one, note that `ulimit -n` only takes effect in the current terminal.

### 7.8 `bm_get_vpu_instant_usage` returns abnormal values / does not work

On SoC devices with some libsophon versions (such as 0.5.3), `bm_get_vpu_instant_usage` returns `BM_SUCCESS` but does not fill the output correctly, and the returned value changes randomly; `bm_get_vpp_instant_usage` and `bm_get_jpu_core_usage` have similar behavior. Currently, check VPU usage via system nodes:
- SE7/SM7 (BM1684X SoC): `cat /proc/vpuinfo`, where `vdec coreid 0/1` are decoder cores and `venc coreid 2` is the encoder core;
- SE9: `cat /proc/soph/vpuinfo`;
- PCIe mode: use `bm-smi`.

### 7.9 SuperGlue/SuperPoint outputs NaN or fails to match with non-360x640 input or FP16

1. **FP16 NaN/huge values**: The normalization layers before SuperPoint output (`ReduceL2`/`ReduceSum`/`Pow`/`Clip`/`Expand`/`descriptors_Div`) easily overflow in FP16. When using `superpoint_fp16_qtable`, make sure the layer names in qtable match the MLIR layer names generated from the current ONNX. For example, the 512x512 ONNX may produce `/ReduceL2_output_0_ReduceL2`; add that layer (and `descriptors_Div` etc.) to qtable as F32 and recompile. Verify with `model_deploy.py --test_input/--test_reference` or compare ONNX outputs on device.
2. **Changing SuperPoint/SuperGlue input resolution**: Update the SuperPoint export input size, `[height, width]` in `normalize_keypoints_onnx` of the SuperGlue export script, and the input size in C++/Python pre/post-processing together. Changing only `--input_shapes` in `model_transform.py` is not enough. Verify the exported ONNX has no NaN and matches correctly with ONNX Runtime before compiling the bmodel.
3. **`--compare_all` fails on GatherElements/Where layers**: SuperGlue outputs include argmax/topk indices; tiny FP16 vs FP32 differences can change the selected indices, which are precision-sensitive. Relax `--tolerance` or exclude those index outputs.
