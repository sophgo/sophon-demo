# Qwen3.5

## 目录
- [Qwen3.5](#qwen35)
  - [目录](#目录)
  - [1. 简介](#1-简介)
  - [2. 特性](#2-特性)
  - [3. 运行环境准备](#3-运行环境准备)
  - [4. 准备模型](#4-准备模型)
    - [4.1 使用提供的模型](#41-使用提供的模型)
    - [4.2 自行编译BModel模型](#42-自行编译bmodel模型)
  - [5. 例程测试](#5-例程测试)
  - [6. 程序性能测试](#6-程序性能测试)

## 1. 简介
Qwen3.5 是阿里巴巴推出的新一代多模态大语言模型（Multimodal Large Language Model, MLLM），属于通义千问（Qwen）系列的最新成员。支持图像、文本、视频等多种输入模态，具备跨模态理解、推理、生成能力。适用于图像描述、视觉问答（VQA）、文档分析、多模态交互等任务。相比前代模型，在推理速度、准确性、多语言支持等方面均有显著提升。Qwen3.5仓库可见[Qwen3.5](https://www.modelscope.cn/collections/Qwen/Qwen35)。

本例程对Qwen3.5进行移植，使其可在Sophon BM1684X、CV84X6以及BM1688芯片上运行。在1684X PCIE模式下，该例程支持在V24.04.01(libsophon_0.5.1)及以上的SDK上运行。在1684X SoC设备（如SE7、SM7、Airbox等），支持在V24.04.01(libsophon_0.5.1)SDK上运行；在84X6 SoC设备（如SE13-64），已在libsophon-0.4.13、sophon-sail 3.11.0环境下测试通过；以及在16G版本的1688设备（例如SE9-16）上，支持在V2.2以上的SDK上运行。在SoC上运行需要额外进行环境配置，请参照[运行环境准备](#3-运行环境准备)完成环境部署。

## 2. 特性

* 支持BM1684X、CV84X6和BM1688(x86 PCIe、SoC)
* 支持INT4模型编译和推理
* 支持基于SAIL推理的Python例程
* 支持连续对话
* 支持单一图片、视频输入
* 支持纯文本对话
* 支持图像Resize
* 支持视频抽帧
* 支持动态模型
* 支持历史上下文（仅`use_history_kv`的bmodel，详见[自行编译BModel模型](#42-自行编译bmodel模型)）
* 提供 Web UI 例程（浏览器对话、流式输出、图片/视频上传、停止生成，见[Python例程](./python/README.md) 2.4 节）

## 3. 运行环境准备

在PCIe上无需修改内存，以下为soc模式相关：
对于1684X系列设备（如SE7/SM7），都可以通过这种方式完成环境准备，使其满足Qwen3.5运行条件。首先，确保使用V24.04.01 SDK以上的版本，可以通过bm_version命令检查SDK版本，如需要升级，可从sophgo.com获取最新版本的SDK，刷机包位于sophon-img-xxx/sdcard.tgz中，参考对应的产品手册进行刷机。

确保SDK版本后，在1684x SoC环境上，参考如下命令修改设备内存。

```bash
cd /data/
mkdir memedit && cd memedit
wget -nd https://github.com/sophgo/sophon-tools/releases/download/v24.09.21/memory_edit_v2.10.tar.xz
tar xvf memory_edit_v2.10.tar.xz
cd memory_edit
./memory_edit.sh -p #这个命令会打印当前的内存布局信息
./memory_edit.sh -c -npu 7615 -vpu 2048 -vpp 2048 #如果是在1688平台上请修改为：./memory_edit.sh -c -npu 10240 -vpu 0 -vpp 3072
sudo cp output/emmcboot.itb /boot/emmcboot.itb && sync #如果是在1688平台上请修改为：sudo cp output/boot.itb /boot/boot.itb && sync
sudo reboot
```

> **注意：**
> 1. tpu总内存为npu/vpu/vpp三者之和。
> 2. 更多教程请参考[SoC内存修改工具](https://doc.sophgo.com/sdk-docs/v24.04.01/docs_latest_release/docs/SophonSDK_doc/zh/html/appendix/2_mem_edit_tools.html#)

## 4. 准备模型

该模型目前支持在1684X、84X6以及1688上运行，已提供编译好的bmodel。其中编译好的BModel上下文长度为2k，若需要自行编译其他上下文长度模型，需要参考[4.2 自行编译BModel模型](#42-自行编译bmodel模型)

### 4.1 使用提供的模型

​本例程在`scripts`目录下提供了相关模型和数据的下载脚本
```bash
└── scripts
    └──download_bmodel.sh                                        # 通过该脚本下载Qwen3.5的BModel
```

> **注意：**
> 1. 下载BModel之前，应该保证存储空间大于10G (bmodel文件大小，35B模型较大)
> 2. Qwen3.6-35B-A3B 128k模型（约20GB）加载时占用NPU内存约25GB（sophon-sail例程实测峰值24.7GB），请确认设备的NPU内存足够

> 3. CV84X6的20261217版本模型由新版TPU-MLIR whl编译，内置的固件包含多进程并行支持（按任务分配固件消息ID窗口和L2 SRAM分区，已在0.8B模型上实测多进程同时运行），多个进程可以同时运行；进程不绑定TPU核运行时需要配套的新版bmtpu驱动，旧版驱动下请将各进程绑定到不同的TPU核。
```bash
# 安装unzip，若已安装请跳过，非ubuntu系统视情况使用yum或其他方式安装
sudo apt install unzip
chmod -R +x scripts/
./scripts/download_bmodel.sh all # 提供了all|bm1684x_2b|bm1684x_4b|bm1684x_9b|bm1688|cv84x6_08b|cv84x6_2b|cv84x6_4b|cv84x6_9b|cv84x6_35b|cv84x6_35b_3.6|cv84x6_35b_3.6_128k模型的下载
```

执行下载脚本，将所有的模型都下载后，目录结构如下：

```bash
├── models
|   ├── BM1684X
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260415_111517.bmodel
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1684x_1dev_history_dynamic_20260722_164018.bmodel  # 支持历史上下文，上下文长度为8k
|   |   ├── qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_144422.bmodel
|   |   └── qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_150658.bmodel  
|   ├── CV84X6
|   |   ├── qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_105051.bmodel  # 20261217更新，支持多进程并行
|   |   ├── qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_105227.bmodel  # 20261217更新，支持多进程并行
|   |   ├── qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_3core_dynamic_20261217_105502.bmodel
|   |   ├── qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_105618.bmodel
|   |   ├── qwen3.5-0.8b-int4-autoround_w4bf16_seq8192_cv84x6_4core_history_dynamic_20261217_110033.bmodel  # 支持历史上下文，上下文长度为8k
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_110221.bmodel
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_110514.bmodel
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_3core_dynamic_20261217_110900.bmodel
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_111210.bmodel
|   |   ├── qwen3.5-2b-int4-autoround_w4bf16_seq8192_cv84x6_4core_history_dynamic_20261217_111439.bmodel  # 支持历史上下文，上下文长度为8k
|   |   ├── qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_102849.bmodel
|   |   ├── qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_103355.bmodel  # 20261217更新
|   |   ├── qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_103745.bmodel  # 20261217更新
|   |   ├── qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_104451.bmodel  # 支持历史上下文
|   |   ├── qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_111940.bmodel
|   |   ├── qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_112912.bmodel
|   |   ├── qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_114439.bmodel
|   |   ├── qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_120005.bmodel  # 支持历史上下文
|   |   ├── qwen3.5-35b-a3b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_121701.bmodel
|   |   ├── qwen3.5-35b-a3b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_125337.bmodel  # 支持历史上下文，MoE(256专家/8活跃)
|   |   ├── qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_134152.bmodel  # Qwen3.6-35B-A3B，int4-mixed AutoRound
|   |   ├── qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_164000.bmodel  # 支持历史上下文
|   |   └── qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq131072_cv84x6_4core_history_dynamic_20261211_144754.bmodel  # 支持历史上下文，上下文长度为128k，通过`./scripts/download_bmodel.sh cv84x6_35b_3.6_128k`下载
|   └── BM1688
|       ├── qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260415_212627.bmodel
|       ├── qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1688_2core_history_dynamic_20260722_160000.bmodel  # 支持历史上下文，上下文长度为8k
|       └── qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260416_145112.bmodel
└── datasets # 测试图片和视频
```

### 4.2 自行编译BModel模型

Qwen3.5模型编译需要依赖[transformers官方仓库](https://github.com/huggingface/transformers)和[TPU-MLIR工具包](https://github.com/sophgo/tpu-mlir)，目前只支持在x86主机进行模型编译。  

> **注意:**
> 
> 1.编译模型需要保证CPU运行内存至少15G以上，编译的bmodel模型需要存储空间30G以上，请确保有足够的内存和磁盘空间完成此操作。  
> 2.由于transformers版本要求，需要Python版本大于等于3.10.0。使用TPU-MLIR工具链提供的docker环境可满足此要求。
> 3.推荐源模型使用Huggingface上的AWQ量化版本，编译成bmodel的过程基本没有精度损失。

- 模型编译前需要安装最新版本TPU-MLIR，具体可参考[TPU-MLIR环境搭建](../../docs/Environment_Install_Guide.md#1-tpu-mlir环境搭建)创建并进入docker环境。

- 进入docker环境后需要安装TPU-MLIR。本例程提供一个whl包（v1.30.beta.0-98-g78fcbf76a-20261216，基于TPU-MLIR master，含CV84X6多核bmodel编译支持及CV84X6多核dynamic算子分发修复），供下载安装：
```bash
pip3 install dfss -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade
python3 -m dfss --url=open@sophgo.com:/sophon-demo/common/tpu-mlir/cv84x6/tpu_mlir-1.30b0.post20261216-py3-none-any.whl
pip install tpu_mlir-1.30b0.post20261216-py3-none-any.whl
```
> **注意：**
> 1. 该whl基于TPU-MLIR master（78fcbf76a）并带有CV84X6多核dynamic算子分发的修复；TPU-MLIR master在2026-11-16之后、带此修复之前的版本，编译出的CV84X6多核模型在prefill阶段会卡死。
> 2. 此whl不再强制动态编译，编译时需要加`--dynamic`参数（下方命令均已带上）。
> 3. CV84X6平台编译时`-c`参数使用`cv84x6`。

- 安装依赖
```bash
pip3 install qwen-vl-utils accelerate torch==2.6.0 transformers==5.7.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
``` 

- 从ModelScope或Huggingface下载`Qwen3.5-2B-Instruct`

(比较大，会花费较长时间)

``` shell
# 下载2B模型 (推荐使用AWQ量化版本)
git clone https://huggingface.co/Intel/Qwen3.5-2B-int4-AutoRound

# 如果想用4B模型
git clone https://huggingface.co/Intel/Qwen3.5-4B-int4-AutoRound

# 如果想用9B模型
git clone https://huggingface.co/Intel/Qwen3.5-9B-int4-AutoRound

# 如果想用0.8B模型
git clone https://huggingface.co/Intel/Qwen3.5-0.8B-int4-AutoRound
```

- 编译模型生成bmodel

``` shell
# 如果有提示transformers/torch版本问题，pip3 install transformers torchvision -U
# 这里max_input_length指定最大输入长度，如果不指定则为-s指定的长度
llm_convert.py -m /workspace/Qwen3.5-2B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c bm1684x --out_dir qwen3.5_2b --max_pixels 768,768 --dynamic
``` 

编译84X6平台的模型时，将`-c`参数改为`cv84x6`即可（默认使用4个TPU核编译，即4core模型）：
``` shell
llm_convert.py -m /workspace/Qwen3.5-2B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c cv84x6 --out_dir qwen3.5_2b --max_pixels 768,768 --dynamic
``` 

若需要只使用单个TPU核的单核模型，可加上`--num_core 1`参数：
``` shell
llm_convert.py -m /workspace/Qwen3.5-2B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c cv84x6 --num_core 1 --out_dir qwen3.5_2b --max_pixels 768,768 --dynamic
``` 

若需要2核/3核模型，将`--num_core`改为`2`或`3`即可（0.8B/2B支持1~4核；4B/9B目前支持1/2/4核，`--num_core 3`编译存在已知问题暂不可用）：
``` shell
llm_convert.py -m /workspace/Qwen3.5-2B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c cv84x6 --num_core 2 --out_dir qwen3.5_2b --max_pixels 768,768 --dynamic
``` 

默认情况下，模型不支持历史上下文；--use_history_kv参数是必需的；使用--chunk_length指定每次预填充处理的最大长度；如果未指定，则默认为seq_length的1/4。当实际输入超过该值时，将执行多次预填充运行；历史KV长度固定为seq_length。
``` shell
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-4B-int4-AutoRound -s 8192 -c bm1684x --out_dir qwen3.5_kv --use_history_kv --chunk_length 1024 --dynamic
```

- **编译0.8B模型**（Qwen3.5-0.8B，混合线性注意力架构：每4层中3层linear_attention + 1层full_attention，需transformers≥5.3.0）

``` shell
# 编译4core模型
llm_convert.py -m /workspace/Qwen3.5-0.8B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c cv84x6 --out_dir qwen3.5_0.8b --max_pixels 768,768 --dynamic

# 编译单核模型
llm_convert.py -m /workspace/Qwen3.5-0.8B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c cv84x6 --num_core 1 --out_dir qwen3.5_0.8b --max_pixels 768,768 --dynamic

# 编译2核/3核模型（将 --num_core 改为 2 或 3）
llm_convert.py -m /workspace/Qwen3.5-0.8B-int4-AutoRound --max_input_length 1024 -s 2048 --quantize w4bf16 -c cv84x6 --num_core 2 --out_dir qwen3.5_0.8b --max_pixels 768,768 --dynamic

# 编译支持历史上下文的模型（seq8192）
llm_convert.py -m /workspace/Qwen3.5-0.8B-int4-AutoRound -s 8192 --quantize w4bf16 -c cv84x6 --out_dir qwen3.5_0.8b_kv --use_history_kv --chunk_length 1024 --max_pixels 768,768 --dynamic
```

- **编译35B MoE模型**（Qwen3.5-35B-A3B，MoE架构，256专家/8活跃，约3B激活参数，INT4 AutoRound量化）

``` shell
# 下载35B MoE模型 (约18GB，INT4量化)
git clone https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound

# 编译base模型（默认4core）
llm_convert.py -m /workspace/Qwen3.5-35B-A3B-int4-AutoRound -s 2048 --quantize w4bf16 -c cv84x6 --out_dir qwen3.5_35b --max_pixels 768,768 --dynamic

# 编译history模型（支持多轮对话）
llm_convert.py -m /workspace/Qwen3.5-35B-A3B-int4-AutoRound -s 2048 --quantize w4bf16 -c cv84x6 --out_dir qwen3.5_35b_kv --max_pixels 768,768 --use_history_kv --dynamic
```

> **注意：**
> 1. 35B模型使用MoE架构，llm_convert.py已支持`qwen3_5_moe`模型类型，无需额外参数；
> 2. 编译35B模型需要较大内存（建议32GB以上）和磁盘空间（临时文件可能达数十GB），编译时间也较长；
> 3. CV84X6平台`-c`参数使用`cv84x6`；
> 4. 35B模型运行在Python端无需任何代码改动，`qwen3_5.py`自动适配模型层数和hidden_size。
编译完成后，在指定目录`qwen3.5_2b`生成`qwen3.5-xxx.bmodel`和`config`

- **编译Qwen3.6-35B-A3B模型**（Qwen3.6-35B-A3B，与3.5同架构`Qwen3_5MoeForConditionalGeneration`，新增MTP投机解码层，编译时MTP层自动跳过，按标准自回归推理编译；源模型为int4-mixed AutoRound量化，部分mlp.gate/shared_expert/attn权重保留fp16）

``` shell
# 下载Qwen3.6-35B-A3B模型 (约20GB，int4-mixed量化)
git clone https://huggingface.co/Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound

# 编译base模型（默认4core）
llm_convert.py -m /workspace/Qwen3.6-35B-A3B-int4-mixed-AutoRound -s 2048 --quantize w4bf16 -c cv84x6 --out_dir qwen3.6_35b --max_pixels 768,768 --dynamic

# 编译history模型（支持多轮对话）
llm_convert.py -m /workspace/Qwen3.6-35B-A3B-int4-mixed-AutoRound -s 2048 --quantize w4bf16 -c cv84x6 --out_dir qwen3.6_35b_kv --max_pixels 768,768 --use_history_kv --dynamic

# 编译128k长上下文history模型（支持多轮对话，每次预填充最长2048个token；`cv84x6_35b_3.6_128k`对应的模型）
llm_convert.py -m /workspace/Qwen3.6-35B-A3B-int4-mixed-AutoRound -s 131072 --quantize w4bf16 -c cv84x6 --use_history_kv --chunk_length 2048 --out_dir qwen3.6_35b_128k_kv --max_pixels 768,768 --dynamic
```

> **注意：**
> 1. Qwen3.6-35B-A3B的`model_type`仍为`qwen3_5_moe`，与3.5共用`Qwen3_5Converter`，llm_convert自动识别；
> 2. 3.6新增的MTP（Multi-Token Prediction）投机解码层在编译时会被Converter自动跳过，产出标准自回归bmodel，`qwen3_5.py`无需改动即可运行；
> 3. int4-mixed量化版本体积（约20GB）大于纯int4（约18GB），因部分关键层（gate/shared_expert/部分attn）保留fp16。


## 5. 例程测试

- [Python例程](./python/README.md)

## 6. 程序性能测试

输入`../datasets/images/test.jpg`测试图片，测试问题为："请描述图片中的内容"，测试命令如下:

```bash
cd python
python3 qwen3_5.py -m ../models/BM1684X/qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260415_111517.bmodel -c config/ -d 0
```

|    测试平台   |               测试模型                                          | first token latency(s) | token per second(tokens/s) |
| -----------  | ---------------------------------------------------------------| ---------------------   | -----------------------  |
|    SE7-32    | qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260415_111517.bmodel  |         0.528           |        23.91           |
|    SE7-32    | qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_144422.bmodel  |        0.849          |        13.17           |
|    SE7-32    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_150658.bmodel  |          1.189       |           8.20         |
|    SE9-16    | qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260415_212627.bmodel  |        1.799           |        11.860           |
|    SE9-16    | qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260416_145112.bmodel  |        2.882          |        6.299           |
|    SE13-64    | qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_105051.bmodel  |         1.541           |        40.00           |
|    SE13-64    | qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_105227.bmodel  |         1.015           |        55.73           |
|    SE13-64    | qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_3core_dynamic_20261217_105502.bmodel  |         0.910           |        59.41           |
|    SE13-64    | qwen3.5-0.8b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_105618.bmodel  |         0.747           |        58.85           |
|    SE13-64    | qwen3.5-0.8b-int4-autoround_w4bf16_seq8192_cv84x6_4core_history_dynamic_20261217_110033.bmodel  |         0.586           |        55.90           |
|    SE13-64    | qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_110221.bmodel  |         2.203           |        22.92           |
|    SE13-64    | qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_102849.bmodel  |         3.909           |        13.08           |
|    SE13-64    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_1core_dynamic_20261217_111940.bmodel  |         5.050           |        7.81           |
|    SE13-64    | qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_110514.bmodel  |         1.451           |        34.68           |
|    SE13-64    | qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_3core_dynamic_20261217_110900.bmodel  |         1.271           |        39.50           |
|    SE13-64    | qwen3.5-2b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_111210.bmodel  |         1.081           |        38.94           |
|    SE13-64    | qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_103355.bmodel  |         2.540           |        20.68           |
|    SE13-64    | qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_103745.bmodel  |         1.775           |        23.86           |
|    SE13-64    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_2core_dynamic_20261217_112912.bmodel  |         3.104           |        12.81           |
|    SE13-64    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_114439.bmodel  |         2.120           |        15.08           |
|    SE13-64    | qwen3.5-2b-int4-autoround_w4bf16_seq8192_cv84x6_4core_history_dynamic_20261217_111439.bmodel  |         0.854           |        37.75           |
|    SE13-64    | qwen3.5-4b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_104451.bmodel  |         1.341           |        23.72           |
|    SE13-64    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_120005.bmodel  |         1.473           |        15.06           |
|    SE13-64    | qwen3.5-35b-a3b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_121701.bmodel  |         2.715           |        23.87           |
|    SE13-64    | qwen3.5-35b-a3b-int4-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_125337.bmodel  |         2.354           |        23.73           |
|    SE13-64    | qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_134152.bmodel  |         2.639           |        24.79           |
|    SE13-64    | qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_164000.bmodel  |         2.296           |        24.67           |
|    SE13-64    | qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq131072_cv84x6_4core_history_dynamic_20261211_144754.bmodel  |        2.261           |        14.46           |

> **测试说明**：  
> 1. 性能测试结果具有一定的波动性，且与输入也有关；
> 2. SE7-32的主控处理器为8核 ARM A53 42320 DMIPS @2.3GHz，PCIe上的性能由于处理器的不同可能存在较大差异；
> 3. 图片或者视频尺寸越大，一般精度越高，直到达到一定尺寸，较大输入需要上下文较长的模型；
> 4. SE13-64的TPU有4个核，文件名含`1dev`/`1core`的bmodel为单核编译，含`2core`/`3core`/`4core`的为对应核数编译；相同模型下多核bmodel的首token延迟和吞吐均明显优于单核bmodel（0.8B/2B提供1~4核，4B/9B提供1/2/4核）；
> 5. CV84X6（SE13-64）测试时TPU时钟频率为1GHz。
> 6. SE13-64的20261217版本模型为python例程单进程串行运行20轮的均值（输入test.jpg，问题"请描述图片中的内容"；history模型每轮前清空历史，计全新预填充），20轮全部通过无报错。

## 7. 固定文本前缀缓存测试

针对**文字固定、图片变化**的场景（如对同一批图片反复提问同一个问题），提供[固定文本前缀缓存例程](./python/qwen3_5_prefix_cache.py)：提问的文本部分只预填充一次，其 FA 层 KV cache 与线性层 conv/recurrent state 被快照下来；之后每张图片仅需执行视觉塔和图片 token + 尾部文本的预填充，固定文本越长首个 token 延迟下降越明显。

使用前需用 `--use_history_kv` 编译的 bmodel（含 `block_kv_<i>` 子图，见第 4.2 节），并按第 3 节准备 `config` 目录。测试命令如下：

```bash
cd python
python3 qwen3_5_prefix_cache.py -m ../models/BM1684X/qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_history_dynamic_xxx.bmodel -c config/ --question "请描述图片中的内容" --images a.jpg b.jpg c.jpg
```

使用 `../datasets/images/test.jpg` 测试图片、`max_tokens=50`，缓存命中后的 FTL/TPS 统计口径与上表一致（不含前缀预填充的一次性开销），在 SE7-32 上测试结果如下（图片占 300 token，"固定文本长度"为提示词中文字部分的 token 数）：

|    测试平台   |               测试模型                                          | 固定文本长度(token) | 首token延迟-无缓存(s) | 首token延迟-前缀缓存(s) | FTL降幅 | 吞吐量(tokens/s) |
| -----------  | ---------------------------------------------------------------| ------------------ | --------------------- | ---------------------- | ------- | ----------------- |
|    SE7-32    | qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1684x_1dev_history_dynamic_20260722_164018.bmodel  |        9           |         0.507           |        0.490           |   -3.4% |       24.53       |
|    SE7-32    | qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1684x_1dev_history_dynamic_20260722_164018.bmodel  |        170          |         0.628           |        0.491           |   -21.8% |       24.51       |
|    SE7-32    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_history_dynamic_20260909_145930.bmodel  |        9           |         1.164           |        1.034           |   -11.2% |       8.99        |
|    SE7-32    | qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_history_dynamic_20260909_145930.bmodel  |        170          |         1.460           |        1.036           |   -29.0% |       8.99        |

> **测试说明**：  
> 1. 无缓存列使用 `qwen3_5.py` 对同一图片完整预填充的 FTL（多次取中位数），前缀缓存列为快照恢复后各图片调用的 FTL（不含首次前缀预填充，约 0.1~0.6 s 一次性开销）；
> 2. 前缀缓存收益随固定文本占比增大而增大：固定文本 170 token（约 288 字的固定提问）时，9B 模型 FTL 从 1.460 s 降至 1.036 s；
> 3. 吞吐量（decode 速度）不受前缀缓存影响，与无缓存一致。