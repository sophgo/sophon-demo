# WeVisOne-VL Python 例程

`inference.py` 通过 C++17 BMRT 绑定执行 CV84X6 / BM1684X / BM1688 / CV186X 上的 BModel。以下命令从例程根目录运行。各平台模型下载与 `--backbone` / `--decoder` / `--config` 的对应关系见[主 README 第 3 节](../README.md#31-使用提供的模型)。

## 1. 环境准备

板端需要 AArch64 Linux、Python 3（含开发头文件和 venv）、系统 NumPy、pip、g++ 和同版的 libsophon 运行库及开发包。各平台实测环境（NPU/VPP 堆容量与系统内存取自设备树 `ion_npu_mem`/`ion_vpp_mem` 的 `reg` 与 `/proc/meminfo`，并可用 `bm-smi` 核对）：

| 平台 | 实测环境 | NPU / VPP 堆与系统内存 | 说明 |
| --- | --- | --- | --- |
| CV84X6 (SE13-64) | Python 3.10.12、libsophon 0.4.16 | NPU 堆 24,320 MB | |
| BM1684X (SE7) | Python 3.8.10、libsophon 0.5.3、SDK 26.03.01 | NPU 堆 3,950 MB、VPP 堆 1,024 MB、系统内存 7.1 GiB | Python 3.8 需安装 `tokenizers==0.20.3`、`pybind11==2.11.1`（见下文） |
| BM1688 (SE9-16) | Python 3.10.12、libsophon 0.4.14、SDK 2.2 | NPU 堆 4,096 MB、VPP 堆 4,092 MB、系统内存 7.4 GiB | 另有 16G DDR 变体：NPU 堆 1,536 MB、VPP 堆 4,092 MB、系统内存 2.0 GiB，4B/2B 均可运行（无需 `--sequential`） |
| CV186X (SE9-8) | Python 3.10.12、libsophon 0.4.14、SDK 2.2 | NPU 堆 768 MB、VPP 堆 1,536 MB、系统内存 1.3 GiB | 仅支持 2B；需 `--sequential`（见下文） |

缺少 `sophon-soc-libsophon` / `sophon-soc-libsophon-dev` 时向设备供应商或算能技术支持申请匹配板型的 SoC SDK，安装其中的 ARM64 deb 包。绑定默认从 `/opt/sophon/libsophon-current` 查找头文件和库。[算能开发者资料中心](https://developer.sophgo.com/site/index/material/all/all.html)

在宿主按[模型准备](../README.md#31-使用提供的模型)完成下载。以下用下载阶段的 venv 准备板端离线 wheel，将例程传至板端。将 `wevis-board` 换成自己的 SSH 别名。

```bash
# Python 3.10 板端（CV84X6 / BM1688 / CV186X）
.venv-dfss/bin/python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_aarch64 \
  --implementation cp --python-version 310 --abi cp310 --abi abi3 --abi none \
  -r python/requirements.txt -d wheels
ssh wevis-board 'mkdir -p ~/WeVisOne-VL'
(set -o pipefail; tar -cf - cpp scripts python models datasets tests wheels | ssh wevis-board 'tar -xf - -C ~/WeVisOne-VL')
```

> **SE7 (BM1684X) 说明：** 板端 Python 为 3.8，`python/requirements.txt` 中的 `tokenizers==0.22.2`、`Pillow==11.3.0`、`pybind11==3.1.0` 与 `MarkupSafe==3.0.2` 均要求 Python ≥ 3.9，无法直接安装。SE7 请单独下载 `tokenizers==0.20.3` 的 cp38 轮子（`--python-version 38 --abi cp38`）和 `pybind11==2.11.1`（`--python-version 38 --abi none`），直接使用系统自带的 Pillow（实测 10.4.0）与 MarkupSafe（2.1.5），其余包（Jinja2、NumPy）板端已有。`soc_build` 需要 pybind11 头文件（或通过 `PYBIND11_INCLUDE` 指定）；若使用预编译的 `python/wevis_bmrt*.so` 可跳过 `soc_build`。

登录板端并安装依赖。venv 复用系统 pip 和 NumPy，其余包的版本见 [requirements.txt](requirements.txt)。

```bash
cd ~/WeVisOne-VL
python3 -m venv --without-pip --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-index --find-links wheels --no-deps -r python/requirements.txt
# SE7 (Python 3.8) 改用：python -m pip install --no-index --find-links wheels --no-deps tokenizers==0.20.3 pybind11==2.11.1
./scripts/auto_test.sh -m soc_build -t CV84X6     # 按板型替换 -t：CV84X6|BM1684X|BM1688|CV186X
sha256sum -c --ignore-missing scripts/bmodels.sha256
```

## 2. 单图推理

重新登录后，进入部署目录即可运行。模型和配置均相对例程源码定位。为不同任务或输入选择独立的输出目录。以下按平台给出命令：

```bash
# CV84X6 4B（默认模型路径）
cd ~/WeVisOne-VL
.venv/bin/python python/inference.py --task referring --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/referring
.venv/bin/python python/inference.py --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting

# BM1684X 4B（解码器为 BF16）
.venv/bin/python python/inference.py \
  --backbone models/BM1684X/weights_w4bf16_seq256_bm1684x_1dev_static_20261217_154813.bmodel \
  --decoder  models/BM1684X/wevisone_vl_4b_mask_bf16_bm1684x.bmodel \
  --config python/config --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting

# BM1688 4B
.venv/bin/python python/inference.py \
  --backbone models/BM1688/weights_w4bf16_seq256_bm1688_2core_static_20261217_155605.bmodel \
  --decoder  models/BM1688/wevisone_vl_4b_mask_f16_bm1688.bmodel \
  --config python/config --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting

# BM1688 2B（必须用 config_2b）
.venv/bin/python python/inference.py \
  --backbone models/BM1688/weights_2b_w4bf16_seq256_bm1688_2core_static_20261217_202646.bmodel \
  --decoder  models/BM1688/wevisone_vl_2b_mask_f16_bm1688.bmodel \
  --config python/config_2b --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting

# CV186X 2B（主干与解码器顺序加载）
.venv/bin/python python/inference.py --sequential \
  --backbone models/CV186X/weights_2b_w4bf16_seq256_cv186x_1core_static_20261217_204648.bmodel \
  --decoder  models/CV186X/wevisone_vl_2b_mask_f16_cv186x.bmodel \
  --config python/config_2b --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting
```

- **2B**：模型 `config.json` 中 `hidden_size=2048`，与 4B（2560）不同，必须 `--config python/config_2b`。2B 的 `-g 64` 量化版本在 matting 中不会输出 `<OBJ>`，发布版本使用 `-g 32`。
- **2B 的 `--embedding_disk`**：CV186X 的 2B 主干不包含 `embedding` 网络，`config_2b/embedding.bin`（词表 BF16 表）由 CPU 侧查表；代码根据 bmodel 是否含 `embedding` 网络自动切换，无需额外参数。
- **`--sequential`**：CV186X 的 NPU 堆只有 768 MB，主干（约 797 MB）与解码器（约 624 MB）无法同时加载，指定后先释放主干再加载解码器（每次推理重新加载主干，单图约 30 s）。

`result.json` 含原始回答、词元、归一化框 `[x1,y1,x2,y2]` 及逐次耗时。固定示例的板端框：CV84X6 4B 为 `[0.148, 0.42, 0.664, 0.998]`，BM1684X 4B 为 `[0.148, 0.42, 0.664, 0.998]`（抠图为 `[0.148, 0.419, 0.664, 0.998]`），BM1688 4B 为 `[0.148, 0.42, 0.665, 0.998]`，BM1688 2B 为 `[0.15, 0.418, 0.667, 0.998]`，CV186X 2B 为 `[0.15, 0.419, 0.667, 0.998]`。抠图按实例从 0 编号，每个实例输出与原图等大的 `alpha-N.npy`（浮点 0–1）和 `alpha-N.png`（灰度 0–255）。

| 参数 | 用法 |
| --- | --- |
| `--image`、`--query` | 必填。输入图像路径及目标描述。视觉输入转成 RGB 并缩放至 256 × 256。 |
| `--task`、`--output` | 必填。`referring` 或 `matting`，以及输出目录。 |
| `--backbone`、`--decoder` | 主干和像素解码器路径。默认指向 `models/CV84X6/` 的 4B 模型；其他平台请显式指定（见上）。 |
| `--config`、`--device` | 默认使用 `python/config/` 和设备 0；2B 请传 `python/config_2b`。 |
| `--sequential` | 先释放主干再加载解码器（CV186X 必需）。 |
| `--max-tokens` | 最多新生成 64 个 token（默认），总长度受 256 token 上下文限制。 |
| `--warmup`、`--repeat` | 预热次数和计时次数，默认分别为 0、1。 |

## 3. 运行两项测试

在新的板端 shell 执行以下命令。脚本对每项任务预热 1 次、计时 3 次，写入 `board-results/referring/` 和 `board-results/matting/`。

```bash
cd ~/WeVisOne-VL
source .venv/bin/activate
./scripts/auto_test.sh -m soc_test -t BM1688 -n 2b -d 0
```

| 参数 | 说明 |
| --- | --- |
| `-t TARGET` | `CV84X6`（或 `BM1684X2`）/ `BM1684X` / `BM1688` / `CV186X`（或 `CV186AH`） |
| `-n MODEL` | `4b` / `2b`；缺省 `auto`：CV186X 用 `2b`，其余用 `4b` |
| `-s SOCSDK` | libsophon 根目录（默认 `/opt/sophon/libsophon-current`） |
| `-d TPUID` | TPU 设备号（默认 0） |

在宿主[生成官方 FP32 参考](../docs/evaluation.md#生成官方-fp32-参考)后，可[对比板端输出](../docs/evaluation.md#对比板端输出)。
