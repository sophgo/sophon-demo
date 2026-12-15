# WeVisOne-VL-4B Python 例程

`inference.py` 通过 C++17 BMRT 绑定执行 CV84X6 上的 BModel。以下命令从例程根目录运行。

## 1. 环境准备

板端需要 AArch64 Linux、Python 3.10（含开发头文件和 venv）、系统 NumPy 1.21.5、pip、g++ 和同版的 libsophon 运行库及开发包。实测设备出厂环境提供 `sophon-soc-libsophon` 与 `sophon-soc-libsophon-dev` 0.4.16。缺少时向设备供应商或算能技术支持申请匹配板型的 CV84X6 SoC SDK，安装其中的这两个 ARM64 deb 包。绑定默认从 `/opt/sophon/libsophon-current` 查找头文件和库。[算能 CV84X6 产品页](https://www.sophgo.com/sophon-u/product/introduce/CV84X6.html?locale=zh_CN) · [SDK 资料中心](https://developer.sophgo.com/site/index/material/all/all.html)

在宿主按[模型准备](../README.md#31-使用提供的模型)完成下载。以下用下载阶段的 venv 准备板端离线 wheel，将例程传至板端。将 `wevis-board` 换成自己的 SSH 别名。

```bash
.venv-dfss/bin/python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_aarch64 \
  --implementation cp --python-version 310 --abi cp310 --abi abi3 --abi none \
  -r python/requirements.txt -d wheels
ssh wevis-board 'mkdir -p ~/WeVisOne-VL-4B'
(set -o pipefail; tar -cf - cpp scripts python models datasets tests wheels | ssh wevis-board 'tar -xf - -C ~/WeVisOne-VL-4B')
```

登录板端并安装依赖。venv 复用系统 pip 和 NumPy，其余五个包的版本见 [requirements.txt](requirements.txt)。

```bash
cd ~/WeVisOne-VL-4B
python3 -m venv --without-pip --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-index --find-links wheels --no-deps -r python/requirements.txt
./scripts/auto_test.sh -m soc_build -t CV84X6
sha256sum -c scripts/bmodels.sha256
```

## 2. 单图推理

重新登录后，进入部署目录即可运行。模型和配置均相对例程源码定位。为不同任务或输入选择独立的输出目录。

```bash
cd ~/WeVisOne-VL-4B
.venv/bin/python python/inference.py --task referring --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/referring
.venv/bin/python python/inference.py --task matting --image datasets/parasol.png \
  --query 'the red umbrella in the lower center' --output results/matting
```

`result.json` 含原始回答、词元、归一化框 `[x1,y1,x2,y2]` 及逐次耗时。固定示例的板端框为 `[0.148, 0.420, 0.664, 0.998]`。抠图按实例从 0 编号，每个实例输出与原图等大的 `alpha-N.npy`（浮点 0–1）和 `alpha-N.png`（灰度 0–255）。

| 参数 | 用法 |
| --- | --- |
| `--image`、`--query` | 必填。输入图像路径及目标描述。视觉输入转成 RGB 并缩放至 256 × 256。 |
| `--task`、`--output` | 必填。`referring` 或 `matting`，以及输出目录。 |
| `--backbone`、`--decoder` | 覆盖默认的 `models/CV84X6/` 主干或像素解码器。抠图使用两份模型。 |
| `--config`、`--device` | 默认使用 `python/config/` 和设备 0。 |
| `--max-tokens` | 最多新生成 64 个 token（默认），总长度受 256 token 上下文限制。 |
| `--warmup`、`--repeat` | 预热次数和计时次数，默认分别为 0、1。 |

## 3. 运行两项测试

在新的板端 shell 执行以下命令。脚本对每项任务预热 1 次、计时 3 次，写入 `board-results/referring/` 和 `board-results/matting/`。

```bash
cd ~/WeVisOne-VL-4B
source .venv/bin/activate
./scripts/auto_test.sh -m soc_test -t CV84X6 -d 0
```

在宿主[生成官方 FP32 参考](../docs/evaluation.md#生成官方-fp32-参考)后，可[对比板端输出](../docs/evaluation.md#对比板端输出)。
