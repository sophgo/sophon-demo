# 从原始权重编译 BModel

## 环境与原始模型

编译和精度复核需要 x86 Linux 宿主机上的 **TPU-MLIR v1.31** 环境：以 `sophgo/tpuc_dev:v3.4` 为基础镜像，安装 `tpu_mlir-1.31-py3-none-any.whl`（版本 `1.31-20261130`）和 PyTorch 2.6.0+cpu。注意基础镜像自带 PyTorch 2.1.0+cpu，安装 `tpu_mlir` wheel 不会升级它，而 `tools/export_decoder.py` 需要 torch 2.6 的 `torch.onnx.export(..., dynamo=...)` 与 `torch.backends.mha`。建议先构建本地镜像：

```bash
docker run -d --name wevis-mlir-build sophgo/tpuc_dev:v3.4 sleep infinity
docker exec wevis-mlir-build bash -lc '
  python3 -m pip install https://github.com/sophgo/tpu-mlir/releases/download/v1.31/tpu_mlir-1.31-py3-none-any.whl &&
  python3 -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu torchvision==0.21.0+cpu torchaudio==2.6.0+cpu
'
docker commit wevis-mlir-build wevis-mlir:1.31
docker rm wevis-mlir-build
```

构建后的镜像含 PyTorch 2.6.0+cpu、Transformers 5.6.2、ONNX 1.14.1、Pillow 10.0.0、pytest 8.3.5。板端运行成品只需 libsophon 运行库和开发包。[算能开发者资料中心](https://developer.sophgo.com/site/index/material/all/all.html)

宿主需具备 Bash、Python 3、curl、sha256sum 和 Pillow ≥ 9.1（下载脚本 `scripts/download.sh` 通过 `scripts/prepare_image.py` 生成测试图）。将构建工作目录设在有足够空间的任务盘上，原始权重 4B 约 9.7 GB、2B 约 5 GB，编译还会生成临时权重。

```bash
export SAMPLE="$PWD"
export WORK="${WEVIS_WORK:-$PWD/build}"
export IMG=wevis-mlir:1.31
mkdir -p "$WORK"
bash scripts/download.sh "$WORK"        # 4B 权重；2B 权重用：bash scripts/download.sh "$WORK" 2b
```

`scripts/weights.sha256` 逐项校验主干、像素解码器、分词器和配置。下载脚本还校验源码包和原图。也可用 `WEVIS_MODEL_URL` 为最大的 `model.safetensors` 指定镜像；脚本仍校验官方 SHA256。原始 4B 主干大小为 9,661,250,408 字节，SHA256 为 `002c3ac0783af7c86dc28b282c84dd4bcd0c29dcb3b5e0d584492fe3212acb4a`。魔搭 WeChat-Vision 镜像在 revision `33c60b70dd52641631f9fa6894e2640bdd772fa7` 列出的文件长度与 SHA256 与官方相同；2B 权重见 `tencent/WeVisOne-VL-2B`（`bash scripts/download.sh "$WORK" 2b`，见下）。测试图来自官方 `demo/examples/images/parasol.jpg`，解码后用 bicubic 缩放到 256 × 256。两端输入的 RGB 像素 SHA256 应均为 `cd655ba62984ce224332c08d1803e1c1665a8881f335a0672b838404cbc3ee22`。许可见[上游代码](../licenses/WeVisOne-VL.txt)、[4B 权重](../licenses/WeVisOne-VL-weights.txt)和[2B 权重](../licenses/WeVisOne-VL-2B-weights.txt)。

## 生成 BModel

在例程根目录的 TPU-MLIR v1.31 环境内执行。可把仓库和 `$WORK` 挂载进容器（例如 `docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task "$IMG" bash`，进入后 `SAMPLE=/sample`、`WORK=/task`；若仓库与 `$WORK` 都在 `/home` 下，也可直接 `-v /home:/home` 沿用在宿主机上的路径），或直接在宿主机已安装 TPU-MLIR v1.31 的环境中运行。`compile_backbone.py` 会把安装目录下的 `tpu_mlir/python/llm` 复制到临时目录，应用本样例的 `tools/premerge.patch`（ViT 返回 merger 前特征、最终 RMSNorm 移到 lm_head 前、adapter 使用 basic 地址模式），然后调用 `llm_convert.py` 编译。

```bash
# 在 TPU-MLIR 环境内执行；SAMPLE 指向 sample/WeVisOne-VL
cd "$SAMPLE"
export PYTHONPATH="$WORK/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH"
WEVIS_COMPILE_JOBS=8 python3 scripts/compile_backbone.py "$WORK/weights" "$WORK/compiled/backbone" \
  --chip cv84x6 --quantize w4bf16 --num-core 4 --q-group-size 64
bash scripts/gen_decoder.sh "$WORK/weights" "$WORK/compiled/mask" cv84x6
```

`export PYTHONPATH` 用于让 `gen_decoder.sh` 调用的 `tools/export_decoder.py` 导入腾讯 `wevisone_vl` 源码（编译容器默认未安装该包）。

或通过 `auto_test.sh` 的 `compile_mlir` 模式一步完成（芯片由 `-t` 指定，2B 加 `-n 2b` 并指定权重目录 `WEVIS_WEIGHTS_DIR`）：

```bash
WEVIS_WORK="$WORK" bash scripts/auto_test.sh -m compile_mlir -t CV84X6
# 例：BM1688 2B
WEVIS_WORK="$WORK" WEVIS_WEIGHTS_DIR=weights_2b bash scripts/auto_test.sh -m compile_mlir -t BM1688 -n 2b
```

### 各平台编译参数

| 平台 | 主干 `--chip` / `--num-core` | 主干量化 | 产出 bmodel 关键参数 | 像素解码器 |
| --- | --- | --- | --- | --- |
| CV84X6 (BM1684X2) | `cv84x6` / 4 | W4BF16 `-g 64` | `-s 256 --max_pixels 256,256` | F16（`--chip cv84x6`） |
| BM1684X (SE7) | `bm1684x` / 1 | W4BF16 `-g 64` | 同上 | **BF16**（F16 解码器在该芯片输出 NaN） |
| BM1688 (SE9-16) 4B | `bm1688` / 2 | W4BF16 `-g 64` | 同上 | F16（`--chip bm1688`，`gen_decoder.sh` 自动加 `--opt 1`） |
| BM1688 2B | `bm1688` / 2 | W4BF16 **`-g 32`** | 同上 | F16（`--chip bm1688`，`gen_decoder.sh` 自动加 `--opt 1`） |
| CV186X (SE9-8) 2B | `cv186x` / 1 | W4BF16 **`-g 32`** + **`--embedding-disk`** | 同上；`config/embedding.bin` 随 bmodel 一起分发 | F16（`--chip cv186x`，`gen_decoder.sh` 自动加 `--opt 1`） |

说明：

- 2B 模型必须使用 `-g 32`（`-g 64` 在 matting 任务中不会输出 `<OBJ>`）；2B 解码器的 `<OBJ>` 投影输入维度为 2048，`export_decoder.py` 从 `mask_decoder.pt` 的权重形状自动推导（4B 为 2560）。
- CV186X 的 4B 主干（1core W4BF16，device mem 4.47 GB）超出 SE9-8 的 4 GB DDR，无法加载；仅支持 2B 且需 `--embedding-disk`（主干 device mem 2.29 GB）。板端需 `--sequential` 顺序加载主干与解码器。
- 主干以 `basic` 地址模式编译（`premerge.patch` 固定）；像素解码器用 `model_transform.py` + `model_deploy.py` 常规流程编译，板端由 BMRT 原生绑定执行。
- `compile_backbone.py` 的 `fp16_weights` 仅在 `--quantize f16` 时需要（把 BF16 权重转换为 FP16）。`--quantize w4bf16` 直接使用原始 BF16 权重。

### 像素解码器接口

像素解码器为单实例图，接口保持 FP32。每次接收 RGB `[1,3,1024,1024]`、四组 `[256,1024]`、隐状态 `[1,2560]`（2B 为 `[1,2048]`）、归一化 xyxy 框 `[1,4]` 及框的 256 维傅里叶编码。框编码在主机以 FP32 求值，最高频率为 2³¹。导出器保留可变形注意力中单查询采样轴的语义。

| 已核对的工具或实测行为 | 说明 |
| --- | --- |
| 工具链版本 | `compile_backbone.py` 不再对 converter 源码做 SHA256 硬校验，要求 TPU-MLIR **v1.31**（`Qwen3VLConverter.py` / `LlmConverter.py` 的 `tools/premerge.patch` 按 1.31 源码编写）；旧版 1.30.2 需使用旧 patch。 |
| 芯片参数 | v1.31 的 `llm_convert.py -c` 已改为 `bm1684x` / `bm1688` / `cv186x` / `cv84x6`（旧名 `bm1684x2` 由 `normalize_chip` 兼容，但命令行 `choices` 不再接受）。 |
| FP32 | 原始 BF16 主干运行 `--quantize f32` 时报 `Quantize f32 mismatch with model dtype :torch.bfloat16`。纯 FP32 像素解码器在部分后端报 `mm1 removed, use mm2 instead`。 |
| FP16 | `--quantize f16` 会生成临时 FP16 权重；像素解码器 F16 在 BM1684X 上输出 NaN（用 BF16 代替）。 |
| INT8 | `llm_convert.py -q int8` 不支持；`w8bf16` 在 2B 上输出异常（全 0 token）。 |
| Batch 4 | 同结构小模型用 `-b 4` 生成 `block_0` 时，`tpuc-opt --shape-infer` 报 `Shape Verify failed` 并退出 SIGABRT。 |
| 推理接口 | Python 负责预处理、KV 缓存、生成、后处理。C++17 绑定通过 libsophon BMRT 执行图。 |

### 验收产物

本次编译产物的字节数及 SHA-256（见 `scripts/bmodels.sha256` 与 DFSS `/open/sophon-demo/WeVisOne-VL/MANIFEST.sha256`；构建工具写入生成时间，重编译时请用该次生成的 `compiled/SHA256SUMS` 校验板端副本）：

| 平台 | 产物 | 字节 | SHA-256 |
| --- | --- | ---: | --- |
| CV84X6 | 主干 + 解码器 | 4,451,246,080 / 45,031,424 | `2de1f844…` / `6194b6a1…` |
| BM1684X | 主干 + BF16 解码器 | 4,392,275,968 / 35,131,392 | `795523ff…` / `8f127a94…` |
| BM1688 | 4B 主干 + F16 解码器 | 4,396,191,744 / 42,651,648 | `434d9ad6…` / `93d815ee…` |
| BM1688 | 2B 主干 + F16 解码器 | 2,914,258,944 / 42,450,944 | `883b26e8…` / `bfdf7c00…` |
| CV186X | 2B 主干（embdisk）+ F16 解码器 | 2,288,525,312 / 42,450,944 | `07adf260…` / `debc6a08…` |

若要用自行编译的模型运行 Python 例程，将 `$WORK/compiled/` 传到板端。在已安装成品配套配置和提示词的例程根目录，显式选择新模型。

```bash
models=(compiled/backbone/*.bmodel)
test "${#models[@]}" -eq 1 && .venv/bin/python python/inference.py \
  --backbone "${models[0]}" --decoder compiled/mask/mask.bmodel --config compiled/backbone/config \
  --task matting --image datasets/parasol.png --query 'the red umbrella in the lower center' --output results/compiled
```
