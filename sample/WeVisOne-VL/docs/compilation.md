# 从原始权重编译 BModel

## 环境与原始模型

向设备供应商或算能技术支持索取 **CV84X6 / BM1684X2** 的 SDK 和配套 x86 编译镜像，申请时注明下列标签和镜像摘要。板端运行成品只需 libsophon 运行库和开发包。[算能开发者资料中心](https://developer.sophgo.com/site/index/material/all/all.html)

宿主实测为 x86-64 Linux、Docker 29.10.1、Python 3.14.10 和 Pillow 13.0.0，下载脚本还使用 Bash、curl 和 sha256sum。编译镜像为设备 SDK 配套的 `tpu-mlir:1.30.2-38`，镜像 ID 为 `sha256:c0557edd68801aa3eb63ff0200475f4f9079e8f16017f684b533f6812bb201d9`。编译器版本为 `v1.30.2-20260831`，容器含 PyTorch 2.11.0+cpu、Transformers 5.6.2、ONNX 1.14.1。编译器脚本校验它所使用的两个源文件的 SHA256。已安装 Docker 的宿主可用 `docker load -i <SDK 提供的镜像 tar>` 导入镜像。

在例程根目录执行以下命令。宿主先用 Python 3 安装 Pillow（本次使用 13.0.0）。将构建工作目录设在有足够空间的任务盘上，完整原始权重约 9.7 GB，编译还会生成临时权重。

```bash
export SAMPLE="$PWD"
export WORK="${WEVIS_WORK:-$PWD/build}"
export IMG=tpu-mlir:1.30.2-38
mkdir -p "$WORK"
docker image inspect "$IMG" --format '{{.Id}}'
bash scripts/download.sh "$WORK"
```

`scripts/weights.sha256` 逐项校验主干、像素解码器、分词器和配置。下载脚本还校验源码包和原图。也可用 `WEVIS_MODEL_URL` 为最大的 `model.safetensors` 指定镜像；脚本仍校验官方 SHA256。原始主干大小为 9,661,250,408 字节，SHA256 为 `002c3ac0783af7c86dc28b282c84dd4bcd0c29dcb3b5e0d584492fe3212acb4a`。魔搭 WeChat-Vision 镜像在 revision `33c60b70dd52641631f9fa6894e2640bdd772fa7` 列出的文件长度和 SHA256 与官方相同。测试图来自官方 `demo/examples/images/parasol.jpg`，解码后用 bicubic 缩放到 256 × 256。两端输入的 RGB 像素 SHA256 应均为 `cd655ba62984ce224332c08d1803e1c1665a8881f335a0672b838404cbc3ee22`。许可见[上游代码](../licenses/WeVisOne-VL.txt)和[权重](../licenses/WeVisOne-VL-weights.txt)。

## 生成 BModel

实测构建把中间文件放在容器 tmpfs 中，上限 72 GiB。最终 BModel、分词配置和校验清单写入宿主的 `$WORK/compiled`。使用磁盘作临时空间时可省略 `--tmpfs` 参数。

```bash
mkdir -p "$WORK/compiled/backbone/weights_w4bf16_seq256_bm1684x2_4core_static"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task \
  --tmpfs /task/compiled/backbone/weights_w4bf16_seq256_bm1684x2_4core_static:rw,size=72g \
  -e WEVIS_COMPILE_JOBS=4 -e OMP_NUM_THREADS=4 "$IMG" bash -lc '
  set -e
  export PYTHONPATH=/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH
  WEVIS_WORK=/task bash /sample/scripts/auto_test.sh -m compile_mlir -t BM1684X2
'
```

主干以 `-q w4bf16 -g 64 --num_core 4` 编译。该配置对语言 Transformer 块采用 W4BF16，编译器为视觉编码器和 LM head 生成 BF16 子图。例程增加四个 merger 前的视觉输出，并把最终 RMSNorm 移到 LM head，以便取得 `<OBJ>` 的原始状态。主干使用 `basic` 地址模式。板端抠图时，原生绑定将主干和解码器载入同一个 BMRT 上下文。像素解码器为 F16 单核，接口保持 FP32。每次接收 RGB `[1,3,1024,1024]`、四组 `[256,1024]`、隐状态 `[1,2560]`、归一化 xyxy 框 `[1,4]` 及框的 256 维傅里叶编码。框编码在主机以 FP32 求值，最高频率为 2³¹。导出器保留可变形注意力中单查询采样轴的语义。

| 贡献指南项目 | 已核对的工具或实测行为 |
| --- | --- |
| FP32 | 原始 BF16 主干运行 `--quantize f32` 时报 `Quantize f32 mismatch with model dtype :torch.bfloat16`。纯 FP32 像素解码器在 BM1684X2 后端报 `mm1 removed, use mm2 instead`。 |
| FP16 | `--quantize f16` 会生成临时 FP16 权重。小型同结构模型已编译；真实像素解码器已编译、上板。 |
| INT8 | 当前 `llm_convert.py -q int8` 报 `invalid choice: 'int8'`。其 `w8bf16` 选项量化权重，激活为 BF16。 |
| Batch 4 | 同结构小模型用 `-b 4` 生成 `block_0` 时，`tpuc-opt --shape-infer` 报 `Shape Verify failed` 并退出 SIGABRT。 |
| 推理接口 | Python 负责预处理、KV 缓存、生成、后处理。C++17 绑定通过 libsophon BMRT 执行图。当前提供一个 Python 命令行入口。 |

本次验收产物的字节数及 SHA-256 如下。构建工具写入生成时间，重编译时请用该次生成的 `compiled/SHA256SUMS` 校验板端副本。

| 产物 | 字节 | SHA-256 |
| --- | ---: | --- |
| 主干（77 个网络，36 个预填充块、36 个缓存解码块） | 4,451,246,080 | `2de1f8441953c0b772862f1a3adeefef1a7cd289b8a39cd8e7f8a77318c9e26f` |
| 单实例像素解码器 | 45,031,424 | `6194b6a1cbe59450eea93cd099048a705fd1486cc72817a8753087c71a120a94` |


若要用自行编译的模型运行 Python 例程，将 `$WORK/compiled/` 传到板端。在已安装成品配套配置和提示词的例程根目录，显式选择新模型。

```bash
models=(compiled/backbone/*.bmodel)
test "${#models[@]}" -eq 1 && .venv/bin/python python/inference.py \
  --backbone "${models[0]}" --decoder compiled/mask/mask.bmodel --config compiled/backbone/config \
  --task matting --image datasets/parasol.png --query 'the red umbrella in the lower center' --output results/compiled
```
