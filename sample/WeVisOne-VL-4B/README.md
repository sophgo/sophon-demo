# WeVisOne-VL-4B 在 CV84X6 上的定位与抠图

给定一张 RGB 图和目标描述，例程用腾讯发布的 Qwen3-VL 主干生成文字与归一化坐标。抠图还会取得每个 `<OBJ>` 的最后一层归一化前状态，以及视觉层 5、11、17、23 进入 merger 前的特征。单实例像素解码器生成 1024 × 1024 logits，经 sigmoid 和半像素双线性插值返回输入图大小的 alpha。每个实例保存一张浮点数组和一张 PNG。

当前入口使用静态 batch 1、256 × 256 视觉输入、256 token 上下文、贪心解码。测试图已固定为正方形，同一个 PNG 同时提供给参考端和板端。覆盖任务为 `referring` 和 `matting`。[官方源码](https://github.com/Tencent/WeVisOne-VL/tree/80ecbdddb9526727c312f2c837d97e0ddf04e01f) · [官方权重](https://huggingface.co/tencent/WeVisOne-VL-4B/tree/6b44a45873b4bbc7dca383922504430dc60eca23)

## 下载板测成品

0.1.1 提供本页实测的 W4BF16 主干和 F16 像素解码器。主干使用 zstd 无损压缩，按顺序切成 28 个分片（`000` 至 `027`），解码器为单个 BModel。`board-support.tar.gz` 包含配套的分词器、配置、官方提示词代码、固定 PNG 和两份 BModel 的 SHA-256 清单。[全部发布文件](https://github.com/zzttzzmyswy/sophon-demo/releases/tag/wevisone-vl-4b-v0.1.1) · [主干第一个分片](https://github.com/zzttzzmyswy/sophon-demo/releases/download/wevisone-vl-4b-v0.1.1/backbone.bmodel.zst.part-000) · [F16 解码器](https://github.com/zzttzzmyswy/sophon-demo/releases/download/wevisone-vl-4b-v0.1.1/mask.bmodel)

在例程根目录用 Bash 执行以下命令。宿主需要 curl、GNU coreutils、xargs、tar 和 zstd。将 `WEVIS_WORK` 设为新的空目录，下载和解压合计预留 9 GB；后续若按“板端运行”再生成传输包，另预留 5 GB。

```bash
export SAMPLE="$PWD"
export WORK="${WEVIS_WORK:-$HOME/workspace/cv84x2/wevis-prebuilt}"
export IMG=tpu-mlir:1.30.2-38
mkdir -p "$WORK"
(
  set -euo pipefail
  export LC_ALL=C
  cd "$WORK"
  mkdir -p downloads compiled/backbone compiled/mask
  release=https://github.com/zzttzzmyswy/sophon-demo/releases/download/wevisone-vl-4b-v0.1.1
  (
    cd downloads
    curl -fsSL --retry 5 -o SHA256SUMS.assets "$release/SHA256SUMS.assets"
    echo '1b0d4a4a9117e62e8acf93ec23794a2854562cc1193b7348cb4f0fd526aeccef  SHA256SUMS.assets' | sha256sum -c -
    awk '{print $2}' SHA256SUMS.assets | xargs -P 6 -I '{}' \
      curl -fsSL --retry 5 --retry-all-errors -C - -o '{}' "$release/{}"
    sha256sum -c SHA256SUMS.assets
  )
  tar -xzf downloads/board-support.tar.gz
  backbone=compiled/backbone/weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel
  cat downloads/backbone.bmodel.zst.part-[0-9][0-9][0-9] | zstd -dc --long=27 > "$backbone.part"
  mv "$backbone.part" "$backbone"
  cp downloads/mask.bmodel compiled/mask/mask.bmodel
  sha256sum -c compiled/SHA256SUMS
)
```

两行模型校验均显示 `OK` 后，可直接按“板端运行”部署 `$WORK` 中的文件。主干的配套配置位于 `compiled/backbone/config/`。需要重新编译或生成官方 FP32 参考时，继续下载下面的原始权重。

## 原始权重与编译环境

宿主实测为 x86-64 Linux、Docker 29.10.1、Python 3.14.10 和 Pillow 13.0.0，下载脚本还使用 Bash、curl 和 sha256sum。编译镜像为设备 SDK 配套的 `tpu-mlir:1.30.2-38`，镜像 ID 为 `sha256:c0557edd68801aa3eb63ff0200475f4f9079e8f16017f684b533f6812bb201d9`。编译器版本为 `v1.30.2-20260831`，容器含 PyTorch 2.11.0+cpu、Transformers 5.6.2、ONNX 1.14.1。编译器脚本校验它所使用的两个源文件的 SHA256。已安装 Docker 的宿主可用 `docker load -i <SDK 提供的镜像 tar>` 导入镜像。

在例程根目录执行以下命令。将构建工作目录设在有足够空间的任务盘上，完整原始权重约 9.7 GB，编译还会生成临时权重。

```bash
export SAMPLE="$PWD"
export WORK="${WEVIS_WORK:-$HOME/workspace/cv84x2/wevis-build}"
export IMG=tpu-mlir:1.30.2-38
mkdir -p "$WORK"
docker image inspect "$IMG" --format '{{.Id}}'
bash scripts/download.sh "$WORK"
```

`scripts/weights.sha256` 逐项校验主干、像素解码器、分词器和配置。下载脚本还校验源码包和原图。也可用 `WEVIS_MODEL_URL` 为最大的 `model.safetensors` 指定镜像；脚本仍校验官方 SHA256。原始主干大小为 9,661,250,408 字节，SHA256 为 `002c3ac0783af7c86dc28b282c84dd4bcd0c29dcb3b5e0d584492fe3212acb4a`。魔搭 WeChat-Vision 镜像在 revision `33c60b70dd52641631f9fa6894e2640bdd772fa7` 列出的文件长度和 SHA256 与官方相同。测试图来自官方 `demo/examples/images/parasol.jpg`，解码后用 bicubic 缩放到 256 × 256。两端输入的 RGB 像素 SHA256 应均为 `cd655ba62984ce224332c08d1803e1c1665a8881f335a0672b838404cbc3ee22`。源码及权重各自的许可见 `licenses/`。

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

## 官方参考

在宿主执行。依赖覆盖仅用于官方参考，避免改变编译器自带 Transformers 的版本。

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task \
  -e OMP_NUM_THREADS=6 "$IMG" bash -lc '
  set -e
  python3 -m pip install --no-deps --target /task/refdeps \
    transformers==5.12.1 accelerate==1.14.0 huggingface-hub==1.21.0
  export PYTHONPATH=/task/refdeps:/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH
  python3 /sample/tools/reference.py weights datasets/parasol.png reference
'
```

例程的 10 项宿主测试覆盖图文输入、生成与坐标解析、解码器导出和精度评分。在已配置官方参考依赖的工作目录执行以下命令。

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task \
  -e PYTHONDONTWRITEBYTECODE=1 -e WEVIS_WEIGHTS=/task/weights -e OMP_NUM_THREADS=4 "$IMG" bash -lc '
  set -e
  python3 -m pip install --target /task/testdeps pytest==8.4.2
  export PYTHONPATH=/task/testdeps:/task/refdeps:/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH
  python3 -m pytest -q /sample/tests -p no:cacheprovider
'
```

## 板端运行

实测设备的设备树型号为 `Sophon. CV84X6 ASIC. ARM64.`，系统内存 2.6 GiB，NPU 堆 24320 MB。使用 libsophon 与开发包 0.4.16、Python 3.10.12、NumPy 1.21.5 和 g++。目标账户需要对新建的任务目录有写权限。以下命令在宿主把运行所需文件打成包。请用自己的 SSH 别名替换 `wevis-board`。

```bash
mkdir -p "$WORK/board-files/wheels"
python3 -m pip download --only-binary=:all: --no-deps --platform manylinux2014_aarch64 \
  --implementation cp --python-version 310 --abi cp310 --abi abi3 --abi none \
  --dest "$WORK/board-files/wheels" pybind11==3.1.0 tokenizers==0.22.2 \
  Pillow==11.3.0 Jinja2==3.1.6 MarkupSafe==3.0.2
tar -C "$SAMPLE" -cf "$WORK/board-files/sample.tar" cpp python scripts/build_runtime.sh scripts/auto_test.sh
cd "$WORK"
tar -cf board-files/models.tar compiled/backbone/*.bmodel compiled/backbone/config \
  compiled/mask/mask.bmodel compiled/SHA256SUMS datasets/parasol.png \
  WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f/wevisone_vl
ssh wevis-board 'mkdir -p "$HOME/wevis-test/sample"'
scp board-files/sample.tar wevis-board:wevis-test/
scp -r board-files/wheels wevis-board:wevis-test/
# models.tar 较大，直接解包到目标目录，避免板上保留两份模型。
ssh wevis-board 'cd "$HOME/wevis-test" && tar -xf -' < board-files/models.tar
```

在板上执行以下命令，从已传入的 wheel 安装到任务目录。系统软件包提供 NumPy 1.21.5、Python 3.10 的开发头文件和 g++ 11.4.0。

```bash
cd "$HOME/wevis-test"
tar -C sample -xf sample.tar
sha256sum -c compiled/SHA256SUMS
python3 -m pip install --no-index --find-links "$PWD/wheels" --target "$PWD/deps-batch1" --no-deps pybind11==3.1.0 \
  tokenizers==0.22.2 Pillow==11.3.0 Jinja2==3.1.6 MarkupSafe==3.0.2
export PYTHONPATH="$PWD/deps-batch1:$PWD/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f"
export WEVIS_WORK="$PWD"
bash sample/scripts/auto_test.sh -m soc_build -t BM1684X2
bash sample/scripts/auto_test.sh -m soc_test -t BM1684X2 -d 0
```

`auto_test.sh` 对两个任务分别使用 `the red umbrella in the lower center`、64 个新 token 上限、1 次预热和 3 次计时。每个任务的 `result.json` 记录完整提示、原始文字、token、归一化框、RGB 校验值及各次秒数。耗时覆盖输入编码、视觉和语言推理、主机与设备间的数据传输、坐标解析及 alpha 数组生成。模型加载、文件解码、结果落盘均在计时区间外。

若需测量单条命令的总耗时，在同一板端工作目录执行以下命令。每个任务各启动一个 Python 进程，计时覆盖模块导入、模型加载、图像读取、推理、结果写盘及进程退出。文件系统保持正常缓存状态。

```bash
models=(compiled/backbone/*.bmodel)
mkdir -p cold-results
TIMEFORMAT='%3R'
for task in referring matting; do
  { time python3 sample/python/inference.py --backbone "${models[0]}" \
      --decoder compiled/mask/mask.bmodel --config compiled/backbone/config \
      --image datasets/parasol.png --query 'the red umbrella in the lower center' \
      --task "$task" --device 0 --warmup 0 --repeat 1 --output "cold-results/$task" \
      >"cold-results/$task.stdout" 2>"cold-results/$task.stderr"; } 2>"cold-results/$task.wall_s"
done
```

## 精度与性能

在宿主取回输出并用官方参考比对。

```bash
scp -r wevis-board:wevis-test/board-results "$WORK/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tools/evaluate.py reference board-results
```

端到端测试集为一张图，同一目标描述分别套用定位和抠图任务提示。框按最大总 IoU 一一匹配。缺失或多出的实例计入 IoU 分母，数量不符时比较程序返回失败。抠图还报告 0.5 阈值的 mask IoU 和匹配实例的 alpha MAE；单图结果只用于复现本例。

本次指定板卡的完整 4B 模型实测结果如下。每项任务均为一张图、一个参考实例和一个板端实例。

| 任务 | 官方 FP32 框 xyxy | 板端框 xyxy | 框 IoU | 预热后 3 次耗时（秒） | 均值（秒） | 独立进程总耗时（秒，1 次） |
| --- | --- | --- | ---: | --- | ---: | ---: |
| referring | `[0.151, 0.419, 0.665, 0.998]` | `[0.148, 0.420, 0.664, 0.998]` | 0.990559 | 1.499, 1.545, 1.500 | 1.515 | 19.421 |
| matting | `[0.151, 0.419, 0.665, 0.998]` | `[0.148, 0.420, 0.664, 0.998]` | 0.990559 | 1.905, 1.903, 1.898 | 1.902 | 19.688 |

抠图输出为 256 × 256 的浮点 alpha。阈值 0.5 下的完整模型 mask IoU 为 **0.996010**，alpha MAE 为 **0.001286**。参考与板端的前景像素分别为 16,481 和 16,539。两次独立进程与各自预热测试的文字、框和 token 相同，抠图 alpha 逐像素相同。

## 视觉与文本组件对照

对固定的 256 × 256 PNG 单独执行原始 24 层视觉编码器。板端与 PyTorch FP32 在 4 组 merger 输出上的余弦相似度为 0.999591、0.999964、0.999923、0.999643，层 5、11、17、23 的 merger 输入分别为 0.999929、0.999922、0.999707、0.999799。该测试直接比较 8 个输出数组。

另取原始前两个文本层、词嵌入和 LM head，执行一次预填充和一次单 token 解码。板端与 CPU FP32 选出的词元分别一致，为 47225 和 141313。归一化前隐状态余弦相似度分别为 0.997979 和 0.996775。该输入仅含文本。

## 像素解码器单独验证

诊断用例从官方原图 `parasol.jpg` 直接缩放到 1024 × 1024。随机种子 3248 生成四组视觉特征和一组 `<OBJ>` 隐状态，人工指定归一化框 `[0.1, 0.2, 0.7, 0.8]`。和腾讯 FP32 解码器比较，板端 F16 的 mask IoU 为 **0.994405**，alpha MAE 为 **0.000234**。从主机输入数组到主机输出数组，预热 1 次后为 **395.08、393.89、394.03 ms**。直接用 BMRT 的逐 logit 容差比较会失败。这组数据只衡量像素解码器。


在已完成前述环境配置的宿主上执行以下命令。输入和输出文件均为小端 FP32，原始 logits 形状为 `[1,1024,1024]`。

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task "$IMG" bash -lc '
  set -e
  upstream=/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f
  export PYTHONPATH=/task/refdeps:$upstream:$PYTHONPATH
  python3 /sample/tests/probe_decoder.py reference weights "$upstream/demo/examples/images/parasol.jpg" probe
'
ssh wevis-board 'cd "$HOME/wevis-test" && mkdir -p probe sample/tests'
scp "$SAMPLE/tests/probe_decoder.py" wevis-board:wevis-test/sample/tests/
scp "$WORK/probe/input_ref_data.dat" wevis-board:wevis-test/probe/
ssh wevis-board 'cd "$HOME/wevis-test" && PYTHONPATH="$PWD/deps-batch1" python3 sample/tests/probe_decoder.py board compiled/mask/mask.bmodel probe'
scp wevis-board:wevis-test/probe/board.dat "$WORK/probe/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tests/probe_decoder.py scores probe
```
