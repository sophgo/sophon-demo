# 精度、计时与组件诊断

## 生成官方 FP32 参考

先完成[环境与原始模型](compilation.md#环境与原始模型)中的准备步骤（执行 `scripts/download.sh` 下载腾讯代码、完整权重和测试图，源码会解压到 `$WORK/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f`），并沿用同一编译说明中设置的 `SAMPLE`、`WORK` 和 `IMG` 环境变量。若仅需复核精度评分，可跳过 BModel 编译步骤。

以下命令在宿主机上执行，使用上节构建的 `$IMG`（自带 PyTorch 2.6.0+cpu 与 Transformers 5.6.2，无需再安装依赖）。实测 Transformers 5.6.2 生成的 4B/2B 参考结果（response、boxes 与 alpha）与上游固定的 Transformers 5.12.1 一致：

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task \
  -e OMP_NUM_THREADS=6 "$IMG" bash -lc '
  set -e
  export PYTHONPATH=/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH
  python3 /sample/tools/reference.py weights datasets/parasol.png reference
'
```

> 如需严格使用上游 `pyproject.toml` 固定的 Transformers 5.12.1，可安装到独立目录：`python3 -m pip install --no-deps --target /task/refdeps transformers==5.12.1 accelerate==1.14.0 huggingface-hub==1.21.0 regex==2026.9.29 tokenizers==0.22.2`，并把 `/task/refdeps` 放到 `PYTHONPATH` 最前；注意 torchaudio 必须与 torch 同为 2.6.0，否则 `AutoProcessor` 导入会因 `libtorchaudio.so` 符号不匹配而失败。

本例程另提供 11 项宿主机测试，覆盖图文输入、生成与坐标解析、像素解码器导出、fixture 组装和精度评分逻辑。其中 `test_fourier_box_features_match_reference_for_generated_bins` 的参考值使用 float64 `log` 再转 float32（与 `inputs.box_fourier` 的正确舍入一致；PyTorch CPU float32 向量化 `log` 对约 7% 输入差 1 ulp，经 `2^31` 频率放大后会产生大相位偏差，故不直接用它作期望）。在已配置上述环境的工作目录中执行以下命令即可运行：

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task \
  -e PYTHONDONTWRITEBYTECODE=1 -e WEVIS_WEIGHTS=/task/weights -e OMP_NUM_THREADS=4 "$IMG" bash -lc '
  set -e
  export PYTHONPATH=/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH
  python3 -m pytest -q /sample/tests -p no:cacheprovider
'
```

2B 模型的测试需将 `WEVIS_WEIGHTS` 改为 2B 权重目录（`/task/weights_2b`），其余命令相同。

## 对比板端输出

在板端执行 `./scripts/auto_test.sh -m soc_test -t CV84X6`（其他平台加 `-t BM1684X|BM1688|CV186X`，2B 加 `-n 2b`）后，在宿主机拉取产物并运行评分脚本（以下命令沿用 [Python 部署说明](../python/README.md) 中的 SSH 别名和目录路径）：

```bash
scp -r wevis-board:WeVisOne-VL/board-results "$WORK/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tools/evaluate.py reference board-results
```

2B 模型的参考结果需用 `scripts/download.sh "$WORK" 2b` 下载的 2B 权重（含 `mask_decoder.pt`）单独生成（`reference.py` 对 2B 同样适用，传入 2B 权重目录即可），目录约定相同。

参考目录和板端结果目录都应包含 `referring/result.json`、`matting/result.json`，并为每个抠图实例提供对应的 `matting/alpha-<序号>.npy`。评分程序会先核对两侧的图像像素哈希、提示词、任务类型和图像尺寸是否一致，再按最大总框 IoU 对两侧实例执行一一匹配；框 IoU 和 mask IoU 均以两侧实例数的较大值为分母，实例数不符时程序返回非零退出码。`mask IoU` 按前景阈值 0.5 计算，`alpha MAE` 为已匹配实例的平均绝对误差。

## 计时

在板端例程根目录运行以下命令，即可复现主 README 中的性能表。每项任务均采用单图输入、batch 1 配置：单次加载模型后先预热 1 次，再连续测量 3 次并输出各次测量值及算术平均值。

```bash
.venv/bin/python scripts/benchmark.py referring --chip BM1688 --model 2b
.venv/bin/python scripts/benchmark.py matting --chip BM1688 --model 2b
# CV186X 自动启用顺序加载（也可显式传 --sequential）
.venv/bin/python scripts/benchmark.py referring --chip CV186X --model 2b
```

首 token 延迟从主干开始预填充计到返回首 token，包含视觉编码。生成速度按后续 KV 解码步数（含产生 EOS 的一步）除以该段解码耗时计算。

四段耗时以 ms 计，从打开图像到返回结果数组。模型加载和结果写盘在计时区间外。使用 `--sequential`（或 `--chip CV186X`）时每次推理前会重新加载主干与解码器，该加载耗时单独记录在 `load_time`（ms）字段，不计入四段耗时。`--device N` 可指定 TPU 设备号（默认 0）。

- `decode_time`：读取 PNG 文件、解码并转换为 RGB。
- `preprocess_time`：基于 RGB 图像和目标描述生成提示词、token 及视觉输入。
- `inference_time`：主干预填充与逐 token 解码；抠图任务中还包含像素解码器调用及其数据传输。
- `postprocess_time`：文本与坐标框解析、像素解码器输入准备及 alpha 还原。

### 整体耗时

除上述分阶段计时外，还可从以下两种口径观察单图整体耗时（以下数值均为 CV84X6 4B 实测）：

- **批量入口预热后耗时**：批量测试入口（单图、batch 1）对每项任务预热 1 次、计时 3 次。定位三次实测为 1.499、1.545、1.500 秒，抠图三次实测为 1.905、1.903、1.898 秒。该口径覆盖图像和提示词处理、数据传输、主干推理、坐标解析及生成 alpha 数组，不含模型加载、图像读取与结果写盘。
- **独立进程全流程耗时**：在板端例程根目录使用 Bash `time` 记录从启动独立进程到结果写盘退出的总耗时，定位与抠图各运行 1 次，分别为 19.421 秒和 19.688 秒：

```bash
for task in referring matting; do
  time .venv/bin/python python/inference.py --task "$task" --image datasets/parasol.png \
    --query 'the red umbrella in the lower center' --output "results/cold-$task"
done
```

## 视觉与文本组件对照

以下对照用于定位视觉编码或文本解码环节的偏差（以下数值均为 CV84X6 4B 实测）：

- **视觉编码器**：以固定的 256 × 256 PNG 为输入，单独执行原始 24 层视觉编码器并直接比对 8 个输出数组。板端与 PyTorch FP32 在 4 组 merger 输出上的余弦相似度为 0.999591、0.999964、0.999923、0.999643，在层 5、11、17、23 的 merger 输入上分别为 0.999929、0.999922、0.999707、0.999799。
- **文本解码**：另取原始前两个文本层、词嵌入和 LM head，使用纯文本输入各执行 1 次预填充和 1 次单 token 解码。板端与 CPU FP32 选出的词元完全一致，分别为 47225 和 141313；归一化前隐状态余弦相似度分别为 0.997979 和 0.996775。

## 像素解码器单独验证

该诊断用例仅单独衡量像素解码器：从官方原图 `parasol.jpg` 直接缩放到 1024 × 1024，以随机种子 3248 生成四组视觉特征和一组 `<OBJ>` 隐状态，并人工指定归一化框 `[0.1, 0.2, 0.7, 0.8]`。与腾讯 FP32 解码器相比，板端 F16 解码器（CV84X6 4B）的 mask IoU 为 **0.994405**，alpha MAE 为 **0.000234**；预热 1 次后，从主机输入数组到主机输出数组的 3 次实测耗时分别为 **395.08、393.89、394.03 ms**。注意：直接采用 BMRT 的逐 logit 容差比对会失败。

在已完成前述环境配置的宿主机上执行以下命令即可复现（输入和输出文件均为小端 FP32，原始 logits 形状为 `[1,1024,1024]`）：

```bash
# 4B
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task "$IMG" bash -lc '
  set -e
  upstream=/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f
  export PYTHONPATH=$upstream:$PYTHONPATH
  python3 /sample/tests/probe_decoder.py reference weights "$upstream/demo/examples/images/parasol.jpg" probe
'
# 2B：将最后的 weights 换成 weights_2b
ssh wevis-board 'mkdir -p ~/WeVisOne-VL/probe'
scp "$WORK/probe/input_ref_data.dat" wevis-board:WeVisOne-VL/probe/
ssh wevis-board 'cd ~/WeVisOne-VL && .venv/bin/python tests/probe_decoder.py board models/CV84X6/wevisone_vl_4b_mask_f16_bm1684x2.bmodel probe'
# 其他平台/模型：BM1684X 用 models/BM1684X/wevisone_vl_4b_mask_bf16_bm1684x.bmodel；
# BM1688 用 models/BM1688/wevisone_vl_4b_mask_f16_bm1688.bmodel 或 wevisone_vl_2b_mask_f16_bm1688.bmodel；
# CV186X 用 models/CV186X/wevisone_vl_2b_mask_f16_cv186x.bmodel（2B 模型需用 weights_2b 生成 reference 输入）
scp wevis-board:WeVisOne-VL/probe/board.dat "$WORK/probe/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tests/probe_decoder.py scores probe
```

`tests/check_bmrt.py <fixture>` 用于对比 Python 绑定与 `bmrt_test` 的输出，需提供含 `compilation.bmodel`、`input_ref_data.dat`、`output.dat` 的 fixture 目录。`tests/make_bmrt_fixture.py` 可一次完成 fixture 组装、`bmrt_test` 导出和比对：

```bash
.venv/bin/python tests/make_bmrt_fixture.py mask.bmodel probe/input_ref_data.dat probe/output_ref_data.dat fixture
```

它等价于以下步骤：`bmrt_test --context_dir fixture --compare 1 --accuracy_f 100 --export_output` 导出 `output.dat`，再运行 `tests/check_bmrt.py fixture`。注意必须用 `--compare 1`（`--compare 0` 会把输入清零，导致部分解码器输出 NaN），并同时提供 `output_ref_data.dat`（否则 `bmrt_test` 打开参考输出失败）；`--accuracy_f 100` 放宽与 FP32 参考的比对，避免因量化差异提前中止。`input_ref_data.dat`/`output_ref_data.dat` 可直接使用前面 `probe_decoder.py reference` 生成的两个文件（2B 模型需用 2B 权重生成）。
