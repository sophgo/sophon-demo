# 精度、计时与组件诊断

## 生成官方 FP32 参考

开始前需先完成[环境与原始模型](compilation.md#环境与原始模型)中的准备步骤（下载腾讯代码、完整权重和测试图），并沿用同一宿主机 shell 中设置的 `SAMPLE`、`WORK` 和 `IMG` 环境变量。若仅需复核精度评分，可跳过 BModel 编译步骤。

以下命令在宿主机上执行。官方参考所需的依赖包会独立安装到 `/task/refdeps`，避免覆盖编译镜像中自带的 Transformers 版本：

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

本例程另提供 10 项宿主机测试，覆盖图文输入、生成与坐标解析、像素解码器导出和精度评分逻辑。在已配置官方参考依赖的工作目录中执行以下命令即可运行：

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task \
  -e PYTHONDONTWRITEBYTECODE=1 -e WEVIS_WEIGHTS=/task/weights -e OMP_NUM_THREADS=4 "$IMG" bash -lc '
  set -e
  python3 -m pip install --target /task/testdeps pytest==8.4.2
  export PYTHONPATH=/task/testdeps:/task/refdeps:/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f:$PYTHONPATH
  python3 -m pytest -q /sample/tests -p no:cacheprovider
'
```

## 对比板端输出

在板端执行 `./scripts/auto_test.sh -m soc_test -t CV84X6` 后，在宿主机拉取产物并运行评分脚本（以下命令沿用 [Python 部署说明](../python/README.md) 中的 SSH 别名和目录路径）：

```bash
scp -r wevis-board:WeVisOne-VL-4B/board-results "$WORK/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tools/evaluate.py reference board-results
```

评分前，由上一步生成的参考目录与取回的板端结果目录均需包含 `referring/result.json`、`matting/result.json`，并为每个抠图实例提供对应的 `matting/alpha-<序号>.npy`。评分程序会先核对两侧的图像像素哈希、提示词、任务类型和图像尺寸是否一致，再按最大总框 IoU 对两侧实例执行一一匹配；缺失或多出的实例会计入分母，且实例数不符时程序返回非零。指标口径方面，`mask IoU` 按前景阈值 0.5 计算，`alpha MAE` 为已匹配实例的平均绝对误差。

## 计时

在板端例程根目录运行以下命令，即可复现主 README 中的性能表。每项任务均采用单图输入、batch 1 配置：单次加载模型后先预热 1 次，再连续测量 3 次并输出各次测量值及算术平均值。

```bash
.venv/bin/python scripts/benchmark.py referring
.venv/bin/python scripts/benchmark.py matting
```

语言主干指标的计时边界：首 token 延迟从视觉语言主干开始预填充计时，至返回首 token 结束（包含视觉编码耗时）；生成速度按后续 KV 解码步数（含产生 EOS 的一步）除以该段解码耗时计算。

四段程序耗时的计时边界（单位：ms）：整体区间覆盖从打开图像到返回结果数组，模型加载与结果写盘均在计时区间之外，各阶段划分如下：

- `decode_time`：读取 PNG 文件、解码并转换为 RGB。
- `preprocess_time`：基于 RGB 图像和目标描述生成提示词、token 及视觉输入。
- `inference_time`：主干预填充与逐 token 解码；抠图任务中还包含像素解码器调用及其数据传输。
- `postprocess_time`：文本与坐标框解析、像素解码器输入准备及 alpha 还原。

### 整体耗时

除上述分阶段计时外，还可从以下两种口径观察单图整体耗时：

- **批量入口预热后耗时**：批量测试入口（单图、batch 1）对每项任务预热 1 次、计时 3 次。定位三次实测为 1.499、1.545、1.500 秒，抠图三次实测为 1.905、1.903、1.898 秒。该口径覆盖图像和提示词处理、数据传输、主干推理、坐标解析及生成 alpha 数组，不含模型加载、图像读取与结果写盘。
- **独立进程全流程耗时**：在板端例程根目录使用 Bash `time` 记录从启动独立进程到结果写盘退出的总耗时，定位与抠图各运行 1 次，分别为 19.421 秒和 19.688 秒：

```bash
for task in referring matting; do
  time .venv/bin/python python/inference.py --task "$task" --image datasets/parasol.png \
    --query 'the red umbrella in the lower center' --output "results/cold-$task"
done
```

## 视觉与文本组件对照

以下为用于辅助排查偏差的组件级对照测试（不代表端到端结果）：

- **视觉编码器**：以固定的 256 × 256 PNG 为输入，单独执行原始 24 层视觉编码器并直接比对 8 个输出数组。板端与 PyTorch FP32 在 4 组 merger 输出上的余弦相似度为 0.999591、0.999964、0.999923、0.999643，在第 5、11、17、23 层的 merger 输入上分别为 0.999929、0.999922、0.999707、0.999799。
- **文本前端**：另取原始前两个文本层、词嵌入和 LM head，使用纯文本输入各执行 1 次预填充和 1 次单 token 解码。板端与 CPU FP32 选出的词元完全一致，分别为 47225 和 141313；归一化前隐状态余弦相似度分别为 0.997979 和 0.996775。

## 像素解码器单独验证

该诊断用例仅单独衡量像素解码器：从官方原图 `parasol.jpg` 直接缩放到 1024 × 1024，以随机种子 3248 生成四组视觉特征和一组 `<OBJ>` 隐状态，并人工指定归一化框 `[0.1, 0.2, 0.7, 0.8]`。与腾讯 FP32 解码器相比，板端 F16 解码器的 mask IoU 为 **0.994405**，alpha MAE 为 **0.000234**；预热 1 次后，从主机输入数组到主机输出数组的 3 次实测耗时分别为 **395.08、393.89、394.03 ms**。注意：直接采用 BMRT 的逐 logit 容差比对会失败。

在已完成前述环境配置的宿主机上执行以下命令即可复现（输入和输出文件均为小端 FP32，原始 logits 形状为 `[1,1024,1024]`）：

```bash
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task" -w /task "$IMG" bash -lc '
  set -e
  upstream=/task/WeVisOne-VL-80ecbdddb9526727c312f2c837d97e0ddf04e01f
  export PYTHONPATH=/task/refdeps:$upstream:$PYTHONPATH
  python3 /sample/tests/probe_decoder.py reference weights "$upstream/demo/examples/images/parasol.jpg" probe
'
ssh wevis-board 'mkdir -p ~/WeVisOne-VL-4B/probe'
scp "$WORK/probe/input_ref_data.dat" wevis-board:WeVisOne-VL-4B/probe/
ssh wevis-board 'cd ~/WeVisOne-VL-4B && .venv/bin/python tests/probe_decoder.py board models/CV84X6/wevisone_vl_4b_mask_f16_bm1684x2.bmodel probe'
scp wevis-board:WeVisOne-VL-4B/probe/board.dat "$WORK/probe/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tests/probe_decoder.py scores probe
```
