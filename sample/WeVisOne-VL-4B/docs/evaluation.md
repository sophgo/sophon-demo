# 精度、计时与组件诊断

## 生成官方 FP32 参考

先完成[环境与原始模型](compilation.md#环境与原始模型)，包括下载腾讯代码、完整权重和测试图。在同一宿主 shell 中使用其中的 `SAMPLE`、`WORK` 和 `IMG`。仅做评分时可以跳过 BModel 编译。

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

## 对比板端输出

在板上执行 `./scripts/auto_test.sh -m soc_test -t CV84X6` 后，从宿主取回结果。以下命令沿用 [Python 部署说明](../python/README.md) 中的 SSH 别名和目录。

```bash
scp -r wevis-board:WeVisOne-VL-4B/board-results "$WORK/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tools/evaluate.py reference board-results
```

两侧均需 `referring/result.json`、`matting/result.json`，并为每个抠图实例提供 `matting/alpha-<序号>.npy`。参考文件由上一步生成。评分程序核对图像像素哈希、提示词、任务和图像大小，再以最大总框 IoU 一一匹配实例；缺失或多出的实例计入分母，实例数不符时返回非零。mask IoU 采用 0.5 阈值，alpha MAE 为匹配实例的平均绝对误差。

## 计时

在板端例程根目录运行以下命令，复现主 README 的性能表。每个任务加载一次模型，预热 1 次，打印随后 3 次测量值及算术平均值。

```bash
.venv/bin/python scripts/benchmark.py referring
.venv/bin/python scripts/benchmark.py matting
```

首 token 延迟从视觉语言主干开始预填充计到返回首 token，包含视觉编码。生成速度按后续 KV 解码步数（含产生 EOS 的一步）除以该段耗时计算。四段计时从打开图像到返回结果数组，单位为 ms，模型加载与输出写盘在计时区间外。

- `decode_time` 包含读取 PNG、解码并转换为 RGB。
- `preprocess_time` 包含从 RGB 图像和目标描述生成提示词、token 和视觉输入。
- `inference_time` 包含主干预填充与逐 token 解码，抠图时还包含像素解码器调用及其数据传输。
- `postprocess_time` 包含文本与框解析、像素解码器输入准备及 alpha 还原。

### 整体耗时

批量入口对每项任务预热 1 次、计时 3 次。定位的三次实测为 1.499、1.545、1.500 秒，抠图为 1.905、1.903、1.898 秒。耗时含图像和提示词处理、数据传输、主干推理、坐标解析及生成 alpha 数组。另在板端例程目录用 Bash `time` 记录从启动独立进程到写盘退出的耗时，各任务运行一次，分别为 19.421 和 19.688 秒。

```bash
for task in referring matting; do
  time .venv/bin/python python/inference.py --task "$task" --image datasets/parasol.png \
    --query 'the red umbrella in the lower center' --output "results/cold-$task"
done
```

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
ssh wevis-board 'mkdir -p ~/WeVisOne-VL-4B/probe'
scp "$WORK/probe/input_ref_data.dat" wevis-board:WeVisOne-VL-4B/probe/
ssh wevis-board 'cd ~/WeVisOne-VL-4B && .venv/bin/python tests/probe_decoder.py board models/CV84X6/wevisone_vl_4b_mask_f16_bm1684x2.bmodel probe'
scp wevis-board:WeVisOne-VL-4B/probe/board.dat "$WORK/probe/"
docker run --rm -v "$SAMPLE:/sample:ro" -v "$WORK:/task:ro" -w /task "$IMG" \
  python3 /sample/tests/probe_decoder.py scores probe
```
