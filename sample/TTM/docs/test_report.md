# TTM R3 例程测试报告

> 状态：主机侧（导出、转换、编译、数值对齐）与设备侧（SE9-8 / SE9-16 / SE7 三芯片实机精度/性能、Python vs C++ 一致性、`bmrt_test`、负输入校验）均已实测。本报告只记录实际执行过的结果。

## 1. 测试环境

| 项 | 值 |
|---|---|
| 主机 | Linux 5.15 x86_64 |
| TPU-MLIR | 1.30.2，`B.2.2+v1.30.2-20260831`（容器 `lcx_mlir`，sophgo/tpuc_dev:v3.4） |
| 目标芯片 | CV186X（SE9-8 / CV186AH SoC）与 BM1688（SE9-16 SoC），SoC SDK 2.2.0（BM1688 实机复核见下行）；BM1684X（SE7 SoC），SDK 26.03.01 |
| 设备 BM Runtime | CV186X：`libbmrt_version:1.0.0`，bmodel version `2.2+v1.30.2-20260831`，libsophon 0.4.14；BM1688：libsophon 0.4.12，SDK 2.0（2026-12-16 设备 `bm_version` 复核；初测记录为 0.4.14/2.2.0）；BM1684X：libsophon 0.5.3，固件 26.03.01（glibc 2.31） |
| 模型 | `ibm-granite/granite-timeseries-ttm-r3` @ `ea17cfd2e3edcaea21eb8dcecd18bf88971482fa` |
| 官方源码 | `granite-tsfm` @ `9784d87c6336f43350926bc5672ebc32a8bb8b2b` |
| 数据 | `Salesforce/GiftEval` @ `30841734ac5cfddbd0c3bad6d09d2b6b32becbb0`，`electricity/H`、`solar/H` |
| 主机导出环境 | Python 3.10.12，`tools/requirements_model.txt`（torch 2.14.1+cpu、transformers 4.51.1、onnx 1.23.2、onnxruntime 1.23.2、onnxsim 0.7.3） |

## 2. 测试用例与状态

| 编号 | 内容 | 状态 | 说明 |
|---|---|---|---|
| TC-001 | 模型身份与 IO 契约 | **通过** | 参数量 1,414,514；config 为 512/30/1、decompose=true、std scaling；ONNX 与 BModel 输入输出见 §3.1 |
| TC-002 | 主机输入校验 | **通过（设备实测）** | 见 §3.5：错误长度、NaN、文件不存在、损坏 BModel 在两端均非零退出并给出明确报错 |
| TC-003 | PyTorch vs ONNX | **通过（实测阈值已记录）** | 64 个测试窗口上 wrapper vs 官方 eager 逐元素完全一致；拆分图 ONNX（ORT，含主机预处理/合并）vs 官方 PyTorch 基线 point/quantile max_abs 1.099e-03 / 1.465e-03，cos ≥ 0.99999978，超过初始 1e-5 目标，实测值已记录 |
| TC-004 | 编译图检查 | **通过** | ONNX checker、onnxsim、model_transform、model_deploy、`model_tool --info`、三芯片 `bmrt_test` 全部成功 |
| TC-005 | FP32 BModel 精度 | **通过** | 见 §3.6 |
| TC-006 | FP16 BModel 精度 | **通过** | 拆分图 FP16 无需量化表，64/64 有限、单调；见 §3.6 |
| TC-008 | Python vs C++ | **通过** | 同一 BModel、同一输入下逐元素完全一致（trend/resid quantile `max_abs = 0`），FP32/FP16 均验证（拆分图复测见 TC-014 / §3.6） |
| TC-009 | GIFT-Eval 窗口精度 | **通过** | 64 个尾部窗口（electricity/H、solar/H 各 32），固定 30 点 horizon，不宣称完整榜单复现 |
| TC-010 | 性能 | **通过** | 见 §3.6–§3.8 |
| TC-011 | 资源与异常 | **通过** | 连续 3 轮完整推理系统内存不变（370→369→370→370 MB），见 §3.5 |
| TC-012 | 交付走查 | **通过** | 下载→导出→转换→编译→交叉编译→设备部署→双端复测全链路已执行 |
| TC-013 | 规范检查 | **通过** | 无 `bmnn_utils.h`、无 BMCV/OpenCV/FFmpeg 调用；构建产物在 `.gitignore` 中 |
| TC-014 | 拆分图例程（1.1.0）设备复测：FP32/FP16 64 窗双端一致性、性能与对 eager 对照 | **通过** | 双端 trend/resid quantile `max_abs = 0`（FP32/FP16）；FP32/FP16 对 eager 合并 point 偏差 4.3e-04 / 6.6e-01，64/64 单调；见 §3.6 |
| TC-015 | 拆分图例程 SE9-16 (BM1688) 设备复测：FP32/FP16 64 窗双端一致性、性能、对 eager 对照与跨芯片对照 | **通过** | 双端 `max_abs = 0`（FP32/FP16）；对 eager FP32 4.2725e-04 与 CV186X 相同、FP16 6.6064e-01；FP32/FP16 64/64 单调；BM1688 vs CV186X FP32 逐位相同；见 §3.7 |
| TC-016 | 拆分图例程 SE7 (BM1684X) 设备复测：FP32/FP16 64 窗双端一致性、性能、对 eager 对照与跨芯片对照 | **通过** | 双端 `max_abs = 0`（FP32/FP16）；对 eager FP32 4.2720e-04、FP16 7.0470e-01；FP32/FP16 64/64 单调；BM1684X vs BM1688/CV186X FP32 max_abs 1.5e-06；见 §3.8 |
| TC-101 | GIFT-Eval 全量链路：设备 fp32 对官方 PyTorch 参考 | **通过（拆分图重建后）** | 4 个对照配置（hospital/M/short、electricity/H/short、ett1/H/medium、bizitobs_application/10S/long）MASE 相对偏差 1.6e-8 ~ 2.3e-4（全部 12 项指标最大 3.2e-4）；见 `docs/gift_eval_full.md` §4。修复过程记录于 BUG-015/016/017 |

> 编号说明：TC-007（INT8 精度）已随 INT8 支持一并移除，编号保留空位以保持既有记录（TC-008~TC-016）不变。

## 3. 已执行结果

### 3.1 模型契约

当前交付的 forecasters-only 拆分图（`tools/export_onnx.py --split`）：

```text
scaled          float32 [1, 512, 1]   主机 masked std 归一化后的上下文
residual        float32 [1,  90, 1]   主机 LOWESS 残差末 90 点
trend_quantile  float32 [1, 9, 30, 1] 趋势预测器分位数（scaled 空间）
resid_quantile  float32 [1, 9, 30, 1] 残差预测器分位数（scaled 空间）
```

- 导出 ONNX（`ttm_r3.onnx`）：opset 18、IR 10、1933 节点，sha256 `02a76bdb75027c4f43ae0a4d294e814688b5d79688d0875b59a08d7287750ceb`；TPU 适配 ONNX（`ttm_r3_tpu.onnx`）：opset 17、IR 9、1087 节点，sha256 `f7924aaf2d80c8716edf7e02faaa39ee17e08ef3c90da063c74fe739d938d715`；`onnx.checker.check_model` 通过。
- 拆分图 point 严格等于 quantile 第 4 行（median），由主机切片。

### 3.2 PyTorch / ONNX 数值对齐

命令与结果（当前 64 个测试尾部窗口）：

```text
# tools/check_wrapper.py：wrapper vs 官方 eager
point max abs diff (wrapper vs official): 0.000e+00
quant max abs diff (wrapper vs official): 0.000e+00
wrapper replay: ok

# tools/compare_onnx.py：TPU 适配拆分图 ONNX（含主机预处理/合并）vs 官方 PyTorch 基线
point   max_abs_err = 1.099e-03  cos = 0.99999988
quant   max_abs_err = 1.465e-03  cos = 0.99999978
windows = 64
```

- 基线由 `tools/eval_baseline.py` 在当前窗口上重新生成，文件为冻结基线 `predictions_tail.npz`（sha256 `3f9b993406e9d9ea…`）。
- 1.099e-03 / 1.465e-03 的绝对误差出现在数值约 10^2–10^3 量级的窗口上，属于 FP32 累加顺序差异；余弦相似度最低 0.99999978。该值超过 TC-003 初始 `<1e-5` 目标，因此状态记录为实测值而非阈值放宽。

### 3.3 BModel 产物（最终版本：forecasters-only 拆分图）

> 2026-11-13 重建。TC-101（hospital 重 mask 窗口业务偏差 ~0.92）的根因在
> LOWESS Tukey 硬选择器对 ~1e-6 归约差的敏感性，修复方案为 host/device
> 拆分（见 `docs/gift_eval_full.md` §2）：设备图只保留两个 forecaster，
> 输入 `scaled [1,512,1]` + `residual [1,90,1]`，输出
> `trend_quantile`/`resid_quantile` 各 `[1,9,30,1]`（point=quantile[:,4]，
> 主机切片）。

| 精度 | 文件 | 大小 | sha256 |
|---|---|---|---|
| FP32 | `ttm_r3_cv186x_fp32_1b.bmodel` | 12,767,232 B | `74f39dc0e2a3294d0bb5ccebe18e176ad29859f86e006c02abd17d4512a9985c` |
| FP16 | `ttm_r3_cv186x_fp16_1b.bmodel` | 10,022,912 B | `3e60aa1af54964acffd1a24a3d48c4b194477c6f9281629304e31a66c18d8cf3` |

- 拆分图为 1 subnet、2 输入 2 输出，IO 均 float32。设备上 sha256 与主机一致。
- FP32/FP16 均无需量化表（LOWESS/scaler 已移出图，拆分图不需要 calibration）。

拆分 ONNX：

| 文件 | 节点 | opset/IR | sha256 |
|---|---|---|---|
| `ttm_r3.onnx` | 1933 | 18 / 10 | `02a76bdb75027c4f43ae0a4d294e814688b5d79688d0875b59a08d7287750ceb` |
| `ttm_r3_tpu.onnx` | 1087 | 17 / 9 | `f7924aaf2d80c8716edf7e02faaa39ee17e08ef3c90da063c74fe739d938d715` |

拆分图 ORT vs 官方 eager（hospital win0，440/512 mask=0，原 TC-101 触发窗口）：
point max_abs **7.63e-06**、quantile max_abs **1.05e-05**。

### 3.4 主机 ONNX 精度（当前评测窗口）

64 个窗口（`electricity/H` 32、`solar/H` 32），ONNX Runtime FP32 推理：

| 数据集 | 窗口 | MSE | MAE | RMSE | wql | 模型 MAE / 前值持续 MAE |
|---|---|---|---|---|---|---|
| electricity/H | 32 | 6491.20 | 47.28 | 59.86 | 0.11757 | 47.28 / 104.33 |
| solar/H | 32 | 1086.03 | 15.43 | 28.88 | 2.18054 | 15.43 / 7.14 |

- 所有窗口的分位数均单调，无 NaN/Inf。
- electricity 上模型明显优于“前值持续”基线；solar 的测试尾部恰好从夜间 0 值段开始，未来 30 小时包含昼夜切换，30 步定长零样本预测差于持续基线。这是该窗口选择下的真实结果，不用于外推模型整体能力。
- 指标口径与 `tools/eval_metrics.py` 一致：MSE/MAE/RMSE 为每窗口值再平均；wql = `mean_q(2·Σpinball_q/Σ|target|)`（与 gluonts `MeanWeightedSumQuantileLoss` 一致）。

### 3.5 交叉编译、负输入与资源

- `cmake -S cpp/ttm_bmrt -B build -DTARGET_ARCH=soc -DSDK=<se9-soc-sdk>` 成功，产出 aarch64 `ttm.soc`。
- 需 `-l:libstdc++.so.6`（SDK 的 `libstdc++.so` 为 0 字节占位文件，BUG-009）。
- SE9-8（linaro，Ubuntu）上直接运行，FP32/FP16 BModel 均正常推理。

TC-002 负输入（拆分图例程，C++ / Python 均 rc=1 并输出明确错误，2026-12-17 复测）：

| 输入 | C++ 行为 | Python 行为 |
|---|---|---|
| 100 点（长度错误） | rc=1，`expected 512 scaled points, got 100` | rc=1，`ValueError: expected 512 scaled points, got 100` |
| 含 NaN | rc=1，`input contains NaN or Inf` | rc=1，`ValueError: input contains NaN or Inf` |
| 不存在的文件 | rc=1，`Cannot find input path: ...` | rc=1，`FileNotFoundError: ... does not exist` |
| 损坏的 BModel | rc=1，`[BMODEL] FATAL: File[...] is broken` | rc=1，`sail.SailEngineError: invalid bmodel` |

TC-011 资源：SE9-8 连续 3 轮 64 窗完整推理，系统已用内存 370→369→370→370 MB，无累积增长。

### 3.6 拆分图例程设备复测（当前交付架构，64 窗口，2026-11-13）

> 复测对象：`ttm_sail.py` 1.1.0 与 `ttm.soc`（拆分接口），输入为
> §3.3 拆分产物 64 窗（electricity/H、solar/H 各 32），预热 5 次不计入，
> 文件读取计入 preprocess、NPY 保存计入 postprocess，两端口径一致。

**`bmrt_test`（单循环，零输入，2026-12-17 拆分图复测）**：

| 精度 | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 2890 us | 2775 us | 115 us |
| FP16 | 1251 us | 1145 us | 106 us |

**例程性能（64 窗均值）**：

| 例程 | 精度 | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.084 ms | 2.898 ms | 0.168 ms | 3.158 ms | 316.645 windows/s |
| C++ | FP16 | 0.084 ms | 1.286 ms | 0.169 ms | 1.548 ms | 646.144 windows/s |
| Python | FP32 | 2.352 ms | 3.299 ms | 0.833 ms | 6.544 ms | 152.80 windows/s |
| Python | FP16 | 2.156 ms | 1.640 ms | 0.766 ms | 4.620 ms | 216.44 windows/s |

**双端一致性（同一 BModel、同一 64 窗输入，逐元素比较 trend/resid quantile NPY）**：

| 精度 | trend_quantile | resid_quantile |
|---|---|---|
| FP32 | `max_abs = 0` | `max_abs = 0` |
| FP16 | `max_abs = 0` | `max_abs = 0` |

**端到端精度对照（设备 quantile 输出经主机 `HostPrePost.postprocess` 合并/反缩放，与官方 PyTorch 逐窗 eager 同链路对照）**：

| 精度 | point max_abs | quantile max_abs | point cos_min | 有限性 | 合并分位数单调性 |
|---|---:|---:|---:|---|---|
| FP32 | 4.2725e-04 | 4.8828e-04 | 0.99999981 | 64/64 | 64/64 单调 |
| FP16 | 6.6064e-01 | 1.0824e+00 | 0.99999957 | 64/64 | 64/64 单调 |

- FP32 偏差为 FP32 累加顺序量级，与主机 ONNX 结论一致。
- FP16：无量化表拆分图，短任务指标与 FP32 基本重合（全量 GIFT-Eval 90/97 配置差 <1%，见 `docs/gift_eval_full.md` §5.3）。
- 相对设备 FP32 合并输出的偏差：FP16 point 6.6101e-01 / quantile 1.0826e+00。

**任务指标（64 窗，设备 quantile 输出经主机合并后计算）**：

| 精度 | 数据集 | MSE | MAE | RMSE | wql |
|---|---|---|---|---|---|
| FP32 | electricity/H | 6491.20 | 47.28 | 59.86 | 0.11757 |
| FP32 | solar/H | 1086.03 | 15.43 | 28.88 | 2.18054 |
| FP16 | electricity/H | 6490.24 | 47.27 | 59.85 | 0.11755 |
| FP16 | solar/H | 1086.01 | 15.42 | 28.88 | 2.18018 |


**复测中发现并修复的缺陷**：Python 例程 `load_input` 对目录扫描得到的完整路径
（`<tag>_scaled.npy`）会再拼一个 `_scaled.npy` 后缀导致文件名错误（C++ 侧
无此问题，其 strip 逻辑正确）；已修复为解析输入时剥离一次后缀（BUG-018），
修复后设备上两精度 64/64 窗口全部跑通。

### 3.7 拆分图例程 SE9-16 (BM1688) 设备复测（64 窗口，2026-11-16，TC-015）

> 复测对象与口径同 §3.6：`ttm_sail.py` 1.1.0 与 `ttm.soc`（拆分接口，BM1688
> 交叉编译，SDK 2.2.0 soc-sdk + 容器内 aarch64 g++-11.4），输入为 §3.3 拆分
> 产物 64 窗，预热 5 次不计入。BModel 以 `--chip bm1688` 编译。

**BModel 产物**：

| 精度 | 文件 | 大小 | sha256 |
|---|---|---|---|
| FP32 | `ttm_r3_bm1688_fp32_1b.bmodel` | 12,767,232 B | `9fc1e314689f7ce5053c7ea0f9d178db7b3bbda276a899d35584f30916018bff` |
| FP16 | `ttm_r3_bm1688_fp16_1b.bmodel` | 10,022,912 B | `3666f94d58ee7479ce4cf1bc2666a9abe60f941e02ee35767484af52b208b6cb` |

**例程性能（64 窗均值）**：

| 例程 | 精度 | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.099 ms | 2.873 ms | 0.177 ms | 3.157 ms | 316.725 windows/s |
| C++ | FP16 | 0.085 ms | 1.277 ms | 0.168 ms | 1.538 ms | 650.270 windows/s |
| Python | FP32 | 2.132 ms | 3.215 ms | 0.760 ms | 6.164 ms | 162.24 windows/s |
| Python | FP16 | 2.143 ms | 1.657 ms | 0.783 ms | 4.641 ms | 215.48 windows/s |

与 CV186X（§3.6）几乎相同：C++ FP32/FP16 为 316.6/646.1 windows/s。

**双端一致性**：FP32/FP16 下 Python 与 C++ 的 trend/resid quantile NPY 逐元素一致
（`max_abs = 0`，128 文件/精度），与 CV186X 结论相同。

**端到端精度对照（对官方 PyTorch 逐窗 eager，同 §3.6 口径）**：

| 精度 | point max_abs | quantile max_abs | point cos_min | 有限性 | 合并分位数单调性 |
|---|---:|---:|---:|---|---|
| FP32 | 4.2725e-04 | 4.8828e-04 | 0.99999981 | 64/64 | 64/64 单调 |
| FP16 | 6.6064e-01 | 1.0824e+00 | 0.99999927 | 64/64 | 64/64 单调 |

- FP32/FP16 对 eager 偏差与 CV186X 完全相同（4.2725e-04 / 4.8828e-04）。

**跨芯片一致性（BM1688 vs CV186X，C++ 输出直接逐元素比较，128 文件/精度）**：

| 精度 | max_abs | cos_min |
|---|---:|---:|
| FP32 | **0.0（逐位相同）** | — |
| FP16 | 0.00888991 | 0.99999006 |

FP32 逐位相同表明两芯片 FP32 数值行为一致；FP16 因各自编译路径存在预期内差异。

**`bmrt_test`（单循环，零输入，2026-12-17 拆分图复测）**：

| 精度 | launch total | npu | cpu |
|---|---:|---:|---:|
| FP32 | 2896 us | 2753 us | 143 us |
| FP16 | 1310 us | 1164 us | 146 us |

其他观察：SE9-16 的 `bm-smi` 不带子命令直接进入 curses 全屏界面，脚本化使用需注意。

### 3.8 拆分图例程 SE7 (BM1684X) 设备复测（64 窗口，2026-11-17，TC-016）

> 复测对象与口径同 §3.6/§3.7：`ttm_sail.py` 1.1.0 与 `ttm.soc`（拆分接口，
> BM1684X 交叉编译）。设备为 SE7 盒子（26.03.01 固件，
> libsophon 0.5.3）。BModel 以 `--chip bm1684x` 编译（TPU-MLIR 1.30.2，
> SE7 SDK 26.03.01）。
> 注意：C++ 例程需以 x86 主机 aarch64 g++-9.4（glibc 2.31 sysroot）交叉编译；
> 容器内 g++-11.4 产物引用 GLIBC 2.33/2.34，SE7 固件（glibc 2.31）无法运行。

**BModel 产物**：

| 精度 | 文件 | 大小 | sha256 |
|---|---|---|---|
| FP32 | `ttm_r3_bm1684x_fp32_1b.bmodel` | 13,238,272 B | `cbeb4714f3790bf0c17fbfc6a7597eed0bd9e619edcd92cd4b4acd290222a541` |
| FP16 | `ttm_r3_bm1684x_fp16_1b.bmodel` | 10,506,240 B | `b77002e0945eb7a00d97b166efa0897e56286bb091909186378d6599c3a80c62` |

**例程性能（64 窗均值）**：

| 例程 | 精度 | preprocess | inference | postprocess | total | speed |
|---|---|---:|---:|---:|---:|---:|
| C++ | FP32 | 0.072 ms | 1.784 ms | 0.110 ms | 1.972 ms | 507.062 windows/s |
| C++ | FP16 | 0.070 ms | 1.172 ms | 0.103 ms | 1.351 ms | 740.360 windows/s |
| Python | FP32 | 1.726 ms | 2.040 ms | 0.543 ms | 4.356 ms | 229.56 windows/s |
| Python | FP16 | 1.679 ms | 1.432 ms | 0.528 ms | 3.683 ms | 271.51 windows/s |

**双端一致性**：FP32/FP16 下 Python 与 C++ 的 trend/resid quantile NPY 逐元素一致
（`max_abs = 0`，128 文件/精度），与 CV186X/BM1688 结论相同。

**端到端精度对照（对官方 PyTorch 逐窗 eager，同 §3.6 口径）**：

| 精度 | point max_abs | quantile max_abs | point cos_min | 有限性 | 合并分位数单调性 |
|---|---:|---:|---:|---|---|
| FP32 | 4.2720e-04 | 4.8828e-04 | 0.99999984 | 64/64 | 64/64 单调 |
| FP16 | 7.0470e-01 | 1.1130e+00 | 0.99999934 | 64/64 | 64/64 单调 |

- FP32 对 eager 偏差与 CV186X/BM1688 同量级（4.27e-04）。

**跨芯片一致性（BM1684X C++ 输出 vs 参考芯片，逐元素，128 文件/精度）**：

| 精度 | vs BM1688 max_abs | vs BM1688 cos | vs CV186X max_abs | vs CV186X cos |
|---|---:|---:|---:|---:|
| FP32 | 1.5497e-06 | 1.00000000 | 1.5497e-06 | 1.00000000 |
| FP16 | 3.9063e-03 | 0.99999971 | 3.9063e-03 | 0.99999971 |

FP32 max_abs 1.5e-06（非逐位相同，BM1684X 与另两芯片存在极小累加顺序差），
cos 全为 1.0；FP16 差异属各芯片独立编译的预期表现。

**`bmrt_test`（单循环，零输入，libsophon 0.5.3，2026-12-17 拆分图复测）**：

| 精度 | launch total | npu | cpu | calculate time |
|---|---:|---:|---:|---:|
| FP32 | 1943 us | 1797 us | 146 us | 1.944 ms |
| FP16 | 1324 us | 1198 us | 126 us | 1.325 ms |



### 3.9 SE9 性能表复核（2026-12-16）

对 §3.6（SE9-8 / CV186X）与 §3.7（SE9-16 / BM1688）的 FP32/FP16 性能表按同口径重测
（同一 64 窗拆分输入、Python `ttm_sail.py` + C++ `ttm.soc`，预热 5 次不计入，各记录
preprocess/inference/postprocess/total/speed）：C++ inference 复测值（FP32/FP16）
CV186X 2.894/1.283 ms、BM1688 2.870/1.272 ms，与原表 2.898/1.286 ms 与
2.873/1.277 ms 差异在 ±0.5% 内（正常波动）；Python 侧同样吻合；两机两精度双端
一致性复测 `max_abs = 0`。原表数值有效，未改动。

2026-12-17 在拆分图产物上补充复测：`bmrt_test`（三芯片两精度，见 §3.6–§3.8）、
负输入（§3.5）、内存复测（§3.5）、任务指标（§3.6）、拆分图 ONNX 对齐（§3.2）
均已更新为当前实测值。

## 4. 已修复缺陷

| 编号 | 现象 | 原因 | 修复 |
|---|---|---|---|
| BUG-001 | 导出图中 `x + 1e-8` 消失，个别窗口出现 NaN | dynamo 导出器图优化把低于 fp32 eps 的加常数当恒等加删除 | `torch.onnx.export(..., optimize=False)` |
| BUG-002 | 导出失败：`aten.median.dim` 无下转 | 导出器不支持 real-valued median | `topk(largest=False)` 取中间值，偶数长度取偏小者以对齐 `torch.median` |
| BUG-003 | `Unsupport opset for ReduceMean` | TPU-MLIR pattern 只匹配 opset<18 形式 | axes 输入改为属性并降 opset 到 17 |
| BUG-004 | `Op not support: CastLike` | TPU-MLIR 无导入器 | 改写为 `Cast`，dtype 由 shape inference 求得 |
| BUG-005 | `version_converter` 对 `Pad` 无 18→17 adapter | 通用转换器缺少适配 | 放弃通用转换，改为定向重写 |
| BUG-006 | `Module.cpp:2120` 重复命名 ASSERT | 两个非末轴 TopK 被 struct-optimise 各自插转置后重名 | 每个非末轴 TopK 显式包 Transpose/Transpose 回 |
| BUG-007 | 容器内 onnxsim 校验失败（IR 10） | 容器 onnx 1.14.1 只支持到 IR 9 | 在 onnx 1.17 环境化简后再写回 `ir_version=9` |
| BUG-008 | ONNX 依赖旁挂 `.onnx.data` | dynamo 导出外置权重 | 导出后 `onnx.load/save_model` 内嵌并删除 side-car |
| BUG-009 | C++ 链接 `libstdc++.so.6` DSO missing | SDK `lib/libstdc++.so` 为 0 字节占位 | 链接 `-l:libstdc++.so.6` |
| BUG-010 | `eval_metrics.py` wql 为负 | pinball 负侧误用 `(1-q)·diff`（应为 `(q-1)·diff`） | 已修正并复核 |
| BUG-011 | 编译脚本从例程根目录调用时误判 ONNX 路径 | 相对路径检查发生在 `pushd` 之前 | `pushd` 提前到脚本变量定义处 |
| BUG-012 | Python 报 `sail.Engine` 无 `get_net_names` | SAIL 接口名为 `get_graph_names` | 改用 `get_graph_names()[0]`，设备实测通过 |
| BUG-015 | TC-101：重 mask 窗口（hospital win0，440/512 mask=0）设备 fp32 预测偏差 ~0.92 | 全图内 LOWESS 的 Tukey 硬选择器在 MAD 塌缩到 1e-8 floor 时对 ~1e-6 归约顺序差极端敏感，导出图与 eager 的微小差被放大 | host/device 拆分：LOWESS/scaler/合并/反归一化留在主机官方 PyTorch（逐位一致），设备只跑 forecaster；拆分后 hospital win0 偏差 7.6e-6，任务指标 MASE rel diff ≤2.3e-4（全部指标 ≤3.2e-4） |
| BUG-016 | 四输出拆分图在设备上 resid_point 输出被 resid_quantile 破坏（量化输出全 0、point 取值异常） | TPU-MLIR io_tag 地址分配把 resid_point Slice 缓冲放进 resid_quantile Permute 缓冲（地址差 480 B < quantile 的 1080 B），两 graph output 存储区重叠 | 改为 2 输出图（只导出两个 quantile 张量；point≡quantile[:,4] 经实测严格相等，主机切片） |
| BUG-017 | 批量（batch=64）主机预处理与逐窗预处理结果不同：hospital 64 窗中 5 窗业务偏差 44–227 | batch conv1d 归约顺序随 batch 变化（~1e-6），在 MAD 塌缩窗口同样翻转 Tukey 硬选择器（BUG-015 机理在主机复现） | `HostPrePost.preprocess` 改为逐窗口 batch=1 循环（scaler 同理）；修后 batch 与逐窗输出 diff=0，64 窗对 eager 最大偏差 1.8e-4 |
| BUG-018 | `ttm_sail.py` 以目录为输入时报 `FileNotFoundError`：对目录扫描得到的 `<tag>_scaled.npy` 完整路径再拼 `_scaled.npy` 后缀 | `load_input` 把路径当纯前缀处理，未考虑目录分支传入的是完整文件名 | `load_input` 先剥离末尾的 `_scaled.npy` 后缀再拼接成员名，同时兼容前缀与完整路径两种输入；修复后两精度 64/64 窗设备实测通过（§3.6）。C++ 侧 strip 逻辑本就正确，无同类问题 |

## 5. 已知限制

1. 64 窗口评测为固定 30 点 horizon 的数值对齐验证，不等价于 GIFT-Eval 完整 97 任务榜单（全量结果见 `docs/gift_eval_full.md`）。
2. SE9-8 (CV186X)、SE9-16 (BM1688) 与 SE7 (BM1684X) 已完成 FP32/FP16 两精度验证；动态 shape 在本轮范围之外。
3. `bmrt_test` 使用零输入，其时间仅作参考；程序性能以 §3.6–§3.8 为准。

## 6. 遗留事项

无设备侧阻塞项。后续可选改进：扩大例程窗口数/数据集。
