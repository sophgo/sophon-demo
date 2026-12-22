# TTM R3 例程设计说明

## 1. 总体方案

**host/device 拆分**：R3 分解链路中的归一化（masked std scaler）、robust LOWESS-like 分解、分位数合并与反归一化留在主机用官方 PyTorch 代码执行（`tools/ttm_host_prepost.py`，与官方 eager 逐位一致），设备 BModel 只跑趋势/残差两个 forecaster（2 输入 2 输出，均 float32）。

这样做的原因：

- R3 的 LOWESS 分解在重 mask 窗口上病态：当 `median(|residual|)` 塌缩到 `1e-8` floor 时，Tukey 权重退化为硬选择器，导出图与 eager 之间约 `1e-6` 的归约顺序差会被放大为业务级偏差（BUG-015）；
- 主机侧逐窗口（batch=1）跑官方 PyTorch，逐位一致；设备只执行数值条件良好的 transformer forecaster（对 eager 约 `4e-7`，scaled 空间）；
- 拆分图只有 2 输入 2 输出，避免四输出图在 TPU-MLIR io_tag 下的地址重叠缺陷（BUG-016）。

数据流：

```text
原始 512 点窗口 + observed mask
   ↓ HostPrePost.preprocess（官方 PyTorch，逐窗口 batch=1）
scaled [1,512,1] , residual [1,90,1]                      float32
   ↓ BModel（SAIL / BMRT，只有两个 forecaster）
trend_quantile [1,9,30,1] , resid_quantile [1,9,30,1]    float32
   ↓ HostPrePost.postprocess（分位数合并 + 反归一化）
point [30] , quantiles [9,30]
```

## 2. 模型结构

配置 `512-30-dec-90-r3`（来自 `config.json`）：

| 项 | 值 |
|---|---|
| 参数量 | 1,414,514（FP32 约 5.7 MB） |
| 上下文 / 预测长度 | 512 / 30 |
| 通道 | 1（`common_channel`） |
| 归一化 | `scaling=std`（masked mean/std，主机侧完成；forecaster 内部为 NOPScaler） |
| 分解 | `decompose=true`，`robust_lowess_like`（高斯核 w=77，两轮 Tukey 重加权） |
| 趋势分支 | context 512，patch 64/stride 64，d_model 8，10 层，decoder 2 层 d_model 8 |
| 残差分支 | context 90，patch 9/stride 9，d_model 128，10 层，decoder 4 层 d_model 64 |
| 多分位数头 | 9 个分位数（0.1–0.9），`mq_hidden=8`，`mq_kernel_size=3` |
| 分位数合并 | `combine_quantiles_fast`（宽度按平方和开方重建，中位宽度置 0） |
| 注意力 / FFT | `self_attn=false`；`use_fft_embedding=true`（sincos 位置编码在图中展开） |

前向关键点（wrapper 按固定 commit 的 `_forward_decomposed` 逐步复刻）：

1. `scaler(past_values, past_observed_mask)` 得到 `scaled`、`loc`、`scale`（主机侧）；
2. `robust_lowess_like(scaled)`：高斯核平滑 → 去均值 → 两轮 Tukey bisquare 重加权（median/MAD 作为尺度）；（主机侧）
3. 残差信号 = `scaled[-90:] - trend[-90:]`；（主机侧）
4. 设备图：趋势预测器吃 `scaled`（512），残差预测器吃 `residual`（90），各自输出 9×30 分位数；
5. 点预测 = 两分支中位分位数（索引 4）之和，再反归一化；（主机侧）
6. 分位数按 `combine_quantiles_fast` 合并后反归一化。（主机侧）

导出时的两个坑（已固化在 `tools/export_onnx.py`）：

- **median**：torch 导出器没有 `aten.median.dim` 的 real-valued 下转，改用 `torch.topk(largest=False)` 取第 `k` 小元素。注意 `torch.median` 对偶数长度返回**偏小**的中间值（不是 numpy 的平均），512 是偶数，这个差别会直接改变 DC 保护项和 MAD 尺度，因此 `median_along_dim` 对偶数取 `k-2`。
- **epsilon**：导出器的图优化会把 fp32 上的 `x + 1e-8` 当成恒等加而删掉。LOWESS 的分母保护（`num/(den+eps)`）、MAD 尺度、分位数宽度项都依赖这些 eps，删掉后会出现 0/0 → NaN。导出使用 `optimize=False`。

## 3. ONNX → TPU-MLIR 适配

`tools/export_onnx.py --split` 导出 forecasters-only 图（opset 18 / IR 10，1933 节点），输入 `scaled [1,512,1]`、`residual [1,90,1]`，输出 `trend_quantile`、`resid_quantile` 各 `[1,9,30,1]`。`tools/prepare_tpu_onnx.py --split` 做**语义不变**的机械重写（opset 17 / IR 9，1087 节点）；其中 TopK 包裹仅在含 TopK 的全图上生效，拆分图无 TopK 节点（median 在主机），该步为空操作：

| 重写 | 原因 |
|---|---|
| onnxsim 常量折叠 | dynamo 导出留下大量 `Constant` 节点，折叠为 initializer 可显著减小图；同时校验图仍可推理 |
| `ReduceMean` 的 axes 由输入改为属性，opset 18 → 17 | TPU-MLIR 1.30.2 的优化 pattern 只匹配 opset<18 的算子形式，否则报 `Unsupport opset for ReduceMean` |
| `CastLike` → `Cast` | TPU-MLIR 没有 `CastLike` 导入器；目标 dtype 通过 ONNX shape inference 求出 |
| 非末轴 `TopK` 外包 `Transpose`/`Transpose` 回（仅全图需要，拆分图为空操作） | 转换器的 struct-optimise 会为非末轴 TopK 自动插转置，两个这样的 TopK 同时存在时触发 `Module.cpp:2120` 的重复命名 ASSERT；显式包裹后不再冲突 |

此外不做通用的 `version_converter`：opset 18→17 对 `Pad` 没有 adapter，直接转换会失败。

拆分图在 hospital 重 mask 窗口（原 TC-101 触发窗口）上，ORT 输出对官方 eager：`point max_abs 7.63e-06`、`quantile max_abs 1.05e-05`。

## 4. BModel 编译

`scripts/gen_{fp32,fp16}bmodel_mlir.sh`（`target` 可选 `cv186x`、`bm1688`、`bm1684x`）：

```bash
model_transform.py --model_name ttm_r3 \
    --model_def ../models/onnx/ttm_r3_tpu.onnx \
    --input_shapes "[[1,512,1],[1,90,1]]" \
    --output_names trend_quantile,resid_quantile \
    --mlir ttm_r3.mlir
model_deploy.py --mlir ttm_r3.mlir --quantize {F32,F16} --chip <target> \
    --model ttm_r3_<target>_<prec>_1b.bmodel
```

- 默认 `cv186x`，可传第一个参数换 target（脚本按大写建 `models/CV186X` 等目录）。
- FP32/FP16 使用拆分图均不需要量化表（LOWESS/scaler 已移出图，无 calibration 步骤）。
- 由于 TPU-MLIR 会给输出名加产生算子后缀，两端运行时按形状识别输出（两路 `[1,9,30,1]`，顺序为 trend、resid）。

实测产物（TPU-MLIR 1.30.2，sha256 见 `docs/test_report.md` §3.3/§3.7/§3.8）：

| 平台 | FP32 | FP16 |
|---|---|---|
| CV186X | `ttm_r3_cv186x_fp32_1b.bmodel`（12,767,232 B） | `ttm_r3_cv186x_fp16_1b.bmodel`（10,022,912 B） |
| BM1688 | `ttm_r3_bm1688_fp32_1b.bmodel`（12,767,232 B） | `ttm_r3_bm1688_fp16_1b.bmodel`（10,022,912 B） |
| BM1684X | `ttm_r3_bm1684x_fp32_1b.bmodel`（13,238,272 B） | `ttm_r3_bm1684x_fp16_1b.bmodel`（10,506,240 B） |

两者均为 1 net、单 subnet、单核，输入输出 float32。

## 5. 数据集与窗口

`tools/prepare_gift_data.py`：

- 从 `datasets/gift_eval/<dataset>/<freq>/data-*.arrow` 读取完整序列（HF 配置只有一个 `train` split，官方测试实例由序列尾部派生）；
- 对每条序列取**末尾** 542 点：前 512 为 `past_values`，后 30 为 `future_values`；
- 只保留窗口内全部有限的序列（GIFT-Eval 的缺失值在原始数据里是 NaN；本模型契约要求完整观测，不做插补）；
- 每个 `--spec` 最多输出 `--test_num`（默认 32）条，记录 `series_indices`、`window_offsets`、`split` 到 `metadata.json`；

`tools/gen_test_inputs.py --split` 在主机对每个窗口做 masked scaler + LOWESS（逐窗口 batch=1），输出 `<tag>_<idx>_scaled.npy`（512）、`<tag>_<idx>_residual.npy`（90），以及该 tag 的 `<tag>_loc.npy`/`<tag>_scale.npy`（形状 `[N,1,1]`，每窗口一行 scaler 统计量）。

## 6. Python 例程（`python/ttm_sail.py`）

- `sail.Engine(bmodel, dev_id, sail.IOMode.SYSIO)`，取第一个 graph；
- 构造时校验输入名集合恰为 `scaled`、`residual`，并按形状 `[1,9,30,1]` 定位两个 quantile 输出（trend 在前、resid 在后）；
- `preprocess`：读 `<tag>_scaled.npy`/`<tag>_residual.npy`，校验长度 512/90 与有限值，reshape 为 `[1,512,1]`/`[1,90,1]`；
- `postprocess`：reshape 为 `(9,30,1)`；
- 预热 5 次后逐窗口计时，输出与 C++ 完全相同的 summary；
- 输入既可以是单个 `<tag>_scaled.npy`，也可以是目录（按文件名排序）。

## 7. C++ 例程（`cpp/ttm_bmrt`）

- 只用 `bm_wrapper.hpp` / `npy.hpp`，无 `bmnn_utils.h`、无视觉依赖；
- `TTM` 类：`bm_dev_request` → `bmrt_create` → `bmrt_load_bmodel` → 取 net 名 → `bmrt_get_network_info` → `check_network()`（2 输入 2 输出、输入 `[1,512,1]`/`[1,90,1]` float32 并按形状定位 scaled/residual 输入索引、输出各 2700 float 并按元素数定位 trend/resid 输出索引）→ 分配设备张量；
- `forecast()`：拷贝 scaled/residual 到设备、`bmrt_launch_tensor`、`bm_thread_sync`、`bm_memcpy_d2s` 两路 quantile；
- `release()` 对称释放设备张量、bmrt 与 device handle，析构自动调用；
- `main.cpp`：手工解析 `--bmodel/--input/--dev_id/--output_dir`，支持单个 `_scaled.npy` 或目录，同样的预热与分段计时，输出 `{9,30,1}` 的 `<name>_trend_quantile.npy` / `<name>_resid_quantile.npy`；
- SoC 交叉编译：`cmake -S . -B build -DTARGET_ARCH=soc -DSDK=<soc-sdk>`。SE9 SDK 的 `lib/libstdc++.so` 是 0 字节占位文件，必须链接 `-l:libstdc++.so.6`。

## 8. 精度与性能工具

| 工具 | 作用 |
|---|---|
| `tools/eval_baseline.py` | 官方 PyTorch R3 前向，生成冻结基线 `predictions_tail.npz`（及 `.meta.json`，需 granite-tsfm 源码） |
| `tools/check_wrapper.py` | wrapper 与官方 eager 前向逐窗口对比，确认导出复刻无误 |
| `tools/compare_onnx.py` | ONNX Runtime 推理（含主机预处理/合并）vs 冻结 PyTorch 基线 |
| `tools/eval_metrics.py` | 读两端输出，算 MSE/MAE/RMSE/wql；拆分图输出自动用 `loc/scale` 主机合并，可带 `--reference` 做对齐 |
| `tools/ttm_host_prepost.py` | 主机预处理（scaler+LOWESS）与后处理（分位数合并+反归一化） |
| `tools/gen_test_inputs.py` | 窗口 NPZ → 每窗口拆分输入 `.npy`（含 `loc`/`scale`） |

计时口径（两端相同）：预热 5 次不计；`preprocess` 从读文件到输入校验完成，`inference` 只包含一次前向（Python `net.process`，C++ launch+sync），`postprocess` 包含 reshape 与落盘；`total` 为整轮墙钟，`windows/s = 窗口数 / total`。

## 9. 已知限制

- 静态 shape：只支持 1 batch、1 通道、512→30；其他长度需重新导出/编译。
- 设备图只接受归一化后的 scaled/residual；主机预处理使用官方 PyTorch，要求完整观测窗口，不做缺失值插补。
- 合并后的分位数单调性：FP32/FP16 64/64 窗单调。
- BModel 输出名带 TPU-MLIR 产生算子后缀属于编译器行为，不是例程契约的一部分。
