# TTM R3 全量 GIFT-Eval 评测（官方协议，97 配置）

> 状态：协议与执行链路已完成；SE9-8 实机两种精度（fp32/fp16）各
> 97/97 配置全量跑完，结果见 §5。
> 参考脚本：主机侧评测驱动（不属于 sample 交付物，复现方法见 §6）。

## 1. 评测口径

完全采用官方 GIFT-Eval 协议（gift-eval commit `ae3c634`，granite-tsfm commit
`9784d87`）：

| 项目 | 取值 |
|---|---|
| 配置数 | 97 = 55 个 short 配置 + 21 个数据集 × (medium, long) |
| 数据 | `Salesforce/GiftEval`，revision `30841734ac…`（本地 1.5 GB 全量） |
| 切窗 | 官方 `gift_eval.data.Dataset`：short 每序列 1 个窗口（M4 同）；其余 `min(max(1,ceil(0.1·min_len/H)),20)` 个尾部滚动窗口，distance=H |
| horizon | M=12, W=8, D=30, H/T=48, S=60；M4 另有 A=6,Q=8,M=18,W=13,D=14,H=48；medium=×10，long=×15 |
| 评估函数 | `gluonts.model.evaluate_model(axis=None, mask_invalid_label=True, allow_nan_forecast=False, seasonality=get_seasonality(freq))` |
| 指标 | 官方 12 项：MSE[mean], MSE[0.5], MAE[mean], MAE[0.5], MASE[0.5], MAPE[0.5], sMAPE[0.5], MSIS, RMSE[mean], NRMSE[mean], ND[0.5], mean_weighted_sum_quantile_loss(0.1…0.9) |
| 输出 | 官方 23 列 schema（`all_results_<precision>.csv`） |
| 模型 | `ibm-granite/granite-timeseries-ttm-r3`（Apache-2.0），revision `ea17cfd2…`，默认配置 `512-30-dec-90-r3` |
| 模式 | zero-shot（不训练、不调参） |

窗口总数：97 配置合计 371,330 个 channel 级窗口；单精度推理调用
1,461,540 次（H>30 时按 30 步递推）。多变量配置按通道逐行展开：每条通道作为
一个 `[1,512,1]` 单变量窗口进入同一套主机预处理/设备推理链路，组装结果时再按
`[9,H,C]` 还原通道维（`build_windows.py` 的 `n_channel_rows` / `run_eval.py` 的
`_iter_forecasts`）。

## 2. 推理链路（forecasters-only host/device 拆分）

```
主机（容器 Python 3.10 + gluonts 0.15.1）        SE9-8（SAIL，1.4 GB 内存）
├─ 官方 Dataset 切窗 → 窗口 npz（512 点+mask）
├─ 预处理：NaN 前向填充（LastValueImputation）
│   不足 512 → 先插补后左零填 + mask=0；超过 → 先取末 512 再插补
├─ 主机预处理（ttm_host_prepost.HostPrePost，逐窗口 batch=1）：
│   masked StdScaler → robust LOWESS → 取末 90 点残差
├─ 8192 行/批 scaled[512]+residual[90] ──────────▶ ttm_device_chunk.py
│                                                 （2 输入 / 2 输出 BModel）
├─ 回收 trend_quantile / resid_quantile ◀────────
├─ 主机后处理：quantile 合并 + 反归一化；point=两路 quantile[:,4] 之和
├─ H>30：median（0.5 分位 30 步）回灌 context，
│   保留末 512，mask 补 1，重复 ceil(H/30) 步
└─ 组装 QuantileForecast[10,H(,C)] → evaluate_model
```

**拆分原因（TC-101）**：LOWESS 的 Tukey 重加权在重 mask 窗口上病态——当
`median(|residual|)` 塌缩到 `1e-8` floor 时，Tukey 权重退化为
"residual==median" 的硬选择器，导出图与 eager 之间 ~1e-6 的归约顺序差会被
放大为 ~0.92 量级的业务偏差（hospital 窗口 440/512 mask=0 时复现）。
LOWESS/scaler/合并/反归一化全部留在主机用官方 PyTorch 执行（与 eager 逐位
一致），设备只跑两个数值条件良好的 transformer forecaster（对 eager ~4e-7，scaled 空间）。

**两个必须遵守的实现约束（实测踩坑）**：

1. **主机预处理必须逐窗口（batch=1）执行**。batch conv1d 的归约顺序与
   batch=1 不同（~1e-6 差），同样会翻转 Tukey 硬选择器；批量跑一次
   HostPrePost 会让 hospital 64 窗中 5 窗业务偏差达 44–227。
   `HostPrePost.preprocess` 内部已改为 for 循环逐窗（scaler 同理）。
2. **设备图为 2 输入 2 输出**（scaled/residual → trend_quantile/resid_quantile）：
   - 官方 forecaster 内部是 `TinyTimeMixerNOPScaler`（loc=0/scale=1），
     `past_observed_mask` 在 forecaster 内无 live 数据路径，不进图；
   - point 输出严格等于该 forecaster quantile 的第 4 行（median），主机切片
     即得，不必单独导出；四输出版本曾因 TPU-MLIR io_tag 把 resid_point 的
     Slice 缓冲分配进 resid_quantile 的 Permute 缓冲（地址差 480 B < 1080 B）
     导致设备上两输出互相破坏，已废弃。

## 3. 与官方 wrapper 的差异（必须披露）

1. **单模型 + 递推 vs revision zoo**：官方 `TTMGluonTSPredictor` 按
   dataset/freq/term 从 R3 revision zoo 挑选（如 `2048-96-r3`、
   `2048-720-r3`），H>720 时用 2048 上下文模型。本评测固定部署的
   `512-30` 单模型，H>30 一律用 median 递推（递推逻辑逐行复刻官方
   `ttm_gluonts_predictor.py:2250-2324`）。因此数字与官方榜单不同，属预期。
2. **外部 scaling 关闭**：官方 notebook 对测试输入再做一次
   `StandardScaling`（`scale=True`）。本评测的 masked scaling 由主机 `HostPrePost` 完成，外部必须关闭，
   否则双重归一化。
3. **零样本**：官方 finetune 分支（含 backtest ensemble）不在此范围，
   CSV 的 finetune 字段固定 `False/0`。

## 4. 参考基准

| 基准 | 说明 |
|---|---|
| Seasonal Naive | 官方排行榜的排名分母。97 配置完整跑完（`results/all_results_seasonalnaive.csv`）：季节数组平铺 + 残差 std 的 9 分位。 |
| PyTorch 参考 | 同一导出的 `512-30` 图在主机 PyTorch 逐窗执行（`TTMR3ForecastWrapper`，已由 `check_wrapper.py` 对官方 decomposed 模型逐元素验证）。用于 TC-101：设备 FP32 应与其一致。 |

TC-101 对照配置与结果（PyTorch 参考）：

| 配置 | 类型 | MASE[0.5] | WQL |
|---|---|---|---|
| hospital/M/short | 单变量 short | 0.8798 | 0.0748 |
| electricity/H/short | 单变量 short | 1.2181 | 0.0855 |
| ett1/H/medium | 7 通道 medium（16 步递推） | 1.4359 | 0.3377 |
| bizitobs_application/10S/long | 2 通道 long（30 步递推） | 18.2533 | 0.2818 |

设备 FP32 与上表的逐配置偏差（实机实测，2026-11-13）：

| 配置 | fp32 MASE 偏差 | fp16 MASE 偏差 |
|---|---|---|
| hospital/M/short | +1.6e-08 | -0.00% |
| electricity/H/short | +7.0e-07 | +0.01% |
| ett1/H/medium | +2.8e-07 | -0.01% |
| bizitobs_application/10S/long | +2.3e-04 | **+14.99%** |

- fp32：全部一致（MASE 相对偏差 ≤2.3e-4，为 30 步递推配置的累积；全部 12 项指标最大相对偏差 3.2e-4，出现在该配置的 MSE[mean]）。
- fp16：short/medium 与 fp32 基本重合（≤0.01%）；30 步递推配置 fp16 噪声累积 +14.99%。

## 5. 结果

### 5.1 总量表

两种精度在 SE9-8 实机各跑完 97/97 配置（fp32 于 2026-11-13 完成，
fp16 同日完成）：

- `results/all_results_fp32.csv` / `all_results_fp16.csv`
  （官方 23 列 schema，每份 97 行）；
- 与 PyTorch 参考 / Seasonal Naive 基准的聚合见
  `results/aggregate_rank.json`。

### 5.2 官方口径聚合（MASE_Rank / CRPS_Rank vs Seasonal Naive）

几何平均（越低越好，Seasonal Naive = 1.0）：

| precision | term | n | MASE_geo | CRPS_geo |
|---|---|---:|---:|---:|
| fp32 | short | 55 | 0.8954 | 0.7688 |
| fp32 | medium | 21 | 1.4215 | 1.3806 |
| fp32 | long | 21 | 1.5572 | 1.5614 |
| **fp32** | **all** | **97** | **1.1156** | **1.0173** |
| fp16 | short | 55 | 0.8954 | 0.7687 |
| fp16 | medium | 21 | 1.4236 | 1.3807 |
| fp16 | long | 21 | 1.5725 | 1.5669 |
| **fp16** | **all** | **97** | **1.1183** | **1.0181** |

要点：

- **short 配置（H≤60，1–2 步推理：H≤30 单步，H=48/60 两步）是部署目标场景**：fp32/fp16 的 MASE 优于
  Seasonal Naive（0.895）。
- medium/long 依赖 16–30 步 median 递推，几何平均劣于 Seasonal Naive
  （1.42–1.56）——这是固定 `512-30` 单模型零样本的固有局限（官方榜单用
  2048 上下文 revision 覆盖长 horizon，见 §3 差异 1），不是移植精度问题。

### 5.3 精度间逐配置偏差（相对 fp32，MASE[0.5]）

| precision | \|dev\|<0.1% | \|dev\|<1% | \|dev\|<3% | \|dev\|<5% | \|dev\|≥5% |
|---|---:|---:|---:|---:|---:|
| fp16 | 62/97 | 90/97 | 96/97 | 96/97 | 1/97 |

- fp16：90/97 配置与 fp32 差 <1%；唯一 ≥5% 是 30 步递推的
  `bizitobs_application/10S/long`（+15.0%，fp16 噪声在长递推中累积，
  同 §4 TC-101 结论）；其余 6 个 ≥1% 的配置均为 medium/long 递推配置
  （+1.0~2.7%：bitbrains_* +1.17~2.66%、bizitobs_service +1.00~1.68%、ett2/H/long +1.19%）。

### 5.4 执行开销

单精度全量（97 配置、1,461,540 次设备推理调用）SE9-8 实测：

| precision | 设备推理合计 | 墙钟（含传输/预处理/指标） |
|---|---:|---:|
| fp32 | ~2.4 h | ~2.4 h（91 配置 2.22 h + 首跑 6 配置） |
| fp16 | ~2.0 h | ~1.9 h |

> fp32 曾因 fp16 被误并发启动（watcher 判断条件错误）在
> LOOP_SEATTLE_5T__long 读回截断文件崩溃一次；改为严格串行后两种精度
> 全部无错跑完。设备端脚本输出缺失时主机现在会校验文件大小并整块重试
> （`run_eval.py` `_device_run_chunk`）。

## 6. 复现方法

全量评测由主机侧驱动脚本（不随 sample 交付）完成：协议与官方 `gift-eval` / `gluonts` 对齐，
主机预处理与 `tools/ttm_host_prepost.py` 相同，设备侧仅运行与本 sample 相同的
forecasters-only BModel 推理（`ttm_device_chunk.py` 风格的纯 sail + numpy 批量推理脚本），
最终用 `gluonts.model.evaluate_model` 产出官方 23 列结果并做精度间逐配置对比。

复现要点：

- 数据固定在 `Salesforce/GiftEval` revision `30841734ac…`，97 配置 = 55 short + 21 数据集 × (medium, long)；
- 推理固定部署本 sample 的 `512-30` 单模型，H>30 时按 30 步 median 递推；
- 两种精度各跑 97/97 配置，SE9-8 单精度墙钟约 2–3 h；全量脚本与中间 CSV 属于仓库外的评测资产。
