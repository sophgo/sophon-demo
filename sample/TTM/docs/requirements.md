# TTM R3 例程需求说明

## 1. 背景

IBM Granite **TinyTimeMixer R3**（`granite-timeseries-ttm-r3`）是面向零样本时间序列预测的轻量模型（约 1.41M 参数），官方默认配置 `512-30-dec-90-r3`：输入 512 个历史观测，直接输出未来 30 个点的点预测和 9 个分位数预测。

本例程把官方 Apache-2.0 权重和 R3 分解式前向（host/device 拆分架构）移植到 SOPHON CV186X（SE9-8 / CV186AH）、BM1688（SE9-16）与 BM1684X（SE7）SoC，提供 Python（SAIL）与 C++（BMRT）例程、FP32/FP16 编译脚本、官方 GIFT-Eval 数据上的精度测试和统一口径的性能测试。

## 2. 来源与版本固定

| 项 | 值 |
|---|---|
| 模型 | `ibm-granite/granite-timeseries-ttm-r3`（Apache-2.0） |
| 模型 revision | `ea17cfd2e3edcaea21eb8dcecd18bf88971482fa` |
| 权重文件 | `model.safetensors`，5,729,424 B，sha256 `8ec0509a18a38f65b02f046fc28298ab3acf5d54eecb0a0df959b9fa001bc9fb` |
| 官方模型实现 | `ibm-granite/granite-tsfm`，commit `9784d87c6336f43350926bc5672ebc32a8bb8b2b`，`tsfm_public/models/tinytimemixer` 中的 `TinyTimeMixerForDecomposedPrediction` |
| 评测数据 | `Salesforce/GiftEval`，revision `30841734ac5cfddbd0c3bad6d09d2b6b32becbb0`，配置 `electricity/H`、`solar/H` |
| 工具链 | TPU-MLIR 1.30.2（`B.2.2+v1.30.2-20260831`）；CV186X/BM1688 SoC SDK 2.2.0；BM1684X SE7 SDK 26.03.01 |

约束：

- 必须使用 `ibm-granite/granite-timeseries-ttm-r3` 权重。`ibm-research/ttm-r3` 为非商业许可（CC-BY-NC-SA），不得用于本例程。
- Transformers 内置的 `TinyTimeMixer` 不含 R3 的分解前向，导出时必须显式使用 granite-tsfm 的 R3 模型类；工具链源码与模型都固定 commit/revision，避免结果漂移。
- 第三方源码/数据保留原许可证与出处，不复制进仓库。

## 3. 功能需求（REQ）

| 编号 | 需求 | 验收依据 |
|---|---|---|
| REQ-001 | 使用官方 R3 权重与默认配置 `512-30-dec-90-r3`，保留 zero-shot 语义（不重新训练、不改权重、不改分位数公式）。 | TC-001 |
| REQ-002 | 目标平台 CV186X / SE9-8、BM1688 / SE9-16 与 BM1684X / SE7 SoC；BModel 用对应芯片参数编译，C++ 用对应 SDK 交叉编译。 | TC-004 / TC-012 / TC-015 / TC-016 |
| REQ-003 | 输入固定为 scaled `[1,512,1]` 与 residual `[1,90,1]`，FP32（主机用官方 PyTorch 预处理得到）；只接受完整的 512 点历史窗口，不做隐式补零/插值/重采样。 | TC-002 |
| REQ-004 | 输出两路分位数 `trend_quantile`、`resid_quantile`，各 `[1,9,30,1]`（0.1–0.9 升序）；点预测严格等于两路分位数第 4 行之和经主机反归一化，分位数合并与反归一化在主机用官方公式完成。 | TC-001 |
| REQ-005 | 提供 FP32 / FP16 编译脚本与实际编译产物；每种精度独立实测，不支持或未达标的组合必须在 README 中标注，不能以“脚本存在”代替“可运行”。 | TC-004~TC-006 |
| REQ-006 | Python 使用 SAIL；C++ 使用 BMRT 数值张量路径，只用 `bm_wrapper.hpp`，禁止 `bmnn_utils.h`，不使用 BMCV/OpenCV/FFmpeg。 | TC-013 |
| REQ-007 | 两端输入契约、校验、计时、输出文件名与布局一致，同一 BModel、同一输入可直接对比。 | TC-008 |
| REQ-008 | 精度测试使用官方仓库默认的 evaluation 数据集（Salesforce GIFT-Eval），窗口取法与官方测试集一致，数据与切分可复现。 | TC-003 / TC-009 |
| REQ-009 | 交付目录结构、下载脚本、中英文 README、根索引与其他例程保持一致。 | TC-012 |
| REQ-010 | 全程编号管理（REQ/BUG/TC），缺陷按“现象 → 复现 → 原因 → 修复 → 回归”处理；提交前由用户确认。 | 评审 |
| REQ-011 | 拆分图边界明确：masked std 归一化、robust LOWESS 分解、分位数合并与反归一化留在主机官方 PyTorch 代码（逐窗口 batch=1），设备图只包含两个 forecaster。 | TC-014 / TC-101 |

## 4. 输入输出契约

```text
scaled          float32 [1, 512, 1]   主机 masked std 归一化后的上下文
residual        float32 [1,  90, 1]   主机 LOWESS 残差末 90 点
        ↓ 设备 BModel（SAIL / BMRT）
trend_quantile  float32 [1, 9, 30, 1] 趋势预测器分位数（scaled 空间，轴 1 顺序 0.1..0.9）
resid_quantile  float32 [1, 9, 30, 1] 残差预测器分位数（scaled 空间）
```

- 两种精度下 BModel 的 **输入输出 dtype 均为 float32**；运行时不得按精度猜测 IO dtype。
- TPU-MLIR 会给输出名追加产生算子的后缀，因此两端都**按形状识别输出**（两个 `[1,9,30,1]`，图顺序 trend 在前、resid 在后），而不是硬编码名字。
- 主机后处理按官方 `combine_quantiles_fast` 合并分位数并反归一化；FP32/FP16 下合并分位数必须单调不减（浮点容差），出现 NaN/Inf 视为失败。
- 每窗口输入文件为 `<tag>_<idx>_scaled.npy` + `<tag>_<idx>_residual.npy`；该 tag 的 scaler 统计量（形状 `[N,1,1]`，每窗口一行）由 `gen_test_inputs.py --split` 写入 `<tag>_loc.npy`/`<tag>_scale.npy` 供主机后处理。

## 5. 精度口径

- 数据：官方 `Salesforce/GiftEval` 的 `electricity/H`、`solar/H`，各取 32 个真实单变量序列，窗口为序列末尾 `[512 历史 → 30 真值]`，与官方 `test_data` 在序列尾部生成测试实例的做法一致。
- 主机侧对照：固定 PyTorch（官方 R3 前向）、导出 ONNX、TPU 适配 ONNX、BModel、SAIL、BMRT 在同一输入上比较。
- 指标：MSE、MAE、RMSE（点预测）；weighted quantile loss `mean_q(2·Σpinball_q/Σ|target|)`（与 gluonts 的 `MeanWeightedSumQuantileLoss` 一致）；数值对齐用 max abs error 与 cosine similarity；严格的分位数集合另用 max abs error 与 cosine similarity 对齐。
- 余弦相似度只用于判断“是否为同一模型/同一数值路径”，不作为业务精度结论；也不把 512→30 的定点配置结果冒充官方 97 任务榜单成绩。

## 6. 性能口径（两端统一）

- 固定 1 batch、1 通道、512/90 → 30，静态 shape，batch 维不重复摊薄。
- 先预热 5 次，预热不计入统计；然后对全部窗口逐条统计。
- 分段计时：`preprocess`（读文件/输入校验）、`inference`（SAIL `process` 或 BMRT `launch + sync`）、`postprocess`（reshape/写 NPY），另报 total 与 windows/s。
- 两端打印相同标题与相同统计方式，可直接对照；设备侧另用 `bmrt_test` 报告纯网络时延。

## 7. 不在首版范围

- R3 其余 revision、Lite、动态上下文/预测长度/通道、4B、微调与滚动长预测。
- 完整 GIFT-Eval 97 任务榜单（官方流程会按任务路由不同 checkpoint、上下文、预测长度和通道）。
- 其他芯片（CV84X6 等）的编译与实测；脚本保留 `target` 参数，但未验证的组合不在支持矩阵内。
- 缺失值插补、多变量、外生变量、频率特征（frequency token）路径。

## 8. 验收标准

1. TC-001~TC-004、TC-013 必须全部通过（模型身份、输入校验、导出/编译、规范检查）。
2. TC-005~TC-006 需在 SE9-8 / SE9-16 / SE7 实机给出 FP32/FP16 两种精度的精度与性能数据；未实测的组合在 README 支持矩阵中明确标注。
3. TC-008 双端同输入输出必须逐元素对齐（FP32 严格容差；FP16 按实测另行给出）。
4. TC-009 的数据窗口可一键复现，`metadata.json` 记录数据集、序列索引、窗口偏移与 split。
