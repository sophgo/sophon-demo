模型名称:          TTM_R3 (IBM Granite TinyTimeMixer R3, official default 512-30-dec-90)
算法类别:          其他-时序预测（时间序列单变量零样本预测 / multi-horizon forecast with quantiles）
原始框架:          PyTorch / Hugging Face，显式使用官方 granite-tsfm R3 分解模型类
模型文件位置:       https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3；固定 revision ea17cfd2e3edcaea21eb8dcecd18bf88971482fa；官方源码固定 commit 9784d87c6336f43350926bc5672ebc32a8bb8b2b（`scripts/download.sh --source` 下载到 models/origin/；预编译 BModel/ONNX/测试数据由 `scripts/download.sh` 从 dfss 获取）
输入尺寸:          官方默认 context_length=512，batch=1
输入通道数:         官方默认 num_input_channels=1（common channel；本例程固定单变量）
输入（设备图）:     scaled=[1,512,1] FP32、residual=[1,90,1] FP32（主机预处理后的缩放空间张量）
输出（设备图）:     trend_quantile=[1,9,30,1]、resid_quantile=[1,9,30,1] FP32，quantile 顺序 0.1..0.9；点预测 = 两路 median（quantile[:,4]）之和，主机切片
预处理方式:         主机（官方 PyTorch，逐窗口 batch=1）：masked std scaling → robust LOWESS-like decomposition → 取末 90 点残差
后处理方式:         主机（官方 PyTorch）：combine_quantiles_fast 分位数合并 → 反归一化
模型架构:           分解式 TinyTimeMixer：trend forecaster + residual forecaster（static graph）
子模型个数:         1（forecasters-only 拆分图，2 输入 2 输出）
目标芯片:           CV186X（SE9-8 / CV186AH）、BM1688（SE9-16）、BM1684X（SE7），SoC
需要精度:           FP32, FP16；每种精度均在设备实测
需要 batch:         1b（静态 shape，不开放动态 T/H/C）
需要 Python:        是（SAIL，python/ttm_sail.py）
需要 C++:           是（BMRT 数值张量，cpp/ttm_bmrt/，只用 bm_wrapper.hpp）
C++ 前后处理方式:   自定义数值输入（拆分后的 scaled/residual NPY）与 NPY 输出；不使用 BMCV/OpenCV/FFmpeg
bm1684x soc-sdk路径: SE7 SDK 26.03.01 soc-sdk；C++ 交叉编译需主机 aarch64 g++-9.4（glibc 2.31 sysroot）
bm1688/cv186x soc-sdk路径: SE9 SoC SDK 2.2.0 se9-soc-sdk（含 include/ 与 lib/）；C++ 需 aarch64 g++ 11.x
测试数据集:         Salesforce GIFT-Eval（revision 30841734ac5cfddbd0c3bad6d09d2b6b32becbb0），electricity/H、solar/H 各 32 个尾部窗口；不宣称复现完整 97 任务榜单
精度指标:           MSE / MAE / RMSE；weighted quantile loss；max abs error 与 cosine similarity
性能指标:           单窗口 preprocess / inference / postprocess / total（ms）与 windows/s；bmrt_test calculate time

移植结果（当前交付：host/device 拆分图，详见 docs/test_report.md）：
导出 ONNX:         ttm_r3.onnx（opset 18/IR 10，1933 节点）；ttm_r3_tpu.onnx（opset 17/IR 9，1087 节点）
BModel（TPU-MLIR 1.30.2）:
  CV186X:  fp32 12,767,232 B / fp16 10,022,912 B
  BM1688:  fp32 12,767,232 B / fp16 10,022,912 B
  BM1684X: fp32 13,238,272 B / fp16 10,506,240 B
数值对齐:          双端输出逐元素一致（max_abs=0）；对官方 eager 合并输出、性能与跨芯片数据见 docs/test_report.md §3.6–§3.8
注意事项:          FP32/FP16 合并分位数 64/64 单调
