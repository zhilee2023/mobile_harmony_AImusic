# 历史实验档案索引（EXPERIMENT_ARCHIVE）

> 2026-12-09 建立。本页是**全部历史实验的唯一索引**：按类别列出既有测试/报告文档与原始数据位置，并如实标注各自的实测范围（measured scope）。所有原始路径保持原位，未删除、未移动、未改名任何文件；历史结论以各文档与[统一报告](../reports/levo-test-report.json)为准，本页只做导航与范围澄清，不新增测量。
>
> 约定：主 `docs/` 文档定位为操作指南（路径总览、安装、部署、交接）；其余历史实验记录仅经本档案进入。各条目的“实测范围”沿用文档自述，不扩大解释：恢复的阶段和不是端到端 RTF、RSS 不是独占显存、电池端功率不是整机功耗、数值通过不等于音质验收。本页不含任何服务器 IP、私钥、设备序列号、权重或音频。

## 统一报告与原始数据

| 位置 | 内容与范围 |
|---|---|
| [reports/levo-test-report.json](../reports/levo-test-report.json) | 唯一统一测试报告；每轮新增区块，历史区块永久保留，禁止分叉多份 |
| `reports/local/<主题>-<日期>/` | 本机原始工件（git-ignored，约 400 个任务目录）：VAE/DiT/LM NPU 探针、算子定价、布局桥、功率/温度采样等原始日志与 fixture |
| `reports/*.log`、`reports/*.jsonl`、`reports/*.wav` 等 | 本机构建/运行日志与取回样本（多数 git-ignored），按文件名日期归属各轮 |
| [experiments/catalog.json](../experiments/catalog.json) | 独立实验登记（含 `independent-stream-lab` 等），默认流水线之外 |
| [experiments/public_mixed_validation/](../experiments/public_mixed_validation/README.md) | 2026-11-02 公开主 Mixed LM 真实生成验证的独立实验目录 |

## A. 大小模型整链对照（公开 Mixed 4B vs 0.6B 原型）

研究 App（LeVo Harmony，已移出 GitHub，本机副本保留）内同包对照；小模型音乐头/适配器从未训练，全部为数值链路与流程验收。

| 文档 | 实测范围（如实） |
|---|---|
| [CHAIN_COMPARISON.md](CHAIN_COMPARISON.md) | v0.1.8 串行两步对照：公开 RTF5.675／小模型数值 RTF1.472；30 秒历史成绩，非同温/同前台消融 |
| [CHAIN_COMPARISON_90S.md](CHAIN_COMPARISON_90S.md) | 90 秒：0.6B 单次端到端 RTF2.163（后续重测未复现）；公开 Mixed 恢复码阶段合计 RTF6.225，**不是单次端到端**；功率为 USB 电池端交换功率 |
| [CHAIN_COMPARISON_120S.md](CHAIN_COMPARISON_120S.md) | 120 秒失败与模块记录；两包不同 HAP 版本（v0.1.9/v0.1.10），非严格尺寸消融 |
| [COOLED_60S_COMPARISON.md](COOLED_60S_COMPARISON.md) | 2026-11-03 间隔冷却 900.304 秒的 60 秒：公开 351.818s／RTF5.864／RSS4.645GiB；0.6B 95.060s／RTF1.584／RSS1.157GiB；含配方与温度曲线 |
| [CONSOLIDATED_MODEL_COMPARISON.md](CONSOLIDATED_MODEL_COMPARISON.md) | 汇总表：手机型号、ROM（4B 约 3.641GiB／0.6B 约 0.844GiB 资产）、量化、60 秒 RTF；请求线程数≠固定绑核 |
| [MODEL_THERMAL_SUMMARY.md](MODEL_THERMAL_SUMMARY.md) | 参数构成（0.598B vs 3.106B LM＋DiT＋VAE）、90 秒重测 RTF1.566–1.608、温度采样协议与公开 90 秒归属更正 |
| [SMALL_90S_RETEST.md](SMALL_90S_RETEST.md) | 同配方 90 秒重测 RTF1.566/1.608，RTF2.163 未复现；同输入 VAE 独立重放一致；量化与线程未改 |
| [DEVICE_CPU_SPEED.md](DEVICE_CPU_SPEED.md) | 2026-10-31 新机（自报 Mate 90 Pro Max/Kirin9050）五块 RTF1.791 vs 旧机 2.290；DiT 对 PC 参考 L2 2.646%，未过 1% 门槛 |
| [SMALL_MODEL_OPTIMIZATION_BASELINE.md](SMALL_MODEL_OPTIMIZATION_BASELINE.md) | 用户明确要求保留的 0.6B 既有优化清单；公开大模型验证独立进行、不覆盖 0.6B 路线 |
| [PUBLIC_LEVO_ARCHITECTURE.md](PUBLIC_LEVO_ARCHITECTURE.md) | 公开 LeVo 4B 架构核对与接口合同；公开 4B 当时尚未在本项目生成音乐，W4A4KV4 未通过端侧验证 |

## B. 流式实验 App（stream-app / LeVo 流式实验 v0.1.x）

独立 App（包名 `com.zhilee.levostreamlab`），使用随包交付的 LarkStudio 28 层 0.6B／36 层 4B 预训练声明包；训练状态与速度与产品 App 不可互相转移。

| 文档 | 实测范围（如实） |
|---|---|
| [STREAM_LAB.md](STREAM_LAB.md) | App 说明与两模型契约（分块、播放、EOS、513 位置前缀、seed 42 默认）；v0.1.7 起的 15/60 秒记录 |
| [STREAM_RUNTIME_OPTIMIZATIONS.md](STREAM_RUNTIME_OPTIMIZATIONS.md) | 2026-11-18 v0.1.9：音频头裁剪 750 码/四段 WAV 与旧头一致；36 处 VAE Snake 图级融合后同 HAP 30 秒 RTF1.999→1.856、PCM 完全相同；A8/A4 旋转 QDQ 未过 1% 未接入 |
| [STREAM_120S_TIMING.md](STREAM_120S_TIMING.md) | 120 秒性能与 LLM prefill/decode 补测；主表沿用先前 RTF 约 2.5 那轮，两轮数据不可拼接为一次实测 |
| [STREAM_ALL_LOW_120_20261124.md](STREAM_ALL_LOW_120_20261124.md) | 4B 音乐模型 CPU Low 整链 120 秒实验（配方与启动条件单列） |
| [STREAM_LLM_FP16_20261124.md](STREAM_LLM_FP16_20261124.md) | 36 层音乐 Qwen 的 FP16/FP32 运行时对照；非通用语言模型、非 0.6B |
| [STREAM_LONG_DURATION_20261124.md](STREAM_LONG_DURATION_20261124.md) | 长歌词实机：0.6B 四分钟与 4B 两分钟（318-token 样例、513 位置 prefill、20ms 采样 RSS） |
| [STREAM_VAE_WINDOWS.md](STREAM_VAE_WINDOWS.md) | 共享 VAE 窗口数值验证（独立 CPU CLI）；未改 App、未实现新融合内核 |
| [HIDDEN_CONDITIONING_SPEED.md](HIDDEN_CONDITIONING_SPEED.md) | 0.6B hidden 条件链路首轮优化：三线程候选相邻对照少约 8–12%；独立 CLI 结果，App 默认值与私有整链 RTF 未变 |
| [HIDDEN_STATE_CONDITIONING.md](HIDDEN_STATE_CONDITIONING.md) | 逐 token 最后层 hidden→Diffusion 适配工具与 predictor 对齐设计；46 项 CPU 测试通过，尚未接入任何 App |

## C. VAE 研究

从 CPU W8＋NEON 优化到 NPU 子图、融合定价与估计器的连续研究线；**尚无 VAE 端到端 NPU 加速验收，App 保持 CPU 入口**。

| 文档 | 实测范围（如实） |
|---|---|
| [VAE_OPTIMIZATION.md](VAE_OPTIMIZATION.md) | v0.1.6/0.1.7：W8＋NEON 独立 VAE 三窗 RTF1.193→0.674；Snake 融合接入 App 后 RTF2.697 未提速，保留原入口；CLI 探针对同轮约 1.16 倍（未接入 App） |
| [VAE_NPU_FEASIBILITY.md](VAE_NPU_FEASIBILITY.md) | 2026-10-30 可行性与四组连续子图 OMC 跑通；更正：完整残差图含 CPU 子图，不能称为纯 NPU；无整 VAE NPU RTF |
| [CANN_VAE_QUANTIZATION.md](CANN_VAE_QUANTIZATION.md) | 官方 W8A8 校准（20 校准＋4 留出）：残差 46–47ms 慢于 CPU W8 39–42ms；纯 Conv NPU 快 2.44–3.07 倍但残差块仍慢；OMC 预编译为 NPU3＋CPU2 |
| [VAE_FUSION_PRICING.md](VAE_FUSION_PRICING.md) | 已部署 36 处 FP16 Snake 融合路径上的融合候选定价（每窗 256 帧/10.24 秒 48kHz 立体声） |
| [VAE_PRIMITIVE_COST_MODEL.md](VAE_PRIMITIVE_COST_MODEL.md) | 算子图与执行原语定价模型：读写/Packing/Layout/计算/同步分解，张量版本与存储别名 |
| [VAE_ESTIMATOR_RESEARCH.md](VAE_ESTIMATOR_RESEARCH.md) | 八阶段研究计划；当前验证 S0 真机测量与 S1 单算子估计器（门槛 20% WAPE），阶段编号保留追溯 |
| [VAE_L1_TUNING_MODEL.md](VAE_L1_TUNING_MODEL.md) | VAE 单算子优化的建模、对照与反馈循环 |
| [LARGE_VAE_FUSION_20261124.md](LARGE_VAE_FUSION_20261124.md) | 2026-11-24 较大模型 VAE 融合：同输入验证与入口修正（CPU Low/6 线程、W8/g64） |

## D. Kirin CANN / NPU 研究路径

独立实验路径（探针/重放级）；**整 App 未切换 NPU，尚无整链 NPU 音频**。操作入口在[推理路径总览](INFERENCE_PATHS.md)（操作指南，不入本档案）。

| 文档 | 实测范围（如实） |
|---|---|
| [KIRIN_CANN_BENCHMARK.md](KIRIN_CANN_BENCHMARK.md) | 2026-12-08 基准：固定预缩放整网 Prefill/8 步 Decode 相对 L2 3.03%/5.50% 超门槛；幅值自适应 RMS 后 0.142%/0.262% 过 1%；该轮结束息屏，**速度需亮屏复测，不能宣称整网提速** |
| [ASCEND_FUSED_OPS_TO_KIRIN.md](ASCEND_FUSED_OPS_TO_KIRIN.md) | 算子级精度定位与限制；自定义 NPU FP32 RMS 尚未部署（DelegateOp 打包受阻） |
| [ASCENDC_CLOUD_TO_DEVICE.md](ASCENDC_CLOUD_TO_DEVICE.md) | 云端 Ascend C 开发→麒麟真机运行教程（操作指南性质，兼作历史迁移记录） |
| [CPU_NPU_DECODE_COMPARISON_20261209.md](CPU_NPU_DECODE_COMPARISON_20261209.md) | 2026-12-09 0.6B 音乐 LLM 仅解码对照：CPU 30/60/120 全测（25.33/31.17/53.59 ms/token），NPU 30/60 自回归实测（273.5/401.1 ms/token，60 秒处为 CPU 的 12.87 倍）、120 秒两次执行器构建失败；温度相关不证降频、RSS 非独占；15 秒 CPU 整链 RTF2.080 而 NPU 无整链无音频、端到端不可比 |

## E. LLM 算子研究（llm-operator-app）

独立 App（包名 `com.zhilee.llmoperatorlab`）＋电脑侧求解器；只测 LLM 固定工作量，不生成音乐、不冒充整曲 RTF。

| 文档 | 实测范围（如实） |
|---|---|
| [LLM_OPERATOR_LAB.md](LLM_OPERATOR_LAB.md) | 交付范围与目录职责：B0 为固定 MNN fork 基线（有编译 archive 哈希），未核验为未改上游 |
| [LLM_OPERATOR_BASELINES.md](LLM_OPERATOR_BASELINES.md) | 2026-11-24 真机基线（CPU High/4 线程）：B0–B8 编号与实际实现范围；coreBytes4 不证明每次乘法 FP32 |
| [LLM_OPERATOR_THEORY.md](LLM_OPERATOR_THEORY.md) | 有限候选库两阶段求解与 Roofline；区间池保留为对照 |
| [LLM_MULSILU_PILOT.md](LLM_MULSILU_PILOT.md) | 第一轮 MUL_SILU 候选：数值通过但未证明整 LLM 提速，保留原版 |
| [LLM_GATE_UP_FUSION.md](LLM_GATE_UP_FUSION.md) | 2026-11-25 W4 双投影与直接 SiLU 门控：仅 513 位置 Prefill＋64 次 Decode 工作量对照 |
| [FREQUENCY_AWARE_COLUMN_GENERATION.md](FREQUENCY_AWARE_COLUMN_GENERATION.md) | 执行频率/共享开发两阶段列生成；LP/MIP 最优性仅针对有限成本表，非实机全局最优 |
| [ARM_EXECUTION_PRICING.md](ARM_EXECUTION_PRICING.md) | ARM 执行原语定价与 DiT GELU 验证（固定 token/噪声/两步去噪，原版-候选-候选-原版顺序） |
| [QWEN_LOW_BIT_LANGUAGE_TEST.md](QWEN_LOW_BIT_LANGUAGE_TEST.md) | 2026-10-31 原始 Qwen 低比特：W4＋KV16/6 线程约 25–28 token/s；A4/KV4 数值失败，无可用 packed W4A4KV4 提速 |

## F. 音乐产品 App 与模型替换（LeVo 音乐 v1.0.x）

产品 App（包名 `com.zhilee.levomusic`，已移出 GitHub）的“歌曲模型”选择与替换验收。

| 文档 | 实测范围（如实） |
|---|---|
| [MUSIC_APP.md](MUSIC_APP.md) | v1.0.5 独立歌曲 App：30 秒有实测生成/播放；60–120 秒为未完成整曲验收的实验选项 |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | 完整总结：v1.0.6 模型替换接入（15 秒 89.944s/RTF5.996；ONNX 小 DiT 30 秒 RTF1.487、750 码一致）；33 项测试通过 |
| [MODEL_DEPLOYMENT.md](MODEL_DEPLOYMENT.md) | 替换/部署命令与实验接口（操作指南：`modelctl` 全流程） |
| [AGENT_MODEL_ADAPTATION.md](AGENT_MODEL_ADAPTATION.md) | 给接手 Agent 的模型适配指南与可复用执行清单 |

## G. 早期研究 App（LeVo Harmony v0.1.x，已移出 GitHub）

0.6B 学生原型时代的数值/内存诊断；音乐头为随机初始化，**所有结果都不是训练好的歌曲**。

| 文档 | 实测范围（如实） |
|---|---|
| [THREE_MODULE_VALIDATION.md](THREE_MODULE_VALIDATION.md) | 2026-10-29 三模块 W8 共驻峰值约 2.03GiB、整链 RTF2.40–2.57（W4 约 1.77GiB、RTF2.60–3.03）；数值与内存分开报告 |
| [FIVE_CHUNK_VALIDATION.md](FIVE_CHUNK_VALIDATION.md) | 一次 prefill＋同一 KV 连续 5 块 40.96 秒 PCM：总 113.11s、RTF2.761；目标 1.5 未达，未播放音乐 |
| [STREAMING_AND_STUDENT.md](STREAMING_AND_STUDENT.md) | 0.6B 学生与 10.24 秒分块接口设计（区分已实现调度/真实模块验证/待完成链路） |
| [CPU_VALIDATION.md](CPU_VALIDATION.md) | 2026-10-28/29 CPU 适配验证记录（526 个 CFM 参数张量、20 步 Euler、64 帧重叠的 PC 数值验证） |
| [KERNEL_REUSE_REVIEW.md](KERNEL_REUSE_REVIEW.md) | 旧 CosyVoice 内核优化对 LeVo 的可迁移性评估（不套用不同模型微基准） |
| [DIT_ACCELERATION.md](DIT_ACCELERATION.md) | 39 层 Mixed DiT 加速方向核对（W8/CPU High/6 线程/CFG 双 batch 现状） |
| [DIT_ONNX_LAYOUT.md](DIT_ONNX_LAYOUT.md) | 2026-11-13 22 层 DiT MNN 布局/ONNX 导出/CANN 子图验证（独立布局研究） |
| [SMALL_DIT_SCHEDULING.md](SMALL_DIT_SCHEDULING.md) | 随机小 DiT 十块调度：计算重叠数值 RTF1.382、峰值约 1.75GiB；未接 App、严格 L2 未过 1% |
| [SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md) | MNN 推测解码与本项目接入边界（按本机固定 MNN 提交核对）；音乐链路尚未启用 |

## H. 架构与研究记录

| 文档 | 范围 |
|---|---|
| [architecture.md](architecture.md) | 单路混合歌曲学生模型 v0.1 研究架构（非官方 LeVo 0.6B 检查点） |
| [research.md](research.md) | 公开权重能否缩成 0.6B 的研究记录与许可证边界 |
| [experiments/public_mixed_validation/README.md](../experiments/public_mixed_validation/README.md) | 2026-11-02 主 Mixed 真实生成验证：30 秒 247.545s/RTF8.252/RSS3956.8MiB，未听感验收、未接 App；Mixed-only 路线 |

## 档案维护规则

1. 原始历史路径一律保持原位；新实验继续写各专题文档＋统一报告，再在本档案对应类别加一行（含实测范围）。
2. “实测范围”必须沿用文档自述口径：通过执行、通过精度、获得性能收益是三件事，分别记录；不把消融输出当歌曲、不把阶段和当端到端、不把探针当整 App。
3. 本机 `reports/local/` 与 `reports/*.log` 等 git-ignored 工件不入 GitHub；对外只发布文档化、去标识的结果。
4. 本页不承载任何 IP、序列号、凭据、权重数值或音频路径。
