# Kirin9050 CANN 真机基准

实验用独立 CLI 测量 VAE 风格卷积图。合成图使用种子 42、128 通道、FP32 接口和固定 NCHW 形状。三层图包含 K1、扩张率为 3 的 K7、K1 和两个 ReLU。权重和输入由脚本生成，ONNX Runtime CPU 提供数值参考。

## 真机结果

CMM-AL00，设备报告 Kirin9050，CANN Kit 版本为 111.636.120.010。远程 Linux 使用已有 OMG 导出可移植 OM，请求 FP16 权重。三个产物均完成 SHA-256 核验后传入手机。使用 HIAI_F、High 模式，请求 NPU 并禁用运行时 fallback。设备保持亮屏。每个模型运行一次首次推理和三次预热推理。

| 图 | 时间位置数 | Build 含构造 | 首次 RunSync | 预热 RunSync 中位 | 预热含拷贝中位 | 相对 CPU 参考 L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单层 K1 | 4096 | 663.11 ms | 2.21 ms | 0.80 ms | 0.93 ms | 0.0360% |
| 三层卷积 | 4096 | 17.19 ms | 3.50 ms | 2.27 ms | 2.41 ms | 0.0577% |
| 三层卷积 | 16384 | 13.45 ms | 8.11 ms | 7.91 ms | 8.69 ms | 0.0577% |

首张图的 Build 包含会话首次 CANN 初始化。该进程采样 RSS 峰值为 **140.85 MiB**。未采集 NPU 私有工作区和逐算子硬件轨迹。以上为合成子图基准，语音质量、产品 VAE 和音乐整链 RTF 各需独立测量。

另外验证了公开 VAE 的完整解码图。输入为 `[1,64,64]`，输出为代表 2.56 秒双声道 PCM 的 `[1,2,122880]`。旧 OMG 在远程 **2.80 秒**生成 **161.18 MiB** 的可移植 OM，传入手机后核验哈希。HIAI_F 接受 High、禁回退和 NPU 请求，但 Build 返回 **1**，未进入 RunSync。没有整 VAE 的时延或 RTF。此试验使用公开解码器与合成 latent。

### 三张已通过子图的复测

2026-12-02 复用同一批 SHA-256 核验过的 ONNX、OM 和 FP32 测试输入。顺序为正序、反序、正序，每次启动独立进程。每张图共 3 次 Build、3 次首次推理和 9 次预热推理，模型均通过 1% 相对 L2 验收。设备型号、CANN Kit、NPU 请求和禁回退配置沿用首轮设置。运行前后均为亮屏。

| 子图 | OM 大小 | 首次 RunSync 中位 | 预热 RunSync 中位［范围］ | 预热含拷贝中位 | 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单层 K1，4096 | 34,132 B | 1.91 ms | 1.11 ms［0.74–2.01］ | 1.25 ms | 0.0360% |
| K1–K7–K1，4096 | 297,768 B | 4.03 ms | 2.06 ms［2.02–2.81］ | 2.27 ms | 0.0577% |
| K1–K7–K1，16384 | 297,782 B | 9.00 ms | 8.71 ms［7.23–10.00］ | 9.51 ms | 0.0577% |

探针进程三次中最大采样 RSS 为 **154.48 MiB**。首次推理时长单列，且处在 Build 之后。运行时逐算子执行位置和 NPU 私有内存未采集。

权重格式做了字节核验。源 ONNX 在文件内嵌 **FP32** 卷积权重。OMG 输出为可移植 **`.om`（IMOD 容器）**，三个产物内均找到了源权重按 IEEE FP16 转换后的完整字节序列，覆盖三个图中的 7 个卷积权重张量。输入和输出描述符均为 **FP32**，独立测试输入和 CPU 参考为裸 `.f32`。这些证据确认 OM 的权重存储精度。设备内部累加精度需用另外的硬件或编译报告验证。

## DiT 与 LLM Profiling

2026-12-02 在同台 Kirin9050 上，用相同 OM 和 FP32 输入比较普通加载与 `HIAI_OM_TYPE_PROFILING`。探针绑定 HIAI_F、启用 High、禁用运行时 fallback。显式 NPU 请求下，DiT 做两次独立对照。另测一次默认设备策略。 [CANN Kit Profiling API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-hiai-options-8h/)

| 图 | 显式 NPU，普通加载 | 默认设备策略，普通加载 | 开启 Profiling |
| --- | --- | --- | --- |
| 0.6B 路线的 DiT FFN，双 batch、256 帧 | 两次通过。首次 RunSync 4.03、4.44 ms，预热中位 3.48、4.65 ms，L2 0.1924% | 通过，预热中位 2.49 ms，L2 0.1924% | 两种策略均返回选项 0、Build 0，构造执行器失败 |
| DiT 单个 Transformer block，输出 256 帧 | 两次 Build 均返回 1 | Build 和 RunSync 通过，相对 L2 约 600.25%，数值验收失败 | 显式 NPU 时 Build 返回 1，默认策略 Build 返回 0 后构造执行器失败 |
| 合成单层 K1，4096 位点 | 通过，预热中位 0.91 ms，L2 0.0360% | — | 选项 0、Build 0，构造执行器失败 |

DiT FFN 用的是展开 W8 源权重的转换路径，数值参考是该路径的 FP32 部署前输出。完整 block 的默认设备策略结果已剔除出有效耗时汇总，输出不合格的原因待定位。三组 profiling 目录共找到 **0 个文件**。目前的时间是主机侧 RunSync，不含输入输出拷贝。逐算子执行位置、设备周期及失败根因未验证。签名 App 中的诊断输出路径和服务身份仍待独立验证。

Claude Code `deepseek-v4.1-flash` 复核了匿名诊断摘要。根据其建议补做了同一 OM 的开关复测、默认设备策略对照和单层 K1 控制组。逐算子 profiling 的验收要求保留能解析的设备轨迹，并将算子身份、设备及时间与本次 RunSync 对应。

当前 LeVo 的 LLM 走 MNN CPU，已有独立 Prefill 和纯 Decode 计时。CANN LLM Engine 从 6.1.1(24) 提供 `GetPrefillTimeMs` 和 `GetDecodeTimeMs` 等阶段统计。当前没有已验收的 CANN LLM 模型包，因此没有这两个阶段的 NPU 实测或逐算子数据。 [现有 CPU 分阶段测量](STREAM_120S_TIMING.md) [CANN LLM Engine API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-llm-engine/)

## 同图 MNN CPU 对照和设备确认

0.6B 路线的 DiT FFN 和首个 block 均使用已训练的 **MNN W8/g64 权重展开**，共用同源 ONNX 常量、实测激活和 FP32 数值参考。MNN 由同一 ONNX 转换，使用 6 线程和 Memory Normal。CANN 用已有 OMG 编译的可移植 OM，权重转换请求 FP16。三张前述卷积图使用合成权重。测试设备保持亮屏，电池 30–31 °C。每条路径两次独立进程，每次一次首次推理和三次预热。

| 图 | MNN CPU High | MNN CPU Low | CANN 指定 NPU | 相对最快合格 MNN |
| --- | ---: | ---: | ---: | ---: |
| DiT FFN，双 batch × 256 帧 | 106.05 ms | 54.13 ms，L2 5.64% | **4.10 ms** | **25.9 倍** |
| 单层 K1，4096 位点 | 1.75 ms | 1.06 ms | 0.97 ms | 1.09 倍 |
| K1–K7–K1，4096 位点 | 12.88 ms | 6.97 ms | 2.29 ms | 3.04 倍 |
| K1–K7–K1，16384 位点 | 52.29 ms | 25.20 ms | 8.52 ms | 2.96 倍 |

表中为六次预热的含输入输出处理中位数。FFN 用 MNN 的 BTC 接口和 CANN 含 BTC↔NCHW 转换的耗时，数值验收阈值为相对 L2 ≤ 1%。FFN 的 CANN 直接 NCHW 接口用时 2.71 ms，前向 2.52 ms。表中的 MNN 是同参数展开浮点对照。产品 W8 动态激活路径和整链 RTF 需要另测。

相同 FFN OM 另做 NPU→CPU→NPU，设备列表回读分别为 NPU、CPU、NPU，三轮的 fallback 回读均为禁用。仅运行该 FFN，NPU 两轮日志各有 4 条 `npu_graph_executor_client` 初始化记录，均未看到 `CPUGraphExecutor` 执行记录。CPU 对照出现 4 条 CPU 执行记录，未看到 NPU 执行器初始化。两轮 NPU 纯前向中位数为 2.53、3.14 ms，CANN CPU 为 114.62 ms。设备日志和速度对照支持 FFN 走 NPU 图执行器。CPU 仍负责调用和 BTC 转换，逐算子硬件轨迹仍待采集。 [CANN Kit 设备与回退设置](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-hiai-options-8h/)

完整 block 两版 OM 在显式 NPU 配置下均于 Build 返回 1。MNN CPU High 的含拷贝中位数为 180.62、183.54 ms，相对 L2 均约 0.0060%。同一 OM 显式指定 CANN CPU 也能正确执行，相对 L2 约 0.0485%。默认设备策略输出的 L2 为 600.25%、16.82%，未通过。设备日志在 RoPE 周边的 Reshape、Squeeze 和 ExpandDims 上出现库兼容性告警，具体阻塞节点仍需用最小子图定位。真实权重已经用于这些对照。

MNN 对照用官方转换器从同一 ONNX 生成 `.mnn`，保留 `manifest.json` 的输入、参考和形状字段，每个 CPU case 再加 `cpuModel` 指向对应 `.mnn`。在 HarmonyOS 工具链构建 `levo_stream_cpu_probe` 与 `levo_stream_npu_probe`。探针与数据传入同一测试目录并校验 SHA-256。运行 `levo_stream_cpu_probe FIXTURE_DIR REPORT high 6` 或 `low 6`。CANN 使用 `levo_stream_npu_probe FIXTURE_DIR REPORT`，BTC 入口加 `--bridge`，显式 CPU 控制组加 `--model-cpu`。

### 完整 block 的 RoPE 构建定位

单独重跑原始 R2 OM，Kirin9050 的 `BeforeCompile` 在兼容性检查阶段退出。显式设备为 NPU，fallback 设为禁用。最终节点日志为 `BindSpecificCl: op key_rotated device type 0 is not supported in chkResult`。`key_rotated` 是 K 分支最后的 Reshape，把五维的 `[2,30,256,20,2]` 合回 `[2,30,256,40]`。Q/K 两路的成对 Reshape、五维 Slice（编译后 `StridedSliceV2`）、Squeeze、Unsqueeze（编译后 `ExpandDims`）均有具体维度拒绝。QK/PV 虽在 `elementary_lib` 告警，随后在 `ascendc_lib` 的 `BatchMatMulV2` 检查通过，不能凭第一条告警断定矩阵乘法全面不兼容。 [CANN Kit 设备与回退设置](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-hiai-options-8h/)

`tools/prepare_dit_block_probe.py --rank4-rope` 把 batch 和 head 合并为 60，pair tensor 保持 `[60,256,20,2]`，取奇偶时保留单元素维度以广播 cos/sin。输出顺序、真机重放输入和权重字节均保持一致。ONNX Runtime CPU 上完整 block 与原图逐元素一致，相对 L2 为 0，独立的 RoPE 数值亦完全一致。外部权重沿用远端原有文件并校验 SHA-256。

| 真机对照 | Build | 预热纯前向中位数 | 相对 FP32 参考 L2 |
| --- | --- | ---: | ---: |
| 原始五维独立 RoPE，NPU | 失败，复现 `key_rotated` | — | — |
| 四维独立 RoPE，NPU | 通过 | 11.21 ms | 0.0394% |
| 独立 Attention 核心，NPU | 通过 | 2.59 ms | 0.1268% |
| 四维 RoPE 完整首 block，NPU | 通过 | 238.68 ms | 0.0912% |
| 同一完整 block OM，CANN CPU | 通过 | 196.43 ms | 0.0485% |

独立 Attention 核心为 QK、缩放、Softmax 和 PV，使用固定形状与合成激活。四维完整首 block 使用真实重放输入。NPU 两次运行均回读禁用 fallback，日志有 NPU 图初始化记录，未见 CPU 图执行记录。独立 CPU 对照得到 4 条 CPU 图执行记录。完整 block 加 BTC 布局桥接时含拷贝中位数为 239.93 ms。NPU 纯前向比同一 OM 的 CANN CPU 慢约 21.5%，目前只验证首 block、256 帧、首个全有效窗，逐算子耗时与整 DiT 收益待测。

## 0.6B 整链真机基线

同台 Kirin9050 单轮生成 30 秒，复用手机安装的 0.6B 模型、词表裁剪版音乐头、测试歌词和 MuQ 文本风格。原生 `levo_stream_chain_profile` 以 `baseline` 模式运行 App 共用的 Stream Lab 代码，关闭逐算子回调。固定 seed 42，抑制提前 EOS，三模型共驻且串行推理。LLM 为 MNN CPU High 4 线程、W4 主体、W8 音乐头和分组动态 A8。DiT 为 CPU High 6 线程、两步 Euler、CFG 1.5。VAE 为 CPU Low 6 线程，四窗共执行 144 次融合 Snake。

| 阶段 | 总耗时 | 阶段 RTF | 细分 |
| --- | ---: | ---: | --- |
| LLM | 23.73 s | 0.791 | 加载 708.16 ms，Prefill 513 位置 **1973.37 ms**。纯 Decode 749 次共 19.13 s，**25.54 ms/token，39.15 token/s** |
| DiT | 15.61 s | 0.520 | 初始化 1.09 s，8 次前向共 14.46 s |
| 融合 VAE | 22.00 s | 0.733 | 初始化 0.89 s，4 次前向共 21.08 s |
| 其他 | 0.68 s | 0.023 | 总墙钟时间减前三阶段 |
| **整链** | **62.02 s** | **2.067** | 含首次模型初始化、音频写盘和结束清理 |

纯 Decode 从 forward 调用计至 logits 同步完成，排除采样、条件查表和 DiT/VAE 等待。采样和条件查表分别占 1.68 s 和 0.20 s，已计入 LLM 总时。首块 WAV 写盘 17.99 s。四个 WAV 校验为 48 kHz 双声道、连续 1,440,000 个采样帧，750 个音乐 token。进程采样 RSS 峰值 2098.87 MiB，最低系统可用内存 3257 MiB，电池 31→33 °C，前后亮屏且息屏计数不变。

签名 App 的自动启动尝试未进入生成。本轮使用真机 CLI 测量 CPU 生成至 WAV，播放和界面延迟未计入。整链与 LLM Prefill/Decode 的 NPU 耗时待整图验收。Claude Code `deepseek-v4.1-flash` 对计时口径做了独立复核。

## 四维 DiT block Profiling 和调优复测

2026-12-02，同一份已通过数值验收的四维 RoPE 首 block OM 与相同重放输入。普通 NPU 和默认设备对照均通过，三轮预热纯前向中位数为 238.56、238.31、237.11 ms。

| 设置 | 真机结果 |
| --- | --- |
| 直接 `HIAI_OM_TYPE_PROFILING` | 显式 NPU、默认设备、短绝对路径和相对路径均是选项及 Build 返回 0，构造执行器失败。日志先报 `validate config string failed`，随后 `SendOmEventMsg` 失败。指定目录中无可用的逐算子轨迹 |
| 手机端辅助 `AUTO` 调优 | 选项与缓存设置都返回 0，内部执行器确实完成过前向采样。随后 CANN 拒绝配置的 `.profiling/` 路径，Build 返回 1。短路径、相对路径与复用重试均失败 |
| Attention 核心控制组 | 普通 NPU 2.04 ms。直接 profiling 与辅助调优分别复现执行器构造失败和 Build 失败 |

自动调优内部的客户端采样曾在工作目录中生成 `.profiling_client/*.prof`。本机复核了一份 1120 字节的客户端文件。指定的输出目录与调优缓存均无有效产物，当前缺少可核对算子名称和单算子耗时的硬件轨迹。上述数据只涵盖命令行探针。 [CANN Kit 调优与诊断 API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-hiai-options-8h/)

### LLM 独立测速

`levo_stream_chain_profile ... llm` 使用真实 0.6B 音乐模型、W4 主体、W8 裁剪头、动态 A8、CPU High 4 线程和 seed 42。两次各生成 750 个音乐 token，含一次 513 位置 Prefill 和 749 次纯 Decode。采样、条件查表分开计时，本试验只运行 LLM。

| 运行 | 加载 | Prefill | 纯 Decode | 峰值进程 RSS |
| --- | ---: | ---: | ---: | ---: |
| A | 694.71 ms | 1927.97 ms | 25.12 ms/token，39.80 token/s | 940.88 MiB |
| B | 649.80 ms | 2152.10 ms | 26.51 ms/token，37.72 token/s | 916.38 MiB |

两轮最终 KV 均为 1262 位置。按生成区间，首段纯 Decode 为 20.47–22.72 ms/token，末段为 29.88–29.95 ms/token。测试期间保持亮屏，电池温度 31→29 °C。

另测等形状的单个 `1024→3072` 投影，模型为 1×1 Conv，使用同一组合成参数和 FP32 参考，比较含主机输入输出的预热中位数。

| 投影输入 | CANN NPU | MNN CPU High，4 线程 | NPU 相对 L2 |
| --- | ---: | ---: | ---: |
| 513 个位置 | 1.68 ms | 24.24 ms | 0.0385% |
| 1 个位置 | 0.64 ms | 0.26 ms | 0.0401% |

两种投影普通运行通过，NPU 图执行器日志可见。开启 profiling 后均无法构造执行器。手机存在 CANN LLM Engine 库。项目 0.6B 现有包为 MNN，尚无可加载的 CANN LLM 音乐模型包。合成投影没有 KV、自回归循环或采样，整模型 NPU Prefill/Decode 尚无实测。 [CANN LLM Engine API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-llm-engine/)

## DiT 单算子测量与数据流图

从四维 RoPE 首 block 提取真实 `ffn_up`、`ffn_down`，每份 ONNX 只有一个 1×1 Conv。权重来自原图，输入和 FP32 参考用同一份真机重放数据经 ONNX Runtime 计算。OMG 编成便携 OM 后在 Kirin9050 上固定启用 NPU，回读确认禁用 fallback。设备日志对两份单算子图均记录了 NPU 执行器初始化。

| 算子 | 输入与输出通道 | 预热前向中位数 | 含 I/O 中位数 | 相对 L2 |
| --- | --- | ---: | ---: | ---: |
| FFN Up | 1200→4800 | 2.05 ms | 2.68 ms | 0.0261% |
| FFN Down | 4800→1200 | 3.11 ms | 4.38 ms | 0.0887% |

两者均是双 batch × 256 帧的独立 OM。开启 profiling 后，显式 NPU 和默认设备策略均复现 `validate config string failed`，Build 返回 0 后执行器创建失败，指定目录中共 0 个 trace 文件。单算子时延来自主机 `RunSync` 墙钟，包含驱动开销。完整首 block 同轮复测为 238.71 ms，独立算子时延不能相加回填整图。

`tools/build_dit_cann_execution_graph.py` 从源 ONNX 和同轮手机编译/前向结果导出 JSON 与 Graphviz DOT。源 DAG 含 **85 个算子、158 个张量**，逐边记录形状、逻辑字节数、生产者、消费者和拓扑活跃区间。按未融合的密集 FP32 图估算，激活活跃量峰值 34.72 MiB，出现在 QK 分数缩放附近。QK 和 Softmax 的输出各为 15.00 MiB，FFN 两组原始 FP32 权重各为 21.97 MiB。

完整 block 日志列出 **24 个编译 kernel stub**，包括 `NCHW→NC1HWC0`、`NC1HWC0→NCHW` 和 Permute。QK、Softmax、PV 有按节点名对齐的 CANN task 描述。两个独立 FFN OM 分别出现带 `DN2NZ` 标记的不同 FP16 Conv kernel。编译产物中布局转换路径可见。临时 buffer 的物化、逐算子 Packing 字节与耗时、缓存命中与 DRAM 流量仍缺设备计数。编译日志里的 `kernelSize` 只记二进制代码大小。

同一台设备可见 MindSpore Lite 和 Vulkan 系统库。MindSpore Lite 可通过 NNRT 使用同一 CANN 后端，并由上层选择 CPU/NPU 分区。这条路线适合比较模型转换和分区收益。现有 MNN 测试库未启用 Vulkan，可另构建 Vulkan 或 IREE Vulkan 路线做 GPU 对照。当前尚未测这些替代运行时的 DiT 速度。 [MindSpore Lite CPU/NNRT](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/mindspore-lite-guidelines/) [MNN 后端](https://github.com/alibaba/MNN) [IREE 部署后端](https://iree.dev/guides/deployment-configurations/)

当前手机已有 CANN Foundation 和 CANN LLM Engine 系统库。探针已经通过公开 NNRT/CANN API 加载 OM。本项目使用的 MNN 源树也有 HiAI 后端，源码会构图并生成 OM buffer。该后端依赖另外一套 HiAI 库，当前 MNN 构建使用 CPU。应用可在保留 MNN 的同时，通过已验证的 NNRT/CANN 接口调度指定 OM。若要在这条路径运行音乐 LLM，需要另行导出并验证可执行的 Prefill/Decode 图与 KV 读写契约。CANN LLM Engine 则需要它自己的模型和 executor/context 配置。 [离线模型接入](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-integration-model/) [LLM Engine 接口](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit-llm-engine/)

## 自动调优

远程 ATC 将 ONNX 转成 OM 或指定 SoC 的 OMC。ATC 的算子调优选项以当前安装版本的 `atc --help` 和该 SoC 的支持范围为准。旧版昇腾 ATC 文档中的 `--auto_tune_mode=RL,GA` 有独立的硬件和版本要求。 [华为模型转换示例](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-model-conversion-example/) [昇腾 ATC 调优参数](https://www.hiascend.com/document/detail/zh/canncommercial/5046/inferapplicationdev/atctool/atlasatc_16_0101.html)

远程以发布渠道的 CANN 9.2.2 x86_64 Toolkit 做独立冒烟。解包后通过同版开发库启动 ATC。单层 4096 位点图使用 `--target=omc --soc_version=Kirin9050`，在 `rtSetSocVersion` 报 EE1011，未生成 OMC。同环境的 Kirin9030 对照通过 SoC 选择，在后续 OPP 初始化失败。省略 SoC 的 ATC 对照报必需参数缺失。该二进制的帮助列出 `--op_bank_path` 和 `--mdl_bank_path`。实传 `--auto_tune_mode=GA` 返回 E10001，日志说明旧 Auto Tune 已弃用并指向 AOE。本次设备基准使用旧 OMG 生成的可移植 OM。 [CANN 软件包仓库](https://repo.huaweicloud.com/ascend/repos/conda/linux-64/) [AOE 参数](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/devaids/aoe/aoepar_16_001.html)

同版本 AOE 的 `--job_type=2 --soc_version=Kirin9050` 冒烟返回 2。工具报告该命令的 `soc_version` 取值只支持 Ascend910B 和 Ascend910_93，本轮没有生成可用的 Kirin9050 调优库。

手机侧的自动调优在 CANN Kit 编译阶段启用 `HMS_HiAIOptions_SetTuningMode(AUTO)` 和 `HMS_HiAIOptions_SetTuningCacheDir`。对照固定 HIAI_F、High 和禁用 fallback，按关闭、开启、复用缓存、关闭依次重启探针。两次关闭均通过，两个调优设置接口均返回 0，开启后六次 Build 均返回 1。设备日志报告 profiling 服务无法初始化输出路径。预建 `.profiling` 后重试仍失败。本轮没有可比较的调优后时延。 [CANN Kit 调优 API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit/)

## 复现

可从 [Kirin CANN benchmark Skill](../skills/kirin-cann-benchmark/SKILL.md) 调用完整工作流。

Claude Code 使用无手机源权重的场景做了独立演练，选择了合成夹具、旧 OMG 转 OM、手机验收和受限发布，并把 ATC 与手机调优分开处理。演练漏写的远程转换目录参数已经补进 Skill，参数与脚本的帮助一致。

在准备端用 Python 安装 `numpy`、`onnx` 和 `onnxruntime`。在 Git 仓库根目录运行。

```sh
python tools/benchmark_kirin_cann.py fixtures work/synthetic
```

将脚本、生成的 `fixtures.json` 与三个 ONNX 复制到远程隔离目录。远端旧 OMG 可按下式转换可移植 OM。远端已配置 ATC 时，可另建实验目录生成 Kirin9050 OMC。

```sh
python3 benchmark_kirin_cann.py convert . --compiler omg --target om --toolkit-status <omg-status-json>
python3 benchmark_kirin_cann.py convert . --compiler atc --target omc --platform Kirin9050
```

取回 `compiled/` 后，将编译产物和本地 FP32 夹具打包，并在 DevEco 的 HarmonyOS 工具链中构建 `levo_stream_npu_probe`。

```sh
python tools/benchmark_kirin_cann.py pack work/synthetic work/phone
cmake --build native-build --target levo_stream_npu_probe
```

将 `work/phone/` 的文件及探针传到 HDC 的独立测试目录。以下命令比较同模型的普通加载与辅助调优。

```sh
hdc shell 'chmod 755 /data/local/tmp/cann-bench/levo_stream_npu_probe'
hdc shell '/data/local/tmp/cann-bench/levo_stream_npu_probe /data/local/tmp/cann-bench /data/local/tmp/cann-bench/control.json --device-default'
hdc shell '/data/local/tmp/cann-bench/levo_stream_npu_probe /data/local/tmp/cann-bench /data/local/tmp/cann-bench/tune.json --auto-tune'
```

若能获得同一模型的原始 ONNX 和 FP32 参考，可用 `existing` 准备定长单输入、单输出的图。编译器需要读取参与计算的常量权重。无法访问手机权重时，可用这套合成图验证工具链，或者从有权使用的原始 checkpoint 重新导出做模型验证。
