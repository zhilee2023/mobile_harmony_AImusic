# Kirin9050 CANN 真机基准

推理代码与入口见 [MNN CPU／CANN NPU 路径总览](INFERENCE_PATHS.md)，云端工具链见 [Ascend C 迁移教程](ASCENDC_CLOUD_TO_DEVICE.md)。2026-12-08：固定预缩放整网Prefill／后续8步Decode相对L2为3.0325%／5.4965%；改为幅值自适应RMS后降至 **0.14233%／0.26150%**，短链通过1%门槛。这轮结束时手机已息屏，速度尚需亮屏复测，不能据此宣称整网提速或长音乐生成通过。自定义NPU FP32 RMS仍未部署；算子级证据与限制见 [精度定位记录](ASCEND_FUSED_OPS_TO_KIRIN.md)。

实验用独立 CLI 测量 VAE 风格卷积图。合成图使用种子 42、128 通道、FP32 接口和固定 NCHW 形状。三层图包含 K1、扩张率为 3 的 K7、K1 和两个 ReLU。权重和输入由脚本生成，ONNX Runtime CPU 提供数值参考。

## 真机结果

### LeVo 0.6B 全 NPU 基准

全链对照使用 Kirin9050、同一份歌词与风格、15 秒音频、DiT 两步加 CFG。真实 0.6B 的 MNN CPU 基线为 **30.56 秒、RTF 2.038、进程 RSS 峰值 1803.08 MiB**。全 NPU 侧要求真实音乐模型的 LLM Prefill、连续 Decode 与 KV、完整 DiT 和完整 VAE 均完成，并逐图禁用 CPU 回退。取样、播放和 WAV 写入由宿主负责。整链完成前，NPU 的整链耗时、RTF 和峰值 RAM 留空。

MNN 的当前融合 VAE 使用 W8/group64 权重。已插桩的 32 个普通卷积采用动态 A8，输入输出为 FP16，5 个转置卷积采用 FP16 GEMM。公开 VAE 的 CANN 对照使用 FP16 权重和 FP32 I/O。折叠版 OM 中能找到 ONNX 的 37 个卷积和转置卷积权重转换后的完整 FP16 字节序列。对应的累加精度未验证。 [VAE 卷积执行器插桩](VAE_PRIMITIVE_COST_MODEL.md)

以下保留同一 OM 和输入在 CANN CPU 与 NPU 上的预热 RunSync 中位数，供定位各模块的进展。

| 组件 | 测试对象 | CANN CPU | CANN NPU |
| --- | --- | ---: | ---: |
| LLM Prefill | 513 位置合成投影 | 29.24 ms | 1.75 ms |
| LLM Decode | 单位置合成投影 | 1.95 ms | 1.64 ms |
| DiT | 真实权重首个 block，rank-4 RoPE | 197.93 ms | 239.40 ms |
| VAE | 16384 位置合成三层卷积 | 53.52 ms | 8.06 ms |
| VAE | 公开完整解码器原图，2.56 秒输出 | 5432.70 ms | 首个 Snake 的 `Sin` 拒绝 Build |

### 串接四图的真机诊断链

四个原有 OM 在同一个进程内共驻并串行执行。合成 Prefill 投影的末位置切片送入合成 Decode 投影，两个投影的输出写入真实 DiT 首 block 的条件分支，DiT 输出的 128 个通道按时间轴扩展后送入 16384 位点的合成三层卷积。宿主执行有计时的切片、条件写入、重复展开及张量拷贝。最后得到特征张量。完整 LLM、真实 KV、DiT 两步求解和完整 VAE 解码不在这次测试内。

Kirin9050，CANN Kit 111.636.120.010，测试前后采样电池温度 27–28°C。顺序是 CANN CPU、NPU、NPU、CPU，四个进程均指定单一后端并回读禁用 fallback。每次运行有一次首轮和五次预热，另用取反后的 Prefill 输入做独立验证。以下为各后端 10 次预热中位数，包含相同 OM 和相同初始输入。

| 项目 | CANN CPU（ms） | CANN NPU（ms） |
| --- | ---: | ---: |
| Prefill 合成投影 | 79.40 | 4.76 |
| Decode 合成投影 | 0.82 | 1.88 |
| DiT 真实首 block | 454.16 | 237.90 |
| VAE 合成三层卷积 | 133.78 | 12.84 |
| 三段宿主桥接合计 | 0.67 | 3.62 |
| 张量拷贝合计 | 1.31 | 6.19 |
| **整链墙钟** | **671.44** | **267.29** |

整链预热为 **2.51 倍提速**。CPU 两次进程的首轮为 739.38–742.30 ms，NPU 为 252.23–254.62 ms，均另计初始加载与构图。进程 RSS 峰值分别为 585.68 和 190.71 MiB，NPU 私有内存未测。NPU 末端张量与 CANN CPU 的最大相对 L2 为 **0.09951%**。输入取反时，NPU 末端张量改变了 **12.21% 相对 L2**。性能数据仅代表串接的诊断链，没有音频、音质或整链 RTF。

复跑时，将已核验的原有 `projection/`、`dit/` 和 `control/` 放在同一测试目录。先执行 `levo_stream_npu_probe <目录> <CPU结果.json> --linked --model-cpu` 生成数值参考，再执行 `levo_stream_npu_probe <目录> <NPU结果.json> --linked`；两次使用同一个测试目录。验收看每阶段设备回读和逐段误差。

### Snake 兼容性

在 `[1,128,64]`、`[1,2048,64]`、`[1,2048,1,64]` 三个固定形状上，用同样的 FP32 输入和 CPU 参考分别比较 `Sin`、`Cos` 恒等式和 `Floor` 周期归约。三个变体均通过 OMG 转换与 CANN CPU 运行，在禁用回退的 NPU 上分别卡在 `Sin`、`Cos` 和 `Floor`。用 `ReLU` 与逐点算术做周期折叠，再求多项式的变体在三个形状均通过 NPU Build、RunSync 与 1% 相对 L2 验收。该算法只对已声明的有界相位区间成立。

2048 通道时，折叠版 rank-3 和 rank-4 的 NPU 预热中位分别为 **8.36 ms** 和 **1.26 ms**，相对 L2 约 **0.037%**。探针生成命令为 `python tools/prepare_kirin_snake_probe.py fixtures <输出目录>`，后续沿用本文的 OMG 转换、哈希核验和真机对照流程。

真实模型的改写只匹配 FP32 `Sin → Pow(2)` 的独占连接。公开 VAE 在 `rewrite <输入ONNX> <输出ONNX> --variant fold --fold-max-power 3` 下替换 36 处 Snake，折叠计算的有效范围为 `|phase| ≤ 16π`。同一张合成 latent 的四个幅度测试中，原图实际最大相位为 21.04，FP32 改写的波形最大相对 L2 为 0.000065%。

替换后的完整公开 VAE 成功导出约 **161.62 MiB** 的 OM，并通过真机 SHA-256 校验。同一 OM 的 CANN CPU 预热 RunSync 中位为 **6169.59 ms**，波形相对 L2 为 **0.05565%**。严格 NPU 加载在第一层 `ConvTranspose` 处返回 Build code 1（`/layers/layers.1/layers/layers.1/ConvTranspose`），没有进入 RunSync。该错误发生在原图的 `Sin` 阻断被移除后。真实 0.6B 的完整 DiT 与带 KV 的音乐 LLM 仍需分别验收。 [CANN LLM Engine 支持模型](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/cannkit-llm-summary/)

### 公开 VAE 五层 ConvTranspose 拆图

原始公开 VAE 的 ONNX 有 269 个节点，按类型计有 72 Mul、51 Add、37 Constant、36 Sin、36 Pow、32 Conv、5 ConvTranspose。在 Kirin9050 / CANN Kit 111.636.120.010 上按这 5 层原始几何单测，使用合成权重和激活。所有 18 个固定形状探针都通过 OMG 转换和 CANN CPU 对照。

| 层 | 通道与长度变化 | 核 / 步幅 | 原始 1D NPU | 等价 rank-4 NPU | 多相普通卷积＋重排 NPU |
| --- | --- | --- | --- | --- | --- |
| 1 | 2048→1024，64→640 | 20 / 10 | 拒绝 | 拒绝 | 通过 |
| 2 | 1024→512，640→3840 | 12 / 6 | 通过 | 通过 | 通过 |
| 3 | 512→256，3840→15360 | 8 / 4 | 拒绝 | 拒绝 | 通过 |
| 4 | 256→128，15360→61440 | 8 / 4 | 拒绝 | 拒绝 | 通过 |
| 5 | 128→128，61440→122880 | 4 / 2 | 拒绝 | 拒绝 | 整块拒绝，分块 4/4 通过 |

禁 CPU 回退时，原始 `ConvTranspose` 两种布局均为 **1/5**，另有独立小尺寸 1D/rank-4 对照通过。替换图包含一个 `Conv`、两个 `Reshape` 和一个 `Transpose`，整块通过 **4/5**。第 5 层整块在 `phase_conv` 的算子兼容检查失败。沿时间轴切成 4 段，每段 15360 个输入位置并在两边各传 1 个 halo 位置，所有分块通过。改变相邻块输入幅度，逐块对比原始整层的相应参考切片。主机 ONNX Runtime 拼接结果与原层逐元素一致，真机上误差最大的一块为 **0.18659% 相对 L2**。NPU 四块预热 RunSync 中位数之和约 **62.31 ms**，同图 CANN CPU 约 **145.85 ms**，未计宿主分块、拷贝或拼接。完整 VAE 的重新接图与曲目测试仍待验证。

复现使用 `python tools/prepare_kirin_deconv_probe.py <公开VAE.onnx> <新目录>`，末级分块另加 `--last-layer-tile-frames 15360`。华为文档列出 ConvTranspose 的性能指导，具体 NPU 兼容性按设备与算子参数核对。 [CANN 算子性能指导](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-model-zoo/)

### 公开 VAE 真实权重重新接图

在真实权重图中替换 4 层转置卷积，第 2 层保留原写法。末层使用 15360 点分块与 halo。重写后的完整 2.56 秒解码器在 ONNX Runtime CPU 上，对四个幅度的同一 latent，PCM 最大相对 L2 为 **0.000071%**。同一份真机 OM 在 CANN CPU 预热中位 **5.57 秒**，相对 L2 **0.05565%**。严格 NPU Build 向后推进到第 4 级长序列的普通 `Conv`，路径为 `/layers/layers.4/layers/layers.2/layers/layers.1/Conv`。

对第 4/5 级按卷积感受野切块，取 3840/7680 个中心输入位置，分别保留 12/24 个 halo，实际边界沿原始零填充边界裁切。第一轮的 12 块全部过了离线转换和 CANN CPU，NPU 向量 tiling 报错定位到 Snake 的逐通道广播 `Mul_1`。用真实的通道系数改写为 1×1 逐通道卷积后，禁回退 NPU **12/12** 块通过。

从原图 CPU 截取第 4 级输入，在 NPU 运行第 4 级，把实际输出作为 NPU 第 5 级的输入。末端得到 **每声道 122880 点、48 kHz、2.56 秒双声道 PCM**。相对全图 CPU 参考的 L2 为 **0.07032%**，7 处接缝附近的最大绝对误差为 **0.000217**。第 4/5 级的各块 RunSync 中位数之和分别约 **3.55/6.84 秒**（NPU）和 **0.96/1.81 秒**（CANN CPU，同一分块方案的独立对照）。分块之间通过宿主拼接，以上阶段时间不包含拼接和传输。

前 3 级拼成的真实权重 OM 在 NPU 上 Build 与 RunSync 成功，但切点激活相对 L2 **82.62%**，未通过。相同 OM 的 CANN CPU 在该切点相对 L2 **0.1883%**。把保留的第 2 层转置卷积也改成多相普通卷积后，末端误差相同。

从源图抽出的更早切点上，NPU 输入卷积、第一处 Snake、第一层上采样后的相对 L2 依次为 **0.0403%**、**0.0545%**、**0.0572%**。加上第 1 级后续残差与下一处点激活后，误差升到 **116.20%**，把优先排查范围缩到两切点之间。测试使用公开 VAE 和合成 latent，暂没有数值通过的全 VAE NPU 结果。

把同一份原图 CPU 上采样输出直接传给独立残差子图，依次保留第 1、前 2、前 3 个残差子块。三份 OM 均通过 NPU Build 和 RunSync，NPU 相对 L2 分别为 **35.24% / 56.31% / 67.72%**，CANN CPU 为 **0.0318% / 0.0546% / 0.0724%**。偏差在第一个残差子块可独立复现。其内部还有 Snake、卷积和残差加法，各原语的单独误差尚待拆测。

### 首个残差子块逐算子定位

以公开 VAE 原图的真实中间激活作独立输入，逐个在 Kirin9050 上测第一个残差子块。所有 12 个基础探针通过 NPU Build 和 RunSync，单独输出的两个 Snake 和残差加法低于 1% 相对 L2。沿残差主路径，第一个 Snake 对原图的误差为 0.11595%，通过其后的 K7 后升到 37.42%。

| 独立算子 | CANN CPU 相对 L2 | CANN NPU 相对 L2 |
| --- | ---: | ---: |
| K7 | 0.00965% | 43.96473% |
| K1 | 0.01786% | 43.93016% |
| 第二个 Snake | 0.04769% | 0.10845% |
| 残差 Add | 0.00000% | 0.02939% |

K7 和 K1 的 1D、等价 2D 输出均出现同一段偏差。零基通道 448–559 的误差超过 1%，其中 42 个通道全零。每 16 通道的第一个异常位置分别近似复制正常通道 28–34。把整个残差子块保持为同一 `[N,C,1,T]` 布局后，NPU 残差输出仍有 **33.54%** 相对 L2。异常模式集中在输出通道，这组测量仅将问题定位到设备的卷积执行路径，尚不能确认具体的内部写出或重排步骤。

| 独立卷积改写 | K7 NPU 相对 L2 / 预热 | K1 NPU 相对 L2 / 预热 |
| --- | ---: | ---: |
| 四个 256 输出通道卷积，再按通道拼接 | 0.04624% / 1.94 ms | 0.03768% / 1.81 ms |
| im2col / MatMul | 0.04935% / 16.41 ms | 0.04230% / 7.51 ms |
| 原卷积后显式转成时间优先输出 | 37.19% / 3.24 ms | 32.16% / 1.76 ms |

输出分组和 MatMul 路线均用真实权重、同一实际激活、禁 CPU 回退。带分组的时间优先输出也通过，误差与分组的通道优先输出相同。输入通道拆分方案在 OMG 转换阶段失败，未进入真机推理。

四分组重新接入真实残差块后，NPU 相对 L2 从 35.237% 降至 **0.0765%**，预热 RunSync 为 **6.10 ms**，同图 CANN CPU 为 **118.05 ms**。随后将第 1 级的 6 个普通卷积改成相同分组，单独复测第 1 级和前 3 级切点。误差分别降至 **0.2364%** 和 **0.3015%**。前 3 级的完整 OM 在 NPU、CANN CPU 上分别为 **3.350 秒** 和 **2.236 秒**。

最终用前 3 级 NPU 的真实输出作为第 4 级四块的输入，再将第 4 级 NPU 的输出拼接并切给第 5 级八块。13 次阶段或分块调用均通过单设备 NPU 设置、禁回退回读和相对 L2 验收。完整输出为 **2.56 秒、48 kHz、双声道 PCM**，相对原图 CPU 参考 L2 **0.2756%**，最大绝对误差 **0.001477**。前三段各自的预热前向或分块中位数合计 **3.350 + 3.590 + 6.949 = 13.889 秒**。这是不同探针进程的分项计时汇总，USB/宿主切块拼接不在其中。这条路线验证的是公开 VAE 的一份合成 latent，未接入 App 的音乐 LLM/DiT，也没有完整 VAE 的同进程 RTF。

### 真实歌词到 WAV 的 CPU/NPU 混合整链

0.6B MNN CPU 用真实歌词、MuQ 文本风格 NPY、seed 42，输出 64 个音乐 token。DiT 在 CPU 上执行两步、CFG 1.5。截取其 256 帧 latent 的前 64 帧，交给 CANN 公开 VAE；VAE 依次运行前 3 级、第 4 级四块、第 5 级八块。13 张图均通过显式 NPU、禁回退检查。主机负责切片、拼接和 WAV 封装。生成 **2.56 秒、48 kHz、16 bit、双声道**音频，两阶段之间没有通过 USB 搬运 latent。

| 路线或阶段 | 时间 | RTF |
| --- | ---: | ---: |
| 0.6B CPU LLM + CPU DiT + NPU 公开 VAE，整链墙钟 | 30.72 秒 | 12.00 |
| 0.6B MNN CPU 原链，同一请求 | 13.59 秒 | 5.31 |
| NPU 公开 VAE，本次含构建和 WAV | 20.95 秒 | — |
| 同一套公开 VAE OM，CANN CPU 解码 | 13.05 秒 | — |

两条生成链的音乐 token 和 256 帧 DiT latent 逐字节相同。短音频两条整链均从本次进程启动计到 WAV 落盘，含各自权重会话构建和进程开销。CPU LLM、DiT 的原生阶段计时为 4.05、4.10 秒。NPU VAE 的三段 RunSync 为 3.34、3.51、6.83 秒，合计 13.67 秒，加载与构建约 5.88 秒。混合链的两个顺序 CPU/NNRT 进程 RSS 峰值分别为 963.56 / 551.35 MiB，未测量 NPU 私有内存。

NPU 输出与同一 latent 的公开原图 ONNX Runtime CPU 相对 L2 **1.1005%**，与同套 OM 的 CANN CPU 为 **1.1665%**，略高于此前 1% 数值门槛。原图在该 latent 上的最大 Snake 相位 42.53，处在折叠改写的验证范围内。生成音频没有发生幅度裁剪。这是一次实机命令行混合链验收，App 播放和全 NPU 音乐链仍待接入。

### 分段切换 CPU／NPU 的诊断链

在 Kirin 9050 上运行同一批 OM 和输入。链路依次执行 513 位置的合成 Prefill 投影、63 次相依 Decode 投影、真实 DiT 首块、完整公开 VAE。输出 2.56 秒双声道 WAV。Decode 投影没有 KV，DiT 只包含首块。真实音乐的全 NPU 验收需要可运行的音乐 LLM Prefill、带 KV 的 Decode 及完整 DiT。

每轮可以单独选择四段的后端，启动时生效。默认四段 NPU，`--model-cpu` 将默认值改为 CPU，再用分段参数覆盖。每张图核对单设备配置并禁用回退。分段之间由 CPU 传递张量，VAE 的切片、拼接和 WAV 封装也由 CPU 完成。

```sh
mkdir -p result
./probe . result/profile.json --diagnostic-music-chain \
  --prefill=npu --decode=npu --dit=npu --vae=cpu
```

下表为同图对照，两轮中位数。分项前三行为 RunSync，VAE 含构建、分块及 WAV 写出。整链一行采用真机启动进程到 WAV 就绪的墙钟时间。电池 28–29°C，第一轮 CPU 期间息屏，后续对照在息屏状态运行。

| 诊断阶段 | CANN CPU | CANN NPU |
| --- | ---: | ---: |
| Prefill 投影 | 70.60 ms | 2.78 ms |
| Decode 投影，共 63 次 | 76.99 ms | 55.00 ms |
| DiT 首块 | 289.44 ms | 237.66 ms |
| 完整公开 VAE | 12.09 秒 | 20.65 秒 |
| 全链墙钟 | 13.61 秒 | 21.89 秒 |
| 进程 RSS 峰值中位数 | 2278.62 MiB | 552.58 MiB |

公开 VAE 的 13 张图合计 RunSync 从 CPU 的 7.40 秒增加至 NPU 的 13.69 秒，构建及张量准备从 3.79 秒增加至 5.68 秒。整链 NPU 浮点 PCM 对 CANN CPU 的相对 L2 为 0.233%，两者使用诊断输入。内存统计为进程 RSS，NPU 私有缓冲未测。

分段切换复测在亮屏、电池 29–30°C 下进行。每项跑一轮，五组均检查了后端和禁回退回读，并验证实际 WAV 为双声道、48 kHz、16 bit、2.56 秒。VAE 后端选项应用到全部 13 张图。

| Prefill | Decode | DiT | VAE | 整链墙钟 | PCM 相对 CPU 基准 L2 |
| --- | --- | --- | --- | ---: | ---: |
| NPU | CPU | CPU | CPU | 13.57 秒 | 0.000% |
| CPU | NPU | CPU | CPU | 13.10 秒 | 0.000% |
| CPU | CPU | NPU | CPU | 12.96 秒 | 0.060% |
| CPU | CPU | CPU | NPU | 21.97 秒 | 0.226% |
| NPU | NPU | NPU | CPU | 13.22 秒 | 0.055% |

同轮独立复测真实歌词、MuQ 文本风格、seed 42 的 0.6B MNN 全 CPU 链路，生成 2.56 秒用时 13.59 秒，RTF 5.31。LLM 4.09 秒，其中 Prefill 2041.18 ms、纯 Decode 18.44 ms/token。DiT 两步＋CFG 4.15 秒，融合 VAE 4.75 秒。该轮在息屏下运行，进程 RSS 峰值 1665.21 MiB。

### Decode KV 管理与分桶真机测试

Kirin 9050，CANN Kit 111.636.120.010，亮屏，电池 26–28°C。每种可运行路线在 CANN CPU、CANN NPU 各跑三次新进程，每进程从 56 和 500 个历史位置各连续追加 24 次。使用合成单头 64 维 Q/K/V 和独立 FP64 注意力参考。KV 在连续调用之间保留，逐步验证有效内容和 padding 区域。每张注意力图核对指定的单设备及禁回退配置。

| 路线 | 56 历史 CPU / NPU | 500 历史 CPU / NPU | NPU KV 最大相对 L2 |
| --- | ---: | ---: | ---: |
| MNN Tensor 主机缓存，固定桶 | 0.903 / 0.622 ms | 1.800 / 0.778 ms | 0 |
| MNN Tensor 主机缓存，分桶 Padding | 0.902 / 0.577 ms | 1.718 / 0.728 ms | 0 |
| NPU 图内掩码写入，返回完整 KV | 0.850 / 0.619 ms | 2.302 / 1.013 ms | 0.0210% |

每步耗时为三次进程中位数，包含宿主打包、RunSync、结果拷贝和适用时的 KV 回写，构图和数值验收单列。三条 NPU 路线的注意力输出最大相对 L2 为 0.1377%。分桶以同一块 MNN Tensor 保留完整有效 KV，跨过 64 和 512 位置时分别改用 128 和 1024 桶。首次跨桶构图的 NPU 中位开销为 42.82 和 52.61 ms。掩码图每步将完整 KV 返回宿主，1024 桶输出 524544 字节。宿主管理路径只从图读取 256 字节注意力输出。当前探针用 MNN Tensor 作显式缓存，MNN CPUAttention 内部的 Packed KV 未接入 NNRT。

| Scatter 变体 | 当前工具链表现 |
| --- | --- |
| `ScatterElements` FP32 / FP16 | OMG 拒绝 cache/update 数据类型，未产生 OM |
| `ScatterND` | OMG 将其映射到 `ScatterNdUpdate`，拒绝 ONNX INT64 位置索引 |
| `ScatterElements` INT32 定点 | 两个尺寸均产出 OM。真机 NPU 在设备兼容性检查拒绝 `key-scatter`，CANN CPU 在创建 executor 时失败。各复测三次，均未进入 RunSync |

```sh
python tools/prepare_kirin_kv_probe.py <目录>
cmake --build native-build --target levo_stream_kv_probe
levo_stream_kv_probe <OM和夹具目录> <报告.json> --kv-probe chunk npu
```

`--kv-probe` 也接受 `host`、`mask` 和各 Scatter 变体。生成的图经 OMG 转换后，将成功的 OM 和所有 `.f32` 夹具放在同一真机目录。此轮验证了 Decode 注意力能消费跨步 KV。真实 28 层音乐 LLM 的 NPU Prefill 和 Decode、完整 DiT 仍缺整链验收，真实全 NPU 音乐生成和 RTF 暂无数据。

### 公开 Qwen3-0.6B 首层 GQA 和跨步 KV

用公开预训练权重在 Kirin 9050 上测首层的 16 个 Q 头、8 个 KV 头、128 维头空间及真实输出投影。真实 tokenizer 生成固定输入序列，两个起点分别是 500 和 513 个历史位置，各追加 48 步。样本在亮屏、电池 26–27°C 下，每种后端和配置测三次独立进程。结果用 FP64 注意力及输出投影参考校验。[Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)

| 513 个历史位置 | CANN CPU | CANN NPU |
| --- | ---: | ---: |
| 513 位 QKV Prefill 投影 RunSync | 104.16 ms | 2.82 ms |
| 513 位 QKV Prefill 投影，含构图、传输和宿主 Q/K 处理 | 200.20 ms | 63.25 ms |
| 单位置 QKV 投影 RunSync | 0.616 ms | 0.923 ms |
| 首层单步，含 QKV、宿主 Q/K Norm 与 RoPE、KV 追加、GQA 和真实输出投影 | 2.08 ms | 5.08 ms |

Prefill QKV 的输出经过宿主 Q/K Norm 和 RoPE 后填入 MNN KV，后续每步由设备实时执行 QKV 投影并追加。使用固定输入 token，词嵌入及首个 RMSNorm 离线准备，NPU 计算图逐图核对禁回退，完整模型和真实音乐权重不在本轮。两个起点的 NPU 最终注意力输出最大相对 L2 为 0.106%。

同进程跨后端对照也通过。513 个历史位置时，NPU Prefill → CPU Decode 的 QKV Prefill 含构图为 50.59 ms，连续 Decode 为 2.00 ms/步，相对 L2 0.0070%。CPU Prefill → NPU Decode 对应为 176.76 ms、4.28 ms/步、0.1014%。两个方向各跑三次，亮屏、电池 27°C。跨后端由宿主 MNN Tensor 传递同一份 KV，报告分别记录 Prefill 与 Decode 后端回读。

| 回放真实 Q/K/V，513 个历史位置 | CANN CPU | CANN NPU |
| --- | ---: | ---: |
| 1024 桶，整块打包与拷贝 | 4.10 ms/步 | 6.89 ms/步 |
| 1024 桶，映射缓冲增量追加 | 2.00 ms/步 | 5.28 ms/步 |
| 640 桶，整块打包与拷贝 | 3.34 ms/步 | 5.11 ms/步 |
| 640 桶，映射缓冲增量追加 | 1.98 ms/步 | 3.66 ms/步 |

映射输入保留历史，只写入新的 K/V、当前 Q 和掩码，宿主每步写入由 1024 桶的约 8 MiB 输入变为约 16 KiB。该计数为宿主代码的写入量，NNRT 内部传输量未知。两个桶预先构建。从 500 个位置开始回放时，NPU 的 512 → 640 跨桶一步中位 2.69 ms，稳态步时中位 2.48 ms。513 个位置起步时直接使用 640 桶。跨桶复用同一 MNN Tensor，不截断历史。

```sh
python tools/prepare_kirin_qwen_gqa.py <公开Qwen3权重目录> <GQA夹具目录>
python tools/prepare_kirin_qwen_gqa.py <公开Qwen3权重目录> <QKV夹具目录> --qkv-only
cmake --build native-build --target levo_stream_kv_probe
levo_stream_kv_probe <OM和夹具目录> <报告.json> --gqa-probe projected-buckets npu
```

最后一个参数也可指定 `npu-prefill-cpu-decode` 或 `cpu-prefill-npu-decode`。

GQA 与 QKV 分别转换 OM。真机目录需要成功转换的 OM、归一化词嵌入、Norm/RoPE 系数和两个参考文件。回放模式还需要 Q/K/V 文件。上表说明小图分开提交时 Prefill 投影与单 token Decode 的获益不同，整模型还需按真正的层间数据流和调度测量。

### GQA 分桶拆因与 MNN／NNRT 共享 KV

2026-12-04，Kirin 9050，亮屏，电池 26°C。用 513 个历史位置和当前 query，固定一份真实首层输入。每个桶内四张累计子图共享输入形状和字节数。CANN CPU/NPU 各跑三次独立进程，每张图分别取 11 次预热 RunSync 的中位数。传入共享内存只填一次，输出与 ONNX Runtime CPU 参考核对。

| 桶容量 | FP32 输入 | 仅切片＋Reshape，CPU / NPU | QK＋Mask＋Softmax，CPU / NPU | 再加 PV，CPU / NPU | 再加 O 投影，CPU / NPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 576 | 4.51 MiB | 0.05 / 0.80 ms | 1.16 / 1.47 ms | 1.85 / 1.86 ms | 2.59 / 2.06 ms |
| 640 | 5.01 MiB | 0.05 / 1.05 ms | 2.74 / 1.83 ms | 2.09 / 2.01 ms | 2.62 / 2.13 ms |
| 1024 | 8.01 MiB | 0.05 / 1.41 ms | 3.16 / 2.37 ms | 2.47 / 3.16 ms | 3.33 / 2.96 ms |

最小切片控制已显示 NPU 输入路径随张量容量增长。加入 QK 和 Softmax 后也继续变慢。设备图编译日志记录了 NCHW 与 NC1HWC0 重排、StridedSlice 和两个 BatchMatMulV2。本轮只能定位到输入路径和注意力子图，独立编译可能改变融合、布局和输出，累计子图之间的差值无法当成单个算子时延。没有采集设备内部 DMA 字节数或硬件级逐算子时间。

在同一会话保持数值输入完全一致，交替测试不写入、连续写 16 KiB、按 Q/K/V 槽位跨行重写约 16 KiB、全量重写。三个桶的 NPU `RunSync` 未观察到跨行写入带来方向一致的额外开销。以 640 桶为例，宿主跨行写中位 0.049 ms，全量写中位 1.009 ms。三次混合写入实验分别按进程统计，和上表只读不重写的整段采样口径不同。

| 640 桶，513 个历史位置再生成 48 步 | CPU | NPU | NPU 进程峰值 RSS |
| --- | ---: | ---: | ---: |
| MNN 独立 KV ＋ NNRT 映射输入 | 2.02 ms/步 | 3.18 ms/步 | 159.39 MiB |
| MNN Tensor 直接借用 NNRT 映射地址 | 1.83 ms/步 | 3.59 ms/步 | 151.94 MiB |
| fd 重新绑定，再由 MNN Tensor 写同一块内存 | 2.00 ms/步 | 3.57 ms/步 | 151.31 MiB |

直接映射和 fd 绑定在两种设备各跑三次均通过。fd 模式两份映射虚拟地址不同，双向写入可见，并使用 fd 创建的张量实际运行。NNRT 所有者须比 MNN 的借用视图和 fd 张量活得久。当前 KV 的数据排布由 GQA 的 packed 输入决定，现有 MNN CPUAttention 内部缓存未接入。这个办法省掉一份宿主 KV，三轮中未观察到 NPU Decode 步时改善。HarmonyOS 的公开 NNRT API 接受 NN_Tensor 或 fd 共享内存，可在宿主侧把 NNRT 映射地址作为 MNN Tensor 的外部存储。[HarmonyOS NNRT C API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/capi-neural-network-core-h/)

固定桶容量需要覆盖历史位置和计划追加的 token。513 位历史用 576 桶可追加 63 位，用 640 桶可追加 127 位。上一轮预建 512 → 640 桶已验证 MNN 保存历史和跨桶，新的 fd 实验使用固定 640 桶。真实 28 层音乐 LLM 的跨层调度、驱动内数据搬运和整链性能仍待验证。

```sh
python tools/prepare_kirin_qwen_gqa.py <公开Qwen3权重目录> <成本夹具目录> --cost
levo_stream_kv_probe <成本OM和夹具目录> <报告.json> --gqa-cost npu forward
levo_stream_kv_probe <成本OM和夹具目录> <报告.json> --gqa-cost npu writes
levo_stream_kv_probe <回放OM和夹具目录> <报告.json> --gqa-probe fd-640 npu
```

### KV 小桶与 token 连续布局实机对照

2026-12-04，Kirin 9050，亮屏、电池 26→27°C。比较 576、640、1024 三种固定桶。每种均对照原按通道存放和每个 KV 头内按 token 连续存放。两组均由 MNN Tensor 直接借用 NNRT 内存，逐步追加，省去独立的宿主 KV 副本。使用相同的公开 Qwen3 首层真实 Q/K/V、注意力掩码及输出头权重，500 和 513 两个起点各测 48 步。每个组合在两种后端各跑三次独立进程，并反转第二轮顺序。

| 桶容量 | CPU 原布局 | CPU token 连续 | NPU 原布局 | NPU token 连续 |
| --- | ---: | ---: | ---: | ---: |
| 576 | 1.87 ms | 1.73 ms | 3.32 ms | 2.45 ms |
| 640 | 2.00 ms | 1.94 ms | 3.57 ms | 3.53 ms |
| 1024 | 2.07 ms | 2.07 ms | 5.28 ms | 5.42 ms |

以上为 513 历史位置的每步中位数，含 KV 更新、GQA 和 O 投影，不含 QKV 投影或会话构建。固定原布局，1024 → 576 桶的 NPU 步时下降 37.2%。固定 576 桶，改 token 连续布局再降 26.3%，两者合计下降 53.7%。500 位起点也看到 576 桶上换布局从 3.19 降至 2.27 ms。640 桶对布局不敏感，1024 桶换布局没有观察到提升。576 桶宿主更新从约 0.018 降至 0.005 ms，主要变化出现在 RunSync。所有组合的数值验收通过，513 位起点的 NPU 最大相对 L2 为 0.1031%。

576 桶可容纳 513 位历史加 63 位续写，长于此上限需另选容量，原型使用固定桶。640 桶的共享内存 API 对照在上一节，NNRT 指针直映射和 fd 绑定的 NPU 步时分别为 3.59 和 3.57 ms，属于不同进程的中位数。完整音乐 LLM 和端到端 RTF 未在此基准中测量。

```sh
python tools/prepare_kirin_qwen_gqa.py <公开Qwen3权重目录> <布局夹具目录> --layout
levo_stream_kv_probe <布局OM和原QKV回放夹具目录> <报告.json> --gqa-probe layout-token-576 npu
```

### 同一块 KV 内存的读取偏移与动态长度

2026-12-04，Kirin 9050 / CANN Kit 111.636.120.010，亮屏、电池 27°C。用合成 ReduceSum 图验证 NPU 读取窗口。NNRT 分配形状为 [1,1,1024,16] 的 FP32 共享缓冲，MNN Tensor 借用地址写入，再用 CreateWithFd 复用同一 fd，通过不同的 offset 和 shape 创建输入视图。

| 处理方式 | 结果 |
| --- | --- |
| 固定 128 或 640 长度，改变读取起点 | 两种容量各在字节偏移 0、64、4096、8256 通过三轮，输出与所选窗口之和完全相同 |
| 固定 640 的 OM，输入描述符改成 513 | 四个偏移均可创建视图，RunSync 每次返回 1 |
| 沿 token 维使用 ONNX 符号长度 | 旧 OMG 将该维解析为 0，要求大于 0，未生成 OM |
| 手机 NNRT 在线构建 | 动态 ReduceSum 及 128、640 两个固定对照均完成构图 API 调用，三个均在 NPU Build 阶段拒绝 |

起始指针和计算长度是不同参数。CPU 自己移动指针只改变宿主的访问位置。用 NNRT 的 fd offset 可以让 NPU 换到另一段固定长度内存。消除 padding 需要模型能够按实际长度执行。ReduceSum 的初轮 CANN CPU 对照在厂商 CPU 图执行器内以 SIGSEGV 退出，未取得 CPU 时延。此次结果不覆盖其他动态模型工具链与其他 NPU 后端。 [HarmonyOS NNRT API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/capi-neural-network-core-h/)

对真实 GQA，一次指针平移要求所有 KV 头在读窗口中保持图期望的地址映射。若用上一轮的 [head, token, dim] 预留大容量，一个全局偏移无法同时缩短每个头之间的物理步长。可评估 token 优先的全头布局、支持步长的视图，或设备内分页读取。

```sh
python tools/prepare_kirin_kv_window.py <窗口夹具目录>
levo_stream_kv_probe <窗口OM目录> <报告.json> --kv-window npu
levo_stream_kv_probe <窗口OM目录> <报告.json> --kv-window npu online
```

### 120 秒等效长上下文 Decode

2026-12-04，在 Kirin 9050 上测相当于 120 秒音乐的 3000 token。真实音乐模型和同图 CANN 对照分别计时。真实的 0.6B 音乐 LLM 使用 MNN CPU High、4 线程、dynamic option 2、seed 42 和已部署的裁剪音乐输出头。生成 3000 个音乐 token，首个来自 Prefill，纯 Decode 共前向 2999 次。无 DiT、VAE 或播放等待，电池 27→33°C，前后均亮屏。

| 真实音乐 0.6B，MNN CPU | 真机结果 |
| --- | ---: |
| Prefill，513 位 | 1918.50 ms |
| 纯 Decode | 146.40 秒 |
| Decode 单步 | 48.81 ms/token |
| Decode 吞吐 | 20.49 token/s |
| 含加载、Prefill、采样的 LLM 墙钟 | 156.86 秒 |
| 进程 RSS 峰值 | 1938.57 MiB |

真实音乐模型最后 KV 为 3512 位，首组约 20.22 ms/token，末组 94.17 ms/token。该组通过在手机上实际采样获得。可加载的完整音乐 LLM NPU 图仍待接入。

以下严格同图 A/B 使用公开 Qwen3-0.6B 首层权重和固定 token 回放，两条路径先用 CANN CPU 对相同的 513 位前缀完成 QKV 投影。其后在指定后端各运行 3000 步 QKV、GQA 与输出投影。Q/K Norm 和 RoPE 由宿主完成。KV 用 MNN Tensor 包装 NNRT 映射内存，按 token 连续写入，依次使用 640、1024、1536、2048、3072、3584 桶，保留全部历史。两次运行均在亮屏、电池 31°C 下完成，关闭回退。

| 同图 3000 步 | CANN CPU | CANN NPU |
| --- | ---: | ---: |
| Decode 合计 | 13.81 秒 | 48.06 秒 |
| Decode 平均 | 4.60 ms/步 | 16.02 ms/步 |
| 前 250 步平均 | 2.31 ms/步 | 8.48 ms/步 |
| 后 250 步平均 | 6.33 ms/步 | 21.95 ms/步 |
| QKV RunSync 合计 | 1.58 秒 | 3.56 秒 |
| GQA 与 O 投影 RunSync 合计 | 12.18 秒 | 44.26 秒 |
| Decode 墙钟，含桶切换 | 14.13 秒 | 48.86 秒 |
| 进程 RSS 峰值 | 278.75 MiB | 247.80 MiB |

两端完成全部 3000 步及 36 个数值检查，末步 KV 3513 位。NPU 相对 FP64 参考最大 L2 为 0.200%。CPU 与 NPU 的配对结果适用于公开首层回放，不能与上表真实 28 层 CPU 时延直接比较。

```sh
python tools/prepare_kirin_qwen_gqa.py <公开Qwen3权重目录> <长序列夹具目录> --long
levo_stream_kv_probe <对应OM及长序列夹具目录> <报告.json> --gqa-long-decode npu
```

转换后合并长 GQA OM、先前的公开 Qwen 首层 QKV 1/513 OM、normalized-hidden.f32、norm-rope.f32、long-reference.f32 和 long-positions.json。也可将最后一个参数设为 cpu。

### 3000 步分桶对照固定 3584

在相同公开 Qwen3-0.6B 首层、相同 513 位前缀和 3000 个续写位置上，比较六个固定桶顺序切换与全程固定 3584。两者都用 token 连续布局和 NNRT 映射 KV，无 CPU 回退。四轮均在亮屏、电池 31°C 开始并完成，每个组合跑一轮，36 个数值检查全部通过。

| 3000 步 Decode，含桶构建 | 固定 3584 | 六桶切换 | 墙钟下降 |
| --- | ---: | ---: | ---: |
| CANN CPU | 20.81 秒 | 14.03 秒 | 32.6% |
| CANN NPU | 64.45 秒 | 49.11 秒 | 23.8% |

| 分桶容量 | 步数 | CPU 平均 | NPU 平均 |
| --- | ---: | ---: | ---: |
| 640 | 127 | 2.24 ms | 7.11 ms |
| 1024 | 384 | 2.39 ms | 10.50 ms |
| 1536 | 512 | 3.18 ms | 13.30 ms |
| 2048 | 512 | 4.33 ms | 14.96 ms |
| 3072 | 1024 | 5.55 ms | 18.83 ms |
| 3584 | 441 | 6.78 ms | 21.74 ms |

单桶步均含该桶第一次填入历史 KV，构建单独计时。分桶总构建耗时 CPU/NPU 为 305.70/758.32 ms，含首桶。首桶之后的五次切换构建合计 CPU/NPU 为 263.61/709.20 ms。六次填入历史 KV 的计时合计 CPU/NPU 为 15.07/23.00 ms，已计入 Decode。临时构建占用了部分收益，但两个后端的墙钟均下降。真实 28 层音乐 MNN CPU 的 KV 由 MNN 内部管理，六桶实验应用于 CANN 首层回放。

相同真机夹具上，在 levo_stream_kv_probe 的 --gqa-long-decode 命令末尾加 fixed，可复现全程固定 3584 的对照。

### 真实音乐模型的 28 层 NPU Decode

2026-12-04，Kirin9050 / CANN Kit 111.636.120.010。直接向 NNRT 提交手机的 28 层 MNN 图在 NPU Build 返回 1，同一探针的已知有效 QKV OM 返回 0。由手机实际使用的裁剪模型重建了四张 OM，每张七层，最后一张包含 16,385 类音乐输出头与 EOS。NPU 执行所有层的 RMSNorm、QKV、RoPE、GQA、输出投影与 MLP。宿主提供 token embedding 与 RoPE 系数，传递层组之间的 hidden 并维护各层 KV。测试使用固定回放 token，排除采样与曲目后处理。

| 容量 16，8 位前缀和 8 步 Decode | 平均前向墙钟 | 说明 |
| --- | ---: | --- |
| MNN CPU High，Memory Low，4 线程 | 11.94 ms/token | 原 W4 主体、W8 输出头和动态激活配置 |
| MNN CPU High，浮点参考，4 线程 | 57.22 ms/token | 同一套量化权重解量化后的浮点执行 |
| CANN NPU，FP16 存储 OM | 38.96 ms/token | 四张 OM 的 RunSync 合计 38.44 ms/token |

NPU 前后亮屏、电池 27°C。四张 OM 一次加载，共约 5.31 秒，20 ms 采样进程峰值 RSS 1218.91 MiB。NNRT 读回 NPU 单设备和禁用回退。解码区间 logits 相对 MNN 浮点参考的最大 L2 为 0.6803%，top-1 一致 7/8。桌面 ONNX 参考在同一 decode 区间的最大相对 L2 为 0.001574%。该短测比较全部 28 层，样本为短上下文固定输入。

| 容量 640，513 位真实前缀后的 8 步 | 平均前向墙钟 | 解码区间 logits 最大相对 L2 |
| --- | ---: | ---: |
| MNN CPU High，Memory Low，4 线程 | 39.81 ms/token | — |
| CANN NPU，513 位 prefix 逐步在 NPU 建 KV | 180.15 ms/token | 8.0804% |

两条测速前后均记录到亮屏、电池 30°C。NPU 完成全部 28 层的 521 次逐位置执行，其中前 513 次用于建立 KV，仅最后 8 次计入表中 Decode，未计入 5.415 秒的构建。NPU 热态约为 CPU 原量化路径的 4.53 倍耗时，8/8 的 argmax 一致，但相对 L2 未过 1% 门槛。对同一组权重、输入、KV 管理和 640 位固定形状，桌面 ONNX Runtime 的 Decode 最大相对 L2 仅 0.000495%。偏差出现在移动 NPU 执行路线，具体算子尚未定位。这里的 513 个前缀位置以单步回放写入 KV，批量 Prefill 耗时另有独立口径。

将桌面 ONNX 逐步计算出的 513 位 KV 提前填入相同的四张 OM，只在手机 NPU 上执行随后的全部 28 层 Decode。平均 **182.84 ms/token**，其中 RunSync **181.39 ms/token**，相对 L2 **0.2937%**，top-1 **8/8**。这轮前后亮屏、电池 29°C，进程峰值 RSS 1287.10 MiB。换用 CPU 前缀 KV 后，NPU Decode 步时基本相同，数值误差显著下降，说明精度问题与前缀 KV 的建立过程有关。CPU 快照的计算、传输和四张 OM 构建均未计入这个 Decode 步时。测试所用临时亮屏计时覆盖已恢复。

```sh
python tools/export_kirin_music_lm_decode.py <cropped-mnn.json> <cropped-llm.mnn.weight> <decode-dir> --capacity 640
python tools/prepare_kirin_music_lm_decode_replay.py <decode-dir> <cropped-mnn.json> <prefix.f32> <music-rows.bf16> <fixture-dir> --prefix-steps 513
levo_music_decode_replay <cropped-mnn-dir> <fixture-dir> <reference-dir> floating
python tools/validate_kirin_music_lm_decode_replay.py <decode-dir> <fixture-dir> <reference-dir>/logits.f32 <validation.json>
levo_stream_npu_probe <fixture-dir> <npu.json> --music-full-decode npu
```

用 OMG 分别将 `decode-00/07/14/21.onnx` 编译为 FP16 存储的同名 OM，在 `<fixture-dir>` 放入四张 OM 与 MNN 参考 logits。标准 FP16 OM 编译脚本为 `tools/compile_kirin_music_dit.py`，其单 FP32 输入输出契约也适用于本测试。

在 ONNX 校验命令末尾加 `--kv-snapshot <cpu-kv-dir>`，可保存 CPU 前缀 KV 和相应 manifest。将快照的 manifest 和每个 `decode-*-prefix.f32` 与同一套 640 位 OM、`steps.f32`、`logits.f32` 放在同一目录，再运行 `--music-full-decode npu`，可复现仅 Decode 走 NPU 的数值定位。

### 真机 30–240 秒等效 LLM 全长 CPU 与 NPU 尾段

2026-12-04，Kirin9050，CANN Kit 111.636.120.010。CPU 用现有 28 层裁剪音乐模型自回归生成 6000 个 token，6000 个音乐 token 对应 240 秒。首个音乐 token 来自固定 513 位 Prefill。前向耗时排除了采样和查表。CPU 在同一条轨迹上取五个累计检查点，前后均亮屏，电池 28→36°C。NPU 使用同一轨迹真实 token 的历史 KV 和各长度最后 8 个 token，KV 来自桌面 FP32 参考的实际因果计算，以 FP16 保存和传输，再填入 NPU 输入缓冲。参考的 513 位末 token logits 与 MNN 浮点基准相对 L2 为 0.000423%。

| 音乐等效时长 | KV 结束位置 | CPU 纯 Decode 累计 | CPU 累计平均 | CPU 进程峰值 RSS | NPU 尾段平均 | NPU 进程峰值 RSS | CPU / NPU 尾段最大相对 L2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 s | 1262 | 18.81 s | 25.11 ms/token | 924 MiB | 288.38 ms/token | 1101 MiB | 1.136% / 0.349% |
| 60 s | 2012 | 47.48 s | 31.67 ms/token | 1287 MiB | 403.59 ms/token | 1003 MiB | 0.560% / 0.133% |
| 90 s | 2762 | 90.25 s | 40.13 ms/token | 1589 MiB | 469.66 ms/token | 574 MiB | 2.068% / 0.484% |
| 120 s | 3512 | 157.14 s | 52.40 ms/token | 1917 MiB | 584.73 ms/token | 577 MiB | 1.092% / 0.227% |
| 240 s | 6512 | 565.54 s | 94.27 ms/token | 3205 MiB | 979.86 ms/token | 563 MiB | 1.351% / 0.483% |

CPU 精度另用相同量化模型分批重放真实 token 建立历史，再逐个计算同样 8 个尾段 token。两边误差都相对同一浮点参考，CPU 的 KV 由量化模型自行计算，NPU 的输入历史 KV 来自浮点参考。CPU 五档 top-1 分别为 8/8、7/8、8/8、8/8、8/8。

NPU 30/60 秒的四段会话同时常驻。90/120/240 秒的常驻测试分别在第四、第四、第二段资源分配时失败，CANN 服务日志报告 DMA/feature-map 分配与系统应用分配总额限制。诊断改用每次只保留一段会话，按模型段先后重放同一批固定 8 个 token。表中较长三档的 NPU 数字是完整 28 层各段的前向时间之和除以 8，不含每段构建。该排程使用预先固定的 token 序列；普通自回归采样需等上一个 token 跨过全部模型段才能确定下一个 token。五个长度的 NPU 尾段 top-1 均 8/8 一致。RSS 为探针进程，CANN 服务内的 DMA 私有分配不在此列。

| 513 位批量 Prefill | 时间 | 进程峰值 RSS | 对 MNN 浮点 reference |
| --- | ---: | ---: | ---: |
| MNN CPU 原量化路径 | 1.908 s | 488 MiB | 相对 L2 1.351% |
| CANN NPU 原 513 形状 | 0.553 s，热态 | 1485 MiB | 最大相对 L2 110.62%，不通过 |
| CANN NPU 补齐到 544、有效 513 | 0.577 s，热态 | 1274 MiB | 最大相对 L2 110.19%，不通过 |

CANN 原 513 形状的四个 batch Prefill OM 均完成前向，产出的 KV 用在 NPU Decode 后相对 L2 最高 83.48%。对比第 1 个模型组输出的缓存，首层 K/V 相对 L2 为 0.128%/0.240%，第二层升至 34.78%/37.70%。这个切点将误差定位在第 1 层 QKV 输出之后到第 2 层 KV 之间。换成桌面 FP32 计算得到的历史 KV 后，NPU 的五档尾段数值均通过 1% 门槛。

### 60 秒等效完整音乐 LLM NPU 阶梯桶

2026-12-04，Kirin 9050，CANN Kit 111.636.120.010。0.6B 音乐 LLM 的 28 层分成四张 NPU 图，每个 token 依次跑完四段，禁用回退。两组用同一份 513 位浮点参考 KV、同一串 1499 个真实音乐 token 和同一份 logits 参考。每步使用本组 NPU 前向产出的 KV，换桶保留全部有效历史，先释放旧桶四张图，再构建新桶。输入 token 固定以便逐步配对，范围为 LLM Decode。

| 路线 | 总墙钟 | 纯 Decode | 平均步时 | 进程峰值 RSS | 最大相对 L2 / top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定 2048 | 648.09 s | 618.28 s | 412.46 ms | 984 MiB | 0.884% / 1491 of 1499 |
| 640 → 1024 → 1536 → 2048 | 524.89 s | 476.80 s | 318.08 ms | 1337 MiB | 0.843% / 1492 of 1499 |

整段墙钟计入首桶构建、每次换桶及数值检查，比固定桶下降 19.0%。三次换桶共 19.57 秒，消耗分别为 5.91、6.58 和 7.08 秒。对应迁移的 FP32 KV 有效数据量为 140、224 和 336 MiB；迁移时保留快照直到相应段恢复。RSS 峰值覆盖这一过程，阶梯桶峰值比固定桶多 353 MiB；CANN 服务内部私有 DMA 仍不计入进程 RSS。

| 使用的阶梯桶 | 前向步数 | 固定 2048 相同位置平均步时 | 阶梯桶平均步时 |
| ---: | ---: | ---: | ---: |
| 640 | 127 | 411.67 ms | 184.42 ms |
| 1024 | 384 | 411.95 ms | 247.60 ms |
| 1536 | 512 | 413.85 ms | 321.01 ms |
| 2048 | 476 | 411.58 ms | 407.44 ms |

两组各跑一轮，前后均亮屏。固定组电池 27→31°C，停机冷却 7 分钟后阶梯组为 30→32°C；起始温度相差 3°C。同用 2048 的末段耗时相差约 1%。两条 NPU 路线的 top-1 互相一致 1498/1499。阶梯桶的整网跨桶结论适用于本次 60 秒档，90–240 秒的四段同时常驻仍受前述 CANN 分配限制。

### 真实 28 层 Decode 无填充与 CPU/NPU 瓶颈

2026-12-07，Kirin 9050 / CANN Kit 111.636.120.010。LeVo 0.6B 的 28 层按每 7 层一段，单 token，16 个 Q head、8 个 KV head、head dimension 128，音乐输出头含 EOS 共 16385 logits。CANN 使用 OMG 可移植 OM、FP16 权重、FP32 输入输出、High 性能模式、指定 NPU 且禁用回退。量化源权重展开后编入 OM。每段输入 `[1,1024,16,容量]`，其中两平面是隐藏状态/RoPE 和 mask，14 平面装 7 层 K/V。每层新 K/V 在固定输出中单独返回。

| 实际参与注意力的位置数，含当前 token | 精确长度 OM / 原桶 | 精确长度 / 原桶热态步时 | 精确长度四段输入总大小 | 精确长度最大 logits 相对 L2 |
| ---: | ---: | ---: | ---: | ---: |
| 514 | 514 / 640 | 167.50 / 192.16 ms | 128.50 MiB | 0.305% |
| 515 | 515 / 640 | 159.17 / 183.76 ms | 128.75 MiB | 0.303% |
| 2012 | 2012 / 2048 | 382.45 / 398.24 ms | 503.00 MiB | 0.083% |

静态对照每档用同一真实位置、浮点参考历史 KV 和 logits 重放 13 遍，首轮单列，表取后 12 轮中位。记录的是逻辑输入字节数，不是 DMA 流量。2012 档的四段 `RunSync` 合计中位 381.96 ms，整步 382.45 ms。四段各自的 `RunSync` 中位为 89.78、89.04、100.45 和 95.26 ms，逐段中位的和与整步中位采用不同统计口径。计时分布说明开销集中在执行器内部；它还包含驱动、图内数据搬运和计算，无法分别归到 DMA 或单个算子。

动态形状对照用 OMG 的 `--dynamic_dims` 编译相邻三档。同一合成 ReduceSum 执行器在 513、514、515 均执行正确。真实网络的 514/515/516 多形状 OM 编译通过，真机首段 Build 返回 1。驱动在 `CheckWeightList` 报 `srcBuffer and dstBuffer are not equal`，原始占位权重 OM 复现该错误。动态整网没有可用时延。静态 514 的设备 trace 选项和 Build 均返回 0，随后执行器构造失败，trace 目录无文件。逐段 `RunSync` 是本轮可用的 NPU profiling 粒度。 [Huawei 形状配置](https://developer.huawei.com/consumer/en/doc/harmonyos-guides/cannkit-overall-parameter/)

同机 CPU 使用现有 W4 主体、W8 音乐头、动态 A8 选项 2 的 MNN CPU High 四线程路线。用同一段真实音乐 token，关闭非测量区间的回调记录，分别在两个区间抓 8 次单 token 前向。电池 27→28°C。

| 有效位置区间 | CPU 前向均值 | 线性层（FFN + Q/K/V/O + 输出头） | FusedAttention |
| --- | ---: | ---: | ---: |
| 514–521 | 18.88 ms | 10.98 ms | 5.72 ms |
| 2005–2012 | 34.31 ms | 11.43 ms | 21.25 ms |

CPU 短上下文主要耗在投影和 FFN，长上下文的增量集中在 FusedAttention。当前 CANN Decode 的四段耗时都随物理输入变长上升。其图把 KV Slice/Transpose、QK、Softmax 和 PV 表达成独立节点，支持情况和图内搬运仍需设备算子轨迹确认。

### Prefill FP16 基准与首层 Q 投影误差定位

2026-12-07，513 位相同真实输入。浮点参考仍使用已部署 W4 主体、W8 裁剪头解码后的权重。CPU ONNX 的 FP32、FP16 常量/权重舍入、FP16 图三组均使用相同计算语义和同一个末位置 logits 参考。

| CPU ONNX Runtime 基准 | 完整 28 层 logits 相对 L2 | top-1 |
| --- | ---: | --- |
| FP32 | 0.000371% | 一致 |
| 常量和权重 FP16 舍入，FP32 图计算 | 0.029665% | 一致 |
| FP16 ONNX 图，保留 FP32 IO | 0.040818% | 一致 |

这些是主机数值基准。ONNX Runtime CPU provider 可在内部提升运算精度。量化源权重带来的原始误差仍保留在三个参考中。NPU 路线使用 OMG `weight_data_type=FP16`、FP32 IO，未新增请求 W8/A8 或 W4/A4。

真机独立输出检查点显示首层 Q 投影相对 L2 为 34.2636%，Q 归一化/RoPE 后为 35.3587%，Softmax 为 75.2435%，Attention O 投影后为 22.0098%，首层残差及 FFN 后为 37.6534%。各图分别导出一个原生形状输出，边界变化会改变融合，无法直接把这些局部误差相加。

Q 输出 `[1,2048,1,513]` 的 2048 个通道中，896–1007 和 1456–1567 两段共 224 个通道在 NPU 上全为零。参考输出这些通道的能量占比按 L2 为 34.2638%，几乎解释了全部 Q 投影误差，其余通道多数仅有 FP16 量级误差。已有原始七层图的第一层 K/V 误差为 0.1276%/0.2395%，第二层 K/V 升至 34.7794%/37.7019%。

为排除占位权重传输流程，在 Linux 上用真实原始权重直接转换 Q 和整层两个 OM。真机 NPU Q 和整层误差分别仍为 34.2636% 和 37.6534%，与恢复权重后的 OM 相同。同一个直接转换的 Q OM 指定 CANN CPU 时误差为 0.008122%；同轮整层 CANN CPU 在 Build 阶段被拒，未取得整层 CPUCL 对照。以上将主要异常缩小到 NPU 的该投影执行路径，具体卷积 tiling、布局或设备 kernel 原因尚未确定。

最初的扁平化多检查点输出图会改变执行路径，O 投影等误差明显高于独立输出图，数据作为诊断副作用保留。正式局部结论采用独立原生形状输出和同 OM CPU/NPU 对照。完整 28 层 NPU Prefill 的约 110% 误差尚未修复。

### Prefill 零通道问题的投影改写对照

2026-12-07，Kirin9050，沿用 513 个真实输入 token 和展开后的 W4/W8 源权重。Q 的独立等价改写先通过 CPU ONNX 数值验证，再用实际权重直接转换为 OM。保持现有性能请求和禁止回退。

| 独立 Q 投影 | 相对 L2 | 零通道 |
| --- | ---: | ---: |
| 原 2048 输出通道 Conv | 34.2636% | 224 |
| 两路 1024 通道 Conv + Concat | 0.15775% | 0 |
| 四路 512 通道 Conv + Concat | 0.15775% | 0 |
| MatMul 替换 | 1.18503% | 未独立计数 |

MatMul 版本的 OM 体积比单 Conv 明显增加。虽使用相同 FP16 权重转换请求，尚未核对该类 initializer 的实际存储和内部计算精度。完整链路试验选用显式输出通道拆分。

| 扩大改写范围 | 相对 L2 | 结果 |
| --- | ---: | --- |
| 第一层所有投影限制 512 输出通道 | 0.15649% | 独立层输出通过 |
| 第一层所有 Conv 将时间维换至 height | 0.15649% | 独立层输出通过 |
| 第一层 512 通道限制并换至 height | 0.15649% | 独立层输出通过 |
| 完整 28 层限制 1024 输出通道 | 110.8804% | 完整图未通过 |
| 完整 28 层限制 512 输出通道 | 4.05521% | 三轮 top-1 一致，仍超出 1% 验收门槛 |

512 通道整图的 FP32 CPU ONNX 等价误差为 0.00037136%。NPU 热态 Prefill 两轮为 608.96 和 627.89 ms，中位约 618.42 ms。首轮 639.97 ms。输出保存后，第一层到第七层 K 相对 L2 依次为 0.1276%、0.1291%、0.1746%、0.2343%、0.2224%、0.2208%、0.2884%，对应 V 为 0.2395%、0.1378%、0.1467%、0.1348%、0.1390%、0.1717%、0.1381%。前七层原先的误差突增已经消除，深层和输出头残余误差需要继续定位。

把完整 512 通道 Prefill 生成的 KV 接入现有 NPU Decode，八次连续真实 token 回放平均为 170.76 ms/token，最大 logits 相对 L2 为 8.0695%，top-1 为 8/8。所有层执行完毕，原有 1% 数值守卫仍判失败。该试验改善了大偏差，但尚不能标记为已验收的全 NPU 音乐路线。

导出选项保留原生基线 `0`，可显式选择 `--max-projection-channels 512` 或 `1024`。对超过上限的权重按输出行切分，每一块计算后沿通道拼接，权重与网络数学关系保持一致。

```powershell
python tools/export_kirin_music_lm_prefill.py <graph.json> <weights> <new-output> --positions 513 --group-size 7 --max-projection-channels 512
```

### 小模型 DiT 两步 CFG 真机复测

2026-12-04，Kirin 9050，已部署的 0.6B 音乐模型配套 DiT，MNN CPU High、Memory Low、6 线程，seed 42。每窗 256 帧，两个 Euler 步使用 CFG 1.5，无条件和有条件在同一次前向按 batch 2 执行。

独立探针用 256 个真实音乐 token 的条件向量和固定噪声，单会话连续运行三轮。首次建图 0.731 秒，首窗两步 2.966 秒，合计 3.696 秒。两个预热窗口是 3.156 和 3.194 秒，中位 3.175 秒，两个求解步的中位分别为 1.582 和 1.593 秒。进程峰值 RSS 474.73 MiB。此轮保持亮屏、电池 29°C。步时覆盖输入输出、数值检查与 Euler 更新。

同轮另用 App 共用的原生代码生成 448 帧对应的 17.92 秒音频，两个窗口均为 256 帧，重叠 64 帧。首窗 DiT 4.012 秒，含 0.644 秒建图，第二窗 3.810 秒。DiT 合计 7.822 秒，其中四次模型前向合计 7.150 秒，按实际输出折算的 DiT 分项 RTF 为 0.437。该次前后均亮屏，电池 29→31°C。此分项只计 DiT。单窗的完整 NPU 对照见下文。

```sh
levo_dit_gelu_pricing <已部署模型目录> <已采样音乐token.json> <新结果目录> stock --seed 42
```

### 真 CFG 双步输入的 DiT 首块 CPU／NPU 对照

2026-12-04，Kirin 9050 / CANN Kit 111.636.120.010，亮屏、电池 30°C。用已部署完整 DiT 的 CPU 调试轮，取真实音乐 token、seed 42、batch 2、CFG 1.5，捕获两个 Euler 步的首块输入及调制量。两组输入来自 t=0 与 t=0.5，第二步的输入已包含完整 CPU DiT 第一步的求解结果。ONNX 原图的逐步输出对捕获 MNN 首块的相对 L2 分别为 0.000230% 和 0.000323%。

在严格 CPU、NPU、NPU、CPU 顺序下，用同一份 FP16 权重 OM 分别重放两个输入。每次新进程构建一次模型，首轮单列，再跑五轮预热。每张图固定设备并禁用 fallback。

| 同一 DiT 首块 OM | CANN CPU | CANN NPU |
| --- | ---: | ---: |
| 构建中位 | 558.52 ms | 451.09 ms |
| t=0 预热 RunSync 中位 | 255.44 ms | 236.21 ms |
| t=0.5 预热 RunSync 中位 | 255.86 ms | 236.26 ms |
| 两步 RunSync 中位 | 511.71 ms | 472.57 ms |
| 两步含输入输出拷贝中位 | 512.12 ms | 473.13 ms |
| 进程峰值 RSS | 441.96 MiB | 183.94 MiB |
| 两步最大相对 L2 对 ONNX 参考 | 0.0719% | 0.1203% |

首块 NPU 两步前向耗时下降 7.65%。这两步在 CANN 侧各自读取回放输入，整网串行求解见下文。内存表记录进程 RSS，未覆盖 NPU 私有内存。

```sh
levo_dit_gelu_pricing <bundle> <codes.json> <capture> stock --seed 42 --float-activation --capture-first-block
python tools/prepare_dit_cfg_replay.py <capture> <block_spatial.onnx> <replay-dir>
levo_stream_npu_probe <replay-dir> <report.json> --dit-cfg-replay npu
```

### 真 22 层音乐 DiT 整图 NPU 测试

2026-12-04，Kirin 9050 / CANN Kit 111.636.120.010。导出使用已部署的 0.6B 音乐路线配套 DiT，保留 22 层、92 个投影、位置编码、AdaLN 与输出头。窗口 256 帧，batch 2，Euler 两步为 t=0 与 0.5，CFG 1.5，seed 42。该图固定使用全有效注意力窗口。

原整图通过 ONNX 与 OMG 转换。真机日志先定位到 `angles`，随后定位到 `head_mods`。将固定两步的 Fourier 特征放在输入末列，并把输出头的 shift 和 scale 偏置分别相加后，一张 OM 通过构建和两步执行。可学习的时间投影保留在图内。改版 ONNX 与真机 MNN 浮点参考的两个 velocity 相对 L2 为 0.000315% 和 0.000634%，串行两步最终 latent 为 0.000785%。

| 256 帧、两步 CFG | 初始化 | 首窗两步 | 热态两步中位 | DiT RTF | 进程峰值 RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNN CPU High，Memory Low，6 线程 | 0.717 s | 2.971 s | 3.196 s | 0.312 | 475.13 MiB |
| MNN CPU High，Memory Normal，6 线程 | 1.851 s | 9.164 s | 9.569 s | 0.935 | 1596.52 MiB |
| CANN NPU，FP16 存储 OM | 4.915 s | 10.313 s | 10.282 s | 1.004 | 1554.40 MiB |

三条路线使用同一音乐条件、seed 和两步求解口径，CPU 和 NPU 的预热样本分别为 2 和 3 窗。NPU 轮次前后亮屏，电池均为 29°C。NPU 热态两步 RunSync 中位为 10.275 秒，约为 MNN Memory Low 两步墙钟的 3.22 倍。NPU 对 MNN 浮点参考的两个速度场相对 L2 为 0.233% 和 0.269%，串行求解的最终 latent 为 0.517%。CFG 合并与 Euler 更新在宿主侧执行，步时包含了这一加和操作和 I/O。

NNRT 读回 NPU 单设备和禁用 fallback，当前没有逐算子硬件执行 trace。把同一份可运行的 OM 限定到 CANN CPU 时，在 `time_down_silu_sigmoid_time_down_silu_fusion_Swish` 构建失败。CPU 数字来自 MNN 真机基线。OM 755.17 MiB，原 MNN 图加权重 394.67 MiB。手机侧 OM 与同源权重直接由 OMG 生成的 OM 在偏移 1 MiB 至文件末尾的 SHA-256 一致。

```sh
python tools/export_kirin_music_dit.py <dit.json> <dit.mnn.weight> <rank4-block.onnx> <onnx-dir> --precomputed-time
python tools/validate_kirin_music_dit.py <onnx-dir>/music-dit.onnx <capture> <replay-dir> --precomputed-time <dit.json>
python3 tools/compile_kirin_music_dit.py <onnx-dir>/music-dit.onnx <om-dir>
levo_stream_npu_probe <replay-dir> <report.json> --dit-full-cfg npu
```

`rank4-block.onnx` 使用已校验的单块拓扑作为模板。`<replay-dir>` 放入生成的 `music-dit.om` 和同一份原 MNN 捕获导出的 `.f32` 夹具。普通 NPU 测试显式指定 NPU、禁用 fallback，逐步速度场与串行最终 latent 均做数值对照。

在 replay-dir 放入已确认的 block-rank4.om，仍使用原 rank-4 block 的 FP16 OM。最后一个参数可选 cpu 或 npu。

### 合成卷积模型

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

## Claude 调用真机整链 Profiling

Claude Code `deepseek-v4.1-flash` 通过一次限定的本地命令运行真机脚本。0.6B 使用已有权重、seed 42、四线程 LLM、六线程 DiT/VAE、两步 CFG 1.5。15 秒基线 **29.93 s，RTF 1.995**。LLM、DiT 和融合 VAE 各用 **12.14、8.09、9.26 s**。开启 MNN 逐算子回调后为 **31.05 s**，两轮的音乐 token 与两个 WAV 的 SHA-256 一致。回调记录数为 Prefill 351、Decode 349、DiT 1506、VAE 162。分别以卷积、卷积和 Attention、卷积和 Raster/BinaryOp、卷积和转置卷积为主。回调时间用于定位热点，统计口径是主机墙钟。LLM 独立轮 Prefill 513 位置为 **1982.14 ms**。374 次纯 Decode 平均 **21.69 ms/token，46.10 token/s**。

同台设备上，真实 DiT 首 block 的 NPU 普通推理为 **237.69 ms**，开启 profiling 后仍在执行器构造失败。公开完整 VAE 的 OM 在 NPU 构建被拒，日志点名 `/layers/layers.1/layers/layers.0/Sin`。ONNX 中这是 Snake 激活的正弦算子，输入 `[1,2048,64]`。三个合成 VAE 卷积控制组的 NPU 前向为 0.85、4.51、7.95 ms，开启 profiling 后均未生成轨迹。LLM 的两个等形状合成投影控制组分别为 1.45 和 0.61 ms。完整 LLM、完整 DiT 和产品 VAE 仍缺 NPU 整网实测。测试前后亮屏，息屏计数不变，电池温度 29→32 °C。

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
