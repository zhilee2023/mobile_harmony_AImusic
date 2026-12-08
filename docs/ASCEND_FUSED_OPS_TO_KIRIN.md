# Ascend 融合算子迁移到麒麟 CANN Kit

更新日期 2026-12-08。目标设备为本项目当前连接的 Kirin9050，CANN 111.636.120.010。

本日后续完整验证：113个RMS区域改为幅值自适应缩放后，完整513位置Prefill logits相对L2为0.14233%；以其KV继续NPU Decode 8步，最大相对L2为0.26150%、Top-1为8/8。两者通过1%门槛；运行后检测到息屏，这轮速度不作为正式基准。该方法仍不是自定义FP32累加kernel，完整长序列与音乐质量待验收。原版／固定缩放／自适应的CPU/NPU同图对照见[推理路径总览](INFERENCE_PATHS.md)。以下保留此前定位过程。

后续查到官方已发布 Kirin9050 对应的新移动工具链与算子包。请优先阅读 [从云端到端侧的完整教程](ASCENDC_CLOUD_TO_DEVICE.md)。下面的 DDK6.1.1／9030 限制属于当时安装环境，不代表官方没有 9050 支持。

## 当前结论与证据范围

Ascend C 的 FP32 向量运算可以作为 RMSNorm 的实现路线。需要用匹配目标麒麟的 DDK、平台插件和 API 重新编译、验证。服务器上的 `aclnn*` 二进制和手机的 CANN Kit 接口不能直接等同。

当前真实权重 Prefill 已执行全部 28 层、513 个位置和音频输出头。Conv 拆分及固定预缩放 RMS 改写后，logits 相对 L2 为 3.0325%，后续 8 步 teacher-forced Decode 为 5.4965%，仍未通过 1% 门槛。8 步 top-1 一致不代表长序列生成一致。

当前已安装的官方 DDK-tools-next-6.1.1.0 仅发现 `tools/platform/kirin9030`。其 `lib64/config/npu_ascendc_opinfo.json` 实际注册以下入口。

| 注册项 | 实现信息 | 已证明的范围 |
| --- | --- | --- |
| `RmsNorm` | `rmsnorm_kernel`，FP16 输入、gamma 与输出，ND | Kirin9030 平台表中存在，内部累加精度未注明 |
| `Rope` | `transpose_rope_kernel` / `TransposeRope`，FP16，ND | Kirin9030 平台表中存在，具体布局及位置契约待验证 |
| `ScatterNdUpdateLlmFusion` | 平台表中存在 | 不等于已经具备端到端 KV 原地更新方案 |
| PFA / IFA / FlashAttention | 上述 Ascend C 注册表中未找到对应名称 | 仅针对这一份表，不能推断所有手机运行时均无内部实现 |

本项目旧 Kirin9030 OMC 在 Kirin9050 Build 阶段被拒绝。便携 OM 可以运行标准图。尚无匹配 Kirin9050 的自定义算子 OMC 实机成功记录。

## 先解决 RMSNorm 的精度

采用以下精度契约。

```text
FP16 或 FP32 输入
  → 转到 FP32 局部缓冲
  → FP32 平方
  → FP32 ReduceSum
  → FP32 除以 C、加 epsilon、开方与倒数
  → FP32 归一化与 gamma 乘法
  → 按输出契约最后一次转换
```

平方也必须在 FP32 中完成。只把最终和转换为 FP32，无法恢复此前的饱和或小值损失。FP32 临时量优先放入片上缓冲，避免将平方张量写回全局内存。RMSNorm 用向量计算，不能由“FP32 Cube 是否支持”推断它的向量运算能力。

当前图的归一化轴有 C=1024 和 head_dim=128。前者输入为 `[1,1024,1,513]`，通道不连续；实现必须遵守真实 stride，或者显式转换成每个 token 的通道连续布局。布局转换也要计时。不能直接套用 `[T,C]` 连续行 kernel。

保留原始 epsilon、gamma、Q/K 归一化顺序。支持非整 tile 长度与尾部 mask，避免越界。输出 dtype、布局与模型接口保持一致。

### 已完成的真机单算子对照

以下均与相同输入和权重的 FP32 参考比较，相对 L2 以百分数表示。设备禁止 fallback，未取得逐硬件 kernel trace。

| 输入 | 原始 NPU RMS 图 | 固定 x/32 后平方求和 | 自适应幅值缩放图 | 显式 CPU FP32 |
| --- | ---: | ---: | ---: | ---: |
| 第 0 层实际小值输入 | 0.07511% | 7.97599% | 0.07511% | 0.00000364% |
| 第 17 层实际大值输入 | 8.20141% | 0.07221% | 0.08874% | 0.00000534% |

第 17 层平方和峰值 83908.18。原 ReduceMean 输出峰值正好是 `65504/1024=63.96875`。61/513 个位置超过这一阈值。单独对平方值做 ReduceMean 的误差为 19.4694%，先除以 1024 再求和后为 0.07410%。这证明该执行路径存在与 FP16 有限范围一致的饱和，尚不能区分归约时饱和与中间转换时饱和。

固定预缩放改善大值，却使早层小值变差，不能作为最终全网修复。自适应幅值方案的单算子对照通过，但尚未完成整网验证。它也不能证明内部采用 FP32 累加。

实测把 OMG `--weight_data_type` 改成 `FP32` 后，大值 RMS 的误差仍为 8.20141%。该参数控制常量权重存储，不保证归约内部精度。FP32 图输入输出同样不构成这种保证。

`native-bench/RmsNormFp32Probe.cpp` 是已通过实机测试的 ARM FP32 NEON 基准，七轮中去掉首次，热态中位数分别为 0.6314、0.5581 ms。它用于精度与混合执行的成本基准，尚未接入完整模型，时延不包含 NPU 同步、拆图、传输和布局转换。

```powershell
cmake --build native-build --target levo_rms_fp32_probe -j 4
```

探针的命令契约如下。输入和参考都是小端 FP32，gamma 为 C 个 FP32，输入布局 `[1,C,1,T]`。

```sh
./levo_rms_fp32_probe input.f32 gamma.f32 reference.f32 1024 513 0.000001 result.json
```

## 自定义 Ascend C 算子的打通步骤

1. 查询真机 SoC、CANN 版本，确认 DDK 的平台目录和支持矩阵。用实际 SoC 编译。不要把 Kirin9030 产物改名成 Kirin9050。
2. 按官方 AddCustom 示例先验证编译、注册、ONNX 映射、OMC 加载和执行。该最小闭环通过后，替换为 FP32 中间量的 RMS kernel。
3. 参考官方平台迁移要求检查 `Cast`、`Mul`、归约、开方及同步 API，明确每个局部张量为 `float`。查询片上存储和核心数后生成 tiling，不沿用服务器的核数或 UB 大小。
4. 为 C=128、1024 分别生成 shape 合法性与 tile 策略；先以 1、17、513 个位置验证。用全零、极小值、大值、阈值两侧和实际输入验证 epsilon、饱和、尾部和有限性。
5. 注册自定义算子及 ONNX 映射。官方文档要求自定义算子图转换目标为 OMC。使用当前工具实际支持的 `--platform` 或 `--soc_version`，不能混用两套工具的参数。
6. 在 `StreamLabNpuProbe.cpp` 现有 NNRT 路线执行单算子 OMC，分开记录兼容检查、Build、RunSync、输入输出与误差。显式请求 NPU、关闭 fallback，并尽可能收集硬件 trace。
7. 接回一个真实 block，再验证完整 Prefill、全层 KV 和后续 Decode。最后做自由生成和音乐试听。精度通过后才比较总延迟。

编译命令模板如下，需匹配目标平台的工具包。此模板不是 Kirin9050 已跑通记录。

```sh
# 使用该 DDK 对应的官方构建脚本安装自定义算子及 ONNX 映射插件后
./omg --model rms_fp32_custom.onnx --framework 5 --output out/rms_fp32_custom --target=omc --platform <匹配的实际平台>
```

FP32 自定义 NPU 路径尚未完成之前，可以显式拆分 RMS 到已验证的 CPU FP32 实现，其余图请求 NPU。必须计入额外执行器、同步、布局和传输时间，不能把单算子约 0.6 ms 直接相加当作全网耗时。

## PFA、FlashAttention 和 RoPE 的选择

| 需求 | Ascend 已有参考 | 本项目的迁移条件 |
| --- | --- | --- |
| LLM Prefill | `aclnnPromptFlashAttentionV3`，PFA | 服务器文档列 Atlas 产品；需另证目标麒麟入口。当前 GQA 为 Q 16 头、KV 8 头、head_dim 128，需支持因果 mask 与实际长度 |
| LLM Decode | `aclnnIncreFlashAttention*`，IFA，以及对应融合推理 Attention | 单 query、长 KV；同时处理 KV 更新、有效长度、布局和持久缓冲，避免每步整块传输 |
| DiT Attention | FlashAttention 算法及相关 fused attention | 按模型保持双 batch CFG、非因果 mask 与 RoPE，不能直接套用 LLM 的因果 PFA 配置 |
| RoPE | `aclnnApplyRotaryPosEmb`、`aclnnRotaryPositionEmbedding`；本地麒麟表的 `Rope` | 核对 half-split/interleave、sin/cos 顺序、position offset、head layout；保留 Q/K RMSNorm 在 RoPE 前的顺序 |
| Softmax 子步骤 | CANN Kit 高阶 Softmax API，包括文档中的 `SoftmaxFlashV2` | FlashSoftmax 不是完整 QK→Softmax→PV 的 FlashAttention，不能据名字宣称已接入完整 FA |

建议优先验证内置 `RmsNorm` 精度和 `Rope` 接口，再开发带明确 FP32 契约的 RMS；随后比较普通 Attention 与分块 FlashAttention。Prefill 的 S×S 中间矩阵通常是分块融合的主要优化对象。Decode 的收益还受 KV 搬运和每步提交开销限制。

## 报告与源码入口

- 统一报告 `reports/levo-test-report.json` 的 `kirinRmsNormPrecisionLocalization20261208`。
- 本轮本地原始数据 `reports/local/kirin-prefill-stable-rms-20261208/`。
- Prefill 导出 `tools/export_kirin_music_lm_prefill.py`。`--stable-rms` 保留为已发现小值问题的历史实验选项。
- 手机探针 `native-bench/StreamLabNpuProbe.cpp` 和 `StreamLabNpuFullLm.hpp`。
- 显式 CPU FP32 基准 `native-bench/RmsNormFp32Probe.cpp`。

## 官方资料

- [CANN Kit 与 Ascend C](https://developer.huawei.com/consumer/cn/doc/harmonyos-Guides/cannkit-introduction/)
- [平台迁移要求](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-migration-guidance-overview/)
- [麒麟数据类型差异](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-basic-datatype)
- [精度转换与 half→float](https://developer.huawei.com/consumer/en/doc/harmonyos-guides/cannkit-precision-conversion-instruction/)
- [自定义算子开发](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-operator-development/)
- [ONNX 映射与 OMC](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/cannkit-onnx-framework/)
- [CANN Kit 高阶 API](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/cannkit-api-overview/)
- [Ascend PFA V3 与产品支持范围](https://www.hiascend.com/document/detail/zh/canncommercial/900/API/aolapi/context/ops-transformer/aclnnPromptFlashAttentionV3.md)
- [Ascend RoPE 与产品支持范围](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-transformer/aclnnRotaryPositionEmbedding.md)

上述在线资料及本地平台表于本次核对。公开接口、特定平台表和实机成功是三种证据，分别记录。
