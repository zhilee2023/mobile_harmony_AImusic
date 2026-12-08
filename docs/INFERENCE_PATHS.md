# MNN CPU 与 CANN/NPU 推理路径

更新于 2026-12-08。当前实测设备 Kirin9050，CANN `111.636.120.010`。本文用于定位代码和选择实验入口；历史测量保留在[统一报告](../reports/levo-test-report.json)。

## 三条路径的区别

| 路径 | 模型与执行器 | KV／调度 | 当前用途 |
| --- | --- | --- | --- |
| MNN CPU | MNN 模型，通过 MNN CPU 后端执行 | MNN LLM 管理 KV，宿主调度 DiT 和 VAE | 已有音乐 App 的主要可用路径 |
| CANN CPU 对照 | ONNX→OM，用 NNRT/CANN 显式选择 CPU | 探针管理图间数据与 KV | 同一 OM 的后端消融；不等于 MNN CPU |
| CANN NPU | ONNX→便携 OM 或匹配 SoC 的 OMC，用 NNRT/CANN 请求 NPU | 当前音乐 LM 分四组、每组七层；宿主更新 KV | 独立实验路径，需分别检查执行、精度与速度 |

MNN 源码中的 HiAI 后端与本项目直接调用 NNRT/CANN 的实验入口不同。现有 MNN CPU 运行不会因为手机存在 CANN 库就自动使用 NPU。

## 各模块如何执行

| 模块 | MNN CPU | 当前 CANN/NPU 实验 |
| --- | --- | --- |
| 音乐 LLM | 28 层 0.6B 的主体 W4、裁剪音频头 W8、分组动态 A8；历史基准 CPU High／4 线程 | 从相同量化源解码到 FP16 OM 权重，未新增 A8；不能称为 NPU W4A8 |
| Prefill | 一次处理歌词／风格前缀，保存 KV | 当前 513 位置，四个七层图，输出所有层 KV 与音乐 logits；宽投影拆为≤512通道 |
| Decode | MNN KV 随历史增长，逐 token 前向 | 宿主 KV 更新、固定容量／分桶／逐长度图策略；输入输出契约为 FP32，短 KV 基准容量640 |
| DiT | 当前训练版为22层、宽1200；CPU High／6线程、两步 Euler＋CFG1.5 | 完整图与首 block／单算子分别测试；同源权重导出及显式布局适配，不能用单块速度替代整网 |
| VAE | CPU Low／6线程，W8与融合 Snake 路径 | Snake 有界改写、ConvTranspose 多相卷积与分块；宿主执行切块、halo及拼接，独立卷积速度不等于完整 VAE 加速 |

`CPU High/Low` 是运行时精度策略。模型原始 dtype、存储量化位宽、计算精度、累加精度和 KV dtype 必须分开记录。FP32 输入输出并不保证 NPU 内部归约为 FP32。

## 代码入口

| 工作 | 文件 |
| --- | --- |
| App 共用的 MNN 生成链 | [StreamLab.hpp](../runtime/include/levo/experimental/StreamLab.hpp) |
| MNN 整链／独立 LLM 计时 | [StreamLabChainProfile.cpp](../native-bench/StreamLabChainProfile.cpp) |
| 同源日志／历史重放 | [StreamLabMusicDecodeReplay.cpp](../native-bench/StreamLabMusicDecodeReplay.cpp) |
| NNRT/CANN 通用探针 | [StreamLabNpuProbe.cpp](../native-bench/StreamLabNpuProbe.cpp) |
| 完整28层 Prefill／Decode | [StreamLabNpuFullLm.hpp](../native-bench/StreamLabNpuFullLm.hpp) |
| KV 布局／共享映射 | [StreamLabNpuKvWindow.hpp](../native-bench/StreamLabNpuKvWindow.hpp) |
| Prefill／Decode ONNX 导出 | [Prefill](../tools/export_kirin_music_lm_prefill.py)、[Decode](../tools/export_kirin_music_lm_decode.py) |
| RMS 自适应缩放实验 | [rewrite_kirin_prefill_rms.py](../tools/rewrite_kirin_prefill_rms.py) |
| 基础转换／打包流程 | [benchmark_kirin_cann.py](../tools/benchmark_kirin_cann.py) |
| 自定义 Ascend C 云端迁移 | [教程](ASCENDC_CLOUD_TO_DEVICE.md)、[Skill](../skills/ascendc-kirin-migration/SKILL.md) |

构建采用仓库原生 CMake 工程和匹配的 HarmonyOS SDK、MNN ARM64 archive。模型、权重、SDK、签名及手机捕获文件不随源码发布。

```sh
cmake --build native-build --target levo_stream_chain_profile levo_stream_npu_probe levo_stream_kv_probe
# MNN CPU；choice=0，750音乐token约对应30秒。request包含真实歌词及风格路径。
levo_stream_chain_profile <app-files> 0 750 <request.json> <new-result-dir> llm
# NPU完整Prefill；layout.json的saveKv=true会将KV写到结果文件旁。
levo_stream_npu_probe <prefill-fixture> <new-prefill-result.json> --music-full-prefill npu
# 将同一模型的前缀KV放入Decode fixture，保持fixture声明的dtype／布局一致。
levo_stream_npu_probe <decode-fixture> <new-decode-result.json> --music-full-decode npu
```

Decode 基准固定输入重放，排除随机采样、DiT/VAE等待和播放。报告纯 `RunSync` 与含宿主更新／I/O 的 ms/token；初始化单列。真实连续自回归与 stage-major teacher-forced 重放不可混用。

## 本轮精度定位与短基准

两轮 NPU 测量期间电池26–27°C，始终亮屏。均是完整28层、513位置Prefill及随后8次Decode，不是长音乐生成。

| 项目 | 本轮结果 | 验收 |
| --- | ---: | --- |
| 固定预缩放 RMS＋拆分投影的 NPU Prefill | 预热墙钟中位593.82 ms；logits相对L2 3.0325% | 执行完成，1%精度门槛失败 |
| 使用该 NPU Prefill KV 的 NPU Decode | 174.64／175.47 ms/token；最大相对L2 5.4965% | 两轮均失败；Top-1均8/8不等于logits精度通过 |
| 独立 CPU 前缀 KV→同一个 NPU Decode 图 | 180.56 ms/token，纯RunSync 179.06 ms/token；相对L2 0.2937% | 8步通过，不能外推到长序列 |
| 同一大图强制 CANN CPU | Prefill及Decode均在首组Build code1停止 | 没有有效时延，不能计算速度比 |

上述NPU Decode模型首组SHA256相同；更换前缀KV显著改变误差，支持优先排查Prefill误差传播。NPU Prefill进程RSS峰值约1204–1472MiB，Decode约1136–1192MiB；不包含已核实的NPU私有workspace。

早层／后层真实RMS输入的同图CPU/NPU对照进一步定位了问题：

| RMS输入／改写 | CANN CPU相对L2 | CANN NPU相对L2 |
| --- | ---: | ---: |
| 早层小值，原版 | 测得0% | 0.0751% |
| 早层小值，固定预缩放 | 测得0% | 7.9760% |
| 早层小值，自适应缩放 | 测得0% | 0.0751% |
| 后层大值，原版 | 测得0% | 8.2014% |
| 后层大值，固定预缩放 | 测得0% | 0.0722% |
| 后层大值，自适应缩放 | 0.000052% | 0.0887% |

这里的“0%”是该输入和计量口径测得的输出一致，不能证明所有形状或所有内部算子精度。自适应缩放的完整Prefill验收单独记录；不要把单算子通过当作整网通过。更早的MNN CPU完整750-token测试约25–27ms/token，属于历史独立轮次，不与本轮NPU短重放构成受控速度对照。

### 自适应 RMS 完整 Prefill 修正

使用 `rewrite_kirin_prefill_rms.py` 将固定预缩放区域改为：`a=max(max(abs(x)),1)`、`u=x/a`、`epsilon'=epsilon/a²`，再计算 `u/sqrt(mean(u²)+epsilon')*gamma`。113个RMS区域全部改写，保留投影≤512通道拆分与原有权重。

四组完整NPU Prefill的三轮logits相对L2均为 **0.14233%**，Top-1一致；使用此次Prefill的全部层KV继续NPU Decode 8步，最大相对L2 **0.26150%**、Top-1 **8/8**，均通过1%门槛。该轮结束时检测到息屏，后续Decode也在此状态执行，因此这些轮次的时延不作为正式亮屏基准。它们是短序列数值验证，不是长曲目或端到端音乐验收。这是避免半精度数值范围问题的代数改写，尚不能证明NPU内部RMS使用FP32累加。
