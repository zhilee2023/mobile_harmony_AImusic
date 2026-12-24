# Kirin 9050 音乐 D1 实验

独立 HarmonyOS 工程 com.zhilee.liteqwenlab。复制 build-profile.template.json5 为 build-profile.json5，使用 DevEco 自动签名。当前 HAP 仅展示外部报告，实测由手机 CLI 运行。未签名构建已通过。安装后可通过 aa start 的 --ps d1Report 参数传递展示文字，展示内容不作为测试证据。

[执行步骤](../skills/kirin-d1-decode/SKILL.md) · [上游 PR](https://gitcode.com/mindspore/mindspore-lite/pull/1763)

## CANN Kit 基准

CMM-AL00，28 层音乐模型，513 位置，四组 OM。每次从当前 NPU Prefill 写出 KV 和 logits，再由独立 Decode 进程加载。Top250、温度 0.95、seed 42，屏蔽 EOS，容量 1280。750 个码，750 次前向，最后一次预测未消费。设备选择 NPU 并禁用运行时回退，缺少逐核放置证明。

- Prefill 三次 RunSync 中位 632.94 ms，墙钟中位 704.56 ms，参考相对 L2 0.1423%，Top1 三次一致。
- Decode 单轮均值 276.07 ms/步（3.62 tok/s），其中 RunSync 273.58 ms。Decode 进程含初始化共 223.80 s，采样峰值 RSS 1329.11 MiB。未验证自由生成逐步误差，未测 DiT/VAE。没有同温度 CPU 配对，不报告提速。
- 独立合成 1×1 Conv 投影，OMG FP16 权重，FP32 接口。三次预热后计时的中位数（ms），M=1 / M=64 分别为 QKV 0.6795 / 1.4833，O 0.7202 / 0.6730，GateUp 1.1217 / 0.9852，Down 0.6594 / 0.7753。八项相对 L2 均低于 0.04%。固定权重缓存和调用成本影响结果。
- 上游 97.19 tok/s 是通用模型 S16S4 greedy 参考。当前缺少配套自定义算子。优先验证低比特算子实际派发，再比较融合与 KV 驻留。只消除 RunSync 外全部耗时也仅约 3.66 tok/s。

## CANN Kit 投影合并试验

在 tools/export_kirin_music_lm_decode.py 使用 --fusion none（默认）、gateup、qkv 或 both。沿输出通道拼接权重，沿 NCHW 通道轴切回原结果。使用与裁剪权重匹配的图描述。28 层 both 在容量 1280、plane packing 下导出四组 ONNX 并通过结构检查。真实首层权重、随机输入、容量 16、ONNX ReferenceEvaluator 的 both 相对原图 L2 为 8.79e-8。

合成对照用 tools/kirin_d1_projection_pair.py 生成目录，沿用 benchmark_kirin_cann.py convert 和 pack，打包根目录名 pair-phone。用 tools/run_kirin_d1_pair.py --hdc HDC --probe DEVICE_PROBE pair.tar NEW_DIR 运行。8 轮交替正反序，每轮取三次 warm RunSync 中位数，再取跨轮中位数。任一轮未通过的方案不报告速度。

Kirin 9050，FP16 权重 OM，M=1。Gate/Up 加 SiLU 乘法从 0.8444 降至 0.7698 ms，8/8 轮更快，合并版最大相对 L2 0.0703%。QKV 合并后直接切片再拼回的合成图 8/8 轮 L2=1，拒绝部署。需单独验证带实际 RoPE 和 KV 消费者的分支。优先尝试 gateup。未证实整网提速或 S16S4 运行。

## Music D1 0.6B · Gate/Up verification

The FP16 device CLI ran 64 forwards per arm with the same starting KV and Top250 sampling. ABBA baseline 278.94/273.35 ms per step, joined 276.91/271.12 ms. Mean decrease 0.77% across only two pairs. Only 14/64 sampled IDs agree across variants. Free running after divergence does not measure matched-input logits. Keep the baseline.

Run `python tools/d1_gate_sensitivity.py INPUT OUT.json` with the cropped MNN JSON, external weights and prefix.f32 in INPUT. The script compares gated outputs at the last 16 of 513 prefix positions separately in each of 28 layers. Reference is reconstructed deployed weights with float arithmetic. Local relative L2, median / maximum across layers:

| Weight treatment | Dynamic A8 | Simulated S16 ×1024 |
|---|---:|---:|
| Original reconstruction | 0.552% / 3.074% | 0.046% / 0.140% |
| Requantized signed G128 | 4.798% / 16.298% | 4.779% / 16.241% |

G128 weight change alone gives 4.781% / 16.241%. Avoid double quantization. These are local simulations on one input. They establish neither native S16S4 behavior nor decode speed.

For the Kirin9050 CANN 9.2 custom operator template, use native-bench/ascendc/d1_host files under op_host and d1_gate_up_w4a8.cpp plus d1_w4a8.h under op_kernel. Keep template CMake files, configure for kirin9050 and build target binary. The scalar single-block probe requires contiguous A8[1024], signed low-first packed W4[6144,512], float group scales[6144,16], float token scale[1]. Host arithmetic check is d1_w4a8_check.cpp. Device integration, native mixed-width hardware execution and 97 tok/s remain unverified.

### Kirin9050 device replay and custom packaging

Awake 28-layer NPU baseline, 513 cached prefix positions, capacity 1280, seed 42, Top250 with EOS suppressed. All 64 autoregressive steps completed. Mean step 277.17 ms (3.61 tokens/s), including 274.94 ms RunSync. Total elapsed 24.558 s including setup and migration 5.903 s (2.61 tokens/s overall). Sampled process RSS peak 1278.61 MiB. No matched numerical reference or per-op hardware trace in this run.

D1GateUpW4a8 built and installed as an isolated Linux vendor package. The custom ONNX conversion failed during OMG compatibility checking of delegate_graph0 (DelegateOp unsupported). Missing ascendcpp plugin and config diagnostics accompanied this failure. No deployable OMC or custom NPU speed result. Phone CPU reference passed G64 and G128 with 6144 rows each.
