# 麒麟 9050 NPU 量化实验与排障指南

**当前可用基线为浮点、静态 W8A16 和静态 W8A8。** 三条路径都通过了单层真机验证，同轮浮点最快。W4 可以导出，压缩字节也能在运行时解包并得到正确结果。原生 W4 矩阵乘仍缺少真机正确性与速度数据。

适用范围为 Kirin 9050、CANN Kit 9.2.0、HiAI 111.636.120.010。D1 指单 token Decode。下文 W 表示权重位宽，A 表示激活位宽。静态 A16 指有符号 INT16，浮点路径单列。G128 表示每 128 个输入通道共用一组权重量化参数。

| 想了解什么 | 从哪里开始 |
|---|---|
| 真机跑通的配置及耗时 | 本页第 1 节 |
| 编译成功却无法运行 | 本页第 2 节 |
| 如何复现和判断量化生效 | 本页第 3 节 |
| 原生 INT4 与片上复用 | 本页第 4 节 |
| 逐轮数据、工具版本与限制 | [实验记录](D1_LUT_DEVICE_CHECK.md) |
| 28 层音乐模型的整网基线 | [CPU 与 NPU Decode 对照](CPU_NPU_DECODE_COMPARISON_20261209.md) |

## 1. 真机结果

### 同输入 Gate 投影

合成矩阵 `1 × 1024 × 3072`，固定 seed 42。轮换三种执行顺序，各构建 12 次，去掉每次首轮，各保留 36 次热运行。手机亮屏，请求 NPU 并禁用运行时回退。下表的 RunSync 包含同步等待，未计模型构建和探针显式输入输出拷贝。

| 路线 | RunSync 中位数 | 四分位区间 | 相对 Torch FP32 的 L2 | 相对 DOPT 的 L2 |
|---|---:|---:|---:|---:|
| 浮点 | 0.623 ms | 0.582–0.828 ms | 0.0349% | — |
| 静态 W8A16 | 0.763 ms | 0.718–0.941 ms | 0.3791% | 0.0710% |
| 静态 W8A8 | 0.778 ms | 0.732–0.936 ms | 1.0063% | 0.2815% |

静态 W8A8 通过本轮探索性 2% 门槛，超过 1% 门槛。用 FP32 判断整体偏差，用 DOPT 检查部署输出和量化仿真的一致性。两项误差均取同一输入的最后一次捕获结果。单输入结果只适用于这组 Gate 探针。

### 运行时压缩权重

输入为两组不同的 `128 × 512` 字节矩阵，每字节低半字节在前，对应 `1024 × 128` 投影。固定激活，运行时查表解包。两组均通过数值检查。

| 路线 | 热运行中位数 | 最大相对 L2 | 设备状态 |
|---|---:|---:|---|
| UINT8 字节输入 → Gather → 浮点矩阵乘 | 15.243 ms | 0.0273% | 亮屏 |
| INT8 字节输入 → Gather → 浮点矩阵乘 | 15.244 ms | 0.0273% | 亮屏 |
| 另一组固定激活，直接浮点乘 | 15.421 ms | 0.0241% | 结束时息屏 |
| 同组激活拆成高低位，另算补偿项 | 15.642 ms | 0.0367% | 结束时息屏 |

浮点模拟使用 `BatchMatMulV2`。亮屏 UINT8 输入拷贝中位数为 0.035 ms，主要时间落在 RunSync 内。逐算子耗时和 DDR 实际流量仍待测。早期 0.588 ms 结果来自编译期常量折叠，不能用于估计运行时解包速度。

## 2. 失败位置与诊断

| 阶段 | 配置和现象 | 证据及处理 |
|---|---|---|
| 导出后匹配 | OMG 报成功，但出现 `not in the graph` | `process_onnx` 添加了节点前缀。核对 sidecar 与节点名，检查两个输入的匹配日志，丢弃漏量化产物。 |
| OMC 编译或 OM 手机 Build | 动态 W4A8 G128、加 SiLU、动态 W8A8 的 OMC 均拒绝 `DynamicDequant` | W4 普通 OM 导出成功，手机 Build 在同一节点失败。独立反量化节点在当前路径受阻。 |
| OMC 编译 | 静态 W4A8 G64/G128 的 `MergeQuantizeBias` 失败 | 逐通道另见 131072 个元素与 65536 字节的检查失败。保留真实打包尺寸，检查偏置处理。1×1 Conv 也拒绝该类型组合。 |
| 内核选择 | ECO W4A16 G128 传入 INT4，配置 7 要求 UINT4 | `unsigned_quant=True` 增加了偏移补偿分支，主投影仍传入 INT4。另一次逐通道 LUT 的 `quant_pre` 是 UINT64，内核要求 FLOAT16。 |
| 手机 RunSync | LUT G64、G128、G512 均 Build 成功，执行返回 1 | G128 无符号补偿版和固定权重版均定位到下方内核。更改分组或输入数值仍复现。 |
| 自定义算子封装 | 内层子图生成 OMC，外层拒绝 `DelegateOp` | 外层普通 OM 能导出，手机 Build 同样拒绝。分别保留子图和主图日志。 |
| ONNX 解析 | `MatMulInteger` 在 OMG 预检失败 | 记录导入器限制。芯片指令支持需另做反汇编验证。 |

G128 无符号补偿版的设备日志可按同一模型、流和任务编号关联。记录到 `QuantBatchMatmulV3_cdc71e8799d39fc17d92591a0d0e3327_7`、`0x56060020`、HWTS type 1。W8 对照也有后缀 `_7`，必须比较完整内核名。具体触发条件尚未确定，现有证据不足以归因于 Packing、LUT 或固件。

## 3. 复现与验收

在 Linux x86_64 上准备匹配的 9050 工具链、DOPT LM、PyTorch、ONNX 和 NumPy。按[转换指南](ONNX_TO_MNN_OM_AGENT_HANDOFF.md)设置环境。以下命令从仓库根目录运行，输出保存在独立临时目录。

```bash
set -eu
repo=$PWD
work=$(mktemp -d)
cd "$work"
python "$repo/tools/d1_gate_controls.py"
python "$repo/tools/d1_static_a8_controls.py"
omg --framework=5 --platform=kirin9050 --target=omc \
    --model="$PWD/fpcontrol.onnx" --output="$PWD/fpcontrol"
for name in fullw8 static88gate; do
    omg --framework=5 --platform=kirin9050 --target=omc \
        --model="$PWD/$name.onnx" --compress_conf="$PWD/${name}_v2" \
        --output="$PWD/$name" > "$name.log" 2>&1
    python "$repo/tools/check_d1_eco_gate.py" "$name.log"
done
```

1. 对照同一输入及参考输出。匹配检查脚本面向本组 Gate 的详细日志，只检查节点与量化内核，仍需核对实际位宽。
2. 按[真机基准指南](KIRIN_CANN_BENCHMARK.md)准备探针。Gate 采用 FP32 接口，输入 `[1,1,1024]`，输出 `[1,1,3072]`。清单使用 `format=omc`、`placement=model`。字节输入实验另需支持 INT8/UINT8 的探针，本仓库通用 FP32 入口不能直接复现这组数据。
3. 依次检查 Build、RunSync、相对 L2、首轮及热运行耗时。交错运行基线和候选，记录亮屏状态与温度。遇到同一 HWTS 异常时保留日志，改变验证条件后再测。
4. 进入整网前，固定相同 token 历史比较 logits、Top-1、KV 与真实解码速度。历史整网 OM 使用由 W4/W8 还原的 FP16 权重。外部 97.19 tok/s 来自专用 S16S4 路线，本地尚未复现。[公开 PR](https://gitcode.com/mindspore/mindspore-lite/pull/1763)

## 4. 原生指令与片上复用

- **修正早期结论**。A4W4 和 A8W4 的 `MmadFix` 探针都能构建，反汇编却没有矩阵乘指令。5101 对应的封装走了不支持的类型分支。直接调用 `matmul_to_cbuf_s4s4`、`matmul_to_cbuf_s8s4` 均报 `cannot compile this builtin function yet`。这些结果限定在当前编译器版本。
- **片上复用**。换用 `LoadData2DParamsV2` 后，A8W8 反汇编出现一次 `LOAD_OUT_TO_L0B_2DV2` 和两次读取同一 X5 的 `MATMUL_TO_L1.s8s8`。该源码仅供编译检查，真机数值与 W4 权重复用尚待验证。[编译探针](../native-bench/ascendc/d1_l0b_reuse_compile_only.cpp)
- **MSD 算术**。将有符号 A8 拆为高低位，低位减 8，再按组补回 8 倍权重列和。主机覆盖全部 4096 对标量和合成矩阵，整数误差为零。[主机校验](../tools/d1_msd_check.py)

## 5. 复现实验入口

| 实验 | 代码 |
|---|---|
| 浮点、静态 W8、静态 W4 | [基础对照](../tools/d1_gate_controls.py) · [静态 A8](../tools/d1_static_a8_controls.py) |
| 动态 ECO、静态 A16、LUT | [动态导出](../tools/d1_eco_dynamic_probe.py) · [A16 导出](../tools/d1_eco_a16_export.py) · [LUT 探针](../tools/d1_dopt_lut_probe.py) |
| 量化节点匹配 | [检查脚本](../tools/check_d1_eco_gate.py) |
| 运行时解包及 MSD | [计算图生成](../tools/d1_runtime_msd.py) · [片上缓冲原型](../native-bench/ascendc/d1_gate_up_w4a8_ub.cpp) |
| 工具链与参考文档 | [Ascend C 迁移](ASCENDC_CLOUD_TO_DEVICE.md) · [华为量化模型导出](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-quant-model-export/) |
