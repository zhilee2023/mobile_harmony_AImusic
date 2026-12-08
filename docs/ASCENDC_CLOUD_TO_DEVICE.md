# 从云端 Ascend C 开发到麒麟手机运行

更新于 2026-12-08。本文的“云端”指 Linux 开发主机；真正的推理验收在连接的 HarmonyOS 手机完成。

## 先明确迁移什么

```text
Ascend C 源码及数学参考
    ↓ 核对麒麟 API、数据类型和片上资源
目标平台 OpDef + shape/type inference + tiling + kernel
    ↓ 编译安装 vendor 算子包、注册 ONNX 映射
最小 ONNX 图及输入/golden
    ↓ 匹配麒麟的移动版 ATC，指定真实 SoC
OMC
    ↓ 通过本机中转，HDC 推送
HarmonyOS ARM64 探针 / 已签名测试 App
    ↓ NNRT/CANN Build → RunSync → 回传输出
精度、首轮/预热时延、RAM 与温度验收
```

迁移的是源代码、算子定义和执行契约。服务器 Ascend910 的二进制、驱动、`torch_npu` 扩展或 `aclnn*` 动态库不能直接作为手机端产物使用。Linux 上的 CPU/CAModel 通过，只代表相应模拟环境通过。

## Kirin9050 已有官方工具链入口

华为当前 [OMC 转换文档](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/cannkit-model-conversion-example/) 明确支持 `--soc_version=Kirin9050`。[官方鸿蒙 CANN 实践仓库的安装说明](https://gitcode.com/cann/cann-recipes-harmony-infer/blob/master/docs/quick_install.md) 列出了以下配套文件。本轮分别核对到 HTTP 200。

| 文件 | 本轮 Content-Length | 作用 |
| --- | ---: | --- |
| `Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run` | 715,508,575 B | 移动版 ATC、Ascend C/PyPTO 开发工具 |
| `CANN-Kit-tools-7.0.1.1.run` | 53,800,334 B | CANN Kit 扩展与内置算子转换能力 |
| `kirin9050.run` | 71,470,948 B | Kirin9050 内置 Ascend C 算子插件 |

下载链接以该官方仓库页面为准，固定版本复现时同时记录源码提交和包哈希。当前查到的源码提交是 `52853d090aae23aea2d81316e53aaf38eb419865`。本地计算的 SHA-256 不能冒充官方发布的 SHA-256。

**不要因为现有 DDK6.1.1 仅安装了 Kirin9030，就判断 Kirin9050 不支持。也不要使用同名通用服务器 Toolkit 替代 mobile-station 基础包。** 本项目此前通用 CANN9.2.2 ATC 的 SoC 识别失败，只证明当时那套环境未配置成功。

## 在云端 Linux 建立独立环境

先查看磁盘与内存余量。保留旧环境，用新的安装前缀。推荐 Ubuntu x86_64，具体 Python、GCC、CMake 版本以这套软件包的要求为准。

```sh
export LEVO_CANN_PREFIX="$HOME/levo-cann-mobile"
mkdir -p "$LEVO_CANN_PREFIX"
df -h "$LEVO_CANN_PREFIX"
sha256sum ./*.run
```

按官方顺序安装基础包、扩展包、目标算子包。下面是对应发布版的命令模板，先阅读各包 `--help` 并确认实际安装目录，避免与其他版本混装。

```sh
chmod +x Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run
./Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run --install --force --install-path="$LEVO_CANN_PREFIX"

chmod +x CANN-Kit-tools-7.0.1.1.run
./CANN-Kit-tools-7.0.1.1.run --full --install-path="$LEVO_CANN_PREFIX"

chmod +x kirin9050.run
./kirin9050.run --install-path="$LEVO_CANN_PREFIX"
```

根据安装日志找到该版本的 `set_env.sh` 并 source，随后检查实际调用到的 ATC。旧版 DDK 的 `tools_ascendc/set_ascendc_env.sh` 是另一套环境入口，不要混用。

小内存云主机应记录任务 PID、设置总超时并限制编译并发，选项以实际版本文档/帮助为准。检查暂存峰值，不能仅按下载包大小估算空间。本轮 `/dev/shm` 暂存不足，切换到任务专用磁盘临时目录后基础包安装成功。

本仓库提供 [有资源上限的转换脚本](../skills/ascendc-kirin-migration/scripts/compile_omc.py)，在 Linux 的 systemd user service 内限制 RAM、swap、任务数和运行时长。脚本读取该版本实际支持的 `TE_PARALLEL_COMPILER`、`MAX_COMPILE_CORE_NUMBER`、`CANN_KNOWLEDGE_BANK_PROCESS_NUM` 环境变量；前者控制 TE worker，后两项不能替代它。

```sh
python3 skills/ascendc-kirin-migration/scripts/compile_omc.py \
  --toolkit /path/to/versioned/cann-9.2.0 \
  --model /path/to/rms-control.onnx --output-dir /path/to/new-output \
  --soc Kirin9050 --jobs 1 --seconds 180 \
  --memory-mib 2500 --swap-mib 1400 \
  --python-deps /path/to/task-python-deps
```

配额需适应实际主机，以上只是本轮 3.66 GiB RAM 主机的试验配置。2,200 MiB RAM＋512 MiB swap 的前次任务被 cgroup 明确记录为 `oom-kill`。不能把资源终止当作算子不受支持。systemd 的单次 memory peak 统计不应直接作为所有编译子进程的已验证峰值。

```sh
find "$LEVO_CANN_PREFIX" -name set_env.sh
# source 上一步确认的实际 set_env.sh
command -v atc
atc --help > atc-help.txt
```

安装扩展包后 `atc` 可能是分图、编译和封装的 wrapper。本轮 `atc --version` 被该 wrapper 以缺少 `--model` 拒绝；应进一步检查实际子程序和最小转换，不能仅由此判断编译器损坏。若首次转换报告缺少 `decorator`、`scipy` 等 Python 模块，使用隔离环境补齐依赖，保留每次失败日志再复测。不要将这些依赖错误归因于 NPU 算子不支持。

若源码只依赖 CPU golden 和离线编译，不需要在普通云 CPU 主机安装一个虚假的麒麟设备驱动。真机驱动属于手机系统。

## 从最小样例开始移植

以官方 [鸿蒙推理实践仓库](https://gitcode.com/cann/cann-recipes-harmony-infer) 为起点。它包含 AddKernelInvocation、RMSNorm、量化 MatMul 等真实端侧案例。克隆后记录提交，读与当前工具链对应的安装说明。

```sh
git clone https://gitcode.com/cann/cann-recipes-harmony-infer.git
git -C cann-recipes-harmony-infer rev-parse HEAD
```

首次验证新工具链先跑 AddCustom 最小链路，再加入 RMSNorm。仓库的 RMS 示例在 `ops/ascendc/src/rmsNorm_custom`，原例说明支持 KirinX90、固定形状；这不是已完成 Kirin9050 适配的证明。

一个可入图的自定义算子至少包含以下部分。

| 部分 | 必须明确的内容 |
| --- | --- |
| Kernel | 目标支持的 Cast、向量/矩阵计算、归约、同步与搬运 |
| Host OpDef | 输入输出名字、dtype、format、attributes |
| Shape/type inference | 输出形状和输出类型，不依赖碰巧一致 |
| Tiling | 按真实 UB、核心数、尾块生成参数和 workspace |
| ONNX plugin | 源 op 名、opset、属性到目标算子的映射 |

### 本轮 AddCustom 的实际移植差异

原例直接修改目标到 `kirin9050` 后，编译在 `AscendC::Add` 报“no member named Add”。本轮 SDK 对应路径提供的是 `AscendC::Reg` 寄存器向量 API；采用 `__simd_vf__`、`RegTensor<half>`、`LoadAlign/Reg::Add/StoreAlign` 后，目标 `.o` 和 vendor RUN 包编译通过。可复现修改见 [addcustom-9050.patch](../native-bench/ascendc/addcustom-9050.patch)，基于上文固定的官方提交。

补丁只验证 `[1,1024]`、bias=0 的冒烟契约。原例 kernel 不使用 bias，补丁中的 ONNX 回调也仅固定 bias=0，以避免原例 JSON 回调在当前桥接表示上读取空整数而中止。它不是支持任意 bias、shape 或尾块的通用 Add 实现，更不能代替 FP32 RMSNorm。

```sh
cd /path/to/copied/ops/ascendc/src/add_custom
git apply /path/to/levo/native-bench/ascendc/addcustom-9050.patch
# source 该版 toolkit 的 set_env.sh，准备 Python/CMake 后执行。
cmake -S . -B build-9050 --preset=default \
  -DASCEND_COMPUTE_UNIT=kirin9050 \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build-9050 --target binary -j1
cmake --build build-9050 --target package -j1
bash build-9050/custom_opp_ubuntu_x86_64.run --quiet --install-path=/path/to/task-opp
source /path/to/task-opp/vendors/customize/bin/set_env.bash
```

**修改源码后使用新构建目录，并核对安装后的 `customize_impl/dynamic/add_custom.cpp` 哈希。** 旧构建目录曾出现二进制已更新、但源代码打包副本仍为旧版的情况，导致 ATC delegate 重编译再次使用旧 `AscendC::Add`。

本轮工具链 ONNX Python bridge 目录只有 `cp310-linux-x86_64`。默认 Python3.12 环境对自定义图报 `LoadOnnxPythonPluginBridge failed`；切换既有 Python3.10 环境后进入回调和 delegate 编译。核对真实桥接 ABI，再统一 Python 可执行文件、依赖与 libpython，不能把 cp310 动态库改名冒充 cp312。

修正回调并全新打包后，ATC 已识别 AddCustom 并编译 delegate 子图，OMG 随后读入了 8,425 B 的 compiled target。但最终封装报 `DelegateOp don't support`，同时出现 `libai_npucore_ascendcpp.so` 和 AscendC 配置路径缺失日志。当前失败点已从 kernel 编译推进到扩展/平台的 delegate 封装兼容检查。尚不能确定单个缺失文件就是全部原因，也不能据此断言手机芯片不支持自定义算子。该自定义样例尚无真机执行结果。

用 [固定 Add fixture 生成脚本](../skills/ascendc-kirin-migration/scripts/prepare_add_probe.py) 创建单 FP32 输入/输出图，图内显式 Cast 到 FP16，常量第二输入，参考值也执行相同 FP16 舍入。转换脚本的 `--vendor-env` 可指定隔离的 vendor 环境脚本。
| Vendor 安装包 | 元数据、host 库、目标 kernel 及其安装位置 |

本仓库 `native-bench/ascendc/FusedOnnxMapping.cpp` 只是映射加载实验，不是完整 vendor 算子包。它在旧工具链成功编译和加载之后，`RmsNorm/Rope` 仍在 ONNX 预检查失败。因此不能把它当作已跑通的迁移实现。

对现代 CANN 工程，检查 `ASCEND_CANN_PACKAGE_PATH`，使用对应 `build_and_install.sh`。老 DDK 工程可能使用 `ASCEND_COMPUTE_UNIT`、`AICore().AddConfig(...)` 和 `build.sh`。以实际包内生成模板为准，先确认目标芯片受支持，不能只把配置字符串替换成 9050 就宣称移植成功。

### RMSNorm 的精度契约

目标计算顺序如下，所有中间计算显式采用 FP32，最终才按接口转换。

```text
x_fp32 = cast(x)
square_fp32 = x_fp32 * x_fp32
variance_fp32 = reduce_sum(square_fp32) / C
rstd_fp32 = 1 / sqrt(variance_fp32 + epsilon)
y_fp32 = x_fp32 * rstd_fp32 * cast(gamma)
y = cast_to_output_dtype(y_fp32)
```

先做 FP16 平方再转 FP32，无法恢复平方时的饱和/小值损失。只改图输入输出或 `--weight_data_type=FP32` 也不保证内部累加精度。优先将 FP32 临时数据放在片上，避免物化完整平方张量。

当前 LeVo Conv 接口是 `[1,C,1,T]`，归一化通道不连续。官方 BSH 示例不能直接读取同一块内存；需要正确 stride 或显式转换，并计入转换时间。测试 C=128/1024、T=1/17/513，覆盖零值、极小值、较大值、尾部和原始模型输入。

RoPE 另外核对 half-split/interleave、sin/cos 顺序、位置偏移及 Q/K 头数。Attention 核对 GQA、因果性、有效 KV 长度。DiT 非因果 Attention 不能直接替换为带 LLM 因果配置的 PFA。

## 生成匹配手机的 OMC

先用最简单模型验证该 ATC 确实识别 Kirin9050，再转换含自定义算子的图。此前应已完成 vendor 安装和 ONNX 注册。

```sh
atc --model=probe.onnx --framework=5 --target=omc --soc_version=Kirin9050 --output=out/probe
sha256sum out/probe.omc
```

记录转换日志、返回码、文件大小、哈希和模型 IO 契约。区分导入失败、shape/type 推理失败、tiling/编译失败及封装失败。文件后缀改名不改变芯片兼容性。

## 通过本机中转到手机

远程云主机通常看不到本机 USB。先通过已有 SSH/scp 取回 OMC，再由本机 HDC 推送；无需把手机的调试端口暴露到公网。

```text
云端 out/probe.omc → scp → 本机测试目录 → hdc file send → 手机沙箱/临时测试目录
```

本项目 PowerShell 示例。多设备时先确定目标并使用 `hdc -t <target>`。

```powershell
$levoHdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
& $levoHdc list targets
& $levoHdc shell 'param get ohos.boot.chiptype'
& $levoHdc shell 'param get const.hiai.vendor.hiaiversion'
& $levoHdc shell 'mkdir -p /data/local/tmp/levo-custom-op'
& $levoHdc file send 'C:\absolute\probe.omc' /data/local/tmp/levo-custom-op/
& $levoHdc shell 'sha256sum /data/local/tmp/levo-custom-op/probe.omc'
```

Windows 端文件传输使用绝对反斜杠路径，远端使用已存在目录；若目标是一个新文件，先 `touch`。这样可避免 HDC 将新路径误建为目录。

## 用 NNRT/CANN 执行并验收

用 HarmonyOS SDK 交叉编译 ARM64 探针。发布 App 时通过 DevEco 的有效签名/Profile 安装；现有独立 CLI 探针验证不要求修改音乐 App。

本仓库已有通用探针，可测单 FP32 输入、单 FP32 输出的离线图。FP16 接口需要在图外/图内显式适配或扩展探针，不能只改 manifest 冒充 FP32。

```sh
cmake --build native-build --target levo_stream_npu_probe
```

测试目录包含 `probe.omc`、`input.f32`、`reference.f32` 和如下 manifest。形状替换成真实契约，输入字节序为 little-endian。

```json
{
  "scope": "Custom fused operator validation, not full music generation",
  "format": "omc",
  "cases": [{
    "id": "rms-fp32-custom",
    "model": "probe.omc",
    "input": "input.f32",
    "reference": "reference.f32",
    "inputShape": [1, 1024, 1, 17],
    "outputShape": [1, 1024, 1, 17],
    "placement": "model"
  }]
}
```

推送探针与数据后，在手机目录执行。

```sh
chmod 755 /data/local/tmp/levo-custom-op/levo_stream_npu_probe
cd /data/local/tmp/levo-custom-op
./levo_stream_npu_probe . result.json --capture-output
```

分别保存兼容检查、Build、executor、RunSync、输入输出复制与精度结果。明确请求 NPU、禁用并回读 fallback；若要证明每个 kernel 的执行硬件，需要真实 trace。单独报告首轮和预热，记录温度、亮屏状态、进程 RSS；RSS 不是专用显存。

最后才逐级接入真实 block、完整 Prefill、所有层 KV、后续 Decode 与音乐生成。CPU/NPU 混合时计入拆图、布局、同步和复制，不能将独立单算子耗时直接当作端到端收益。

## 本轮实测与当前边界

| 测试 | 转换 / Build | 手机结果 |
| --- | --- | --- |
| 分解 RoPE，16 头、17 位置、D=128 | 便携 OM 转换通过，Build=0 | 相对 L2 0.03574%，预热 RunSync 中位数 0.506 ms |
| 分解 RMS，NCHW C=1024、T=17 | 便携 OM 转换通过，Build=0 | 相对 L2 0.05458%，预热 RunSync 中位数约 0.472 ms |
| 分解 RMS，另一 last-axis 几何 | 转换通过，Build=1 | 尚未执行；该失败不能解释成所有 RMS 不受支持 |
| 旧 DDK 直接导入 `RmsNorm/Rope` | ONNX 预检查失败 | 没有可上机融合产物 |
| 旧 DDK 加载注册映射后导入 | 映射库加载成功，仍预检查失败 | 尚未形成完整自定义算子链路 |
| 新工具链 RoPE OMC | 221,361 B，手机 Build=0 | 相对 L2 0.03574%，预热 RunSync 中位数 0.955 ms |
| 新工具链 RMS OMC | 65,972 B，手机 Build=0 | 相对 L2 0.05458%，预热 RunSync 中位数 0.691 ms |

新工具链两次转换均出现 `RunCustomPass` 的 E19999 报错，但 wrapper 继续生成/使用 `main_graph.air`，未找到 delegate 子图，最终 OMG 编译成功且退出码为 0。这证明这两个分解控制图的 OMC 路线可运行，**不能作为 Ascend C delegate 编译成功的证明**。保留中间失败和最终成功两项记录，不能只读 wrapper 的“ATC split succeeded”。

本次 OMC 测量进程采样 RSS 约 57 MiB，不包含已核实的 NPU 私有 workspace；未采集逐硬件 trace 和与便携 OM 配对的温控对照。因此新旧控制组时延不能用来得出性能优劣结论。自定义融合算子和真正 FP32 RMS 累加仍需独立验收。

前两项是控制组，不是融合加速的成果。单算子图未收集到逐硬件 trace。本轮 CPU FP32 RMS 的极低误差也不能替代 NPU 验收。

聚合结果保存在 `reports/levo-test-report.json`；原始记录位于 `reports/local/kirin-fused-migration-20261208/`。不要把权重、SDK、签名、私钥或原始用户数据放进公开提交。

可复用流程见 [ascendc-kirin-migration Skill](../skills/ascendc-kirin-migration/SKILL.md)。数值定位详见 [RMSNorm 与融合算子迁移记录](ASCEND_FUSED_OPS_TO_KIRIN.md)。
