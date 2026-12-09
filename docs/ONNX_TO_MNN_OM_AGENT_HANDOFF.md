# ONNX → MNN(CPU) 与 ONNX → OM/OMC(NPU) 代理交接指南

> 日期:2026-12-09。本文面向接手 LeVo Harmony 仓库的代理,给出可直接执行的操作路线,不包含任何私有凭据、IP、设备序列号或权重路径;所有私有路径一律用尖括号占位符表示,由执行代理在本机环境中替换。
>
> 铁律:本文只写"已观察到的证据"与"未验证的假设"两类信息,禁止混同。转换通过 ≠ 数值正确;数值正确 ≠ 音乐质量。详见仓库 `AGENTS.md` 与 `skills/levo-cpu-npu-research-handoff/SKILL.md`。

## 1. 范围与两条路线的本质区别

| | 路线 A:ONNX → MNN(CPU) | 路线 B:ONNX → OM / OMC(NPU) |
| --- | --- | --- |
| 产物 | `.mnn` 模型(可为外置权重) | `.om`(可移植性取决于目标侧 CANN/NNRT 运行时兼容性,未逐设备验证)或 `.omc`(SoC 专用) |
| 执行方 | App 内置 MNN ARM64 运行时(CPU) | HarmonyOS NNRT + Kirin NPU(CANN) |
| 工具 | MNN 自带转换器(`MNNConvert`),经 `tools/mnn_convert_once.py` 封装 | 远程 Ubuntu 上的 ATC(→OMC)或 OMG(→OM),经 `tools/benchmark_kirin_cann.py` 封装 |
| 量化 | W4/W8 权重量化(`--weightQuantBits` 等) | FP16 OM 权重(由 W4/W8 反量化),FP32 图输入输出 |
| 数据可比性 | MNN CPU 计时 **不可** 与 CANN CPU 消融数据比较 | NPU 计时需设备端 `RunSync` 实测 |
| 所在机器 | Windows 本机 | 远程 Linux 编译机(转换)+ 手机(执行) |

二者绝不可混报:同一个 ONNX 走两条路线的耗时、精度、内存口径都不同。

## 2. 硬件/软件前置条件

**Windows(仓库检出,本机)**
- Python(仓库单元测试用)+ MNN 转换器 Python 包(`MNN`/`_tools` 扩展,本地占位符 `<MNN_PYTHON_PATH>`;见第 5 节的当前状态)。
- HarmonyOS SDK(含 `native/build-tools/cmake/bin` 的 cmake)与 MNN ARM64 运行时压缩包,均通过本机私有 cmake 注入文件接入(仓库中为被 ignore 的 `app/entry/src/main/cpp/levo-local.cmake`、`music-app/.../music-local.cmake`、`stream-app/.../stream-local.cmake`、`llm-operator-app/.../operator-local.cmake`),**绝不提交**。
- `hdc`(设备控制,本路线本文档只做说明,不在交接当轮执行)。

**远程 Linux(编译机,SSH 别名占位 `<levo-build-host>`)**
- Ubuntu;CANN mobile-station 工具链 + CANN Kit 扩展 + **独立 Kirin9050 插件包**(交接时版本 mobile CANN 9.2.0;不得用同号服务器版 Ascend 工具链顶替)。
- Python 3.10(cp310)专用 venv 运行 ONNX bridge。
- 磁盘/内存极紧:每次编译前必须 `df -h / /dev/shm` 与 `free -m`;禁止无界并行转换;禁止删除历史工件腾空间。
- 工具链状态记录在安装旁的 toolkit-status JSON,转换时用 `--toolkit-status` 传入;所有产物用 SHA256 校验。

**HarmonyOS 手机(Kirin9050)**
- 交接时设备答复 `ohos.boot.chiptype=Kirin9050`、`const.hiai.vendor.hiaiversion=<CANN版本>`。
- ⚠️ **2026-12-09 服务器清理公告**:用户正在清空远程服务器上的 OM 文件;**此前已删除的服务器端 OM/OMC/ONNX 权重工件在重新核验(SHA256 与工具链)前一律视为不可用**。**本文档不声称任何远程 OM/OMC 工件仍存在**;接手代理必须先重新核对工具链与工件(SHA256),缺失则按第 6 节重新编译。清理完成前不要在服务器上编译、创建或访问 OM。

## 3. 目标选择规则(ATC/OMG、OM/OMC)

1. **SoC 专用 OMC**:ATC + `--target omc`,平台/SoC 用设备实际值(如 `Kirin9050`)。先用 ATC 帮助输出确认实际支持的 SoC 串,**不要假设**。
2. **可移植 OM**:OMG + `--target om`,用 OMG 自己的 `--platform` 语法;其跨设备可用性以目标侧运行时兼容为前提,不是无条件保证。
3. **不要混用两套编译器标志**;不要把为其它 SoC 构建的 OMC 改名或改目标元数据冒充 Kirin9050 支持。
4. 若 ATC 拒绝该平台:保留其日志,再用 OMG 在**不同命名**的目录产出一个可移植 OM 单独验证。
5. 量化/精度:OM 路线默认 FP16 权重 + FP32 图输入输出。**FP32 输入输出标签不能证明内部 FP32 累加精度**;内部累加精度未验证(见第 8 节)。

## 4. 模型输入输出要求

- ONNX 必须**自包含**(权重内嵌或配套外置文件齐全)、**固定形状**(这是本仓库现有转换/验证链路的要求,不是所有 NPU 图的普遍限制)、FP32 输入输出;`existing` 路线要求单输入单输出。
- 现有 NPU 图路线按固定形状导出:不同形状需分别导出/分别转换,或由宿主侧做形状调度;目标工具链/运行时是否支持动态维未验证,不要表述成"所有 NPU 图都不支持动态维"。
- 新的不兼容条件/Codec 形状需要**适配器**,禁止静默 reshape 或改变 token 偏移(仓库 AGENTS.md 规则)。
- 模型包是不可变版本:改动必须生成新 `modelId`,保留原模型与共享 Codec 身份。
- 每个案例必须能提供匹配的 FP32 CPU 参考输出(`reference.f32`)与输入(`input.f32`),否则只能做管线验证,不能做数值验证。

## 5. 路线 A:ONNX → MNN(本机执行)

### 5.1 命令(仓库封装,逐次隔离转换器状态)

```sh
# 基本转换
python tools/mnn_convert_once.py --mnn-python-path <MNN_PYTHON_PATH> -- \
  -f ONNX --modelFile <input.onnx> --MNNModel <output.mnn> --bizCode <tag>

# W4 权重量化(仓库已用过的组合,含外置权重)
python tools/mnn_convert_once.py --mnn-python-path <MNN_PYTHON_PATH> -- \
  -f ONNX --modelFile <input.onnx> --MNNModel <output.mnn> \
  --weightQuantBits 4 --weightQuantBlock 48 --saveExternalData --bizCode <tag>
```

`tools/mnn_convert_once.py` 的作用就是把 `--mnn-python-path` 插到 `sys.path` 后调用 `_tools.mnnconvert(['MNNConvert', ...])`,从而隔离原生转换器失败与每次调用的选项状态。仓库内已验证过的用法见 `tools/prepare_vae_npu_probe.py`、`tools/export_full_dit.py`、`tools/export_small_music_dit_probe.py`(W8/W4、`--saveExternalData`、`--bizCode`);`docs/THREE_MODULE_VALIDATION.md` 记录了三模块 bundle 的完整转换约定。

### 5.2 2026-12-09 本机转换器状态(实测,未通过)

**冒烟测试未完成,按"未测试"上报,不得当作已验证**。实测观察:

- `<MNN_PYTHON_PATH>` 处存在 `mnn 3.6.1` 轮子(`_tools.cp312-win_amd64.pyd`、`_mnncengine.cp312-win_amd64.pyd`、`MNN` 包)以及 `onnx 1.23.2`、`numpy 2.5.4`。
- 该 venv 的基础解释器(uv cpython 3.12.15)**已不存在**(目录被清),venv 的 `python.exe` 无法启动,历史转换路线因此中断。
- 用系统 Python 3.12.10 加 `sys.path` 指向该 site-packages 后,`import _tools` 报 **DLL 加载失败(0xc0000142)**,`numpy` 先导入亦无效;尚未定位缺失 DLL(PE 导入表脚本一次解析未果,判为工具脚本问题,不是转换器结论)。
- 另观察到:该 site-packages 无 protobuf 运行库,而 `onnx 1.23.2` 的 gencode 需要更高版本 protobuf,直接 `import onnx` 会报 gencode/runtime 不匹配——**未验证** MNN 编译型转换器是否真的依赖 Python `onnx` 包,不要据此下结论。

**接手代理的修复路径(未执行,仅为建议)**:恢复一个能加载 cp312 `_tools.pyd` 的 Python 3.12(重装 uv cpython 3.12.x 或修复依赖 DLL),然后:

```sh
# 冒烟测试(先做这个,再做真实模型)
python tools/mnn_convert_once.py --mnn-python-path <MNN_PYTHON_PATH> -- \
  -f ONNX --modelFile <tiny.onnx> --MNNModel <tiny.mnn>
# 检查:退出码 0;产物存在且非空;再在设备/App 侧加载并比对输出
```

### 5.3 部署与验证(MNN 路线)

- `.mnn`(与外置权重)放入 App 私有模型目录;App 原生运行时经本地 cmake 注入的 MNN ARM64 运行时加载。产品 UI 用模型名/"歌曲模型"呈现,不暴露研究配置。
- 端到端验证用仓库既有工具链:`native-build` 构建探针,`levo_stream_chain_profile <app-files> 0 <tokens> <request.json> <new-result-dir> llm` 跑 MNN CPU 全链;Python 行为改动后 `python -m unittest discover -s tests -v`;App 改动 `build.ps1 -WithMnn` 或 `tools/build_music_app.ps1`;运行时改动必须实际验证所选 bundle 的真实生成。
- 数值验证以逐级相对 L2 ≤ 1% 为门槛;报告有效音频时长、逐级/整链 RTF、请求的采样配方、HAP/模型哈希与内存口径。

## 6. 路线 B:ONNX → OM/OMC(远程编译机执行)

**使用仓库已验证工作流 `tools/benchmark_kirin_cann.py`,不要绕开它手写 ATC/OMG 命令。** ⚠️ 2026-12-09 起服务器正在清理 OM 文件:清理结束前**禁止**在服务器上编译、创建或访问 OM;恢复工作前先与用户确认清理状态。

```sh
# 0) 连接与健康检查(仅检查,不触碰 OM 工件)
ssh <levo-build-host> 'uname -a; df -h / /dev/shm; free -m'

# 1) 无可导出权重时:确定性卷积夹具 + FP32 CPU 参考(合成管线验证)
python tools/benchmark_kirin_cann.py fixtures <new-fixture-dir>
# 1') 有授权既有模型时:
python tools/benchmark_kirin_cann.py existing <new-dir> <case> <onnx> <input.f32> <reference.f32>

# 2) 远程转换(在 Linux 上运行;先读实际 ATC 帮助确认平台串)
python3 tools/benchmark_kirin_cann.py convert <remote-fixture-dir> \
  --compiler atc --target omc --platform Kirin9050 --case <case>
# ATC 拒绝平台时,保留日志,另目录单独试 OMG 可移植 OM:
python3 tools/benchmark_kirin_cann.py convert <other-remote-dir> \
  --compiler omg --target om --toolkit-status <toolkit-status.json>

# 3) 打包部署(SHA256 校验 + 输入/参考/manifest)
python tools/benchmark_kirin_cann.py pack <fixture-dir> <phone-dir>
```

`convert` 的完整参数面:`--compiler atc|omg`、`--target om|omc`、`--platform`、`--toolkit-status`、`--auto-tune-mode`、可重复 `--case`、`--timeout`(默认 180 秒/次,资源紧张的主机务必保留超时)。

### 6.1 设备端执行与计时(另行安排,勿与并行 App 工作互相干扰)

1. `hdc list targets` 为空 = 无测量;用 `<authorized-device>` 占位,序列号视为凭据。
2. `hdc -t <authorized-device> shell 'param get ohos.boot.chiptype; param get const.hiai.vendor.hiaiversion'` 确认芯片与 CANN 版本。
3. 绝对路径传输(`hdc file send <本地绝对路径> <远端绝对路径>`;Windows 源路径用反斜杠),两端校验哈希;在**全新** `/data/local/tmp/<新任务目录>` 运行;多 GiB 模型用符号链接。
4. 用 SDK cmake 构建 `native-build` 目标 `levo_stream_npu_probe`,读取逐条 Build / RunSync / 相对 L2 结果;首跑与热跑分开记录;RSS 注明是进程口径,NPU 私有工作区另计,不得称专用显存。
5. 调优(ATC/AOE 主机调优、CANN Kit 手机辅助调优)是**独立实验**:控制-调优-缓存复用-控制四段顺序,先确认编译器与 SoC 支持;选项设置成功 ≠ 调优成功。

## 7. 数值验证与精度口径(两条路线通用)

- 门槛:每级相对 L2 ≤ 1%,实测值照报,禁止放宽门槛或换弱指标。
- 三种结果口径不得混报:教师强制回放(固定输入,数值验证)、自回归采样(真实 token 回喂,token 统计与 ms/token)、真实音频/全链(VAE 渲染后才有;含时长、采样率、有限样本、听感、整链 RTF)。
- Top-1 一致不是 logits 精度;去量化恢复的相位和不是端到端结果;不同 token 数 ≠ 音乐质量。

## 8. FP32/FP16 与 CPU 回退告诫

1. **FP16 OM 权重 + FP32 图输入输出**是当前 NPU 路线约定;**内部累加精度未经证明**。不得从 FP32 I/O 标签宣称 FP32 内部累加(如 RMS 归约)。自定义 Ascend C FP32 归约路线曾受阻(算子可编译,但 OMG 打包拒绝 `DelegateOp`)。
2. **CPU 回退**:NNRT 可能把不支持的算子回退 CPU。"回退已禁用 + NPU 请求被接受"只证明请求本身,**不证明逐算子硬件摆放**;逐算子摆放需要可解析的设备 trace(`--profile`)佐证。
3. **CANN CPU 消融**(把 OM 强制到 CANN CPU)与 MNN CPU 是两回事;交接时 CANN CPU 路线在 Build 返回码 1 处中断,尚无有效 CPU-OM 计时,不得拿它当对比基准。
4. W4/W8 反量化成 FP16 会引入误差,必须重跑数值验证,不能沿用 MNN 侧的量化误差结论。

## 9. 故障排查

**本机 MNN 转换**
- venv 基础解释器缺失 → 恢复 3.12 解释器或修复 `_tools.pyd` 依赖 DLL(0xc0000142)再冒烟。
- protobuf gencode/runtime 不匹配只影响 Python `onnx` 导入;先用小模型确认编译型转换器是否真需要它,再决定是否补装(仅限项目本地环境,禁止全局安装)。
- 转换失败时用 `tools/mnn_convert_once.py` 逐选项隔离;保留首次可操作错误。

**远程 ATC/OMG**
- 编译前必查磁盘/内存;响应劣化时不再加并发任务。
- 失败按导入器 → 类型推断 → 切分 → 内核 → 打包逐层隔离,保留首个可操作错误;同一错误只重试一次已确认可恢复的原因。
- ATC 拒平台 → 存日志,换 OMG/OM 独立目录验证;禁止重贴标签。

**设备端**
- 重连后先复核既有夹具的存在性/身份/SHA256 再复用;输出目录永远新建;屏幕熄灭的运行只算数值证据不算计时;电池温度记录在案。

## 10. 观察到的证据 vs 未验证的兼容性(2026-12-09)

**本轮实测观察(Windows 本机)**
- 仓库工件存在:`tools/benchmark_kirin_cann.py`(子命令 `fixtures|existing|convert|pack` 及上述参数面)、`tools/mnn_convert_once.py`、`native-bench/StreamLabNpuProbe.cpp`、`docs/KIRIN_CANN_BENCHMARK.md`、两个交接 skill。
- `<MNN_PYTHON_PATH>` 下 MNN 3.6.1 / onnx 1.23.2 / numpy 2.5.4 实际存在;venv 基础解释器缺失;系统 3.12.10 加载 `_tools` DLL 失败。
- `reports/local/` 在 `.gitignore` 内(第 12 行),私有产物放这里安全。
- 本轮未连接远程主机、未运行 `hdc`、未执行任何转换 → **两条路线均无数值验证结果**。

**未验证(不得当作事实引用)**
- 远程编译机工具链当前状态、可用性、ATC 实际支持的 SoC 串(服务器清理中,见第 2 节公告)。
- 任何历史 OM/OMC 工件是否仍存在及其哈希。
- 本机 MNN 转换器能否实际运行(冒烟未通过)。
- `MNNConvert` 在 3.6.1 上的完整旗标面(只引用仓库脚本已用过的旗标组合)。
- FP32 内部累加、逐算子 NPU 摆放、调优有效性(见第 8 节)。

**交接文档转述的历史事实(当时验证,本轮未复核)**:mobile CANN 9.2.0 + Kirin9050 插件、ATC/OMG 双路线、设备 Kirin9050 / CANN 111.636.120.010、W4 转换旗标组合、三模块 bundle 流程。引用时注明"历史交接记录,未于 2026-12-09 复核"。

## 11. 隐私与提交规则

- 公开文档/提交中不得出现:凭据、SSH 私钥与别名实值、IP、设备序列号、用户权重、歌词/音频、生成的 token、OM/OMC 工件。一律占位符。
- `git add` 用显式路径,禁止 `git add .`;签名与本地 SDK 配置不进提交;本轮**不做任何 git 提交/推送**。
- 私有原始结果只放 `reports/local/<task>-<date>/`(已 ignore);对外只发脱敏结论,且仅在用户授权范围内。

## 12. 接手检查清单

1. `git rev-parse --show-toplevel` → 读 `AGENTS.md`、`docs/INFERENCE_PATHS.md`、`reports/levo-test-report.json`;`git status` 查并行代理,勿动其文件、勿争设备。
2. 与用户确认服务器 OM 清理是否结束;未结束则只做本机工作。
3. 路线 A:按 5.2 修复本机转换器 → 小合成 ONNX 冒烟 → 数值比对 → 再碰真实导出。
4. 路线 B:健康检查 → 夹具 → `convert`(带 `--timeout`)→ `pack` → 设备端探针,全程哈希校验、新目录、醒屏计时。
5. 每阶段报告:完成/失败、精确命令与数据来源、原始日志路径(`reports/local/<task>-<date>/`)、当前阻塞点;未执行就写未执行,不用替身。
