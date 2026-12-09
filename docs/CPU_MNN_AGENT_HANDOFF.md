# 0.6B 音乐 CPU/MNN 流水线代理交接指南

更新于 2026-12-09。面向立即接手的新 Claude 代理：不需要再考古历史对话，按本文即可操作 Kirin9050 手机上的 0.6B（28 层 LarkStudio small）音乐 CPU/MNN 推理链。本文只覆盖 CPU/MNN 路径；NPU/CANN 实验另见 [INFERENCE_PATHS.md](INFERENCE_PATHS.md)。

私有信息边界：服务器登录参数、设备序列号、本机私钥路径和真机 fixture 位置只写在 gitignored 的 `reports/local/npu-chain-agent-handoff-20261209.md`，不在公开文档出现。本文所有命令使用可移植占位符。

## 0. 第一分钟做什么

1. 读仓库根 `AGENTS.md`（约束优先级最高），再读本文。
2. `git status` 确认工作区状态；只改本任务需要的文件，不动历史模型、App、fixture。
3. 确认设备：`hdc list targets`（路径见下节），选择本次实际连接的目标，不把序列号写死进脚本或文档。
4. 私有连接细节（远程转换服务器、真机路径、既有产物位置）读 `reports/local/npu-chain-agent-handoff-20261209.md`。
5. 任何"完成"的表述必须对应实际执行过的命令；不确定就写"未验证"。

## 1. 两个"0.6B"不要混淆

| 体系 | 结构 | 训练状态声明 | 所在 App |
|---|---|---|---|
| 当前 stream-app 0.6B（本文主线） | Qwen3 28 层、hidden 1024，LarkStudio small 包 `larkstudio-small-0.6b-v1` | 供应商声明预训练；形状兼容、有限 PCM 或声明不能证明音质 | 独立 stream-app `com.zhilee.levostreamlab` |
| 历史 26 层学生原型 | Qwen3 26 层，音乐适配器/小 DiT 未训练 | 明确未训练 | 研究 App `com.zhilee.levoharmony`、旧 `music-app` 记录 |

两者结构、权重、速度互相不可移植：不要把 26 层旧成绩当 28 层包成绩，也不要反向推断。`larkstudio-base-v2`（36 层，约 4B）是 stream-app 的另一个槽位，不是同模型线程对照。

## 2. 工程地图（已核对代码）

| 内容 | 位置 |
|---|---|
| CPU/MNN 生成链（App 共用，单一实现） | `runtime/include/levo/experimental/StreamLab.hpp` |
| App 原生模块入口 | `stream-app/entry/src/main/cpp/napi_init.cpp` |
| 整链/独立 LLM 计时探针 | `native-bench/StreamLabChainProfile.cpp`（模式 `baseline\|operators\|llm\|latent`） |
| 计时/回调采样支撑 | `runtime/include/levo/experimental/StreamLabProfile.hpp` |
| 同源日志/历史重放、块级 CPU 探针 | `native-bench/StreamLabMusicDecodeReplay.cpp`、`StreamLabBlockCpu.cpp` |
| NPU 对照探针（只读参照，不改 CPU 链） | `native-bench/StreamLabNpuProbe.cpp` 等 `StreamLabNpu*.hpp` |
| App 工程 | `stream-app/`（com.zhilee.levostreamlab）；研究 App `app/`（com.zhilee.levoharmony v0.1.14）；产品 `music-app/`（com.zhilee.levomusic v1.0.6）；算子研究 `llm-operator-app/` |
| 模型资产（gitignored） | `models/` 及手机 App 私有目录；权重不进 Git |
| 统一测试报告 | `reports/levo-test-report.json`（只增新独立 key，保留全部历史节） |
| 私有日志/本机小抄 | `reports/local/`（gitignored，不上传） |

`LevoStreamLab` 关键接口（`StreamLab.hpp`）：`inspect(appRoot, choice)` 校验 bundle 就绪；`modelId(0)=larkstudio-small-0.6b-v1`、`modelId(1)=larkstudio-base-v2`；`run(...)` 完整生成；`Prior(root, output, ...)` 是带 KV 的 LLM 阶段对象，`next(i)` 逐 token、`codes()`/`kvPositions()`/`timings()` 取结果。choice 0 的单请求 token 上限：常规 1500、长曲 7500。

## 3. 环境与构建（命令可直接执行）

占位符（按本机实际替换，不要照抄值）：

- `<repo>`＝仓库根，本文以 `C:\levo-harmony` 为例。
- `<deveco-root>`＝DevEco Studio 安装目录（示例 `C:\Program Files\Huawei\DevEco Studio`）。
- `<hdc>`＝`<deveco-root>\sdk\default\openharmony\toolchains\hdc.exe`。
- `<hdc-target>`＝`hdc list targets` 显示的本次设备，每轮重新确认。
- `<mnn-root>`／`<mnn-static-lib>`＝已核对的本地 MNN 源与 arm64 静态库（本机现用 `C:\cosyvoice-harmony\third_party\MNN` 及其 `.cxx` 下的 `libMNN.a`；迁移机器必须重新核对，不凭文件名假定编译选项）。
- `<python-deps>`＝含 torch/onnx 等依赖的本地 site-packages（本机用仓库 `.deps`、`.codec-deps`，见私有小抄）。

```powershell
Set-Location <repo>
& <hdc> list targets          # 每次先确认；空列表时先排查线缆/授权，不要编造设备状态

# 原生探针（native-bench 全量，输出 native-build/）
powershell -File .\build-native-bench.ps1 -MnnRoot <mnn-root> -MnnStaticLibrary <mnn-static-lib>
# 或只重建本流水线相关目标
& "<deveco-root>\sdk\default\openharmony\native\build-tools\cmake\bin\cmake.exe" `
  --build .\native-build --target levo_stream_chain_profile levo_stream_npu_probe levo_stream_kv_probe

# 独立 stream-app（首次会从 template 生成本地 build-profile，需 DevEco 自动签名）
powershell -File .\tools\build_stream_app.ps1
# 安装到手机（读 bundleName、传 HAP、bm install -r）
powershell -File .\tools\deploy_stream_app.ps1 -Device <hdc-target>

# 研究 App / 产品 App（改动其运行时才需要；MNN 依赖必须显式给出）
powershell -File .\build.ps1 -WithMnn
powershell -File .\tools\build_music_app.ps1
```

模型已在手机时不要重复复制 GB 级资产：先核对 manifest/SHA256。资产打包辅助脚本 `tools/prepare_music_app_assets.py` 存在，用前先读其参数声明。

## 4. 手机上的文件布局（stream-app 0.6B）

App 私有根（CLI 调试访问，依赖已授权 HDC；不代表普通 App 能跨沙箱读权重）：

```text
/data/app/el2/100/base/com.zhilee.levostreamlab/haps/entry/files
  model-bundles/larkstudio-small-0.6b-v1     # 0.6B 28层（choice 0）
  model-bundles/larkstudio-base-v2           # 36层 4B（choice 1）
  experimental/music-head-r1                  # 裁剪音频头（0.6B 请求里引用）
  clap-styles/<style>.npy                     # MuQ 文本风格向量
  stream-runs/<run-id>/                       # App 生成结果
```

沙箱内同一根可表示为 `/data/storage/el2/base/haps/entry/files`；CLI 不要未经核对使用别名。CLI 实验一律在 `/data/local/tmp/<新独立目录>/` 建输出并只读链接 App 资产，不写入 App 任务目录、不覆盖既有产物。

## 5. CPU/MNN 基线配置（本轮必须保持）

| 阶段 | 0.6B 基线 |
|---|---|
| LM | Qwen3 28 层、H1024；主体 W4/g64、输出头 W8、输入表 BF16；CPU High、4 线程 |
| 前缀 | start＋511 歌词位置＋1 风格位置＝513 位置；默认 MuQ 文本 512 维 NPY |
| 条件 | 生成 code 查 `cond-token.f16[16384,1024]`；不套用 4B mu 投影 |
| 采样 | App 配方 Top-250、temperature 0.95、seed 42（探针可配 greedy） |
| DiT | 22 层、H1200、FFN4800、W8/g64，CPU High、6 线程；两步 Euler＋CFG1.5、batch2；FFN 为 tanh 近似 GELU，时间/调制分支 SiLU |
| VAE | 共享 Oobleck decoder，W8/g64，CPU Low、6 线程，NEON 正弦；输入 `[1,64,256]`，输出 `[1,2,491520]`＝48kHz 双声道 10.24 秒 |
| 窗口 | 256 帧/10.24 秒，hop 192/7.68 秒，重叠 64/2.56 秒 |
| KV | MNN LLM 管理，每请求独立；一首歌仅首次 prefill，decode 增量携带 KV；不跨请求保留会话池 |
| 生命周期 | 同一请求三网共驻、计算串行；`prefetch` 默认关闭（曾更慢） |

不得为提速擅自关 CFG、改步数、换 batch1 或改激活近似。线程数是请求值，不等于绑核。`CPU High/Low` 是运行时计算精度策略，与权重 W4/W8 是不同开关，报告时要分开写。

## 6. 标准测量入口

### 6.1 LLM 阶段探针（mode=llm，最快得到 prefill/decode/KV/RSS）

原生接口：`levo_stream_chain_profile <app-files-root> 0 <tokens> <request.json> <新输出目录> llm`。`request.json` 关键字段：`lyrics`（真实歌词）、`npy`（手机上存在的风格 NPY 路径）、`lmPrecision`（默认 high）、`lmThreads`（默认 4）、`lmDynamicOption`（默认 2）、`seed`（默认 42）；token 限制 2–6000。它使用 App 同一 `StreamLab.hpp` 链与 App 权重，输出 `profile.json`：含 `timing`（load/prefix/prefill/decode/sampling/lookup 分项）、`decodeBlocks`（每 250 token 的 KV 区间与 ms/token）、`checkpoints`、RSS 峰值。

### 6.2 整链双进程基准（baseline + operators）

```powershell
$RunId = 'stream-chain-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$SeedResult = '<repo>\reports\local\profile-seed-app-result.json'   # 必填：真实 App result.json，不能用随机歌词替代
& .\tools\run_stream_chain_profile.ps1 -Device <hdc-target> -RunId $RunId -Frames 375 -Model 0 -SeedResult $SeedResult
```

脚本自动：校验亮屏（`hidumper PowerManagerService`）与模型/风格就绪、重建 `levo_stream_chain_profile`、在 `/data/local/tmp/levo-chain-profile-<RunId>/` 建独立输出并只读链接 bundle、逐文件核对传输 SHA256、以 900 秒超时跑 `baseline` 与 `operators` 两模式、息屏即拒收速度口径。结果落 `reports/local/<RunId>/`。`-Model 1` 是 4B 架构，不是线程对照。

计时口径：`profile.spans` 为阶段墙钟（嵌套不可相加）；`profile.operators` 为回调累计（不保证互斥，含 debug 开销，只用于定位热点，不能当正常 RTF）。prefill/decode 计时含强制输出同步；采样与查表单列。正常计时轮不启用逐算子回调。

### 6.3 App 端验收（任何运行时改动后）

构建并安装 stream-app（第 3 节命令），在实际选定 bundle 上生成并播放：核对 WAV 采样率/样本数/有效时长、有限值、播放回调。纯 CLI 诊断不冒充 App 验收；`build.ps1 -WithMnn`/`tools/build_music_app.ps1` 只用于研究/产品 App 的运行时改动。

## 7. 已核实的实测数据（CPU/MNN，Kirin9050）

均为真实执行结果；口径各不相同，禁止跨口径直接比较或拼接：

| 测量 | 结果 | 口径与限制 |
|---|---|---|
| 0.6B LLM 阶段探针，64 token（2026-12-09） | load 744.3ms；prefix 35.6ms；**prefill(513 位置) 1932.2ms**；decode **17.476 ms/token**（63 次前向，57.22 token/s）；sampling 120.6ms；RSS 峰值 **492.18MiB**；KV 513→576 | MNN CPU High、4 线程、W4 主体/W8 头动态 A8、Top250/0.95/seed42、抑制 EOS；计时口径＝前向＋输出同步，不含采样/查表/下游等待；短窗，不外推长序列 |
| 整链 CLI 15 秒双进程（2026-11-13） | baseline 30.641s；operators 32.476s；375 code 与两份 WAV 逐字节一致 | 完整 LM→DiT→VAE、两窗、CLI 生成无播放；operators 轮含回调开销 |
| 历史 MNN CPU 完整 750-token | 约 25–27 ms/token | 历史独立轮次，不同热状态/配置，仅作量级参考 |
| NPU 同期对照（仅定位用） | 64 步 App 采样 184.98 ms/token；256 token 241.009 ms/token | NPU 路径宿主 KV、口径与轨迹不同，不能宣称逐 token 精度或受控速度比 |

RSS 为 20ms 采样进程峰值，不是专用显存。每轮记录：屏幕状态、电池温度、loadavg、有效音频秒数、各阶段耗时、RTF、请求配方、模型/二进制 SHA256。

## 8. 功能状态分级（禁止越级宣称）

**已实现（App/CLI 实际使用）**

- MNN CPU 完整链：prefill→自回归 decode（MNN 管理 KV）→码本/投影→两步 DiT 分块→VAE 分块解码→WAV 写出；App 内播放与模型槽位切换（`model-bundle.json` 声明，生成/导入期间锁定切换）。
- CLI 整链与 LLM 阶段探针、逐算子回调热点轮、20ms RSS 采样、息屏拒收机制。
- 模型替换流程（inspect→prepare→pack→verify→deploy，`docs/MODEL_DEPLOYMENT.md`）。

**仅基准/实验（不是产品路径）**

- `native-bench/` 其余探针：块级 CPU/DiT/VAE 消融、W4/W8 对照、算子热点、NPU 探针与阶段级 `tools/npu_route.py`（`connectedChain=false`，不报整链 RTF）。
- 逐算子回调时间、单块/子图加速结论——不得写成整链或 App RTF 收益。
- VAE Snake 融合等改写在 App 中更慢，默认未启用。

**缺失/未验收**

- 0.6B 28 层包的音乐质量验收（有限 PCM、形状兼容、供应商声明都不构成音质证据；需真实听测与对照）。
- token→Codec 增量流式（边生成边出声）、计算重叠与完整长曲流式调度。
- 产品主线的 GPU/NPU 接入（当前产品默认全 CPU）。
- CPU 链与 NPU 链的同输入受控速度/精度对照矩阵；长自回归（30/60/120 秒）KV 误差增长未系统测量。

## 9. 测试与报告

```powershell
# Python 行为改动后（需依赖 site-packages，否则 test_codec/test_deployment 等会 ImportError）
$env:PYTHONPATH = '<python-deps>'
python -m unittest discover -s tests -v

# 已有针对性测试：tests/test_npu_route.py（17 项）、test_kirin_music_greedy.py、test_streaming.py 等
```

- 统一报告只写 `reports/levo-test-report.json` 新独立 key（日期命名），保留全部历史 key；原始日志留 `reports/local/`。
- 真机轮报告要素：有效音频时长、各阶段/整链 RTF、请求配方（seed/topK/temperature/CFG/线程/窗口）、HAP 与模型 SHA256、内存口径（进程 RSS＋系统最低可用）、屏幕/温度/后台负载、以及失败与限制。
- 模块单测通过、分阶段恢复数值都不是单次端到端成绩。

## 10. 隐私与安全红线

公开文档（含本文）不得出现：IP、主机名、SSH 用户/私钥路径、设备序列号、权重/音频/token 数据、签名材料。私有连接细节只在 `reports/local/npu-chain-agent-handoff-20261209.md`（gitignored）维护与转交。不提交 `models/`、`reports/local/`、`*.hap`、证书或 profile；staging 时用显式路径。服务器上他人任务不属于本轮测试，不得停止或改配置。缺匹配权重时停止该分支，不得随机补权重制造"部署成功"。

## 11. 常见陷阱（历史教训）

1. 把 26 层学生原型速度/精度安到 28 层 LarkStudio 包上（或反向）。
2. 把 operators 回调轮速度当正常 RTF；把不同轮次的阶段时间拼成一次端到端。
3. 把"权重 W8"说成"全图 INT8"，把 CPU Low 说成 4bit 量化，或把 FP32 输入输出当成内部 FP32 累加证明。
4. 息屏/后台负载期间的成绩未标注就与亮屏受控轮比较。
5. 用文件大小差当运行内存节省；用进程 RSS 当专用显存。
6. 覆盖旧 RunId 输出目录或既有设备产物（脚本会拒绝；换新 RunId）。
7. 把有限值输出当音质通过；把混合来源输入（模板＋新条件）当全量重算条件。

## 12. 建议的第一轮任务

1. `hdc list targets` 确认设备 → 私有小抄核对 bundle 存在与哈希。
2. 跑 6.1 LLM 探针（64–250 token）复现 17.476 ms/token 量级，记录温度/亮屏/RSS。
3. 跑 6.2 整链 15 秒 baseline，得到当前链 RTF 基线。
4. 与历史 `reports/local/chain-profile-20261113-r1/` 对比，异常先查热状态与线程池初始化（MNN 按首次 CPU mask 复用线程池：先 LM 4 线程可能限制后续 VAE 请求 6 线程）。
5. 结果合并进统一报告新 key；私有原始数据留 `reports/local/npu-chain-20261209/`。
