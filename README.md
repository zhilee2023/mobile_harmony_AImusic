# mobile_harmony_AImusic · levo-harmony

面向 16GB Kirin9050 HarmonyOS 手机的 LeVo 混合歌曲端侧推理研究仓库。仅维护两个 App 源码；历史 App、权重、音频与签名材料不入库。先读 [AGENTS.md](AGENTS.md)（仓库规则）与本页导航；历史实验只通过[实验档案](docs/EXPERIMENT_ARCHIVE.md)进入。

## 当前维护的两个 App

| App | 目录 | 包名 | 用途 |
|---|---|---|---|
| LeVo 流式实验 v0.1.19 | [stream-app](stream-app/) | `com.zhilee.levostreamlab` | 0.6B／4B 音乐生成整链（MNN CPU），分块发布/播放 |
| LLM 算子实验 | [llm-operator-app](llm-operator-app/) | `com.zhilee.llmoperatorlab` | LLM 算子基线/候选诊断，不生成音乐 |

历史 App（`app`＝LeVo Harmony 研究App、`music-app`＝LeVo 音乐 1.0.6）已仅从 GitHub 移除，本机副本与 git 历史完整保留，不再初始化或构建。所有新克隆只含上表两个 App。

## 首次设置与签名

1. `python -m pip install -r requirements.txt`（PC 验证环境）。
2. `powershell -NoProfile -File tools/init_harmony_app.ps1 -App stream-app` 生成 DevEco 需要的本地 `build-profile.json5`（`llm-operator-app` 无需此步，用模板即可）。
3. 在 DevEco 中打开对应子目录，为各自包名配置本地自动签名；证书、HAP、权重单独准备，不入库。
4. 构建：`tools/build_stream_app.ps1` / `tools/build_llm_operator_app.ps1`；安装：`tools/deploy_stream_app.ps1` / `tools/deploy_llm_operator_app.ps1`。两者依赖本机注入且 git-ignored 的 `stream-local.cmake` / `operator-local.cmake`。
5. 换手机/改名并存安装见[换手机安装指南](docs/INSTALL_ON_ANOTHER_PHONE.md)；手动签名见[手动签名安装](docs/INSTALL_MANUAL.md)。

## 模型安装与两种条件接口

统一入口 `tools/modelctl.py`：`inspect → prepare → pack → verify → deploy`。部署包是不可变版本，必须用新 `modelId`，`verify` 通过后才传输；命令与合同见[模型替换、部署与实验接口](docs/MODEL_DEPLOYMENT.md)，实测状态见[完整总结](docs/PROJECT_SUMMARY.md)。

stream-app 两个 LarkStudio 模型的条件接口**不可混用**（详见[音乐模型条件接口交接](docs/MUSIC_MODEL_CONDITIONING_HANDOFF.md)）：

| 模型 | LM 条件接口（实际实现） |
|---|---|
| `larkstudio-base-v2`（4B，36层） | **最后层 hidden**：consume 对齐的 2560 维 hidden，经 `mu.mnn`（2560→2800→SiLU→1024）投影 |
| `larkstudio-small-0.6b-v1`（0.6B，28层） | **离散音频 token**：采样 code 查 `cond-token.f16[16384,1024]` 得 1024 维条件 |

产品/研究 App 的 `public-mixed-v2`（约3.106B）与 `student-mixed-v1`（26层学生）均为离散 token 合同；学生音乐头/适配器未训练。研究中的 `hidden-sequence` 外部提案只有示例 JSON，未接入任何 App。

## CPU MNN 与 NPU 实验边界

- [麒麟 9050 NPU 量化实测与排障](docs/KIRIN9050_NPU_QUANTIZATION.md)涵盖 W8 基线、W4 失败定位、复现命令和原生指令核验。

- **App 与整链现状只在 MNN CPU 上运行**（音乐 LM 主体 W4＋音频头 W8 描述的是权重格式，MNN 管 KV，宿主调度 DiT/VAE）；动态量化请求按模型区分：0.6B 默认请求 `lmDynamicOption=2`，4B 在调用处传 0（`stream-app/entry/src/main/ets/pages/Index.ets`），实际激活精度取决于 MNN 后端与所选路径。
- CANN NPU 是**独立实验路径**（ONNX→OM/OMC，四组七层、宿主更新 KV、FP16 权重自 W4/W8 解码），仅探针/重放级证据，整 App 未切换 NPU，尚无整链 NPU 音频。CANN CPU 对照是同 OM 的后端消融，不等于 MNN CPU。
- 三条路径的区别表、各模块执行方式与代码入口见[推理路径总览](docs/INFERENCE_PATHS.md)；NPU 基准见[Kirin CANN 真机基准](docs/KIRIN_CANN_BENCHMARK.md)。

## 模型转换

ONNX→MNN(CPU) 与 ONNX→OM/OMC(NPU) 的工具链、布局/量化合同与常见失败隔离见[转换代理交接指南](docs/ONNX_TO_MNN_OM_AGENT_HANDOFF.md)；云端 Ascend C 算子迁移教程见[Ascend C 云端→麒麟](docs/ASCENDC_CLOUD_TO_DEVICE.md)。替换权重进 App 走 [levo-model-adaptation](skills/levo-model-adaptation/SKILL.md) skill，禁止用随机张量补缺失权重、静默改形状或改 token 偏移。

## 算子实验入口

[LLM 算子实验：独立App与自动化baseline](docs/LLM_OPERATOR_LAB.md)：手机执行固定工作量 baseline／算子诊断，电脑执行候选库、CPLEX/DP 与编译回归；本 App 不生成音乐、不把算子计时冒充整曲 RTF。相关：[真机基线](docs/LLM_OPERATOR_BASELINES.md)、[候选试验](docs/LLM_MULSILU_PILOT.md)、[频率感知列生成](docs/FREQUENCY_AWARE_COLUMN_GENERATION.md)。

## 仓库 Skills

每个 skill 均可经 Skill 工具按 `name` 调用，或直接读 `skills/<name>/SKILL.md`：

| Skill | 用途 | 触发时机 |
|---|---|---|
| [levo-project](skills/levo-project/SKILL.md) | 项目总路由：读 AGENTS.md 后按任务分流到交接文档/skill | 任务涉及本仓库且路线不明确时，先调它 |
| [levo-phone-operations](skills/levo-phone-operations/SKILL.md) | 真机操作：HDC 枚举、亮屏/温度、构建/签名/安装两 App、取回私有结果 | 真机构建、部署、跑测、收集结果 |
| [levo-model-adaptation](skills/levo-model-adaptation/SKILL.md) | 模型替换：权重→验证过的 MNN 包→App 切换→部署验收 | checkpoint/TorchScript/ONNX/MNN 替换 |
| [levo-cpu-npu-research-handoff](skills/levo-cpu-npu-research-handoff/SKILL.md) | 接手/继续/核验/汇报 Kirin9050 CPU/NPU 音乐研究 | 接手研究、继续基准、核验或汇报 |
| [ascendc-kirin-migration](skills/ascendc-kirin-migration/SKILL.md) | Ascend C 算子云端→麒麟迁移全链 | 融合 RMSNorm/RoPE 等自定义 kernel |
| [kirin-cann-benchmark](skills/kirin-cann-benchmark/SKILL.md) | 可复现 Kirin CANN 基准（ONNX→ATC/OMG→NNRT 真机） | OMC 兼容性、NPU 计时、调优实验 |

## PC 验证与测试

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/check_architecture.py
python tools/audit_public_configs.py
# 以下会下载完整公共文本骨干；不产生已训练音乐能力
python tools/load_backbone.py --checkpoint Qwen/Qwen3-0.6B
```

Python 行为改动跑 `unittest`；App/runtime 改动用 `build.ps1 -WithMnn` 或 `tools/build_music_app.ps1` 构建并在真机验证所选模型包生成；纯文档更新不需真机推理。当前架构与未完成部分见[架构说明](docs/architecture.md)、[研究记录](docs/research.md)。

## 历史实验与统一报告

全部历史测试/报告按类别索引在[实验档案 docs/EXPERIMENT_ARCHIVE.md](docs/EXPERIMENT_ARCHIVE.md)（原始路径不变，未删除/移动任何文件）。所有实测数据合并进唯一统一报告 [reports/levo-test-report.json](reports/levo-test-report.json)，历史区块永久保留；本机原始工件在 git-ignored 的 `reports/local/`。外部 Agent 交接与整链热点测试见[操作指南](docs/AGENT_STREAM_PROFILING.md)；真实服务器访问参数只存于本机忽略目录。

## 核心约束（详见 AGENTS.md）

- 训练状态、速度与音质结论不跨体系转移（公开 Mixed、LarkStudio 流式包、算子研究 App 互相独立）；形状兼容、有限 PCM 或声明不证明音乐质量。
- 模型包不可变：换内容必须新 `modelId`，保留原模型与旧实验。
- 汇报有效时长、阶段/整链 RTF、请求配方、HAP/模型哈希与内存口径；亮屏/后台时段如实记录；RSS 不是独占显存，恢复的阶段和不是端到端 RTF。
- 权重、音频、本地 SDK 配置、签名材料与设备标识不入提交；只在用户授权范围内发布。
