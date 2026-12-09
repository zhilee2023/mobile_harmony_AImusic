# 音乐模型条件接口交接（4B / 0.6B / hidden 研究设计）

> 2026-12-09。写给下一位接入 Agent 的**事实核对文档**：4B 与 0.6B 音乐模型各自的真实条件接口、token/hidden 对齐方式、EOS、形状、投影与风格输入。全部结论以仓库代码与文档为准，未验证处明确标注“未知”。本文不含任何私有 IP、设备序列号、权重数值或本机文件路径。

## 0. 一句话结论（先纠正易混点）

“一个用离散音频 token 条件、另一个用最后层 hidden 条件”这句话**只对 stream-app 的两个 LarkStudio 模型成立**：

| 体系 | 模型 | LM 条件接口（实际实现） |
|---|---|---|
| stream-app（独立实验 App） | `larkstudio-small-0.6b-v1`（0.6B） | **离散音频 token**：采样出的 code 查 `conditioner/cond-token.f16[16384,1024]` 得 1024 维条件 |
| stream-app（独立实验 App） | `larkstudio-base-v2`（4B） | **最后层 hidden**：consume 对齐的 2560 维 hidden，经 `mu/mu.mnn`（2560→2800→SiLU→1024）投影为条件 |
| 产品/研究 App | `public-mixed-v2`（公开 Mixed，约3.106B） | **离散 token**：16385 词表 code → `aux/codebook.f32`＋`aux/weight.f32` 投影 |
| 产品/研究 App | `student-mixed-v1`（26层学生，0.6B级） | **离散 token**（同一合同），音乐头/适配器未训练 |
| 研究合同（未实现） | `hidden-sequence`（外部私有 Qwen 提案） | **最后层 hidden 序列**，predictor 对齐，**只有示例 JSON，没有任何已接入实现** |

三个不可混淆的边界（详见 §6）：
1. stream-app 的 4B hidden 路线是**已随模型包交付并跑通的实际实现**；
2. `configs/conditioning/hidden-sequence.example.json` + `docs/HIDDEN_STATE_CONDITIONING.md` 是**计划中的外部 Qwen hidden 条件设计**，未接入任何 App，未提供权重；
3. 两者对齐定义不同（实际 4B 是 consume 对齐；提案示例是 predictor 对齐），**部署时不能互换**。

## 1. stream-app 两个模型的实际接口

代码入口：`runtime/include/levo/experimental/StreamLab.hpp`（`LevoStreamLab` 命名空间，实验专用，两个旧 App 均不包含它）；规格表：`docs/STREAM_LAB.md`“两个模型契约”一节；实验登记：`experiments/catalog.json`（`independent-stream-lab`，模型 `28L-H1024+22L-H1200` / `36L-H2560+39L-H1200`）。

### 1.1 共同合同

- token/条件速率 25Hz＝条件帧率 25Hz，一一对应（无时序上采样）。
- DiT 窗口 256 帧＝10.24 秒，hop 192 帧＝7.68 秒，context 64 帧＝2.56 秒；每 latent 帧 1920 样本；VAE 输入 `[64,256]`（CHW latent），输出 `2×491520`（48kHz 立体声 10.24 秒）。
- DiT 输入每行 1200 维＝`mask 48 | context latent 64 | 条件 1024 | 噪声 latent 64`；`attention_mask` 256×256；2 步 Euler、CFG 1.5（batch=2，b0 无条件分支条件置零，速度场合成 `v_uncond + 1.5(v_cond − v_uncond)`）。可选单分支（batch=1，无 CFG）。
- 前缀统一 513 位置：`start` 行＋511 歌词位＋1 风格行；整体舍入 BF16 后作为 prefill 输入（small `[513,1024]`，base `[513,2560]`，`MNN::Express::_Const` 形状 `{513,1,width}`）。
- 采样：temperature 0.95、topK 250；**stream-app 源码默认 seed 42**（`stream-app/entry/src/main/ets/pages/Index.ets`，v0.1.17 起默认；CLI `-Seed 2307` 仅用于复现旧配方）；**2307 是历史学生原型／旧配方种子**（随机适配器 seed 2307、历史 120 秒成绩），不是当前 App 默认；**无 D1 CFG**；`sampleMusicCode()` 从 16384 个 code＋可选 EOS 中采样，EOS 提前结束，总样本数＝实际 token 数×1920；`suppressEos` 选项用于定长时长实验。
- 生命周期：0.6B 一轮只有一套 D1 与 KV，DiT/VAE 首块创建后共驻；4B 按块分别创建/释放 DiT 与 VAE。两种不可混称。

### 1.2 0.6B（`larkstudio-small-0.6b-v1`）——离散音频 token 条件

- D1：Qwen3 结构 28 层、hidden 1024、FFN 3072；实际参数 784,969,728；**扩展词表 168214，输入/头不共享**；W4/g64 主体＋W8 头＋BF16 输入表。
- 原始词表映射（`StreamLab.hpp` `musicVocabulary()`）：输入音频 ID＝`151830+code`；**EOS 输出位＝151765**；音频 logits 基址 151830。
- 可选音乐头裁剪（`native-bench/StreamLabHeadCrop.cpp`，产物 `head-range.json`，仅限 small）：`firstRetainedClass=151765`、`eosOutput=0`、`inputAudioBase=151830`，两种合法形态 `classes=16449/audioOutputBase=65` 或 `classes=16385/audioOutputBase=1`；裁剪保留 EOS 与完整输入 embedding，校验真实保留 logits。**裁剪只改输出头布局，输入侧仍用 151830 基址。**
- 条件生成（`Prior::next()`，token 模式）：decode 前向输入 `{151830+previous}` 得 logits → 采样 code → **查 `conditioner/cond-token.f16` 第 code 行**得 1024 维条件。即条件是“采样出的离散 code 的训练查表”，不是 LM hidden。`prefillPositions=513`；`hidden_states` 默认关闭（`"hidden_states", !small || smallHidden`）。
- 实验模式 `smallCondition="hidden-consume"`：打开 hidden 输出改走 hidden 路线（见 1.3 同款 consume 逻辑），是 CLI/App 里的显式实验开关；**App 默认固定 token 查表**（`docs/STREAM_LAB.md`：“当前App固定2步、token查表；保留原7步与hidden条件等CLI研究入口，未静默切换”）。
- 风格：512 维 float32 NPY（MuQ-MuLan 文本分支，0.6B 默认 `muq-text-warm-pop.npy`）＋`conditioner/artist.f32` 首行 256 维拼成 768，经 `conditioner/genre2start.f32`（H×768）投影成第 512 位置的风格行。歌词用 `conditioner/tokenizer.mtok`，前导换行、`\n` 字面量转换、≤511 token、不足补 ID 0、超限报错。
- bundle 校验：`StreamLab.hpp` `inspect()` 检查 `model-bundles/larkstudio-small-0.6b-v1/model-bundle.json` 声明（llm 28 层/H1024/FFN3072，dit 22 层/H1200/FFN4800/30 头）与逐资产文件大小；SHA256 由 `tools/deploy_stream_app.ps1` 部署时核验。权重不在仓库内。

### 1.3 4B（`larkstudio-base-v2`）——最后层 hidden 条件（consume 对齐）

- D1：Qwen3 结构 36 层、hidden 2560、FFN 9728；实际参数 3,675,457,536；**音乐词表 16385**；同 W4/g64＋W8＋BF16 配方。
- 词表映射：**输入音频 ID＝`1+code`；EOS 输出位＝0**；audioBase=1。与 0.6B 的 offset/EOS/embedding **不能互套**。
- `hidden_states` 恒开启（同上配置表达式）。
- 条件生成（`Prior::next()` else 分支，源码注释 `// consume-aligned hidden, as in supplied 4B specification`）：token 0 从 prefill logits 采样；随后每步前向输入 `{code+inputAudioBase}`（即把刚采样的 code 送回模型），**同一次 forward 的 logits 用于采样下一 token，其最后层 hidden 即本 token 的条件**；`LevoHiddenResearch::copySingleStepInto(..., SingleStepLayout::Channels1x1)` 复制 `[1,H,1,1]` FP32 图输出到 2560 维条件缓冲。注意：这里没有“为读 hidden 而额外 forward”——前向本身推进 KV 并产出双输出。
- 每窗口投影（`run()` choice==1 分支）：`Graph projector(root+"/mu/mu.mnn", ...)`，输入缓冲 2048×2560、输出 2048×1024（静态形状），本窗只消费前 256 行；即 **2560→2800→SiLU→1024 的训练投影**（规格见 `docs/STREAM_LAB.md`）。0.6B 不需要该 mu 投影；`genre2start` 是 D1 风格前缀投影，不能删除。
- 风格：同 1.2 的 NPY/artist/genre2start 管线，但 4B 默认 `tanhai.npy`；前缀 `[513,2560]`。
- bundle 校验：`inspect()` 声明 llm 36 层/H2560/FFN9728，dit 39 层/H1200/FFN4800/30 头；同上由部署脚本核 SHA256。
- 时长上限：small 300 秒（longRun 7500 帧）/base 120 秒（longRun 3000 帧），`validateDuration()` 与 bundle `runtime.maxFrames` 双重约束。

### 1.4 已测边界（不得外推）

- 0.6B 出音乐仅用户主观试听确认（2026-11-13 反馈“正常，有音乐”），无客观音质/歌词对齐/风格匹配评测；运行态 JSON 固定 `musicQualityClaimed=false`、无歌词时 `diagnosticOnly=true`。
- 4B/0.6B 速度、RTF、内存数字见 `docs/STREAM_LAB.md` 及各 STREAM_* 报告；**不要把 0.6B 的线程/调度结论套到 4B，也不要把 stream-app 的测速套到产品 App**（AGENTS.md 明令）。

## 2. 计划中的外部 Qwen hidden 条件设计（未实现）

- 合同示例：`configs/conditioning/hidden-sequence.example.json`（`contractId=levo-hidden-sequence-research-v1`，`scope` 自述 "EXAMPLE ONLY"）：`conditioningType=llm_last_layer_sequence`、layout BTH、`hiddenOutputName=hidden_states`、`hiddenPoint=post_final_norm`、**`tokenAlignment=predictor`**、`prefixPositions=514`、`eosPolicy=exclude`、25Hz→25Hz `one_to_one`、`conditionWidth=1024`、`conditionerKind=trained_projection`、 conditioner/diffusion 训练状态 `unknown`、三个 SHA256 均为 null。
- 设计文档：`docs/HIDDEN_STATE_CONDITIONING.md`（对齐定义、工具链、接入顺序）与 `docs/HIDDEN_CONDITIONING_SPEED.md`（0.6B 骨干上的 hidden 收集/投影算子真机优化，合成投影权重，非训练 conditioner）。
- 检查工具：`python tools/inspect_hidden_conditioning.py --contract configs/conditioning/hidden-sequence.example.json --seconds 60`，输出 `currentAppCompatible=false`、`trainingQualityVerified=false`；可复用 helper：`runtime/include/levo/experimental/HiddenStateTap.hpp`（`copySingleStepInto`、`Channels1x1`）与 `FramewiseAffine.hpp`（批量 1×1 线性投影 primitive）。
- **该设计与 stream-app 4B 实现的关键差异**：
  - 对齐：提案是 **predictor**（条件取位置 `P−1…P+T−2`，prefill 最后位置的 h₀ 就是第一个生成 token 的条件；T 个 token＝1 次 prefill＋T−1 次 decode）；stream-app 4B 实现是 **consumed**（条件取位置 `P…P+T−1`，最后采样的 token 也必须送回模型；T 个 token＝1 次 prefill＋T 次 decode）。`docs/HIDDEN_STATE_CONDITIONING.md` 明确两种定义均写了 CPU 对齐测试，**已训练模型不能在部署时换定义**。
  - 归一化取点：示例假设 `post_final_norm`；若训练用 pre-norm 必须改取点。
  - EOS：提案 `eosPolicy=exclude`；实际实现各自不同（见 §3）。
  - H、prefix 位置数等一切维度必须来自私有训练配置，“禁止猜 Qwen 3B 的 H”（示例里的 2560/514 只是示例）。
- 接入前置（按 `docs/HIDDEN_STATE_CONDITIONING.md` “下一位Agent接入顺序”）：私有 LM 权重＋config＋norm 取点＋对齐定义＋EOS 策略；**配套训练过的 conditioner 权重**与 DiT forward；Codec/VAE 身份；固定 token 的参考 hidden/condition/latent 样本；strict checkpoint 加载；MNN `llmexport.py` 双输出导出；先单窗 10.24 秒再 60 秒。缺 conditioner 权重时保留算子实验接口，**不得用随机 Linear/补零冒充**。

## 3. EOS 与词表速查

| 模型 | 输出词表 | 音频输出基址 | EOS 输出位 | 输入音频基址 | 条件来源 |
|---|---|---|---|---|---|
| stream 4B | 16385 | 1 | 0 | 1 | consume hidden→mu.mnn 投影 |
| stream 0.6B 原始 | 168214 | 151830 | 151765 | 151830 | code 查 cond-token.f16 |
| stream 0.6B 裁剪 | 16449 或 16385 | 65 或 1 | 0 | 151830（不变） | 同上 |
| 产品公开 Mixed | 16385 | 0（logits 末 16385 个） | 16384 | 前缀嵌入表（16386 行起） | codebook＋weight/bias 投影 |
| 学生 26 层 | 16385 | — | 16384（`eos_output_id`） | music_offset 起的嵌入 | 同一 token 合同，头未训练 |

产品 App 的 EOS 细节（`runtime/include/levo/MixedLm.hpp` `generatePublicTokens`）：`token==16384` 即停止；定长诊断用 `logits[16384]=-1e30` 抑制（`eosSuppressedForFixedLengthDiagnostic`）。

## 4. 产品/研究 App 的两条 token 链（对照，勿与 stream-app 混淆）

- 公开 Mixed（`public-mixed-v2`，`configs/profiles/public-mixed-v2.json`）：Llama 接口 36 层 hidden 2048 FFN 11008，约 3,106,035,712 参数（**勿称完整官方 4B 双 LM**）；前缀 953 位置（600 歌词＋1 EOT＋251 pad＋100 风格＋1 BOS，双分支条件/无条件，`runtime/include/levo/Conditioner.hpp` `prepareMusicPrefix`）；条件表 `audiolm.condition_provider.conditioners.description/type_info.output_proj.weight`（BF16、2048 维），歌词段落 `[verse]` 等映射 token 151646 起；temperature 0.9、topK 50、近期重复惩罚；可选 LM CFG 1.5（双实例）。
- 学生（`student-mixed-v1` + `tools/export_diagnostic_student.py`）：26 层剪枝 Qwen3-0.6B，`music_trained:false`、随机适配器 seed 2307；前缀 512 歌词＋1 风格＋BOS＝514（`native-bench/ChainBench.cpp:15`、`native-bench/ChainComparison.cpp:74`）；`eos_output_id=16384`、`music_offset=text_rows+32`、`bos_input_id=text_rows+32+16384`。
- 两者条件合同一致（`levo-mixed-1rvq-25hz-64ch-48k-v1`，`runtime/include/levo/ModelBundle.hpp` 强校验），离散 code 经 `aux/codebook.f32(16384×32)`＋`aux/weight.f32(1024×32)`＋`aux/bias.f32` 线性组合成 1024 维条件（`runtime/include/levo/MixedCodec.hpp` `LevoPublicCodecMain`）。**LM hidden 从不直接送 DiT**；MNN 图虽有 `hidden_states` 输出，产品链路只用 logits。

## 5. 未知项（不得假设）

1. 外部私有 Qwen hidden 设计的真实 hiddenSize、norm 取点、对齐（示例的 predictor 未经私有训练方确认）、EOS 策略、conditioner 结构——全部待私有配置提供。
2. LarkStudio 两包的训练出处只有“随包声明”，仓库不含权重与训练日志；4B 音乐质量无任何已记录评测，0.6B 仅主观确认。
3. `mu.mnn`、`cond-token.f16`、`genre2start.f32` 等随包文件的内部数值未在仓库复现；接入新包时仍需按 manifest 逐资产 SHA256。
4. stream 0.6B `hidden-consume` 实验是否对应任何训练接口未知；默认仍为 token 查表。
5. "4B" 命名歧义：stream 4B 参数 3,675,457,536；产品公开 Mixed 约 3.106B；两者是**不同模型、不同词表、不同条件接口**，任何参数量/速度/质量结论不可跨体系引用。

## 6. 转换与接入要求（硬边界）

- 新条件接口＝新不可变 bundle＋新 `modelId`，保留原模型与共享 Codec 身份；不改 token offset、不静默 reshape（`runtime/include/levo/ModelBundle.hpp` 的合同校验、AGENTS.md 模型不可变条款）。
- 缺权重不得用随机张量补位；`student-mixed-v1` 的随机适配器是显式声明的诊断件，不能当训练音乐模型（`musicTrained:false` 守卫在 `LevoBundle::load`/`ModelCatalog.hpp` 强制）。
- hidden 路线需要新 runtime adapter 与 conditioner 组件，重签 App 一次；`hidden-sequence` JSON **不是**可直接导入的 model-bundle。
- 训练定义决定部署对齐：predictor/consumed 二选一，部署侧不可切换。

## 7. 具体验证步骤（新 Agent 入手清单）

```powershell
# 1) 通读规格与实现（勿整读大文件，用 rg 定位）
rg -n "consume-aligned|cond-token|musicVocabulary|hidden-consume" runtime/include/levo/experimental/StreamLab.hpp
rg -n "consume|predictor" docs/HIDDEN_STATE_CONDITIONING.md
rg -n "larkstudio|两个模型契约" docs/STREAM_LAB.md

# 2) 合同/配置静态核对
python tools/inspect_hidden_conditioning.py --contract configs/conditioning/hidden-sequence.example.json --seconds 60
python -m unittest discover -s tests -v          # 行为回归

# 3) 图输出验证（接入真实包后）
#    MNN load 前配置 {"hidden_states":true}；forward 后用 HiddenStateTap::copySingleStepInto
#    核对 [1,H,1,1] FP32 与 hiddenOutputName/宽度；同轨迹比较 logits 与 hidden。

# 4) stream-app 实机（需已部署模型包）
#    tools/deploy_stream_app.ps1 逐资产 SHA256；App 内模型切换后用 inspect() 就绪检查；
#    0.6B 验证 token 模式（默认）与 hidden-consume（实验开关）分别出块；
#    4B 验证 mu 投影每窗输出 1024 维条件形状与 EOS=0 行为。
```

报告口径：任何运行需记录有效音频时长、阶段/整链 RTF、请求配方、HAP/模型哈希、内存口径与前后台状态；结果只写 `reports/levo-test-report.json`（保留历史），不得覆盖。

## 8. 快速索引

| 主题 | 文件 |
|---|---|
| stream 条件实现 | `runtime/include/levo/experimental/StreamLab.hpp`（`Prior::next`/`prefix`/`run`） |
| stream 规格表 | `docs/STREAM_LAB.md` |
| 头裁剪 | `native-bench/StreamLabHeadCrop.cpp`（`head-range.json` 字段见 43–45 行） |
| hidden 提案 | `configs/conditioning/hidden-sequence.example.json`、`docs/HIDDEN_STATE_CONDITIONING.md`、`docs/HIDDEN_CONDITIONING_SPEED.md` |
| hidden helper | `runtime/include/levo/experimental/HiddenStateTap.hpp`、`FramewiseAffine.hpp` |
| 产品 token 链 | `runtime/include/levo/MixedLm.hpp`、`MixedCodec.hpp`、`Conditioner.hpp`、`MusicPipeline.hpp` |
| 学生导出 | `tools/export_diagnostic_student.py`、`native-bench/ChainComparison.cpp` |
| 模型合同 | `runtime/include/levo/ModelBundle.hpp`、`ModelCatalog.hpp`、`configs/profiles/*.json` |
| 实验登记 | `experiments/catalog.json` |
