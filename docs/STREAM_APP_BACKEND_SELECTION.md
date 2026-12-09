# stream-app 阶段算力后端选择（fail-closed）

更新于 2026-12-09。stream-app 新增每个阶段独立选择 CPU/NPU 的实验入口，并把“后端是否支持”做成运行时单一事实来源。当前结论：**CPU 全链可用；NPU 三阶段均未接入，选择被禁用并拒绝，绝不静默回退 CPU。**

## 支持矩阵

| 阶段 | 支持后端 | NPU 状态 |
| --- | --- | --- |
| 前缀计算 Prefill | CPU | 未接入：应用运行时没有在线前缀捕获→HIAI OM 分组执行→KV 交接链路；现有 NPU 证据仅为 native-bench 固定 fixture 回放（prefix.f32＋参考 logits） |
| 自回归解码 Decode | CPU | 未实现：缺少逐 token KV 追加的 NPU 执行与 CPU 兼容 KV 格式；4B（隐层 2560·hidden-projector）与 0.6B（token 1024·cond-token 查找）条件路径不同，不可互相替代 |
| 分块扩散 DiT | CPU | 未接入：native-bench 已有整图 22 层 DiT OM 探针（2 步 CFG 模板/混合 fixture），但应用内缺少在线条件拼装（masks/context/mu/x）与 DiT OM 执行路径 |

## Fail-closed 行为

- `run()` 启动即调用 `validateBackendSelection`：未知后端字符串与任何 NPU 选择都会在生成开始前直接报错拒绝，不会静默改用 CPU。
- NAPI `start` 在设置 busy 之前执行同一校验；UI 端按钮对不支持组合禁用，`native.backends()` 返回支持矩阵驱动 UI，取不到矩阵时按 CPU-only 兜底显示。
- 运行状态 JSON 记录实际使用的 `backends`（prefill/decode/dit），便于报告对账。
- native-bench 的回放/探针 harness（`StreamLabNpuFullLm`、`StreamLabNpuDitReplay`）只验证离线 fixture 张量，不构成应用连通链路。

## 代码入口

| 工作 | 文件 |
| --- | --- |
| 后端校验与支持矩阵（单一事实来源） | [StreamLab.hpp](../runtime/include/levo/experimental/StreamLab.hpp) |
| NAPI `start` 校验与 `backends` 导出 | [napi_init.cpp](../stream-app/entry/src/main/cpp/napi_init.cpp) |
| TS 类型声明 | [index.d.ts](../stream-app/entry/src/main/cpp/types/libentry/index.d.ts) |
| 阶段算力选择 UI（NPU 禁用＋原因提示） | [Index.ets](../stream-app/entry/src/main/ets/pages/Index.ets) |

## 验证状态

- 本机交叉编译通过（OHOS NDK clang，含上述接口 TU），整包可编出 unsigned HAP。
- 签名证书自 2026-11-26 起过期，暂无法产出签名 HAP；**未做任何真机/在设备验证**，NPU 路径在设备上的结论以未来实测为准。
