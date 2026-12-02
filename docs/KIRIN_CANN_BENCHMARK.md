# Kirin9050 CANN 真机基准

实验用独立 CLI 测量 VAE 风格卷积图。合成图使用种子 42、128 通道、FP32 接口和固定 NCHW 形状。三层图包含 K1、扩张率为 3 的 K7、K1 和两个 ReLU。权重和输入由脚本生成，ONNX Runtime CPU 提供数值参考。

## 真机结果

CMM-AL00，设备报告 Kirin9050，CANN Kit 版本为 111.636.120.010。远程 Linux 使用已有 OMG 导出可移植 OM，请求 FP16 权重。三个产物均完成 SHA-256 核验后传入手机。使用 HIAI_F、High 模式，请求 NPU 并禁用运行时 fallback。设备保持亮屏。每个模型运行一次首次推理和三次预热推理。

| 图 | 时间位置数 | Build 含构造 | 首次 RunSync | 预热 RunSync 中位 | 预热含拷贝中位 | 相对 CPU 参考 L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单层 K1 | 4096 | 663.11 ms | 2.21 ms | 0.80 ms | 0.93 ms | 0.0360% |
| 三层卷积 | 4096 | 17.19 ms | 3.50 ms | 2.27 ms | 2.41 ms | 0.0577% |
| 三层卷积 | 16384 | 13.45 ms | 8.11 ms | 7.91 ms | 8.69 ms | 0.0577% |

首张图的 Build 包含会话首次 CANN 初始化。该进程采样 RSS 峰值为 **140.85 MiB**。未采集 NPU 私有工作区和逐算子硬件轨迹。以上为合成子图基准，语音质量、产品 VAE 和音乐整链 RTF 各需独立测量。

## 自动调优

远程 ATC 将 ONNX 转成 OM 或指定 SoC 的 OMC。ATC 的算子调优选项以当前安装版本的 `atc --help` 和该 SoC 的支持范围为准。旧版昇腾 ATC 文档中的 `--auto_tune_mode=RL,GA` 有独立的硬件和版本要求。 [华为模型转换示例](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-model-conversion-example/) [昇腾 ATC 调优参数](https://www.hiascend.com/document/detail/zh/canncommercial/5046/inferapplicationdev/atctool/atlasatc_16_0101.html)

手机侧的自动调优在 CANN Kit 编译阶段启用 `HMS_HiAIOptions_SetTuningMode(AUTO)` 和 `HMS_HiAIOptions_SetTuningCacheDir`。对照固定 HIAI_F、High 和禁用 fallback，按关闭、开启、复用缓存、关闭依次重启探针。两次关闭均通过，两个调优设置接口均返回 0，开启后六次 Build 均返回 1。设备日志报告 profiling 服务无法初始化输出路径。预建 `.profiling` 后重试仍失败。本轮没有可比较的调优后时延。 [CANN Kit 调优 API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/cannkit/)

## 复现

在准备端用 Python 安装 `numpy`、`onnx` 和 `onnxruntime`。在 Git 仓库根目录运行。

```sh
python tools/benchmark_kirin_cann.py fixtures work/synthetic
```

将脚本、生成的 `fixtures.json` 与三个 ONNX 复制到远程隔离目录。远端旧 OMG 可按下式转换可移植 OM。远端已配置 ATC 时，可另建实验目录生成 Kirin9050 OMC。

```sh
python3 benchmark_kirin_cann.py convert . --compiler omg --target om --toolkit-status <omg-status-json>
python3 benchmark_kirin_cann.py convert . --compiler atc --target omc --platform Kirin9050
```

取回 `compiled/` 后，将编译产物和本地 FP32 夹具打包，并在 DevEco 的 HarmonyOS 工具链中构建 `levo_stream_npu_probe`。

```sh
python tools/benchmark_kirin_cann.py pack work/synthetic work/phone
cmake --build native-build --target levo_stream_npu_probe
```

将 `work/phone/` 的文件及探针传到 HDC 的独立测试目录。以下命令比较同模型的普通加载与辅助调优。

```sh
hdc shell 'chmod 755 /data/local/tmp/cann-bench/levo_stream_npu_probe'
hdc shell '/data/local/tmp/cann-bench/levo_stream_npu_probe /data/local/tmp/cann-bench /data/local/tmp/cann-bench/control.json --device-default'
hdc shell '/data/local/tmp/cann-bench/levo_stream_npu_probe /data/local/tmp/cann-bench /data/local/tmp/cann-bench/tune.json --auto-tune'
```

若能获得同一模型的原始 ONNX 和 FP32 参考，可用 `existing` 准备定长单输入、单输出的图。编译器需要读取参与计算的常量权重。无法访问手机权重时，可用这套合成图验证工具链，或者从有权使用的原始 checkpoint 重新导出做模型验证。
