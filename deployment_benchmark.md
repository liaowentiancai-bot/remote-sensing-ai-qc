# GGPNet ONNX CUDA 部署实测

2026-11-29 在 RTX 5060 Ti 16 GB 上，同一权重、FP16、每批 4 张的 256×256 图块驻留 GPU。预热后，ORT CUDA 跑到 **757.91 图块/秒**，PyTorch CUDA 为 **562.10 图块/秒**，吞吐比为 **1.35×**。进程专用显存采样峰值分别为 **371.5 MiB** 和 **317.5 MiB**，批延迟 P95 分别为 **5.874 ms** 和 **7.753 ms**。

## 运行条件

- Windows x64，Python 3.14.0，NVIDIA 驱动 596.36，PyTorch 2.11.0+cu128，CUDA 12.8，cuDNN 9.19，ONNX 1.23.2，ONNX Runtime GPU 1.25.1。PyTorch 和 ORT 均关闭 TF32。ORT 选择 CUDA Execution Provider，使用启发式卷积搜索、NHWC 内部布局偏好及 I/O Binding，复用一个 GPU 输出批次。PyTorch 使用预加载 GPU 输入和 eager 推理。 [CUDA 提供程序选项](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)
- 两种精度都来自同一 `outputs/wv3-pilot/raw_pan/best.pt`。导出为 opset 17，LMS、PAN、融合输出均为 NCHW，空间尺寸和批大小为动态轴，LMS 固定 8 波段、PAN 固定 1 波段。权重、导出文件和 H5 的 SHA-256 记录在原始报告。
- 完整评估使用旧版 `valid_wv3.h5` 的 20 张 256×256 WorldView-3 降分辨率图块，索引 0 至 19。训练切分检查通过。H5 预先读取，LMS 输入直接取 H5 提供的 `lms`，DN 截断至 [0, 2047] 并归一化。质量分数按图块计算后取算术平均，输出截断至 [0,1]，GT 取 H5 中同编号参考。
- 每种精度、运行时和批大小在独立进程启动，预热 12 批，测量 5 轮，每轮 20 张。计时每批开始和结束均同步 CUDA，P95 按实际 100 批或 25 批计算。吞吐以 100 张除以累计推理时间。表中显存来自 Windows WDDM 的 PID 专用显存，每约 20 ms 采样，包含该进程的 CUDA 上下文、驻留张量和运行时分配，峰值为采样值。首次推理单独计时，起点在模型与 GPU 输入准备完成之后。

## 图块推理结果

| 运行时 | 批大小 | 张/秒 | 相对同批 Torch FP32 | 批延迟中位数 ms | 批延迟 P95 ms | PID 峰值 MiB | PSNR dB | 首次推理 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch CUDA FP32 | 1 | 246.01 | 1.00× | 3.860 | 5.442 | 243.5 | 30.584321 | 0.173 |
| PyTorch CUDA FP16 | 1 | 567.32 | 2.31× | 1.688 | 2.055 | 205.5 | 30.584382 | 0.261 |
| ORT CUDA FP32 | 1 | 171.34 | 0.70× | 5.711 | 6.313 | 321.5 | 30.584321 | 60.938 |
| ORT CUDA FP16 | 1 | 455.90 | 1.85× | 2.076 | 2.770 | 239.5 | 30.584388 | 59.255 |
| PyTorch CUDA FP32 | 4 | 114.11 | 1.00× | 35.611 | 37.034 | 1167.5 | 30.584321 | 0.211 |
| PyTorch CUDA FP16 | 4 | 562.10 | 4.93× | 7.120 | 7.753 | 317.5 | 30.584388 | 0.238 |
| ORT CUDA FP32 | 4 | 177.09 | 1.55× | 21.463 | 30.428 | 707.5 | 30.584321 | 53.737 |
| ORT CUDA FP16 | 4 | 757.91 | 6.64× | 5.181 | 5.874 | 371.5 | 30.584388 | 51.578 |

每批 4 张时，ORT FP16 的 5 轮吞吐范围为 742.98–778.65 图块/秒，同批 PyTorch FP32 为 108.93–122.95 图块/秒。同批 FP16 对照下，ORT 的进程专用显存采样峰值高 54.0 MiB。在有真值的这 20 张降分辨率图块上，以同批 PyTorch FP32 为参照，ORT FP16 平均 PSNR 变化 **+0.000067 dB**，逐图最大绝对变化 **0.000639 dB**。

跨批大小对照中，ORT FP16 每批 4 张的吞吐为实测最快 PyTorch FP32 设置的 **3.08×**，该基线为每批 1 张、246.01 图块/秒，采样峰值低 128.0 MiB。相对实测最快的 PyTorch FP16 设置，每批 1 张、567.32 图块/秒，吞吐比为 **1.34×**，该基线的采样峰值低 166.0 MiB。批大小 1 下，PyTorch FP16 的 P95 和采样显存均最低。实测 ORT 首次调用耗时 51.58–60.94 秒。

图块基准衡量预热后 GPU 驻留推理。原生资产的预检、读写、推理和质检由现有 PyTorch GeoTIFF 工作流单独计时。带真值的留出融合评测与注入缺陷的受控送审评测也各有记录。 [原生资产全幅验收](./docs/reproduction.md#worldview-3-原生资产全幅验收) · [机器可读报告](./docs/results/README.md)

本机 TensorRT 提供程序探测在加载时报告 `nvinfer_10.dll` 缺失（Windows 错误 126）。本报告列出成功启用的 ORT CUDA、PyTorch CUDA 两种运行时。探测日志见 `outputs/onnx-deployment/provider-placement.log`。原始结果的批大小 1 模型准备耗时因初版计时变量冲突记为 `null`，首次推理、稳态吞吐和其他指标使用各自的测量值，计时代码已修正。

## 复现

使用已安装 CUDA 版 PyTorch 和项目依赖的 Python 3.14。示例命令将新增依赖限定于工作目录下，`$dataset` 应设置为上述 20 图块归档的实际路径。若 H5Py 已在当前 Python 环境中安装，可从 `PYTHONPATH` 去掉 `outputs/.wv3-deps`。

```powershell
python -m pip install --target outputs/.onnx-deps onnx==1.23.2 onnxruntime-gpu==1.25.1 ml_dtypes==0.7.0
$env:PYTHONPATH = 'outputs/.onnx-deps;outputs/.wv3-deps'
python -m tools.benchmark_onnx `
  --checkpoint outputs/wv3-pilot/raw_pan/best.pt `
  --data-file $dataset --output-dir outputs/onnx-deployment `
  --batch-sizes 1 4 --warmup 12 --repeats 5
```

原始数据、每轮和每个图块指标在 `outputs/onnx-deployment/benchmark.json`。同目录下的 `ggpnet_fp32.onnx` 为 123,196 字节，`ggpnet_fp16.onnx` 为 70,464 字节。代码入口为 `tools/benchmark_onnx.py`。

`tests/test_onnx_benchmark.py` 在同一台 GPU 上通过 3 项检查，包含 FP32 和 FP16 对未参与导出的 2×32×24 批次与非正方形输入的输出一致性。
