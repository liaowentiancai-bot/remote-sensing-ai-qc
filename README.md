# 遥感影像融合与质检

这个项目源于我的毕业设计，研究方向是遥感影像全色锐化。当前版本借鉴 GGPNet 论文的梯度引导思路，将同景高分辨率全色影像（PAN）与低分辨率多光谱影像（MS）融合成保留地理坐标的八波段 GeoTIFF，并在本地工作台复核接缝与重影。 [论文与数据引用](#参考文献)

![WorldView-3 同区局部对照，依次为原始 PAN、插值后的 MS 和 GGPNet 融合结果](docs/images/worldview3-detail.png)

图中三栏对应同一处 400×400 像素窗口，MS 和融合图使用相同的显示拉伸。影像来自 Maxar Open Data Program 的 WorldView-3 `10400100A4C67F00`，拍摄于 2025-02-14，本项目进行了裁切、重采样与融合。 [原始影像条目](https://maxar-opendata.s3.amazonaws.com/events/Earthquake-Myanmar-March-2025/ard/47/122022102203/2025-02-14/10400100A4C67F00.json) · [数据来源与 CC BY-NC 4.0 许可](https://registry.opendata.aws/maxar-open-data/)

## 实测结果

| 评测 | 结果 | 条件 |
| --- | --- | --- |
| 留出图块融合质量 | 原始 PAN 引导 **30.58 dB PSNR**，H5 提供的上采样多光谱 `lms` 基线 **27.07 dB** | 20 张带真值的 256×256 WV3 降分辨率图块 |
| 全幅 GeoTIFF | **14,860×14,860**、8 波段，约 **1.56 亿有效像元**。端到端 **467.75 秒**，PyTorch CUDA 峰值分配 **225.13 MiB** | RTX 5060 Ti，单对公开 WorldView-3 ARD 资产，计时含分块读写、推理、质检和预览 |
| 接缝对照 | 32 像素边缘余量将接缝带归一化平均绝对差从 **0.01291** 降到 **0.0000343** | 同景 1024×1024 子窗，以同一模型的整窗输出为参照 |
| FP16 图块推理 | ONNX Runtime CUDA **757.91 图块/秒**，PyTorch CUDA **562.10 图块/秒**，同批吞吐 **1.35×**。进程专用显存采样峰值分别为 **371.5** 和 **317.5 MiB** | 同一权重，每批 4 张，256×256 图块与输出驻留 GPU，预热后计时 |
| 受控质检筛查 | 规则加轻量模型送审 **23/32** 个注入缺陷，固定规则送审 **7/32**。人工待复核案例分别为 **25/48** 和 **7/48**，全审需复核 **48/48** | 共 99 个受控案例，48 个用于留出评测，含 32 个注入缺陷。轻量模型用于离线评估 |

全幅实测覆盖读取、分块融合、质检和写出。融合 PSNR 来自带真值的降分辨率图块，基线直接读取 H5 中的 `lms`。质检筛查统计受控样本的缺陷送审和人工待复核数量，实际复核工时与现场缺陷检出率待测。 [机器可读报告](./docs/results/README.md) · [实验与复现](docs/reproduction.md) · [ONNX 部署实测](deployment_benchmark.md)

## 项目实现

```mermaid
flowchart LR
    A[同景 PAN 与 MS] --> B[坐标 波段及配准预检]
    B --> C[GGPNet 分块推理]
    C --> D[融合 GeoTIFF 与质检报告]
    C --> E[同区原始与融合预览]
    E --> F[规则与可选视觉模型]
    F --> G[人工复核与记录]
```

- **融合模型**使用 PyTorch 实现多感受野残差块和门控级联，支持原始 PAN 与 Sobel 梯度两种引导。 [模型实现](model/network.py)
- **影像处理**按窗口对齐 MS、运行推理并写出有效核心区，保留坐标、波段定义和 NoData。 [GeoTIFF 管线](geo.py)
- **工作台**用 FastAPI 和 SQLite 管理任务以及人工复核记录。界面同时展示原始影像、融合结果和候选异常的依据。 [服务入口](app.py) · [前端](static/index.html)

## 本地运行

建议在 Python 3.11 或更新版本的虚拟环境中执行。使用 CUDA 时，先安装与驱动兼容的 PyTorch。 [PyTorch 安装指引](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
python -m pytest tests/test_model.py -q
python -m uvicorn app:app --host 127.0.0.1 --port 8011
```

启动后在浏览器打开 `http://127.0.0.1:8011/`。首次运行可以浏览工作台和导入同景影像做预检，也可先用最小样例验证基本流程。模型测试使用程序生成的输入，可在获取训练数据前先跑。 [最小运行样例](./docs/quickstart_sample.md)

融合任务需要本项目生成的 checkpoint，默认从 `outputs/wv3-pilot/raw_pan/best.pt` 读取，也可以设置 `GGP_CHECKPOINT`。访问 `/api/health` 查看 `model_ready`。视觉复核可选用本地 Ollama，配置、配对数据格式与训练命令见 [复现说明](docs/reproduction.md)。

## 数据与项目来源

公开实景可通过 [影像获取脚本](tools/fetch_worldview_scene.py) 复现。训练与留出评测使用 PanCollection 的 WV3 H5 格式，获取数据时请核对使用许可。权重、原始影像和运行产物在本地生成或下载，仓库提供复现脚本和上方带来源标注的对照图。 [PanCollection](https://github.com/liangjiandeng/PanCollection) · [归属与使用范围](NOTICE.md)

## 参考文献

- **GGPNet 原论文。** Lanyue Liang, Tianyu Li, Guoqing Wang, et al. *Unlocking spatial textures: Gradient-guided pansharpening for enhancing multispectral imagery*. Neurocomputing, 2025, 657, 131607. 本项目借鉴其梯度引导思路，扩展了引导方式对照、窗口化融合和人工复核。 [论文 DOI](https://doi.org/10.1016/j.neucom.2025.131607) · [论文作者的代码仓库](https://github.com/sevenzero70/GGPNet_code)
- **PanCollection 的数据制备参考。** 邓良剑、冉燃、吴潇、张添敬。《遥感图像全色锐化的卷积神经网络方法研究进展》。中国图象图形学报，2023，28(1)，57–79。 [论文 DOI](https://doi.org/10.11834/jig.220540)
- **PanCollection 的评测参考。** Liang-Jian Deng, Gemine Vivone, Mercedes E. Paoletti, et al. *Machine Learning in Pansharpening: A Benchmark, From Shallow to Deep Networks*. IEEE Geoscience and Remote Sensing Magazine, 2022, 10(3), 279–315. [论文 DOI](https://doi.org/10.1109/MGRS.2022.3187652) · [PanCollection 原始引用说明](https://github.com/liangjiandeng/PanCollection#reference)
