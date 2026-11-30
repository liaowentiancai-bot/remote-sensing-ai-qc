# 实验与复现

以下命令从仓库根目录执行。首页的主要实测数字对应这里的完整方法、参数和数据说明。 [返回项目首页](../README.md)

[公开实验数据](results/README.md)提供逐图 CSV、逐批 GPU 计时、实景报告和数据与权重摘要。[CPU 小样本](quickstart_sample.md)可以用本机生成的输入和权重试跑工作台的融合、报告和下载流程。

## 多模态复核

1. 从首页打开归档校准裁片，也可以在一项已完成的融合任务中选择「送去视觉复核」。普通融合结果会缩放至长边最多 512 像素，并在匹配的原始、融合预览上检查有重叠的候选区域。框坐标以页面预览的像素网格为准。
2. 选择「只看融合图」「前后对照」或「对照加规则证据」，发起本地视觉检查。程序发送真实对齐裁片给本机 Ollama。模型只返回类别和观察依据，候选框来自程序的固定划分。规则的线段或局部信号若能定位，会另显示规则位置。
3. 查看每个候选区域的模型与规则结果，再确认或驳回。结果和人工意见分别存档，可追溯任务、模型摘要、输入方式与复核时间。规则与模型任一指出问题或无法判断，保留为待复核候选。模型离线、超时或返回无效结构时，任务状态会明确提示。

默认使用本机 Ollama 的 `qwen3.5:9b`。`YINGJIAN_VISION_MODEL` 可指定已安装的本地视觉模型，`YINGJIAN_OLLAMA_URL` 默认为 `http://127.0.0.1:11434`，`YINGJIAN_VISION_TIMEOUT` 默认为 45 秒。`YINGJIAN_DATA_DIR` 可指定校准集及报告目录，默认 `outputs/vision-calibration`。 [Ollama 视觉输入](https://docs.ollama.com/capabilities/vision) · [Ollama 结构化输出](https://docs.ollama.com/capabilities/structured-outputs)

### 受控评测结果

从三份已完成的 WV3 归档样本融合产物取 9 个裁片，包括 3 个保持原样的对照、3 个接缝注入、3 个叠影注入。对照标签和注入位置随实验保存。规则及模型使用同一候选裁片，标签不进入模型上下文。该数据集用于校准和展示，实际采集场景的人工标注验收另需采样。

| 方法 | 明确检出 / 6 | 误报 | 建议人工复核 / 9 | 其中无法判断 |
| --- | ---: | ---: | ---: | ---: |
| 固定规则 | 5 | 0 | 5 | 0 |
| 模型 · 只看融合图 | 2 | 0 | 9 | 7 |
| 模型 · 前后对照 | 1 | 0 | 1 | 0 |
| 模型 · 对照加规则证据 | 0 | 0 | 2 | 2 |
| 固定规则 + 对照加证据模型 | 5 | 0 | 6 | 1 |

本轮辅助策略保持 5 个明确检出，新增 1 个复核候选。27 次本机模型调用均得到有效结构，更多上下文在本轮未带来明确检出提升。评测中的「误报」统计错误的明确缺陷判断，无法判断单列，待复核数量是人工工作量的代理指标。逐片记录保留真实标签、模型判断、用时和规则证据。启动本地服务后可从 `GET /api/vision/evaluation/files/evaluation.json` 查看记录。

使用已保存的校准集重跑三组上下文对照。重新生成校准集前，先用 `tools.import_h5_scenes` 导入带来源标签的归档 WV3 图块，再在工作台完成其中三景的融合。

```powershell
python -m tools.eval_vision --build
python -m tools.eval_vision --modes fused pair evidence --output outputs/vision-calibration/evaluation.json
```

### 轻量复核模型

用原始与融合影像的残差和边缘特征拟合逻辑回归，再在校准集确定送人工的阈值。共构造 99 例，48 例留出评估含 16 个不做缺陷注入的对照和 32 个已知注入缺陷。拟合、校准、留出按图块分组。两份 H5 缺少地理场景 ID，已核对图块哈希，场景独立性仍待验证。

| 策略 | 送人工 / 48 | 已知缺陷漏送 / 32 |
| --- | ---: | ---: |
| 全审 | 48 | 0 |
| 固定规则 | 7 | 25 |
| 固定规则 + 轻量模型 | 25 | 9 |

组合策略在这批留出样本上减少了 16 个规则漏送，多送 18 个复核。校准集上的零漏送没有在留出集复现。按这批样本 2/3 为已知缺陷的构成，全部已知缺陷仍送审时，最多减少 1/3 的复核量。此次评测衡量送审数量。实际复核工时与现场缺陷检出率需另测。轻量模型保留在离线实验里，工作台继续让人工确认。

```powershell
python -m tools.eval_qc_gate --fit-h5 data/train_wv3.h5 --holdout-h5 data/test_wv3.h5 --checkpoint outputs/wv3-pilot/raw_pan/best.pt
```

逐例报告和冻结阈值位于 `outputs/qc-gate/`。复跑使用项目的原始 PAN 引导权重。拟合使用归档的 64×64 图块，留出输入是 `valid_wv3.h5` 中的 20 张 256×256 图块。程序排除工作台已展示的四张，再从每张融合结果取一个 64×64 裁片构造案例。上面的示例命令使用 `data/test_wv3.h5` 作为该归档文件的本地路径。

### GGPNet 影像准备

融合服务把高分辨率全色影像（PAN）与低分辨率多光谱影像（MS）融合为八波段影像。模型基于梯度引导思路，使用 PyTorch 实现普通与空洞卷积分支、门控级联和残差融合。

## 本地运行

Python 3.11 或更新版本。使用 GPU 时，先选择与驱动匹配的 PyTorch 版本。以默认配置启动单进程工作台。

```powershell
python -m pip install -r requirements.txt
.\tools\start_workbench.ps1
```

在浏览器打开 `http://127.0.0.1:8011/`。API 文档在 `/docs`。本轮评测准备了 9 个复核校准裁片、4 个归档 WV3 融合用样本，以及训练权重和中间结果。复现时按下文生成这些本地文件，可用 `GGP_CHECKPOINT` 指定权重文件。服务会显示实际使用的引导分支和设备。

| 配置 | 默认值或用途 |
| --- | --- |
| `GGP_CHECKPOINT` | `outputs/wv3-pilot/raw_pan/best.pt`，使用内部验证损失较低的原始 PAN 引导模型 |
| `GGP_EVALUATION_DIR` | `outputs/wv3-pilot/eval` |
| `GGP_STATE_DIR` | `outputs/workbench`，持久化影像、任务和产物 |
| `GGP_DEVICE` | `auto`。Windows 启动脚本也接受 `-Device cpu` 或 `-Device cuda` |
| `GGP_MAX_FILE_BYTES` | 单个上传文件 512 MiB |
| `GGP_OLLAMA_URL`、`GGP_OLLAMA_MODEL` | 可选，连接已有的本地 Ollama 模型生成结构化草稿。默认使用可离线运行的规则草稿。 [Ollama 结构化输出](https://docs.ollama.com/capabilities/structured-outputs) |

## 处理流程

1. 导入一对北向 PAN 和 MS GeoTIFF。模型接收 1 波段 PAN 与 8 波段 MS，按 WV3 波段顺序和接近 4:1 的像元分辨率设计。预检检查 CRS、相交范围、波段、可读的来源标签和样本边缘的残余位移。预检通过的影像可进队列，疑似错配保留待复核。
2. 提交单景或批量任务。Worker 将 MS 重采样到 PAN 网格，按带边缘余量的窗口运行模型，只写出每个窗口的核心区域。产物包含共同覆盖区的 GeoTIFF、同区对照 PNG、JSON 报告。GeoTIFF 保留 PAN 网格的 CRS 与仿射变换，以 `-9999` 写出无效像元，并附波段信息。报告提供覆盖率、降尺度光谱和接缝诊断。 [GDAL 地理变换](https://gdal.org/en/stable/tutorials/geotransforms_tut.html) · [Rasterio 窗口化读写](https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html)
3. 相同 `Idempotency-Key` 与相同批次参数返回原有任务。键与任务在同一 SQLite 事务中写入。Worker 重启后重新排队中断任务，尝试序号隔离产物，任务绑定权重 SHA-256。界面可下载发布后的影像与报告，也可用同一权重重跑失败项。
4. 草稿可通过规则或可选的 Ollama 生成。规则支持「选择全部通过预检的影像」和「选择当前勾选的影像」。界面核对草稿后仍由用户提交。报告中的异常说明来自已记录的检查证据。

归档 H5 样本有真实遥感像素，缺少原始地理参考。演示将它们放入独立的像素坐标网格，来源、GeoTIFF 标签和质检报告均有标注。导入真实地理产品时请使用同景配对影像。当前服务按单人本地工作台提供。

## 模型对照与实测结果

在 RTX 5060 Ti 上使用归档的 1,080 张 64×64 训练图块，固定随机种子和内部划分（864 训练、216 验证），分别训练 Sobel 与原始 PAN 引导 6 个 epoch。两组共享模型形状、初始化种子、损失与训练预算。另一个归档 H5 的 20 张 256×256 图像用于留出评估，指标取逐图均值。两个文件的身份和划分索引均有记录。归档没有场景 ID，场景级互斥和与官方测试集身份的关系尚无法确认。

| 方法 | PSNR ↑ | SAM ↓ | ERGAS ↓ |
| --- | ---: | ---: | ---: |
| 归档 H5 自带的 LMS | 27.0731 dB | 5.8341° | 7.1283 |
| Sobel 引导 | 29.6780 dB | 6.1231° | 5.2578 |
| 原始 PAN 引导 | 30.5843 dB | 5.8314° | 4.7783 |

本轮原始 PAN 引导比 LMS 高 3.5112 dB，SAM 变化很小。Sobel 引导的 PSNR 有改善，SAM 增大。样本量和单种子设置适合做本轮对照，换数据或训练预算后需要复验。归档评估使用 H5 已提供的 `lms`。工作台部署从原始 MS 以双线性插值构造 LMS。地理产品的质检数字和上述有真值结果分别解读。降分辨率和全分辨率数据可参考 PanCollection。 [PanCollection WV3](https://github.com/liangjiandeng/PanCollection#1-the-training-and-testing-datasets-for-worldview-3)

实际结果保存在 `outputs/wv3-pilot/eval`，包括 `metrics.json`、`metrics.csv`、`preview.png` 和 `samples.npz`。训练目录保留权重、配置、输入与源码 SHA-256、划分索引和每轮损失。相同种子重复运行时，CUDA 指标会有小幅浮动。

另取归档样本 12，固定原始 PAN 权重和 256×256 输入，在 CPU 两线程下测得整区端到端耗时 0.251 s。128 像素分块使用 16 和 32 像素余量时分别为 0.273 和 0.369 s，相对整区输出的归一化平均绝对差异约为 0.000119 和 0.000121。32 像素余量降低了该样本的最大差异。此处衡量分块输出与整区输出的差异。PyTorch 通道注意力在空间维度使用全局平均池化，分块会改变上下文统计。详细结果见 `outputs/tile-comparison/wv3-chip.json`。

### 真实 WorldView-3 窗口实测

从原始 14,860×14,860 的 PAN 资产读取连续 4096×4096 窗口，与同景 1024×1024、八波段 MS 配对。两个输入均保留 EPSG:32647、仿射变换及有效像元掩膜。RTX 5060 Ti 上以 512 像素推理窗、每侧 32 像素余量处理 100 个块。16,777,216 个输出像元均有效，从预检到 GeoTIFF 和预览写出耗时 **38.15 秒**，CUDA PyTorch 峰值已分配 **225.13 MiB**、峰值已保留 **402 MiB**，模型加载时间单列。采样接缝两侧的跨边界与相邻像元跳变均值分别为 138.948 和 139.013 DN。

在同一输入的 1024×1024 有效子窗上，用整窗推理输出作参照。每侧 32 像素余量将分块接缝带的归一化平均绝对差从 **0.013168** 降到 **0.0000342**。这个指标衡量同一模型的拼接偏差。真实原始分辨率影像缺少同分辨率 MS 真值，融合 PSNR 仍由带真值的降分辨率 H5 评估。公开 ARD 产品的 DN 预处理与归档训练图块有差异，本次使用 10000 的归一化上限。 [数据来源](https://registry.opendata.aws/maxar-open-data/)

```powershell
python -m tools.fetch_worldview_scene
python -m tools.benchmark_large_scene
python -m tools.export_scene_detail --pan outputs/large-scene/source/pan.tif --ms outputs/large-scene/source/ms.tif --fused outputs/large-scene/tiled/fused.tif --window 1420 1380 400 400 --output docs/images/worldview3-detail.png --source 'Processed from Maxar Open Data Program | 10400100A4C67F00 | 2025-02-14 | CC BY-NC 4.0'
```

资源来源、权重摘要、原始计时和窗口内对照见 `outputs/large-scene/benchmark.json`。同目录的 `tiled/` 保存 GeoTIFF、预览和独立质检报告。

### WorldView-3 原生资产全幅验收

同一份公开 ARD PAN/MS 资产全幅跑通。PAN 栅格为 **14,860×14,860**，MS 为 3715×3715。处理 1156 个核心窗口，输出网格和 CRS 与 PAN 一致。共 156,253,101 个有效像元，覆盖占 70.76%，其余写为 `NoData`。八波段融合 GeoTIFF 为 **3.90 GB**。

在 RTX 5060 Ti 上，从预检到压缩写出、光谱检查、接缝检查和预览生成，共耗时 **467.75 秒**。数据获取和权重加载单列。PyTorch CUDA 峰值已分配 **225.13 MiB**，峰值已保留 **418 MiB**，以 PyTorch 分配器统计为准。12 处采样接缝的跨边界跳变均值为 139.297 DN，邻近位置为 143.619 DN。以同一资产内 1024×1024 单次推理输出为参考，32 像素余量将接缝带平均绝对差从 0.012910 降到 0.0000343。归一化单位、真实地物边缘对该统计的影响和逐窗记录都保存在报告里。

```powershell
python -m tools.fetch_worldview_scene --whole-asset --output-dir outputs/large-scene/full/source
python -m tools.benchmark_large_scene --source-dir outputs/large-scene/full/source --output-dir outputs/large-scene/full
```

本机保留原始 PAN/MS 下载，可给获取命令加 `--local-source outputs/large-scene/full-originals` 从本地重建。完整报告位于 `outputs/large-scene/full/benchmark.json`，融合产物位于 `outputs/large-scene/full/tiled/`。验收涵盖公开目录中该条目发布的一对原生栅格资产。 [STAC 资产记录](https://maxar-opendata.s3.amazonaws.com/events/Earthquake-Myanmar-March-2025/ard/47/122022102203/2025-02-14/10400100A4C67F00.json)

### CUDA 推理对照

将同一权重导出为 FP32 与 FP16 ONNX，用 RTX 5060 Ti 上的 PyTorch CUDA 和 ONNX Runtime CUDA 比较。输入是 20 张带真值的 256×256 WV3 留出图块。表中吞吐来自预热后五轮同步计时，输入与输出驻留 GPU。显存是 Windows 采样的进程专用 GPU 内存峰值。

| 运行时 | Batch 1 图块/秒 | Batch 1 显存 | Batch 4 图块/秒 | Batch 4 显存 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 246.01 | 243.5 MiB | 114.11 | 1167.5 MiB |
| PyTorch FP16 | 567.32 | 205.5 MiB | 562.10 | 317.5 MiB |
| ONNX Runtime FP32 | 171.34 | 321.5 MiB | 177.09 | 707.5 MiB |
| ONNX Runtime FP16 | 455.90 | 239.5 MiB | 757.91 | 371.5 MiB |

同为 FP16、每批 4 张时，ONNX Runtime CUDA 测得 **757.91 图块/秒**，PyTorch CUDA 为 **562.10 图块/秒**，稳态吞吐比约 **1.35×**。相对同批量 PyTorch FP32 的逐图 PSNR 最大绝对变化约 0.00064 dB。ONNX 首次推理约 52–61 秒。完整影像的载入、掩膜、拼接和 GeoTIFF 压缩由原生资产基准单独测量。 [逐批计时](results/cuda_inference.json) · [部署基准](../deployment_benchmark.md)

## 复现和学习

在确认使用许可后准备本地 `data/train_wv3.h5` 与留出文件 `data/test_wv3.h5`。训练与评估的 H5 使用 `gt`、`lms`、`pan` 三个 NCHW 数组。导入工作台的示例另外使用低分辨率 `ms`。数据和权重保留在本机。

```powershell
python tools/inspect_h5.py --file data/train_wv3.h5
$trainArgs = @('--train-file','data/train_wv3.h5','--valid-file','data/train_wv3.h5',
    '--train-samples','864','--valid-samples','216','--epochs','6','--batch-size','16',
    '--learning-rate','0.0005','--feature-channels','16','--iterations','2',
    '--blocks-per-stage','2','--seed','3047','--split-seed','3047','--device','auto')
python train.py @trainArgs --guidance sobel --output-dir outputs/wv3-pilot/sobel
python train.py @trainArgs --guidance raw_pan --output-dir outputs/wv3-pilot/raw_pan
python evaluate.py --data-file data/test_wv3.h5 --compare sobel=outputs/wv3-pilot/sobel/best.pt --compare raw_pan=outputs/wv3-pilot/raw_pan/best.pt --output-dir outputs/wv3-pilot/eval
python -m tools.import_h5_scenes --data-file data/test_wv3.h5 --indices 0 4 7 12
python -m pytest -q
```

从 [Sobel 固定核](../model/blocks.py)、[网络前向](../model/network.py) 到 [评测指标](../metrics.py) 依次读。先手算一个 3×3 图块的梯度，再跟踪 PAN 和 LMS 的形状，最后用[逐图 CSV](results/wv3_per_image.csv)选一个 PSNR 改善而 SAM 变差的样本，解释空间细节与光谱保真为何需要分开衡量。工作台结构见[项目实现](../README.md#项目实现)。

### 三个工程问题

1. **为什么这轮原始 PAN 引导的 PSNR 更高？** 比较的是相同预算下的两组训练，原始 PAN 一路保留强度与低频信息，Sobel 梯度幅值一路强调局部变化。信息保留差异是一个可以用失败样本和更多种子继续验证的解释。看逐图 PSNR 和 SAM，区分像素误差与波段向量夹角。
2. **为什么增加分块余量以后还有误差？** 注意力通过 `AdaptiveAvgPool2d(1)` 汇总当前输入的每通道均值。地物组成不同的窗口会产生不同的通道权重。余量可给卷积补足块边上下文，整区和每个窗口的池化统计仍会不同。可在一个放得进显存的窗口上，分别比较接缝附近和块内的误差。 [通道注意力](../model/blocks.py)
3. **如何处理 10 GB 的高分二号影像？** 先适配传感器。高分二号的 MS 有蓝、绿、红、近红外四个波段，当前 WV3 权重需要八波段输入，换四波段模型时应重新核验配准、归一化和融合质量。大文件可由队列引用已落盘影像或对象存储 COG。推理限制窗口尺寸、批量和 GPU 并发，CPU 分块写出 BigTIFF 并保留 NoData，按报告核对覆盖、接缝、显存与磁盘空间。当前页面的单文件上传限制为 512 MiB，基准脚本可以直接处理本地 GeoTIFF。 [高分二号波段参数，GB/T 42190—2022 表 A.1](https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202503/P020250319110688608898.pdf) · [窗口读写](https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html)
