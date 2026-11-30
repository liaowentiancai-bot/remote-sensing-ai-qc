# 实验数据与性能记录

这些表和 JSON 来自项目的本地实验档案。它们保留了用于核对结论的数值和配置，路径统一为仓库相对路径。

| 文件 | 可以核对的内容 |
| --- | --- |
| [逐图融合指标 CSV](wv3_per_image.csv) | 20 张 256×256 留出图块，每张各有归档 H5 自带的 LMS、Sobel 引导、原始 PAN 引导三行。PSNR、SAM、ERGAS 和归一化 RMSE 均为逐图值。 |
| [来源与配置清单 JSON](manifest.json) | 训练与留出 H5、两份历史 checkpoint、训练源码的 SHA-256，以及训练配置、评估索引和逐方法均值。 |
| [CUDA 推理计时 JSON](cuda_inference.json) | 两个运行时、两种精度和两种批大小的 8 组结果。每组保留 5 轮的逐批计时（毫秒）、吞吐、显存采样摘要、误差与启动数据。 |
| [WorldView-3 实景处理 JSON](worldview3_pipeline.json) | 4096×4096 窗口和 14,860×14,860 原生资产全幅的来源、SHA-256、耗时、PyTorch 显存、输出网格和接缝对照。全幅来自一对公开资产。 |
| [受控缺陷筛查 JSON](controlled_qc.json) | 99 个构造案例的分组统计和 48 个留出案例的逐例送审决定。组合策略送审 25 例，覆盖 32 个已知注入缺陷中的 23 个。 |

## 如何核对与复跑

- **数据。** [PanCollection 的 WV3 下载区](https://github.com/liangjiandeng/PanCollection#1-the-training-and-testing-datasets-for-worldview-3) 提供上游数据入口。历史实验用本地归档的 `train_wv3.h5` 和 `valid_wv3.h5`。复跑时留出文件放到 `data/test_wv3.h5`。公开入口的文件与历史归档是否逐字节一致尚未确认，请核对清单中的 SHA-256。实景资产可通过 [STAC 条目](https://maxar-opendata.s3.amazonaws.com/events/Earthquake-Myanmar-March-2025/ard/47/122022102203/2025-02-14/10400100A4C67F00.json) 和项目下载脚本取得，来源与使用范围见 [NOTICE](../../NOTICE.md)。
- **权重。** 归档权重对应清单中的历史 SHA-256。新生成的权重按[复现步骤](../reproduction.md#复现和学习)从训练数据和配置训练。CUDA 训练有非确定性，新训练产物可能有不同摘要和评估结果。报告文件只含数值、配置和来源摘要。
- **源码。** 清单列出了可用于复跑的公开提交。训练归档的五个源码摘要均与该提交对应文件的 Git 内容一致。后续基准档案保留了运行配置和产物摘要，代码版本的证据以清单中已核对的范围为准。
- **公开 CSV。** 60 条结果与原始 CSV 的数值一致。清单中分别记录原始档案摘要和发布表的 UTF-8、LF 换行摘要。按模型分组取四项指标的算术均值，可核对 README 的质量数据。

[完整复现说明](../reproduction.md) · [CPU 小样本](../quickstart_sample.md) · [部署基准解读](../../deployment_benchmark.md)
