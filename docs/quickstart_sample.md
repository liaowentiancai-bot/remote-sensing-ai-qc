# CPU 小样例

在仓库根目录使用 Python 3.11 或更新版本，建议先启用虚拟环境。

```bash
python -m pip install -r requirements.txt
python -m tools.run_smoke_sample
```

依赖安装后，示例可离线运行。脚本临时生成一张 128×112 的单波段 PAN 和一张 32×28 的八波段 MS，使用固定种子初始化一份未训练的 GGPNet 权重。两张影像中的像素和投影位置均为合成测试数据。脚本通过进程内的 FastAPI 客户端调用实际上传、预检、任务和下载接口，所有推理在 CPU 完成。

成功后终端显示 `CPU smoke passed`，产物保存在 `outputs/smoke-sample/`。可用 `--output-dir` 指定其他目录。

| 文件 | 查看内容 |
| --- | --- |
| `fused.tif` | 128×112 八波段栅格。脚本复读并检查 EPSG:32650、PAN 像元网格、波段顺序和 NoData。 |
| `preview.png` | 同区 PAN、上采样 MS 和模型输出的并排预览。 |
| `report.json` | 实际下载的作业报告，包含输入来源、预检、有效像元和接缝诊断。 |

这次运行验证本地工作流及文件结构。样例使用未训练的权重，输出仅用于功能检查。真实融合质量、全幅耗时和质检评测使用各自的数据与训练权重。配置和复跑命令见[实验与复现](reproduction.md)。WorldView-3 影像来源和读取范围见[原始 STAC 资产](https://maxar-opendata.s3.amazonaws.com/events/Earthquake-Myanmar-March-2025/ard/47/122022102203/2025-02-14/10400100A4C67F00.json)。带真值图块和训练数据说明见[PanCollection](https://github.com/liangjiandeng/PanCollection#1-the-training-and-testing-datasets-for-worldview-3)。
