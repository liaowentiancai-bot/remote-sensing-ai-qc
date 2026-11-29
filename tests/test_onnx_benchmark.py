from pathlib import Path

import numpy as np
import pytest
import torch

from model.network import GGPNet, GGPNetConfig
from tools.benchmark_onnx import CudaOrtRunner, compare_to_baseline, export_models, latency_summary, nearest_rank


def test_latency_reports_batch_percentiles_and_tile_throughput() -> None:
    result = latency_summary([[1, 2], [3, 4]], batch=2)
    assert result["call_count"] == 4
    assert result["tile_count"] == 8
    assert result["median_batch_ms"] == 2.5
    assert result["p95_batch_ms"] == 4
    assert result["tiles_per_second"] == 800
    assert result["round_tiles_per_second"] == pytest.approx([4000 / 3, 4000 / 7])
    with pytest.raises(ValueError):
        nearest_rank([], 0.95)


def test_baseline_comparison_joins_by_sample_and_keeps_memory_scopes_distinct() -> None:
    baseline = {
        "latency": {"tiles_per_second": 50},
        "quality": {"psnr": 30},
        "samples": [{"sample_index": 0, "psnr": 30}, {"sample_index": 1, "psnr": 30}],
        "memory": {"scope": "process", "peak_mib": 20},
    }
    candidate = {
        "latency": {"tiles_per_second": 100},
        "quality": {"psnr": 30},
        "samples": [{"sample_index": 1, "psnr": 31}, {"sample_index": 0, "psnr": 29}],
        "memory": {"scope": "whole_device", "peak_mib": 22},
    }
    assert compare_to_baseline(candidate, baseline) == {
        "throughput_ratio": 2, "psnr_delta_db": 0, "max_abs_tile_psnr_delta_db": 1,
        "sampled_peak_memory_delta_mib": None,
    }


def test_cuda_export_matches_at_untraced_batch_and_spatial_size(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is optional")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("ONNX Runtime CUDA wheel is an optional benchmark dependency")

    config = GGPNetConfig(ms_channels=8, feature_channels=4, iterations=1, blocks_per_stage=1, guidance="raw_pan")
    torch.manual_seed(7)
    model = GGPNet(config).cuda().eval()
    checkpoint = {"model_config": vars(config), "model_state": model.state_dict()}
    artifacts = export_models(checkpoint, (1, 8, 16, 16), tmp_path)
    lms = torch.rand(2, 8, 32, 24, device="cuda")
    pan = torch.rand(2, 1, 32, 24, device="cuda")
    for precision, dtype, tolerance in (("fp32", torch.float32, 1e-4), ("fp16", torch.float16, 2e-3)):
        runner = CudaOrtRunner(tmp_path / artifacts[precision]["file"], half=precision == "fp16")
        lms_device, pan_device = lms.to(dtype), pan.to(dtype)
        with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
            torch.cuda.synchronize()
            result = runner.bind(lms_device, pan_device)()
            torch.cuda.synchronize()
            actual = result.float().cpu().numpy()
            expected = model.to(dtype)(lms_device, pan_device).float().cpu().numpy()
        assert runner.providers[0] == "CUDAExecutionProvider"
        assert actual.shape == (2, 8, 32, 24)
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
