"""Export a trusted GGPNet checkpoint and compare matched CUDA inference paths."""

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from data import PansharpeningDataset, describe_h5, file_sha256
from evaluate import validate_holdout
from metrics import METRIC_NAMES, image_metrics
from model.inference import restore_model


METHODS = ("torch_fp32", "torch_fp16", "ort_fp32", "ort_fp16")
MIB = 1024 * 1024


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def configure_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. CPU fallback would invalidate this benchmark.")
    torch.cuda.init()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def export_models(checkpoint: dict, shape: tuple, destination: Path) -> dict:
    import onnx

    batch, channels, height, width = shape
    if channels != checkpoint["model_config"]["ms_channels"]:
        raise ValueError("Dataset MS bands do not match the checkpoint")
    artifacts = {}
    for precision, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        model = restore_model(checkpoint, "cuda").to(dtype=dtype)
        lms = torch.zeros(batch, channels, height, width, device="cuda", dtype=dtype)
        pan = torch.zeros(batch, 1, height, width, device="cuda", dtype=dtype)
        path = destination / f"ggpnet_{precision}.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                model, (lms, pan), path, dynamo=False, opset_version=17, external_data=False,
                input_names=["lms", "pan"], output_names=["fused"],
                dynamic_axes={name: {0: "batch", 2: "height", 3: "width"} for name in ("lms", "pan", "fused")},
            )
        onnx.checker.check_model(path)
        artifacts[precision] = {
            "file": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size,
            "dtype": str(dtype), "onnx_version": onnx.__version__, "opset": 17,
        }
    return artifacts


class _PdhValue(ctypes.Union):
    _fields_ = [("integer", ctypes.c_longlong), ("decimal", ctypes.c_double)]


class _PdhFormatted(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("value", _PdhValue)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("formatted", _PdhFormatted)]


class DedicatedGpuMemory:
    """Read this process's dedicated WDDM bytes across physical GPU instances."""

    def __init__(self) -> None:
        self.pdh = ctypes.WinDLL("pdh.dll")
        self.query = ctypes.c_void_p()
        self.counter = ctypes.c_void_p()
        self.pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        self.pdh.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
        ]
        self.pdh.PdhGetFormattedCounterArrayW.argtypes = [
            ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p,
        ]
        self.pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        self.pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)):
            raise OSError("Could not open a WDDM process memory query")
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(self.counter)):
            self.close()
            raise OSError("The WDDM process memory counter is unavailable")
        self.prefix = f"pid_{os.getpid()}_"

    def __call__(self) -> int | None:
        if self.pdh.PdhCollectQueryData(self.query):
            return None
        size = ctypes.c_ulong()
        count = ctypes.c_ulong()
        self.pdh.PdhGetFormattedCounterArrayW(
            self.counter, 0x400, ctypes.byref(size), ctypes.byref(count), None,
        )
        if not size.value:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        status = self.pdh.PdhGetFormattedCounterArrayW(
            self.counter, 0x400, ctypes.byref(size), ctypes.byref(count), buffer,
        )
        if status:
            return None
        items = ctypes.cast(buffer, ctypes.POINTER(_PdhItem))
        readings = [
            item.formatted.value.integer for item in items[:count.value]
            if item.name.startswith(self.prefix) and item.formatted.status in (0, 1)
        ]
        return sum(readings) if readings else None

    def close(self) -> None:
        self.pdh.PdhCloseQuery(self.query)


class MemoryReading:
    """Sample memory during a separate replay so polling does not affect latency."""

    def __init__(self) -> None:
        self.windows_counter = None
        if os.name == "nt":
            try:
                self.windows_counter = DedicatedGpuMemory()
            except OSError:
                pass
        self.stop = threading.Event()
        self.readings = []
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.scope = "whole CUDA device used bytes (includes other processes)"
        self.baseline = self.read_device()
        if self.windows_counter:
            value = self.windows_counter()
            if value is not None:
                self.scope = "benchmark PID WDDM dedicated GPU bytes"
                self.baseline = value

    @staticmethod
    def read_device() -> int:
        free, total = torch.cuda.mem_get_info("cuda:0")
        return total - free

    def collect(self) -> None:
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(0.02)

    def sample(self) -> None:
        if self.scope.startswith("benchmark PID"):
            value = self.windows_counter()
        else:
            value = self.read_device()
        if value is not None:
            self.readings.append(value)

    def finish(self) -> dict:
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.windows_counter:
            self.windows_counter.close()
        peak = max([self.baseline, *self.readings])
        return {
            "scope": self.scope, "samples": len(self.readings),
            "baseline_mib": self.baseline / MIB, "peak_mib": peak / MIB,
            "incremental_mib": (peak - self.baseline) / MIB,
            "poll_interval_ms": 20,
        }


class CudaOrtRunner:
    def __init__(self, path: Path, half: bool) -> None:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(f"CUDA Execution Provider is missing: {ort.get_available_providers()}")
        ort.preload_dlls(directory=str(Path(torch.__file__).resolve().parent / "lib"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        provider_options = {
            "device_id": "0", "use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC",
            "prefer_nhwc": "1",
        }
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=[("CUDAExecutionProvider", provider_options)],
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"ONNX Runtime did not initialize CUDA: {self.session.get_providers()}")
        self.session.disable_fallback()
        self.providers = self.session.get_providers()
        self.options = self.session.get_provider_options()["CUDAExecutionProvider"]
        self.version = ort.__version__
        self.dtype = np.float16 if half else np.float32

    def bind(self, lms: torch.Tensor, pan: torch.Tensor, output: torch.Tensor | None = None):
        if output is None:
            output = torch.empty_like(lms)
        tensors = lms, pan, output
        dtype = torch.float16 if self.dtype == np.float16 else torch.float32
        if any(tensor.device != torch.device("cuda:0") or tensor.dtype != dtype or not tensor.is_contiguous()
               for tensor in tensors):
            raise ValueError("ORT tensors must be contiguous CUDA:0 tensors with the model's precision")
        if lms.ndim != 4 or pan.shape != (lms.shape[0], 1, *lms.shape[2:]) or output.shape != lms.shape:
            raise ValueError("ORT tensors must use matching NCHW spatial and batch dimensions")
        binding = self.session.io_binding()
        for name, tensor in (("lms", lms), ("pan", pan)):
            binding.bind_input(name, "cuda", 0, self.dtype, tuple(tensor.shape), tensor.data_ptr())
        binding.bind_output("fused", "cuda", 0, self.dtype, tuple(output.shape), output.data_ptr())

        def predict() -> torch.Tensor:
            self.session.run_with_iobinding(binding)
            return tensors[2]

        return predict


def nearest_rank(values: list[float], quantile: float) -> float:
    if not values or not 0 < quantile <= 1:
        raise ValueError("Percentile needs observations and a quantile in (0, 1]")
    return sorted(values)[math.ceil(len(values) * quantile) - 1]


def latency_summary(rounds: list[list[float]], batch: int) -> dict:
    times = [value for measurements in rounds for value in measurements]
    tile_count = len(times) * batch
    seconds = sum(times) / 1000
    return {
        "rounds": rounds, "call_count": len(times), "tile_count": tile_count,
        "median_batch_ms": statistics.median(times), "p95_batch_ms": nearest_rank(times, 0.95),
        "tiles_per_second": tile_count / seconds,
        "round_tiles_per_second": [len(values) * batch * 1000 / sum(values) for values in rounds],
    }


def compare_to_baseline(result: dict, baseline: dict) -> dict:
    psnr = result["quality"]["psnr"]
    baseline_psnr = baseline["quality"]["psnr"]
    references = {sample["sample_index"]: sample["psnr"] for sample in baseline["samples"]}
    tile_deltas = [
        abs(sample["psnr"] - references[sample["sample_index"]])
        for sample in result["samples"]
        if sample["psnr"] is not None and references[sample["sample_index"]] is not None
    ]
    memory, baseline_memory = result["memory"], baseline["memory"]
    return {
        "throughput_ratio": result["latency"]["tiles_per_second"] / baseline["latency"]["tiles_per_second"],
        "psnr_delta_db": psnr - baseline_psnr if psnr is not None and baseline_psnr is not None else None,
        "max_abs_tile_psnr_delta_db": max(tile_deltas, default=None),
        "sampled_peak_memory_delta_mib": memory["peak_mib"] - baseline_memory["peak_mib"]
        if memory["scope"] == baseline_memory["scope"] else None,
    }


def benchmark_worker(args, source: PansharpeningDataset, checkpoint: dict) -> None:
    dtype = torch.float16 if args.method.endswith("fp16") else torch.float32
    batch, half = args.batch, dtype == torch.float16
    if len(source) % batch:
        raise ValueError(f"Batch {batch} must divide {len(source)} tiles so no sample is dropped")
    memory = MemoryReading()
    torch.cuda.reset_peak_memory_stats()
    memory.thread.start()
    runtime_stats = {}
    try:
        startup_started = time.perf_counter_ns()
        lms = source.lms.to("cuda", dtype=dtype)
        pan = source.pan.to("cuda", dtype=dtype)
        if args.method.startswith("ort"):
            runtime = CudaOrtRunner(args.output_dir / f"ggpnet_{args.method.split('_')[1]}.onnx", half)
            output = torch.empty_like(lms[:batch])

            def bind(lms_batch, pan_batch):
                return runtime.bind(lms_batch, pan_batch, output)

            runtime_stats = {"onnxruntime": runtime.version, "providers": runtime.providers, "cuda_options": runtime.options}
        else:
            model = restore_model(checkpoint, "cuda").to(dtype=dtype)

            def bind(lms_batch, pan_batch):
                return lambda: model(lms_batch, pan_batch)

        offsets = range(0, len(source), batch)
        calls = [bind(lms[i:i + batch], pan[i:i + batch]) for i in offsets]
        with torch.inference_mode():
            torch.cuda.synchronize()
            prepared = time.perf_counter_ns()
            calls[0]()
            torch.cuda.synchronize()
            initialized = time.perf_counter_ns()
            for i in range(1, args.warmup):
                calls[i % len(calls)]()
            torch.cuda.synchronize()
            for call in calls:
                call()
            torch.cuda.synchronize()
    finally:
        memory_stats = memory.finish()
    memory_stats.update({
        "torch_allocator_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
        "torch_allocator_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
    })
    with torch.inference_mode():
        measurements = []
        for _ in range(args.repeats):
            round_times = []
            for call in calls:
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                call()
                torch.cuda.synchronize()
                round_times.append((time.perf_counter_ns() - started) / 1_000_000)
            measurements.append(round_times)
        quality_rows = []
        for offset, call in zip(offsets, calls):
            prediction_tensor = call()
            torch.cuda.synchronize()
            batch_predictions = prediction_tensor.float().clamp(0, 1).cpu().numpy()
            if not np.isfinite(batch_predictions).all():
                raise ValueError(f"{args.method} produced nonfinite predictions")
            for index, prediction in enumerate(batch_predictions, offset):
                metrics = image_metrics(prediction, source.gt[index].numpy(), ratio=args.ratio)
                quality_rows.append({"sample_index": source.indices[index], **{
                    name: value if value is not None and math.isfinite(value) else None
                    for name, value in metrics.items()
                }})
    mean_quality = {}
    for key in METRIC_NAMES:
        values = [row[key] for row in quality_rows if row[key] is not None]
        mean_quality[key] = statistics.fmean(values) if values else None
    write_json(args.output_dir / f"{args.method}_b{batch}.json", {
        "method": args.method, "batch": batch, "runtime": runtime_stats,
        "startup": {
            "model_and_gpu_inputs_ms": (prepared - startup_started) / 1_000_000,
            "first_inference_ms": (initialized - prepared) / 1_000_000,
        },
        "memory": memory_stats, "latency": latency_summary(measurements, batch),
        "quality": mean_quality, "samples": quality_rows,
    })


def run_benchmark(args, checkpoint: dict) -> None:
    dataset = describe_h5(args.data_file)
    model_config = checkpoint["model_config"]
    indices = list(range(dataset["sample_count"]))
    holdout = validate_holdout(checkpoint, dataset, indices, args.scale)
    if any(len(indices) % batch for batch in args.batches):
        raise ValueError("All batch sizes must divide the sample count")
    dimensions = tuple(dataset["arrays"]["lms"]["shape"])
    artifacts = export_models(checkpoint, (1, *dimensions[1:]), args.output_dir)
    runtime = {
        "os": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0), "vram_mib": torch.cuda.get_device_properties(0).total_memory / MIB,
    }
    del checkpoint
    torch.cuda.empty_cache()
    groups = {}
    failures = []
    for batch in args.batches:
        results = {}
        for method in args.methods:
            status_path = args.output_dir / f"{method}_b{batch}.json"
            command = [
                sys.executable, "-m", "tools.benchmark_onnx",
                "--data-file", str(args.data_file), "--checkpoint", str(args.checkpoint),
                "--output-dir", str(args.output_dir), "--scale", str(args.scale), "--ratio", str(args.ratio),
                "--repeats", str(args.repeats), "--warmup", str(args.warmup), "--method", method, "--batch", str(batch),
            ]
            worker_log = status_path.with_suffix(".log")
            try:
                with worker_log.open("wb") as stream:
                    subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError as error:
                failures.append({"method": method, "batch": batch, "exit_code": error.returncode, "log": worker_log.name})
                print(f"{method} batch={batch} failed; see {worker_log}", flush=True)
                continue
            results[method] = json.loads(status_path.read_text(encoding="utf-8"))
            latency = results[method]["latency"]
            print(f"{method} batch={batch}: {latency['tiles_per_second']:.1f} tiles/s", flush=True)
        if "torch_fp32" in results:
            baseline = results["torch_fp32"]
            for result in results.values():
                result["vs_torch_fp32"] = compare_to_baseline(result, baseline)
        groups[str(batch)] = results
    write_json(args.output_dir / "benchmark.json", {
        "environment": runtime, "dataset": dataset, "sample_indices": indices, "checkpoint": {
            "path": str(args.checkpoint.resolve()), "sha256": file_sha256(args.checkpoint),
            "model_config": model_config,
            "holdout_check": holdout,
        },
        "artifacts": artifacts, "batch_results": groups, "failures": failures,
        "protocol": {
            "lms_shape": dimensions, "pan_shape": dataset["arrays"]["pan"]["shape"],
            "scale": args.scale, "ratio": args.ratio, "tf32_enabled": False, "warmup_calls": args.warmup,
            "measured_full_passes": args.repeats, "additional_untimed_memory_passes": 1,
            "latency": "GPU-resident inputs and outputs, host clock bracketed by full CUDA device synchronization",
            "output": "ORT I/O Binding reuses one GPU output batch; eager PyTorch allocates its output on each call",
            "excluded_costs": ["H5 loading", "GPU transfers", "session creation", "GeoTIFF IO", "reprojection", "stitching"],
            "memory": "fresh worker per method and batch, dedicated process memory where available; sampled, not exact peak",
            "quality": "same archived reduced-resolution reference tiles; mean per tile after clipping predictions to [0,1]",
        },
    })
    if failures:
        raise SystemExit(1)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("requires an integer >= 1")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-sizes", dest="batches", nargs="+", default=[1, 4], type=positive_int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--warmup", default=10, type=positive_int)
    parser.add_argument("--repeats", default=5, type=positive_int)
    parser.add_argument("--scale", default=2047.0, type=float)
    parser.add_argument("--ratio", default=4.0, type=float)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--batch", default=1, type=positive_int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_cuda()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.method:
        benchmark_worker(args, PansharpeningDataset(args.data_file, args.scale), checkpoint)
    else:
        run_benchmark(args, checkpoint)


if __name__ == "__main__":
    main()
