"""
Latency and throughput benchmark for the CrossFormer transaction encoder.

Supports two variants:
  - baseline: manual attention, no compilation
  - optimized: SDPA + torch.compile(fullgraph=True)

Modes:
  - latency: measure latency at batch_size=1
  - sweep:   sweep batch sizes, measure latency + throughput + GPU utilization

Usage:
    python benchmark.py --label baseline --variant baseline --mode latency
    python benchmark.py --label sdpa_compiled --variant optimized --mode sweep --sweep-csv optimized_sweep.csv
"""

import argparse
import csv
import os
import time
import platform
import threading
from datetime import datetime
from typing import Optional, List

import torch
import pynvml

from cross_models.transaction import (
    CrossFormerConfig, CrossFormerEncoder, OptimizedCrossFormerEncoder,
    DEFAULT_FIELD_CONFIGS,
)


# ---------------------------------------------------------------------------
# Model configurations matching the spec table
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    "20M": dict(
        embed_dim=384, final_embed_dim=256, num_layers=6,
        field_num_heads=12, field_ffn_hidden_dim=768,
        seq_num_heads=12, seq_ffn_hidden_dim=768,
    ),
    "120M": dict(
        embed_dim=768, final_embed_dim=512, num_layers=8,
        field_num_heads=12, field_ffn_hidden_dim=2048,
        seq_num_heads=12, seq_ffn_hidden_dim=2048,
    ),
    "700M": dict(
        embed_dim=1536, final_embed_dim=1024, num_layers=12,
        field_num_heads=24, field_ffn_hidden_dim=4096,
        seq_num_heads=24, seq_ffn_hidden_dim=4096,
    ),
}

SEQ_LENGTHS = [32, 64, 128, 256, 512, 1024]
PRECISIONS = ["fp32", "bf16"]
LATENCY_BUDGETS_MS = [5.0, 10.0, 15.0]

LATENCY_CSV_COLUMNS = [
    "run_label", "run_timestamp", "benchmark_type",
    "device_type", "gpu_name", "torch_version", "cuda_version", "python_version",
    "model_name", "total_params", "embed_dim", "final_embed_dim", "num_layers",
    "field_num_heads", "field_ffn_hidden_dim", "seq_num_heads", "seq_ffn_hidden_dim",
    "num_fields",
    "precision", "causal_window_size", "max_seq_len", "batch_size",
    "warmup_iters", "trial_iters",
    "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "latency_p99_ms",
    "latency_min_ms", "latency_max_ms",
]

SWEEP_CSV_COLUMNS = [
    "run_label", "run_timestamp", "benchmark_type",
    "device_type", "gpu_name", "torch_version", "cuda_version", "python_version",
    "model_name", "total_params", "embed_dim", "final_embed_dim", "num_layers",
    "field_num_heads", "field_ffn_hidden_dim", "seq_num_heads", "seq_ffn_hidden_dim",
    "num_fields",
    "precision", "causal_window_size", "max_seq_len",
    "batch_size",
    "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "latency_p99_ms",
    "latency_min_ms", "latency_max_ms",
    "throughput_seqs_per_sec",
    "gpu_utilization_pct", "mem_utilization_pct",
    "gpu_mem_used_mb", "gpu_mem_total_mb",
    "nvml_samples", "actual_trials",
]

SWEEP_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]


# ---------------------------------------------------------------------------
# GPU utilization sampling via NVML
# ---------------------------------------------------------------------------

class GPUUtilSampler:
    """Background thread that polls NVML for GPU & memory utilization.

    NVML averages internally over ~1s driver windows, so we poll at 10ms
    and require measurement phases to run for >=MIN_MEASURE_SECS to ensure
    the NVML window is dominated by actual inference activity.
    """

    MIN_MEASURE_SECS = 3.0

    def __init__(self, device_index: int = 0, interval: float = 0.01):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.interval = interval
        self._samples_gpu = []
        self._samples_mem = []
        self._running = False
        self._thread = None

    def start(self):
        self._samples_gpu.clear()
        self._samples_mem.clear()
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _poll(self):
        while self._running:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                self._samples_gpu.append(util.gpu)
                self._samples_mem.append(util.memory)
            except pynvml.NVMLError:
                pass
            time.sleep(self.interval)

    @staticmethod
    def compute_min_trials(single_iter_ms: float, base_trials: int = 30) -> int:
        """Compute minimum trials needed so measurement phase >= MIN_MEASURE_SECS."""
        if single_iter_ms <= 0:
            return base_trials
        needed = int((GPUUtilSampler.MIN_MEASURE_SECS * 1000) / single_iter_ms) + 1
        return max(base_trials, needed)

    def get_stats(self) -> dict:
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        gpu_samples = self._samples_gpu or [0]
        mem_samples = self._samples_mem or [0]
        n = len(gpu_samples)
        # Drop first and last 10% of samples (ramp-up/ramp-down contamination)
        trim = max(1, n // 10)
        if n > trim * 2 + 2:
            gpu_trimmed = gpu_samples[trim:-trim]
            mem_trimmed = mem_samples[trim:-trim]
        else:
            gpu_trimmed = gpu_samples
            mem_trimmed = mem_samples
        return {
            "gpu_utilization_pct": round(sum(gpu_trimmed) / len(gpu_trimmed), 1),
            "mem_utilization_pct": round(sum(mem_trimmed) / len(mem_trimmed), 1),
            "gpu_mem_used_mb": round(mem_info.used / 1024**2, 1),
            "gpu_mem_total_mb": round(mem_info.total / 1024**2, 1),
            "nvml_samples": n,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_env_metadata(device_str: str) -> dict:
    dev = torch.device(device_str)
    idx = dev.index if dev.index is not None else 0
    return {
        "device_type": device_str,
        "gpu_name": torch.cuda.get_device_name(idx) if dev.type == "cuda" else "N/A",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "N/A",
        "python_version": platform.python_version(),
    }


def get_device_index(device_str: str) -> int:
    dev = torch.device(device_str)
    return dev.index if dev.index is not None else 0


def make_config(model_size: str, max_seq_len: int, use_bf16: bool) -> CrossFormerConfig:
    return CrossFormerConfig(
        field_configs=DEFAULT_FIELD_CONFIGS,
        max_seq_len=max_seq_len,
        causal_window_size=None,
        use_mixed_precision=use_bf16,
        **MODEL_CONFIGS[model_size],
    )


def make_dummy_input(batch_size: int, seq_len: int, config: CrossFormerConfig, device: torch.device):
    fields = []
    for fc in config.field_configs:
        fields.append(torch.randint(0, fc.num_categories, (batch_size, seq_len), device=device))
    return torch.stack(fields, dim=-1)


def write_csv_rows(filepath: str, columns: List[str], rows: List[dict], append: bool):
    file_exists = os.path.isfile(filepath)
    mode = "a" if (append and file_exists) else "w"
    with open(filepath, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if mode == "w" or not file_exists:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Model creation
# ---------------------------------------------------------------------------

def create_model(variant: str, config: CrossFormerConfig, device: torch.device,
                 compile_model: bool = True, compile_mode: str = "reduce-overhead"):
    if variant == "baseline":
        return CrossFormerEncoder(config).to(device).eval()
    model = OptimizedCrossFormerEncoder(config).to(device).eval()
    if compile_model and device.type == "cuda":
        model = torch.compile(model, fullgraph=True, mode=compile_mode)
    return model


def get_total_params(variant: str, config: CrossFormerConfig):
    cls = CrossFormerEncoder if variant == "baseline" else OptimizedCrossFormerEncoder
    return sum(p.numel() for p in cls(config).parameters())


# ---------------------------------------------------------------------------
# Latency measurement (full stats)
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_latency(model, x, warmup=20, trials=100, use_bf16=False):
    device = x.device
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for _ in range(warmup):
        with autocast_ctx:
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    if device.type == "cuda":
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
        for i in range(trials):
            start_events[i].record()
            with autocast_ctx:
                _ = model(x)
            end_events[i].record()
        torch.cuda.synchronize()
        times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    else:
        times_ms = []
        for _ in range(trials):
            t0 = time.perf_counter()
            with autocast_ctx:
                _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000)

    times_ms.sort()
    n = len(times_ms)
    return {
        "latency_mean_ms": round(sum(times_ms) / n, 4),
        "latency_median_ms": round(times_ms[n // 2], 4),
        "latency_p95_ms": round(times_ms[int(n * 0.95)], 4),
        "latency_p99_ms": round(times_ms[int(n * 0.99)], 4),
        "latency_min_ms": round(times_ms[0], 4),
        "latency_max_ms": round(times_ms[-1], 4),
    }


@torch.no_grad()
def measure_latency_with_gpu_util(model, x, gpu_sampler, warmup=10, base_trials=30, use_bf16=False):
    """Full latency stats + GPU utilization sampling during the trial phase.

    Dynamically increases trials so the measurement phase runs for at least
    MIN_MEASURE_SECS (3s), ensuring NVML's ~1s averaging window is fully
    dominated by actual inference and the GPU util numbers are accurate.
    """
    device = x.device
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    # Warmup
    for _ in range(warmup):
        with autocast_ctx:
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Estimate single-iteration time to compute min trials
    if device.type == "cuda":
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        with autocast_ctx:
            _ = model(x)
        e_ev.record()
        torch.cuda.synchronize()
        est_ms = s_ev.elapsed_time(e_ev)
    else:
        t0 = time.perf_counter()
        with autocast_ctx:
            _ = model(x)
        est_ms = (time.perf_counter() - t0) * 1000

    trials = gpu_sampler.compute_min_trials(est_ms, base_trials)

    # Measured phase with GPU sampling
    gpu_sampler.start()

    if device.type == "cuda":
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
        for i in range(trials):
            start_events[i].record()
            with autocast_ctx:
                _ = model(x)
            end_events[i].record()
        torch.cuda.synchronize()
        times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    else:
        times_ms = []
        for _ in range(trials):
            t0 = time.perf_counter()
            with autocast_ctx:
                _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000)

    gpu_sampler.stop()
    gpu_stats = gpu_sampler.get_stats()

    times_ms.sort()
    n = len(times_ms)
    latency_stats = {
        "latency_mean_ms": round(sum(times_ms) / n, 4),
        "latency_median_ms": round(times_ms[n // 2], 4),
        "latency_p95_ms": round(times_ms[int(n * 0.95)], 4),
        "latency_p99_ms": round(times_ms[int(n * 0.99)], 4),
        "latency_min_ms": round(times_ms[0], 4),
        "latency_max_ms": round(times_ms[-1], 4),
    }

    return {**latency_stats, **gpu_stats, "actual_trials": trials}


# ---------------------------------------------------------------------------
# Latency benchmark (batch_size=1)
# ---------------------------------------------------------------------------

def run_latency_benchmark(args, model_names, env_meta):
    device = torch.device(args.device)
    rows = []
    variant = args.variant
    warmup = args.warmup if variant == "baseline" else max(args.warmup, 30)

    for model_size in model_names:
        max_sl = max(SEQ_LENGTHS)
        config = make_config(model_size, max_sl, False)
        total_params = get_total_params(variant, config)

        for precision in PRECISIONS:
            if precision == "bf16" and device.type == "cpu":
                continue
            use_bf16 = precision == "bf16"

            if variant == "optimized":
                torch._dynamo.reset()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            model = create_model(variant, config, device)

            for seq_len in SEQ_LENGTHS:
                x = make_dummy_input(args.batch_size, seq_len, config, device)
                stats = measure_latency(model, x, warmup=warmup,
                                        trials=args.trials, use_bf16=use_bf16)

                row = {
                    "run_label": args.label,
                    "run_timestamp": datetime.now().isoformat(timespec="seconds"),
                    "benchmark_type": "latency",
                    **env_meta,
                    "model_name": model_size,
                    "total_params": total_params,
                    "embed_dim": config.embed_dim,
                    "final_embed_dim": config.final_embed_dim,
                    "num_layers": config.num_layers,
                    "field_num_heads": config.field_num_heads,
                    "field_ffn_hidden_dim": config.field_ffn_hidden_dim,
                    "seq_num_heads": config.seq_num_heads,
                    "seq_ffn_hidden_dim": config.seq_ffn_hidden_dim,
                    "num_fields": config.num_fields,
                    "precision": precision,
                    "causal_window_size": "unbounded",
                    "max_seq_len": seq_len,
                    "batch_size": args.batch_size,
                    "warmup_iters": warmup,
                    "trial_iters": args.trials,
                    **stats,
                }
                rows.append(row)
                print(
                    f"  {model_size:>4s} | {precision} | seq={seq_len:>4d} | "
                    f"median={stats['latency_median_ms']:.2f}ms | "
                    f"p95={stats['latency_p95_ms']:.2f}ms"
                )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return rows


# ---------------------------------------------------------------------------
# Sweep benchmark (sweep batch sizes with full metrics)
# ---------------------------------------------------------------------------

def run_sweep_benchmark(args, model_names, env_meta):
    device = torch.device(args.device)
    dev_idx = get_device_index(args.device)
    rows = []
    variant = args.variant
    gpu_sampler = GPUUtilSampler(device_index=dev_idx, interval=0.02)

    for model_size in model_names:
        max_sl = max(SEQ_LENGTHS)
        config = make_config(model_size, max_sl, False)
        total_params = get_total_params(variant, config)

        for precision in PRECISIONS:
            if precision == "bf16" and device.type == "cpu":
                continue
            use_bf16 = precision == "bf16"

            if variant == "optimized":
                torch._dynamo.reset()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            model = create_model(variant, config, device,
                                 compile_model=(variant == "optimized"),
                                 compile_mode="default")

            for seq_len in SEQ_LENGTHS:
                for bs in SWEEP_BATCH_SIZES:
                    try:
                        x = make_dummy_input(bs, seq_len, config, device)
                    except RuntimeError:
                        print(f"  {model_size:>4s} | {precision} | seq={seq_len:>4d} | "
                              f"bs={bs:>4d} | OOM on input — stopping")
                        break

                    try:
                        stats = measure_latency_with_gpu_util(
                            model, x, gpu_sampler,
                            warmup=10, base_trials=30, use_bf16=use_bf16,
                        )
                    except RuntimeError:
                        print(f"  {model_size:>4s} | {precision} | seq={seq_len:>4d} | "
                              f"bs={bs:>4d} | OOM on forward — stopping")
                        del x
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        break

                    del x
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    tp = bs / (stats["latency_median_ms"] / 1000.0)

                    row = {
                        "run_label": args.label,
                        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
                        "benchmark_type": "sweep",
                        **env_meta,
                        "model_name": model_size,
                        "total_params": total_params,
                        "embed_dim": config.embed_dim,
                        "final_embed_dim": config.final_embed_dim,
                        "num_layers": config.num_layers,
                        "field_num_heads": config.field_num_heads,
                        "field_ffn_hidden_dim": config.field_ffn_hidden_dim,
                        "seq_num_heads": config.seq_num_heads,
                        "seq_ffn_hidden_dim": config.seq_ffn_hidden_dim,
                        "num_fields": config.num_fields,
                        "precision": precision,
                        "causal_window_size": "unbounded",
                        "max_seq_len": seq_len,
                        "batch_size": bs,
                        **stats,
                        "throughput_seqs_per_sec": round(tp, 2),
                    }
                    rows.append(row)
                    print(
                        f"  {model_size:>4s} | {precision} | seq={seq_len:>4d} | "
                        f"bs={bs:>4d} | "
                        f"avg={stats['latency_mean_ms']:.2f}ms "
                        f"p50={stats['latency_median_ms']:.2f}ms "
                        f"p99={stats['latency_p99_ms']:.2f}ms | "
                        f"tp={tp:.0f} seq/s | "
                        f"gpu={stats['gpu_utilization_pct']:.0f}% "
                        f"mem={stats['mem_utilization_pct']:.0f}%"
                    )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CrossFormer transaction encoder benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python benchmark.py --label baseline --variant baseline --mode latency
  python benchmark.py --label sdpa_compiled --variant optimized --mode sweep --sweep-csv optimized_sweep.csv
  python benchmark.py --label baseline --variant baseline --mode sweep --sweep-csv baseline_sweep.csv
        """,
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--variant", choices=["baseline", "optimized"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for latency tests")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--mode", choices=["latency", "sweep"], default="latency")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_CONFIGS.keys()),
                        default=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--latency-csv", default="benchmark_latency.csv")
    parser.add_argument("--sweep-csv", default="optimized_sweep.csv")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    if args.variant == "optimized":
        torch._dynamo.config.cache_size_limit = 64
        dev = torch.device(args.device)
        if dev.type == "cuda":
            torch.set_float32_matmul_precision("high")

    env_meta = get_env_metadata(args.device)

    print(f"{'='*80}")
    print(f"CrossFormer Benchmark  [{args.variant.upper()}]")
    print(f"{'='*80}")
    print(f"  Label:     {args.label}")
    print(f"  Variant:   {args.variant}")
    print(f"  Device:    {env_meta['gpu_name']}")
    print(f"  PyTorch:   {env_meta['torch_version']}")
    print(f"  Models:    {', '.join(args.models)}")
    print(f"  Mode:      {args.mode}")
    if args.variant == "optimized":
        compile_mode = "reduce-overhead" if args.mode == "latency" else "default"
        print(f"  Compile:   fullgraph=True, mode={compile_mode}")
    print(f"{'='*80}\n")

    if args.mode == "latency":
        print("=" * 80)
        print(f"LATENCY  [label={args.label}, variant={args.variant}]")
        print("=" * 80)
        latency_rows = run_latency_benchmark(args, args.models, env_meta)
        write_csv_rows(args.latency_csv, LATENCY_CSV_COLUMNS, latency_rows, args.append)
        print(f"\n  -> {len(latency_rows)} rows written to {args.latency_csv}\n")

    if args.mode == "sweep":
        print("=" * 80)
        print(f"BATCH-SIZE SWEEP  [label={args.label}, variant={args.variant}]")
        print(f"  Batch sizes: {SWEEP_BATCH_SIZES}")
        print(f"  Metrics: latency (avg/p50/p95/p99/min/max), throughput, GPU util, mem util")
        print("=" * 80)
        sweep_rows = run_sweep_benchmark(args, args.models, env_meta)
        write_csv_rows(args.sweep_csv, SWEEP_CSV_COLUMNS, sweep_rows, args.append)
        print(f"\n  -> {len(sweep_rows)} rows written to {args.sweep_csv}\n")

    print(f"{'='*80}\nDONE\n{'='*80}")


if __name__ == "__main__":
    main()
