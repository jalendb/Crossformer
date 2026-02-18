"""
Latency and throughput benchmark for the CrossFormer transaction encoder.

Tests three encoder sizes (20M, 120M, 700M params) across:
    - Max sequence lengths: 32, 64, 128, 256, 512, 1024
    - Precision: FP32, BF16
    - Causal window sizes: unbounded, 64, 128

Outputs a richly descriptive CSV with a --label tag (e.g. "baseline") so that
successive optimization runs can be compared side-by-side in the same file.

Usage:
    python benchmark.py --label baseline --mode latency --device cuda
    python benchmark.py --label baseline --mode both --models 20M 120M
    python benchmark.py --label flash_attn_v1 --mode latency --append
"""

import argparse
import csv
import os
import time
import json
import platform
from datetime import datetime
from typing import Optional, List

import torch

from cross_models.transaction import CrossFormerConfig, CrossFormerEncoder, DEFAULT_FIELD_CONFIGS


# ---------------------------------------------------------------------------
# Model configurations matching the spec table
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    "20M": dict(
        embed_dim=384,
        final_embed_dim=256,
        num_layers=6,
        field_num_heads=12,
        field_ffn_hidden_dim=768,
        seq_num_heads=12,
        seq_ffn_hidden_dim=768,
    ),
    "120M": dict(
        embed_dim=768,
        final_embed_dim=512,
        num_layers=8,
        field_num_heads=12,
        field_ffn_hidden_dim=2048,
        seq_num_heads=12,
        seq_ffn_hidden_dim=2048,
    ),
    "700M": dict(
        embed_dim=1536,
        final_embed_dim=1024,
        num_layers=12,
        field_num_heads=24,
        field_ffn_hidden_dim=4096,
        seq_num_heads=24,
        seq_ffn_hidden_dim=4096,
    ),
}

SEQ_LENGTHS = [32, 64, 128, 256, 512, 1024]
WINDOW_SIZES = [None, 64, 128]  # None = unbounded causal attention
PRECISIONS = ["fp32", "bf16"]
LATENCY_BUDGETS_MS = [5.0, 10.0, 15.0]

LATENCY_CSV_COLUMNS = [
    # --- Run identification ---
    "run_label",               # e.g. "baseline", "flash_attn_v1", "torch_compile"
    "run_timestamp",           # ISO-8601 when this row was recorded
    "benchmark_type",          # "latency"
    # --- Hardware / software environment ---
    "device_type",             # "cuda" or "cpu"
    "gpu_name",                # e.g. "NVIDIA A100-SXM4-80GB"
    "torch_version",           # e.g. "2.9.0+cu128"
    "cuda_version",            # e.g. "12.8"
    "python_version",          # e.g. "3.10.12"
    # --- Model architecture description ---
    "model_name",              # "20M", "120M", "700M"
    "total_params",            # Total trainable parameter count
    "embed_dim",               # Internal representation size
    "final_embed_dim",         # Output embedding size
    "num_layers",              # Number of (Field+Sequence) block pairs
    "field_num_heads",         # Attention heads in field transformer
    "field_ffn_hidden_dim",    # FFN hidden dim in field transformer
    "seq_num_heads",           # Attention heads in sequence transformer
    "seq_ffn_hidden_dim",      # FFN hidden dim in sequence transformer
    "num_fields",              # Number of transaction fields (14)
    # --- Benchmark configuration ---
    "precision",               # "fp32" or "bf16"
    "causal_window_size",      # "unbounded", "64", "128"
    "max_seq_len",             # Sequence length tested
    "batch_size",              # Batch size used in this measurement
    "warmup_iters",            # Number of warmup iterations
    "trial_iters",             # Number of timed iterations
    # --- Latency results (milliseconds) ---
    "latency_mean_ms",
    "latency_median_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "latency_min_ms",
    "latency_max_ms",
]

THROUGHPUT_CSV_COLUMNS = [
    # --- Run identification ---
    "run_label",
    "run_timestamp",
    "benchmark_type",          # "throughput"
    # --- Hardware / software environment ---
    "device_type",
    "gpu_name",
    "torch_version",
    "cuda_version",
    "python_version",
    # --- Model architecture description ---
    "model_name",
    "total_params",
    "embed_dim",
    "final_embed_dim",
    "num_layers",
    "field_num_heads",
    "field_ffn_hidden_dim",
    "seq_num_heads",
    "seq_ffn_hidden_dim",
    "num_fields",
    # --- Benchmark configuration ---
    "precision",
    "causal_window_size",
    "max_seq_len",
    "latency_budget_ms",       # Target latency budget
    # --- Throughput results ---
    "max_batch_size",          # Largest batch fitting in the budget
    "throughput_seqs_per_sec", # Sequences per second at this budget
]


def get_env_metadata(device_str: str) -> dict:
    """Collect hardware/software environment metadata."""
    meta = {
        "device_type": device_str,
        "gpu_name": torch.cuda.get_device_name(0) if device_str == "cuda" else "N/A",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "N/A",
        "python_version": platform.python_version(),
    }
    return meta


def make_config(
    model_size: str,
    max_seq_len: int,
    window_size: Optional[int],
    use_bf16: bool,
) -> CrossFormerConfig:
    params = MODEL_CONFIGS[model_size]
    return CrossFormerConfig(
        field_configs=DEFAULT_FIELD_CONFIGS,
        max_seq_len=max_seq_len,
        causal_window_size=window_size,
        use_mixed_precision=use_bf16,
        **params,
    )


def make_dummy_input(batch_size: int, seq_len: int, config: CrossFormerConfig, device: torch.device):
    """Generate random category/bucket IDs matching field vocab sizes."""
    fields = []
    for fc in config.field_configs:
        fields.append(torch.randint(0, fc.num_categories, (batch_size, seq_len), device=device))
    return torch.stack(fields, dim=-1)  # [B, S, F]


def write_csv_rows(filepath: str, columns: List[str], rows: List[dict], append: bool):
    """Write rows to CSV. Creates file with header if new, appends if exists."""
    file_exists = os.path.isfile(filepath)
    mode = "a" if (append and file_exists) else "w"
    with open(filepath, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if mode == "w" or not file_exists:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Latency measurement
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    x: torch.Tensor,
    warmup: int = 20,
    trials: int = 100,
    use_bf16: bool = False,
) -> dict:
    """Measure forward pass latency in milliseconds."""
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
    return {
        "latency_mean_ms": round(sum(times_ms) / len(times_ms), 4),
        "latency_median_ms": round(times_ms[len(times_ms) // 2], 4),
        "latency_p95_ms": round(times_ms[int(len(times_ms) * 0.95)], 4),
        "latency_p99_ms": round(times_ms[int(len(times_ms) * 0.99)], 4),
        "latency_min_ms": round(times_ms[0], 4),
        "latency_max_ms": round(times_ms[-1], 4),
    }


# ---------------------------------------------------------------------------
# Throughput search
# ---------------------------------------------------------------------------

@torch.no_grad()
def find_max_throughput(
    model_size: str,
    seq_len: int,
    window_size: Optional[int],
    use_bf16: bool,
    latency_budget_ms: float,
    device: torch.device,
    warmup: int = 10,
    trials: int = 30,
) -> dict:
    """Binary-search for the largest batch size fitting within the latency budget."""

    def try_batch_size(bs: int) -> float:
        config = make_config(model_size, seq_len, window_size, use_bf16)
        model = CrossFormerEncoder(config).to(device).eval()
        x = make_dummy_input(bs, seq_len, config, device)
        stats = measure_latency(model, x, warmup=warmup, trials=trials, use_bf16=use_bf16)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return stats["latency_median_ms"]

    lo, hi = 1, 1
    try:
        while try_batch_size(hi) <= latency_budget_ms:
            hi *= 2
            if hi > 4096:
                break
    except RuntimeError:
        pass

    best_bs = 1
    lo = max(1, hi // 2)
    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            lat = try_batch_size(mid)
            if lat <= latency_budget_ms:
                best_bs = mid
                lo = mid + 1
            else:
                hi = mid - 1
        except RuntimeError:
            hi = mid - 1

    throughput = best_bs / (latency_budget_ms / 1000.0)
    return {
        "max_batch_size": best_bs,
        "throughput_seqs_per_sec": round(throughput, 2),
    }


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def run_latency_benchmark(args, model_names, env_meta):
    device = torch.device(args.device)
    rows = []

    for model_size in model_names:
        model_params = MODEL_CONFIGS[model_size]
        config_for_count = make_config(model_size, 512, None, False)
        total_params = sum(p.numel() for p in CrossFormerEncoder(config_for_count).parameters())

        for precision in PRECISIONS:
            if precision == "bf16" and device.type == "cpu":
                continue
            use_bf16 = precision == "bf16"

            for window in WINDOW_SIZES:
                for seq_len in SEQ_LENGTHS:
                    if window is not None and window > seq_len:
                        continue

                    config = make_config(model_size, seq_len, window, use_bf16)
                    model = CrossFormerEncoder(config).to(device).eval()
                    x = make_dummy_input(args.batch_size, seq_len, config, device)

                    stats = measure_latency(model, x, warmup=args.warmup,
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
                        "causal_window_size": "unbounded" if window is None else str(window),
                        "max_seq_len": seq_len,
                        "batch_size": args.batch_size,
                        "warmup_iters": args.warmup,
                        "trial_iters": args.trials,
                        **stats,
                    }
                    rows.append(row)

                    win_str = "unbounded" if window is None else str(window)
                    print(
                        f"  {model_size:>4s} | {precision} | win={win_str:>9s} | "
                        f"seq={seq_len:>4d} | "
                        f"median={stats['latency_median_ms']:.2f}ms | "
                        f"p95={stats['latency_p95_ms']:.2f}ms"
                    )

                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

    return rows


def run_throughput_benchmark(args, model_names, env_meta):
    device = torch.device(args.device)
    rows = []

    for model_size in model_names:
        model_params = MODEL_CONFIGS[model_size]
        config_for_count = make_config(model_size, 512, None, False)
        total_params = sum(p.numel() for p in CrossFormerEncoder(config_for_count).parameters())

        for precision in PRECISIONS:
            if precision == "bf16" and device.type == "cpu":
                continue
            use_bf16 = precision == "bf16"

            for window in WINDOW_SIZES:
                for seq_len in SEQ_LENGTHS:
                    if window is not None and window > seq_len:
                        continue

                    config = make_config(model_size, seq_len, window, use_bf16)

                    for budget in LATENCY_BUDGETS_MS:
                        tp = find_max_throughput(
                            model_size, seq_len, window, use_bf16,
                            budget, device,
                            warmup=args.warmup // 2,
                            trials=args.trials // 3,
                        )

                        row = {
                            "run_label": args.label,
                            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
                            "benchmark_type": "throughput",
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
                            "causal_window_size": "unbounded" if window is None else str(window),
                            "max_seq_len": seq_len,
                            "latency_budget_ms": budget,
                            **tp,
                        }
                        rows.append(row)

                        win_str = "unbounded" if window is None else str(window)
                        print(
                            f"  {model_size:>4s} | {precision} | win={win_str:>9s} | "
                            f"seq={seq_len:>4d} | budget={budget:.0f}ms | "
                            f"bs={tp['max_batch_size']:>4d} | "
                            f"tp={tp['throughput_seqs_per_sec']:.0f} seq/s"
                        )

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CrossFormer transaction encoder benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python benchmark.py --label baseline --mode latency
  python benchmark.py --label baseline --mode both --models 20M 120M
  python benchmark.py --label flash_attn_v1 --mode latency --append
        """,
    )
    parser.add_argument("--label", required=True,
                        help="Run label for this benchmark (e.g. 'baseline', 'flash_attn_v1')")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for latency tests")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--mode", choices=["latency", "throughput", "both"], default="both")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_CONFIGS.keys()),
                        default=list(MODEL_CONFIGS.keys()),
                        help="Which model sizes to benchmark (default: all)")
    parser.add_argument("--latency-csv", default="benchmark_latency.csv",
                        help="Output CSV for latency results")
    parser.add_argument("--throughput-csv", default="benchmark_throughput.csv",
                        help="Output CSV for throughput results")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing CSV instead of overwriting")
    args = parser.parse_args()

    env_meta = get_env_metadata(args.device)

    print(f"{'='*80}")
    print(f"CrossFormer Transaction Encoder Benchmark")
    print(f"{'='*80}")
    print(f"  Label:         {args.label}")
    print(f"  Device:        {env_meta['device_type']}")
    print(f"  GPU:           {env_meta['gpu_name']}")
    print(f"  PyTorch:       {env_meta['torch_version']}")
    print(f"  CUDA:          {env_meta['cuda_version']}")
    print(f"  Python:        {env_meta['python_version']}")
    print(f"  Models:        {', '.join(args.models)}")
    print(f"  Mode:          {args.mode}")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  Warmup/Trials: {args.warmup}/{args.trials}")
    print(f"  Append:        {args.append}")
    print(f"{'='*80}")
    print()

    # --- Parameter counts ---
    print("MODEL SUMMARY")
    print("-" * 80)
    for model_size in args.models:
        config = make_config(model_size, 512, None, False)
        model = CrossFormerEncoder(config)
        counts = model.count_parameters()
        total_m = counts["total"] / 1e6
        print(f"  {model_size} Crossformer: {total_m:.1f}M params "
              f"(embed={config.embed_dim}, layers={config.num_layers}, "
              f"f_heads={config.field_num_heads}, s_heads={config.seq_num_heads}, "
              f"f_ffn={config.field_ffn_hidden_dim}, s_ffn={config.seq_ffn_hidden_dim}, "
              f"final={config.final_embed_dim})")
        del model
    print()

    # --- Latency ---
    if args.mode in ("latency", "both"):
        print("=" * 80)
        print(f"LATENCY BENCHMARK  [label={args.label}]")
        print("=" * 80)
        latency_rows = run_latency_benchmark(args, args.models, env_meta)
        write_csv_rows(args.latency_csv, LATENCY_CSV_COLUMNS, latency_rows, args.append)
        print(f"\n  -> {len(latency_rows)} rows written to {args.latency_csv}")
        print()

    # --- Throughput ---
    if args.mode in ("throughput", "both"):
        print("=" * 80)
        print(f"THROUGHPUT BENCHMARK  [label={args.label}]")
        print("=" * 80)
        throughput_rows = run_throughput_benchmark(args, args.models, env_meta)
        write_csv_rows(args.throughput_csv, THROUGHPUT_CSV_COLUMNS, throughput_rows, args.append)
        print(f"\n  -> {len(throughput_rows)} rows written to {args.throughput_csv}")
        print()

    print("=" * 80)
    print("DONE")
    print("=" * 80)
    print(f"  Latency CSV:    {args.latency_csv}")
    print(f"  Throughput CSV:  {args.throughput_csv}")
    print(f"  Label:           {args.label}")
    print()
    print("Next steps: re-run with a different --label after optimizations,")
    print("use --append to add results to the same CSVs for comparison.")


if __name__ == "__main__":
    main()
