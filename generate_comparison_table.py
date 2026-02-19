"""
Generate comparison tables: Baseline vs Optimized for given seq_len and SLA budgets.

Reads:
  - optimized_sweep.csv     (full batch-size sweep with GPU util)
  - baseline_sweep.csv      (full batch-size sweep with GPU util, if available)
  - baseline_benchmark_latency.csv  (fallback: bs=1 latency only)

Produces:
  - PNG table images matching the screenshot format
  - Console summary

Usage:
    python generate_comparison_table.py
    python generate_comparison_table.py --seq-len 128 --budgets 10 15 20
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = ["20M", "120M", "700M"]
PRECISIONS = ["fp32", "bf16"]


def load_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def find_best_config(rows, model, precision, seq_len, budget_ms):
    """From sweep data, find max batch_size whose p50 latency <= budget."""
    subset = [
        r for r in rows
        if r["model_name"] == model
        and r["precision"] == precision
        and int(r["max_seq_len"]) == seq_len
    ]
    subset.sort(key=lambda r: int(r["batch_size"]))

    best = None
    for r in subset:
        if float(r["latency_median_ms"]) <= budget_ms:
            best = r
        else:
            break
    return best


def find_bs1(rows, model, precision, seq_len):
    """Find bs=1 row from sweep or latency CSV."""
    for r in rows:
        if (r["model_name"] == model
                and r["precision"] == precision
                and int(r["max_seq_len"]) == seq_len):
            bs = r.get("batch_size", "1")
            if int(bs) == 1:
                return r
    return None


def fmt_lat(r, key="latency_median_ms"):
    return f"{float(r[key]):.2f}ms" if r else "N/A"


def fmt_tp(r):
    if not r:
        return "N/A"
    return f"{float(r['throughput_seqs_per_sec']):.0f}"


def fmt_gpu(r):
    if not r or "gpu_utilization_pct" not in r:
        return "N/A"
    return f"{float(r['gpu_utilization_pct']):.0f}%"


def fmt_mem(r):
    if not r or "mem_utilization_pct" not in r:
        return "N/A"
    return f"{float(r['mem_utilization_pct']):.0f}%"


def generate_model_table(model, seq_len, budget_ms, base_rows, opt_rows, base_lat_rows):
    """Generate one comparison table for a single model at given seq_len and budget."""

    results = {}
    for prec in PRECISIONS:
        # Optimized: find best batch within budget
        opt_best = find_best_config(opt_rows, model, prec, seq_len, budget_ms)

        # Baseline: try sweep first, then latency CSV
        base_best = find_best_config(base_rows, model, prec, seq_len, budget_ms) if base_rows else None
        if not base_best:
            base_best = find_bs1(base_lat_rows, model, prec, seq_len)

        results[prec] = {"baseline": base_best, "optimized": opt_best}

    return results


def print_comparison(model, seq_len, budget_ms, results):
    """Print a console table for one model."""
    print(f"\n{'='*80}")
    print(f"  {model} | seq_len={seq_len} | SLA < {budget_ms}ms")
    print(f"{'='*80}")
    print(f"  {'Metric':<22s} | {'Baseline':>20s} | {'Optimized':>20s} | {'Improvement':>15s}")
    print(f"  {'-'*22}-+-{'-'*20}-+-{'-'*20}-+-{'-'*15}")

    for prec in PRECISIONS:
        base = results[prec]["baseline"]
        opt = results[prec]["optimized"]

        base_bs = int(base["batch_size"]) if base and "batch_size" in base else 1
        opt_bs = int(opt["batch_size"]) if opt else 0

        print(f"\n  [{prec.upper()}]")
        print(f"  {'Batch Size':<22s} | {f'bs={base_bs}':>20s} | {f'bs={opt_bs}':>20s} |")

        # Avg Latency
        base_avg = fmt_lat(base, "latency_mean_ms") if base and "latency_mean_ms" in base else fmt_lat(base)
        opt_avg = fmt_lat(opt, "latency_mean_ms") if opt and "latency_mean_ms" in opt else "N/A"
        print(f"  {'Avg Latency':<22s} | {base_avg:>20s} | {opt_avg:>20s} |")

        # P50 Latency
        base_p50 = fmt_lat(base)
        opt_p50 = fmt_lat(opt)
        if base and opt:
            bv = float(base["latency_median_ms"])
            ov = float(opt["latency_median_ms"])
            diff = ((bv - ov) / bv * 100) if bv > 0 else 0
            imp = f"{diff:.0f}% lower" if diff > 0 else f"{-diff:.0f}% higher"
        else:
            imp = ""
        print(f"  {'P50 Latency':<22s} | {base_p50:>20s} | {opt_p50:>20s} | {imp:>15s}")

        # P99 Latency
        base_p99 = fmt_lat(base, "latency_p99_ms") if base and "latency_p99_ms" in base else "N/A"
        opt_p99 = fmt_lat(opt, "latency_p99_ms") if opt and "latency_p99_ms" in opt else "N/A"
        print(f"  {'P99 Latency':<22s} | {base_p99:>20s} | {opt_p99:>20s} |")

        # Throughput
        base_tp = fmt_tp(base) if base and "throughput_seqs_per_sec" in base else "N/A"
        opt_tp = fmt_tp(opt) if opt and "throughput_seqs_per_sec" in opt else "N/A"
        if base and opt and "throughput_seqs_per_sec" in base and "throughput_seqs_per_sec" in opt:
            btp = float(base["throughput_seqs_per_sec"])
            otp = float(opt["throughput_seqs_per_sec"])
            gain = otp / btp if btp > 0 else 0
            tp_imp = f"{gain:.1f}x"
        elif opt and "throughput_seqs_per_sec" in opt:
            tp_imp = ""
        else:
            tp_imp = ""
        print(f"  {'Throughput (seq/s)':<22s} | {base_tp:>20s} | {opt_tp:>20s} | {tp_imp:>15s}")

        # GPU Utilization
        base_gpu = fmt_gpu(base)
        opt_gpu = fmt_gpu(opt)
        print(f"  {'GPU Utilization':<22s} | {base_gpu:>20s} | {opt_gpu:>20s} |")

        # Memory Utilization
        base_mem = fmt_mem(base)
        opt_mem = fmt_mem(opt)
        print(f"  {'Memory BW Util':<22s} | {base_mem:>20s} | {opt_mem:>20s} |")


def plot_comparison_table(model, seq_len, budget_ms, results, output_dir):
    """Generate a PNG table matching the screenshot format."""

    fig, axes = plt.subplots(len(PRECISIONS), 1, figsize=(12, 5 * len(PRECISIONS)))
    if len(PRECISIONS) == 1:
        axes = [axes]

    fig.suptitle(f"{model} CrossFormer — seq_len={seq_len}, SLA < {budget_ms}ms\n"
                 f"Baseline vs SDPA+Compiled (A100-SXM4-80GB)",
                 fontsize=14, fontweight="bold")

    for ax_idx, prec in enumerate(PRECISIONS):
        ax = axes[ax_idx]
        base = results[prec]["baseline"]
        opt = results[prec]["optimized"]

        base_bs = int(base["batch_size"]) if base and "batch_size" in base else 1
        opt_bs = int(opt["batch_size"]) if opt else 0

        metrics = ["Batch Size", "Avg Latency", "P50 Latency", "P99 Latency",
                    "Throughput", "GPU Utilization", "Mem BW Util"]

        def safe_float(r, key, fallback="N/A"):
            if r and key in r:
                return f"{float(r[key]):.2f}ms"
            return fallback

        base_vals = [
            f"bs={base_bs}",
            safe_float(base, "latency_mean_ms"),
            safe_float(base, "latency_median_ms"),
            safe_float(base, "latency_p99_ms"),
            f"{float(base['throughput_seqs_per_sec']):.0f} seq/s" if base and "throughput_seqs_per_sec" in base else "N/A",
            fmt_gpu(base),
            fmt_mem(base),
        ]

        opt_vals = [
            f"bs={opt_bs}",
            safe_float(opt, "latency_mean_ms"),
            safe_float(opt, "latency_median_ms"),
            safe_float(opt, "latency_p99_ms"),
            f"{float(opt['throughput_seqs_per_sec']):.0f} seq/s" if opt and "throughput_seqs_per_sec" in opt else "N/A",
            fmt_gpu(opt),
            fmt_mem(opt),
        ]

        improvements = []
        for i, metric in enumerate(metrics):
            if metric == "Batch Size":
                improvements.append(f"{opt_bs/base_bs:.0f}x" if base_bs > 0 and opt_bs > 0 else "")
            elif metric == "Throughput" and base and opt and "throughput_seqs_per_sec" in base and "throughput_seqs_per_sec" in opt:
                gain = float(opt["throughput_seqs_per_sec"]) / max(float(base["throughput_seqs_per_sec"]), 1)
                improvements.append(f"{gain:.1f}x")
            elif "Latency" in metric and base and opt:
                bkey = {"Avg Latency": "latency_mean_ms", "P50 Latency": "latency_median_ms", "P99 Latency": "latency_p99_ms"}[metric]
                if bkey in base and bkey in opt:
                    bv = float(base[bkey])
                    ov = float(opt[bkey])
                    pct = (bv - ov) / bv * 100 if bv > 0 else 0
                    improvements.append(f"{pct:.0f}% lower" if pct > 0 else f"{-pct:.0f}% higher")
                else:
                    improvements.append("")
            elif "Utilization" in metric or "Util" in metric:
                if base and opt and "gpu_utilization_pct" in base and "gpu_utilization_pct" in opt:
                    if "GPU" in metric:
                        bv = float(base["gpu_utilization_pct"])
                        ov = float(opt["gpu_utilization_pct"])
                    else:
                        bv = float(base.get("mem_utilization_pct", 0))
                        ov = float(opt.get("mem_utilization_pct", 0))
                    ratio = ov / bv if bv > 0 else 0
                    improvements.append(f"{ratio:.1f}x")
                else:
                    improvements.append("")
            else:
                improvements.append("")

        table_data = list(zip(metrics, base_vals, opt_vals, improvements))
        col_labels = ["Metric", f"Baseline (bs={base_bs})", f"Optimized (bs={opt_bs})", "Improvement"]

        cell_text = [[row[0], row[1], row[2], row[3]] for row in table_data]
        colors = []
        for row in table_data:
            rc = ["#f0f0f0", "#ffffff", "#e8f5e9", "#e8f5e9"]
            colors.append(rc)

        ax.axis("off")
        table = ax.table(cellText=cell_text, colLabels=col_labels,
                         cellColours=colors, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 2.0)

        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#1a237e")
                cell.set_text_props(color="white", fontweight="bold")

        ax.set_title(f"{prec.upper()}", fontsize=13, fontweight="bold", pad=20)

    plt.tight_layout()
    path = os.path.join(output_dir, f"comparison_table_{model}_seq{seq_len}_sla{budget_ms}ms.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_summary_table(seq_len, budgets, all_results, output_dir):
    """Summary table: all models, all budgets, best config for each."""

    rows_data = []
    for model in MODELS:
        for budget in budgets:
            res = all_results[(model, budget)]
            for prec in PRECISIONS:
                base = res[prec]["baseline"]
                opt = res[prec]["optimized"]

                base_bs = int(base["batch_size"]) if base and "batch_size" in base else 1
                opt_bs = int(opt["batch_size"]) if opt else 0

                base_tp = float(base["throughput_seqs_per_sec"]) if base and "throughput_seqs_per_sec" in base else 0
                opt_tp = float(opt["throughput_seqs_per_sec"]) if opt and "throughput_seqs_per_sec" in opt else 0
                gain = opt_tp / base_tp if base_tp > 0 else 0

                base_gpu = f"{float(base['gpu_utilization_pct']):.0f}%" if base and "gpu_utilization_pct" in base else "N/A"
                opt_gpu = f"{float(opt['gpu_utilization_pct']):.0f}%" if opt and "gpu_utilization_pct" in opt else "N/A"

                rows_data.append([
                    model, prec.upper(), f"<{budget}ms",
                    str(base_bs), str(opt_bs),
                    f"{base_tp:.0f}", f"{opt_tp:.0f}",
                    f"{gain:.1f}x",
                    base_gpu, opt_gpu,
                ])

    fig, ax = plt.subplots(figsize=(18, 2 + len(rows_data) * 0.5))
    fig.suptitle(f"Throughput Summary — seq_len={seq_len}\n"
                 f"Baseline vs SDPA+Compiled (A100-SXM4-80GB)",
                 fontsize=14, fontweight="bold")

    col_labels = ["Model", "Prec", "SLA", "Base BS", "Opt BS",
                   "Base TP", "Opt TP", "TP Gain", "Base GPU%", "Opt GPU%"]

    colors = []
    for row in rows_data:
        gain_val = float(row[7].replace("x", "")) if "x" in row[7] else 0
        if gain_val >= 5:
            c = "#C8E6C9"
        elif gain_val >= 2:
            c = "#FFF9C4"
        elif gain_val >= 1:
            c = "#FFE0B2"
        else:
            c = "#FFCDD2"
        colors.append(["#f5f5f5"] * 3 + ["#ffffff"] * 2 + ["#ffffff"] * 2 + [c] + ["#ffffff"] * 2)

    ax.axis("off")
    table = ax.table(cellText=rows_data, colLabels=col_labels,
                     cellColours=colors, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1a237e")
            cell.set_text_props(color="white", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, f"summary_comparison_seq{seq_len}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimized-sweep", default="optimized_sweep.csv")
    parser.add_argument("--baseline-sweep", default="baseline_sweep.csv")
    parser.add_argument("--baseline-latency", default="baseline_benchmark_latency.csv")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--budgets", type=float, nargs="+", default=[10.0, 15.0, 20.0])
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    print("Loading data...")
    opt_rows = load_csv(args.optimized_sweep)
    base_sweep_rows = load_csv(args.baseline_sweep)
    base_lat_rows = load_csv(args.baseline_latency)

    print(f"  Optimized sweep:  {len(opt_rows)} rows")
    print(f"  Baseline sweep:   {len(base_sweep_rows)} rows")
    print(f"  Baseline latency: {len(base_lat_rows)} rows (bs=1 fallback)")

    # Use baseline sweep if available, otherwise fall back to latency CSV
    base_rows = base_sweep_rows if base_sweep_rows else []

    # For latency-only fallback, compute throughput from latency
    for r in base_lat_rows:
        if "throughput_seqs_per_sec" not in r:
            lat = float(r.get("latency_median_ms", 1))
            bs = int(r.get("batch_size", 1))
            r["throughput_seqs_per_sec"] = str(round(bs / (lat / 1000.0), 2))

    all_results = {}
    for model in MODELS:
        for budget in args.budgets:
            results = generate_model_table(
                model, args.seq_len, budget,
                base_rows, opt_rows, base_lat_rows,
            )
            all_results[(model, budget)] = results

            print_comparison(model, args.seq_len, budget, results)
            plot_comparison_table(model, args.seq_len, budget, results, args.output_dir)

    print("\n")
    plot_summary_table(args.seq_len, args.budgets, all_results, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
