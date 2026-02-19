"""
Plot benchmark results comparing baseline vs optimized CrossFormer.

Reads from:
  - baseline_benchmark_latency.csv  (baseline results)
  - benchmark_latency.csv           (optimized results)
  - benchmark_throughput.csv        (optimized throughput, budget-based)
  - *_sweep.csv                     (batch-size sweep results)

Usage:
    python plot_results.py
    python plot_results.py --baseline baseline_benchmark_latency.csv --optimized benchmark_latency.csv
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


COLORS = {"20M": "#2196F3", "120M": "#FF9800", "700M": "#E91E63"}
MODELS = ["20M", "120M", "700M"]
SEQ_LENS = [32, 64, 128, 256, 512, 1024]


def load_csv(filepath):
    rows = []
    with open(filepath, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def get_unbounded(rows):
    return [r for r in rows if r["causal_window_size"] == "unbounded"]


def lookup(rows, model, prec):
    """Return sorted list of (seq_len, median_ms) for a given model+precision."""
    subset = [r for r in rows if r["model_name"] == model and r["precision"] == prec]
    subset.sort(key=lambda r: int(r["max_seq_len"]))
    return [(int(r["max_seq_len"]), float(r["latency_median_ms"])) for r in subset]


# ---------------------------------------------------------------------------
# Plot 1: Side-by-side latency curves
# ---------------------------------------------------------------------------

def plot_comparison(base_rows, opt_rows, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.suptitle("CrossFormer Latency: Baseline vs SDPA+Compiled\n(A100-SXM4-80GB, batch_size=1)",
                 fontsize=15, fontweight="bold")

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        for prec, ls_base, ls_opt, marker in [("fp32", "-", "-", "o"), ("bf16", "--", "--", "s")]:
            base = lookup(base_rows, model, prec)
            opt = lookup(opt_rows, model, prec)
            if not base or not opt:
                continue

            bx, by = zip(*base)
            ox, oy = zip(*opt)

            ax.plot(bx, by, color="gray", linestyle=ls_base, marker=marker,
                    markersize=5, linewidth=1.5, alpha=0.6,
                    label=f"baseline {prec.upper()}")
            ax.plot(ox, oy, color=COLORS[model], linestyle=ls_opt, marker=marker,
                    markersize=6, linewidth=2.5,
                    label=f"optimized {prec.upper()}")

        for budget in [5, 10, 15]:
            ax.axhline(y=budget, color="green", linestyle=":", alpha=0.4, linewidth=1)
            ax.text(35, budget * 1.08, f"{budget}ms", fontsize=8, color="green")

        ax.set_xlabel("Sequence Length", fontsize=11)
        ax.set_ylabel("Median Latency (ms)", fontsize=11)
        ax.set_title(f"{model} Crossformer", fontsize=13, fontweight="bold")
        ax.set_yscale("log")
        ax.set_xscale("log", base=2)
        ax.set_xticks(SEQ_LENS)
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2, which="both")

    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_latency.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 2: Speedup bars
# ---------------------------------------------------------------------------

def plot_speedup(base_rows, opt_rows, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Speedup: SDPA+Compiled over Baseline\n(A100-SXM4-80GB, batch_size=1)",
                 fontsize=14, fontweight="bold")

    for ax_idx, prec in enumerate(["fp32", "bf16"]):
        ax = axes[ax_idx]
        bar_width = 0.25
        x = np.arange(len(SEQ_LENS))

        for i, model in enumerate(MODELS):
            base = dict(lookup(base_rows, model, prec))
            opt = dict(lookup(opt_rows, model, prec))
            speedups = []
            for s in SEQ_LENS:
                if s in base and s in opt and opt[s] > 0:
                    speedups.append(base[s] / opt[s])
                else:
                    speedups.append(0)

            bars = ax.bar(x + i * bar_width, speedups, bar_width,
                          label=model, color=COLORS[model], alpha=0.85)
            for bar, sp in zip(bars, speedups):
                if sp > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                            f"{sp:.1f}x", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_xlabel("Sequence Length", fontsize=12)
        ax.set_ylabel("Speedup (baseline / optimized)", fontsize=12)
        ax.set_title(f"{prec.upper()}", fontsize=13, fontweight="bold")
        ax.set_xticks(x + bar_width)
        ax.set_xticklabels([str(s) for s in SEQ_LENS])
        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_speedup.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 3: Combined latency table
# ---------------------------------------------------------------------------

def plot_table(base_rows, opt_rows, output_dir):
    fig, ax = plt.subplots(figsize=(18, 10))
    fig.suptitle("Latency Comparison Table (ms)\nBaseline → SDPA+Compiled  (A100-SXM4-80GB, batch_size=1)",
                 fontsize=13, fontweight="bold")

    table_data = []
    row_labels = []
    cell_colors = []

    for model in MODELS:
        for prec in ["fp32", "bf16"]:
            base = dict(lookup(base_rows, model, prec))
            opt = dict(lookup(opt_rows, model, prec))
            vals = []
            colors_row = []
            for s in SEQ_LENS:
                bv = base.get(s)
                ov = opt.get(s)
                if bv is not None and ov is not None:
                    sp = bv / ov if ov > 0 else 0
                    vals.append(f"{bv:.1f} → {ov:.1f}\n({sp:.1f}x)")
                    if ov <= 5:
                        colors_row.append("#C8E6C9")
                    elif ov <= 15:
                        colors_row.append("#FFF9C4")
                    elif ov <= 50:
                        colors_row.append("#FFE0B2")
                    else:
                        colors_row.append("#FFCDD2")
                else:
                    vals.append("N/A")
                    colors_row.append("#FFFFFF")
            table_data.append(vals)
            row_labels.append(f"{model} {prec.upper()}")
            cell_colors.append(colors_row)

    ax.axis("off")
    table = ax.table(
        cellText=table_data,
        rowLabels=row_labels,
        colLabels=[str(s) for s in SEQ_LENS],
        cellColours=cell_colors,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.3, 2.2)

    ax.set_title("Green ≤5ms  |  Yellow ≤15ms  |  Orange ≤50ms  |  Red >50ms  (colored by optimized latency)",
                 fontsize=10, pad=20)

    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_table.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 4: Latency budget analysis
# ---------------------------------------------------------------------------

def plot_budget_analysis(base_rows, opt_rows, output_dir):
    """Show which configs meet the 5/10/15ms latency budgets."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Latency Budget Feasibility: max sequence length within budget\n"
                 "(A100-SXM4-80GB, batch_size=1)",
                 fontsize=13, fontweight="bold")

    budgets = [5, 10, 15]

    for ax_idx, (label, rows) in enumerate([("Baseline", base_rows), ("SDPA+Compiled", opt_rows)]):
        ax = axes[ax_idx]
        bar_width = 0.12
        x = np.arange(len(budgets))

        for i, model in enumerate(MODELS):
            for j, prec in enumerate(["fp32", "bf16"]):
                data = dict(lookup(rows, model, prec))
                max_seqs = []
                for b in budgets:
                    max_s = 0
                    for s in SEQ_LENS:
                        if s in data and data[s] <= b:
                            max_s = s
                    max_seqs.append(max_s)

                offset = (i * 2 + j) * bar_width
                c = COLORS[model]
                alpha = 0.85 if prec == "bf16" else 0.5
                bars = ax.bar(x + offset, max_seqs, bar_width,
                              label=f"{model} {prec.upper()}", color=c, alpha=alpha,
                              edgecolor="white", linewidth=0.5)
                for bar, ms in zip(bars, max_seqs):
                    if ms > 0:
                        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                                str(ms), ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_xlabel("Latency Budget (ms)", fontsize=12)
        ax.set_ylabel("Max Sequence Length that fits", fontsize=12)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xticks(x + 2.5 * bar_width)
        ax.set_xticklabels([f"{b}ms" for b in budgets])
        ax.set_yticks(SEQ_LENS)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_budget.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Throughput plots (budget-based)
# ---------------------------------------------------------------------------

def plot_throughput_budget(tp_csv, output_dir):
    """Bar chart: throughput (seq/s) vs seq_len, grouped by budget, for each model+prec."""
    rows = load_csv(tp_csv)
    label = rows[0]["run_label"] if rows else "optimized"
    nice = {"sdpa_compiled": "SDPA+Compiled", "baseline": "Baseline"}.get(label, label)

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.suptitle(f"Throughput within Latency Budget — {nice}\n(A100-SXM4-80GB, unbounded attention)",
                 fontsize=14, fontweight="bold")

    budgets = sorted(set(float(r["latency_budget_ms"]) for r in rows))

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        bar_width = 0.12
        x = np.arange(len(SEQ_LENS))
        offset = 0

        for prec in ["fp32", "bf16"]:
            for budget in budgets:
                subset = [r for r in rows
                          if r["model_name"] == model and r["precision"] == prec
                          and float(r["latency_budget_ms"]) == budget]
                tp_map = {int(r["max_seq_len"]): float(r["throughput_seqs_per_sec"]) for r in subset}
                vals = [tp_map.get(s, 0) for s in SEQ_LENS]

                alpha = 0.9 if prec == "bf16" else 0.5
                bars = ax.bar(x + offset * bar_width, vals, bar_width,
                              label=f"{prec.upper()} {budget:.0f}ms", alpha=alpha,
                              color=COLORS[model], edgecolor="white", linewidth=0.5)
                for bar, v in zip(bars, vals):
                    if v > 10:
                        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                                f"{v:.0f}", ha="center", va="bottom", fontsize=6, rotation=90)
                offset += 1

        ax.set_xlabel("Sequence Length", fontsize=11)
        ax.set_ylabel("Throughput (seq/s)", fontsize=11)
        ax.set_title(f"{model}", fontsize=13, fontweight="bold")
        ax.set_xticks(x + 2.5 * bar_width)
        ax.set_xticklabels([str(s) for s in SEQ_LENS])
        ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "throughput_budget.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_throughput_table(tp_csv, output_dir):
    """Table: throughput for each model/prec/seq at best budget."""
    rows = load_csv(tp_csv)
    label = rows[0]["run_label"] if rows else "optimized"
    nice = {"sdpa_compiled": "SDPA+Compiled", "baseline": "Baseline"}.get(label, label)

    fig, ax = plt.subplots(figsize=(16, 10))
    fig.suptitle(f"Throughput Summary — {nice}\n(A100-SXM4-80GB, max batch within budget → seq/s)",
                 fontsize=13, fontweight="bold")

    budgets = sorted(set(float(r["latency_budget_ms"]) for r in rows))
    col_labels = []
    for s in SEQ_LENS:
        for b in budgets:
            col_labels.append(f"S={s}\n{b:.0f}ms")

    table_data = []
    row_labels = []
    cell_colors = []

    for model in MODELS:
        for prec in ["fp32", "bf16"]:
            vals = []
            ccolors = []
            for s in SEQ_LENS:
                for b in budgets:
                    subset = [r for r in rows
                              if r["model_name"] == model and r["precision"] == prec
                              and int(r["max_seq_len"]) == s and float(r["latency_budget_ms"]) == b]
                    if subset:
                        tp = float(subset[0]["throughput_seqs_per_sec"])
                        bs = int(subset[0]["max_batch_size"])
                        vals.append(f"bs={bs}\n{tp:.0f}")
                        if tp > 200:
                            ccolors.append("#C8E6C9")
                        elif tp > 50:
                            ccolors.append("#FFF9C4")
                        elif tp > 10:
                            ccolors.append("#FFE0B2")
                        else:
                            ccolors.append("#FFCDD2")
                    else:
                        vals.append("—")
                        ccolors.append("#FFFFFF")
            table_data.append(vals)
            row_labels.append(f"{model} {prec.upper()}")
            cell_colors.append(ccolors)

    ax.axis("off")
    table = ax.table(cellText=table_data, rowLabels=row_labels,
                     colLabels=col_labels, cellColours=cell_colors,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 2.0)

    plt.tight_layout()
    path = os.path.join(output_dir, "throughput_table.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Sweep plots (batch-size sweep: throughput vs batch_size)
# ---------------------------------------------------------------------------

def load_sweep_csv(filepath):
    rows = []
    with open(filepath, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def plot_sweep_throughput(sweep_csv, tag, output_dir):
    """Throughput (seq/s) vs batch_size curves for each (model, prec, seq_len)."""
    rows = load_sweep_csv(sweep_csv)
    nice = {"baseline": "Baseline", "sdpa_compiled": "SDPA+Compiled"}.get(tag, tag)

    seq_lens_in_data = sorted(set(int(r["max_seq_len"]) for r in rows))
    n = len(seq_lens_in_data)
    cols = min(n, 3)
    fig_rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(fig_rows, cols, figsize=(7 * cols, 6 * fig_rows), squeeze=False)
    fig.suptitle(f"Throughput vs Batch Size — {nice}\n(A100-SXM4-80GB)",
                 fontsize=14, fontweight="bold")

    for i, sl in enumerate(seq_lens_in_data):
        ax = axes[i // cols][i % cols]
        for model in MODELS:
            for prec, ls, mk in [("fp32", "-", "o"), ("bf16", "--", "s")]:
                subset = [r for r in rows
                          if r["model_name"] == model and r["precision"] == prec
                          and int(r["max_seq_len"]) == sl]
                if not subset:
                    continue
                subset.sort(key=lambda r: int(r["batch_size"]))
                bs_vals = [int(r["batch_size"]) for r in subset]
                tp_vals = [float(r["throughput_seqs_per_sec"]) for r in subset]
                ax.plot(bs_vals, tp_vals, color=COLORS[model], linestyle=ls, marker=mk,
                        markersize=5, linewidth=2, label=f"{model} {prec.upper()}")

        ax.set_xlabel("Batch Size", fontsize=11)
        ax.set_ylabel("Throughput (seq/s)", fontsize=11)
        ax.set_title(f"seq_len={sl}", fontsize=12, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which="both")

    for i in range(n, fig_rows * cols):
        axes[i // cols][i % cols].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, f"sweep_throughput_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_sweep_comparison(base_sweep_csv, opt_sweep_csv, output_dir):
    """Side-by-side sweep throughput: baseline vs optimized."""
    base_rows = load_sweep_csv(base_sweep_csv)
    opt_rows = load_sweep_csv(opt_sweep_csv)

    seq_lens_in_data = sorted(set(int(r["max_seq_len"]) for r in base_rows + opt_rows))
    n = len(seq_lens_in_data)
    cols = min(n, 3)
    fig_rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(fig_rows, cols, figsize=(7 * cols, 6 * fig_rows), squeeze=False)
    fig.suptitle("Throughput vs Batch Size: Baseline vs SDPA+Compiled\n(A100-SXM4-80GB)",
                 fontsize=14, fontweight="bold")

    for i, sl in enumerate(seq_lens_in_data):
        ax = axes[i // cols][i % cols]
        for model in MODELS:
            for prec, mk in [("fp32", "o"), ("bf16", "s")]:
                for label_tag, all_rows, ls, alpha in [("base", base_rows, ":", 0.4),
                                                        ("opt", opt_rows, "-", 1.0)]:
                    subset = [r for r in all_rows
                              if r["model_name"] == model and r["precision"] == prec
                              and int(r["max_seq_len"]) == sl]
                    if not subset:
                        continue
                    subset.sort(key=lambda r: int(r["batch_size"]))
                    bs_vals = [int(r["batch_size"]) for r in subset]
                    tp_vals = [float(r["throughput_seqs_per_sec"]) for r in subset]
                    pfx = "B" if label_tag == "base" else "O"
                    ax.plot(bs_vals, tp_vals, color=COLORS[model], linestyle=ls, marker=mk,
                            markersize=4, linewidth=2, alpha=alpha,
                            label=f"{pfx} {model} {prec.upper()}")

        ax.set_xlabel("Batch Size", fontsize=11)
        ax.set_ylabel("Throughput (seq/s)", fontsize=11)
        ax.set_title(f"seq_len={sl}", fontsize=12, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3, which="both")

    for i in range(n, fig_rows * cols):
        axes[i // cols][i % cols].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, "sweep_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_sweep_peak_throughput(base_sweep_csv, opt_sweep_csv, output_dir):
    """Bar chart: peak throughput across all batch sizes, baseline vs optimized."""
    base_rows = load_sweep_csv(base_sweep_csv)
    opt_rows = load_sweep_csv(opt_sweep_csv)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Peak Throughput: Baseline vs SDPA+Compiled\n(A100-SXM4-80GB, best batch size per config)",
                 fontsize=14, fontweight="bold")

    for ax_idx, prec in enumerate(["fp32", "bf16"]):
        ax = axes[ax_idx]
        bar_width = 0.15
        x = np.arange(len(SEQ_LENS))

        for i, model in enumerate(MODELS):
            for j, (tag, all_rows, alpha) in enumerate([("Baseline", base_rows, 0.5),
                                                         ("Optimized", opt_rows, 0.9)]):
                peaks = []
                for sl in SEQ_LENS:
                    subset = [r for r in all_rows
                              if r["model_name"] == model and r["precision"] == prec
                              and int(r["max_seq_len"]) == sl]
                    if subset:
                        peaks.append(max(float(r["throughput_seqs_per_sec"]) for r in subset))
                    else:
                        peaks.append(0)

                offset = (i * 2 + j) * bar_width
                bars = ax.bar(x + offset, peaks, bar_width,
                              label=f"{tag} {model}", color=COLORS[model], alpha=alpha,
                              edgecolor="white", linewidth=0.5)
                for bar, pk in zip(bars, peaks):
                    if pk > 0:
                        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                                f"{pk:.0f}", ha="center", va="bottom", fontsize=6, rotation=90)

        ax.set_xlabel("Sequence Length", fontsize=12)
        ax.set_ylabel("Peak Throughput (seq/s)", fontsize=12)
        ax.set_title(f"{prec.upper()}", fontsize=13, fontweight="bold")
        ax.set_xticks(x + 2.5 * bar_width)
        ax.set_xticklabels([str(s) for s in SEQ_LENS])
        ax.set_yscale("log")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "sweep_peak_throughput.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Standalone plots (same style for any single run)
# ---------------------------------------------------------------------------

def plot_standalone_latency(rows, tag, output_dir):
    """Latency curves: linear + log-log, for a single run."""
    nice = {"baseline": "Baseline", "sdpa_compiled": "SDPA+Compiled"}.get(tag, tag)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"CrossFormer Latency — {nice}\n(A100-SXM4-80GB, batch_size=1, unbounded attention)",
                 fontsize=14, fontweight="bold")

    for ax_idx, (scale, title) in enumerate([(False, "Linear Scale"), (True, "Log-Log Scale")]):
        ax = axes[ax_idx]
        for model in MODELS:
            for prec, ls, mk in [("fp32", "-", "o"), ("bf16", "--", "s")]:
                pts = lookup(rows, model, prec)
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=COLORS[model], linestyle=ls, marker=mk,
                        markersize=6, linewidth=2, label=f"{model} {prec.upper()}")

        for b in [5, 10, 15]:
            ax.axhline(y=b, color="gray", linestyle=":", alpha=0.5, linewidth=1)
            ax.text(35, b * 1.05, f"{b}ms budget", fontsize=8, color="gray")

        ax.set_xlabel("Sequence Length (number of transactions)", fontsize=12)
        ax.set_ylabel("Median Latency (ms)", fontsize=12)
        ax.set_title(title, fontsize=12)
        if scale:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=10)
        ax.set_xticks(SEQ_LENS)
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    path = os.path.join(output_dir, f"latency_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_standalone_table(rows, tag, output_dir):
    """Color-coded latency table for a single run."""
    nice = {"baseline": "Baseline", "sdpa_compiled": "SDPA+Compiled"}.get(tag, tag)

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(f"CrossFormer {nice} — Latency Summary Table\n(A100-SXM4-80GB, batch_size=1)",
                 fontsize=13, fontweight="bold")

    table_data, row_labels, cell_colors = [], [], []
    for model in MODELS:
        for prec in ["fp32", "bf16"]:
            pts = dict(lookup(rows, model, prec))
            vals, crow = [], []
            for s in SEQ_LENS:
                v = pts.get(s)
                if v is not None:
                    vals.append(f"{v:.1f}")
                    if v <= 5:
                        crow.append("#C8E6C9")
                    elif v <= 15:
                        crow.append("#FFF9C4")
                    elif v <= 50:
                        crow.append("#FFE0B2")
                    else:
                        crow.append("#FFCDD2")
                else:
                    vals.append("—")
                    crow.append("#FFFFFF")
            table_data.append(vals)
            row_labels.append(f"{model} {prec.upper()}")
            cell_colors.append(crow)

    ax.axis("off")
    table = ax.table(cellText=table_data, rowLabels=row_labels,
                     colLabels=[str(s) for s in SEQ_LENS],
                     cellColours=cell_colors, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    ax.set_title("Median Latency (ms)  |  Green ≤5ms  |  Yellow ≤15ms  |  Orange ≤50ms  |  Red >50ms",
                 fontsize=10, pad=20)

    plt.tight_layout()
    path = os.path.join(output_dir, f"latency_table_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_standalone_bf16_speedup(rows, tag, output_dir):
    """BF16 speedup over FP32 for a single run."""
    nice = {"baseline": "Baseline", "sdpa_compiled": "SDPA+Compiled"}.get(tag, tag)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(f"BF16 Speedup over FP32 — {nice}\n(A100-SXM4-80GB, batch_size=1)",
                 fontsize=13, fontweight="bold")

    bar_width = 0.25
    x = np.arange(len(SEQ_LENS))
    for i, model in enumerate(MODELS):
        fp32 = dict(lookup(rows, model, "fp32"))
        bf16 = dict(lookup(rows, model, "bf16"))
        speedups = []
        for s in SEQ_LENS:
            if s in fp32 and s in bf16 and bf16[s] > 0:
                speedups.append(fp32[s] / bf16[s])
            else:
                speedups.append(0)
        bars = ax.bar(x + i * bar_width, speedups, bar_width,
                      label=model, color=COLORS[model], alpha=0.85)
        for bar, sp in zip(bars, speedups):
            if sp > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                        f"{sp:.1f}x", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Sequence Length", fontsize=12)
    ax.set_ylabel("Speedup (FP32 / BF16)", fontsize=12)
    ax.set_xticks(x + bar_width)
    ax.set_xticklabels([str(s) for s in SEQ_LENS])
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, f"bf16_speedup_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Plot CrossFormer benchmark comparison")
    parser.add_argument("--baseline", default="baseline_benchmark_latency.csv")
    parser.add_argument("--optimized", default="benchmark_latency.csv")
    parser.add_argument("--throughput-csv", default="benchmark_throughput.csv")
    parser.add_argument("--baseline-sweep", default="baseline_sweep.csv")
    parser.add_argument("--optimized-sweep", default="optimized_sweep.csv")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    print("Loading results...")
    base_rows = get_unbounded(load_csv(args.baseline))
    opt_rows = get_unbounded(load_csv(args.optimized))
    print(f"  Baseline:  {len(base_rows)} rows (unbounded only)")
    print(f"  Optimized: {len(opt_rows)} rows")
    print()

    # Standalone plots for each run
    print("Standalone baseline plots...")
    plot_standalone_latency(base_rows, "baseline", args.output_dir)
    plot_standalone_table(base_rows, "baseline", args.output_dir)
    plot_standalone_bf16_speedup(base_rows, "baseline", args.output_dir)
    print()

    print("Standalone optimized plots...")
    plot_standalone_latency(opt_rows, "sdpa_compiled", args.output_dir)
    plot_standalone_table(opt_rows, "sdpa_compiled", args.output_dir)
    plot_standalone_bf16_speedup(opt_rows, "sdpa_compiled", args.output_dir)
    print()

    # Comparison plots
    print("Comparison plots...")
    plot_comparison(base_rows, opt_rows, args.output_dir)
    plot_speedup(base_rows, opt_rows, args.output_dir)
    plot_table(base_rows, opt_rows, args.output_dir)
    plot_budget_analysis(base_rows, opt_rows, args.output_dir)
    print()

    # Throughput budget plots
    if os.path.isfile(args.throughput_csv):
        print("Throughput (budget-based) plots...")
        plot_throughput_budget(args.throughput_csv, args.output_dir)
        plot_throughput_table(args.throughput_csv, args.output_dir)
        print()

    # Sweep plots
    has_base_sweep = os.path.isfile(args.baseline_sweep)
    has_opt_sweep = os.path.isfile(args.optimized_sweep)

    if has_opt_sweep:
        print("Sweep throughput plots (optimized)...")
        plot_sweep_throughput(args.optimized_sweep, "sdpa_compiled", args.output_dir)
    if has_base_sweep:
        print("Sweep throughput plots (baseline)...")
        plot_sweep_throughput(args.baseline_sweep, "baseline", args.output_dir)
    if has_base_sweep and has_opt_sweep:
        print("Sweep comparison plots...")
        plot_sweep_comparison(args.baseline_sweep, args.optimized_sweep, args.output_dir)
        plot_sweep_peak_throughput(args.baseline_sweep, args.optimized_sweep, args.output_dir)
        print()

    print("\nDone! All plots saved.")


if __name__ == "__main__":
    main()
