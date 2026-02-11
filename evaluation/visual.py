#!/usr/bin/env python3
"""
Visualization script for the experiments results.
"""

import os, csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

EXPERIMENT_TRACKER = os.path.join(SCRIPT_DIR, "experiment_tracker.csv")
EXPERIMENT_TRACKER_FALLBACKS = [
    os.path.join(SCRIPT_DIR, "experiments", "experiment_tracker.csv"),
]
RESULTS_ROOT       = os.path.join(SCRIPT_DIR, "results")
OUTPUT_DIR         = os.path.join(SCRIPT_DIR, "visual_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_ATTRIBUTE   = "n_bytes"
EXCLUDE_FIRST_EVAL_FOR_TIMING = True
USE_FILTERED_IF_PRESENT = True
DPI = 300
METRICS_SUMMARY = "metrics_summary.csv"


plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 14,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
    "legend.fontsize": 12,
    "legend.framealpha": 0.9,
})

# Color palette
COLORS = {
    'rmse': '#E74C3C',  # Red
    'r2': '#3498DB',    # Blue  
    'line1': '#E74C3C', # For line plots
    'line2': '#3498DB',
}

# =========================
# IO helpers
# =========================
def resolve_tracker_path(path):
    if os.path.isfile(path):
        return path
    for candidate in EXPERIMENT_TRACKER_FALLBACKS:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"Experiment tracker not found. Checked: {path} and {EXPERIMENT_TRACKER_FALLBACKS}"
    )

def read_tracker(path):
    """Read tracker CSV and deduplicate by result_directory.

    run_eval_batch.sh creates one row per batch, but all batches of an experiment
    share the same result_directory. We only need one row per experiment.
    """
    tracker_path = resolve_tracker_path(path)
    with open(tracker_path, "r", newline="") as f:
        all_rows = list(csv.DictReader(f))

    # Deduplicate by result_directory (keep first occurrence)
    seen = set()
    unique_rows = []
    for row in all_rows:
        key = row["result_directory"]
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    return unique_rows

def load_results(result_dir):
    base = os.path.join(RESULTS_ROOT, result_dir)
    main = os.path.join(base, "ttm_comprehensive_results.csv")
    alt  = os.path.join(base, "ttm_comprehensive_results_filtered.csv")
    if USE_FILTERED_IF_PRESENT and os.path.isfile(alt):
        df = pd.read_csv(alt)
        df["__source"] = "filtered"
    else:
        df = pd.read_csv(main)
        df["__source"] = "raw"
    for c in ["RMSE","MAE","MSE","R2",
              "EVAL_TIME","EVAL_TIME_PER100_POINTS_S","EVAL_TIME_PER100_WINDOWS_S",
              "TRAINING_TIME","TRAIN_TIME_PER100_POINTS_S","TRAIN_TIME_PER100_WINDOWS_S",
              "CONTEXT_LENGTH","PREDICTION_LENGTH","TEST_SAMPLES","FEWSHOT_PERCENT"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def clean(df, target_attribute=TARGET_ATTRIBUTE, fewshot=None):
    out = df.copy()
    if "TS_ATTRIBUTE" in out.columns:
        out = out[out["TS_ATTRIBUTE"] == target_attribute]
    if fewshot is not None and "FEWSHOT_PERCENT" in out.columns:
        out = out[out["FEWSHOT_PERCENT"] == fewshot]
    return out.reset_index(drop=True)

def drop_first_eval_for_timing(df):
    if not EXCLUDE_FIRST_EVAL_FOR_TIMING or df.empty:
        return df
    if "TS_ID" in df.columns and df["TS_ID"].notna().any():
        min_id = df["TS_ID"].min()
        return df.loc[df["TS_ID"] != min_id].reset_index(drop=True)
    return df.iloc[1:].reset_index(drop=True)


def boxplot(ax, arrays, labels, ylabel, color=None, show_xlabel=True, xlabel=None):

    bp = ax.boxplot(arrays, 
                    showmeans=True, 
                    meanline=True,
                    patch_artist=True,
                    widths=0.6,
                    boxprops=dict(facecolor=color, alpha=0.6, edgecolor='black', linewidth=1.2) if color else None,
                    medianprops=dict(color='darkred', linewidth=2),
                    meanprops=dict(color='darkblue', linewidth=2, linestyle='--'),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2))
    
    if show_xlabel:
        ax.set_xticklabels(labels, fontsize=14)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=14, fontweight='bold')
    else:
        ax.set_xticklabels([])
    
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

def line_with_err(ax, x, y_mean, y_med=None, y_std=None, ylabel=None, xlabel=None):

    ax.plot(x, y_mean, marker='o', linewidth=2.5, markersize=8, 
            label='Mean', color=COLORS['line1'])
    if y_med is not None:
        ax.plot(x, y_med, marker='s', linewidth=2, markersize=7,
                linestyle='--', label='Median', color=COLORS['line2'])
    if y_std is not None:
        ax.fill_between(x, y_mean - y_std, y_mean + y_std, 
                        alpha=0.2, color=COLORS['line1'])
    
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=14, fontweight='bold')
    
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

def add_mean_median_legend(ax):
    """Add legend explaining mean/median lines in boxplots."""
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='darkblue', linewidth=2, linestyle='--', label='Mean'),
        Line2D([0], [0], color='darkred', linewidth=2, label='Median')
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=14)

def summarize_metric(df, metric):
    s = pd.to_numeric(df[metric], errors="coerce")
    return float(np.nanmean(s)), float(np.nanmedian(s)), float(np.nanstd(s))

def save(fig, name):
    fig.savefig(os.path.join(OUTPUT_DIR, f"{name}.png"), bbox_inches="tight", dpi=DPI)
    fig.savefig(os.path.join(OUTPUT_DIR, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)

# =========================
# Figure builders
# =========================
def fig_hourly_context_sensitivity(tracker, out_name):
    """2-column layout: Context length sensitivity."""
    rows = [r for r in tracker
            if r["method"]=="TTM_zero_shot" and r["exogenous"]=="off"
            and r["aggregation_level"]=="agg_1_hour" and r["data_group"]=="institutions"
            and int(r["prediction_length"])==96 and int(r["fewshot_percent"])==0
            and int(r["context_length"]) in (512,1024,1536)]
    rows = sorted(rows, key=lambda x:int(x["context_length"]))

    labels, arr_rmse, arr_r2 = [], [], []
    for r in rows:
        df = clean(load_results(r["result_directory"]), fewshot=0)
        labels.append(f"L={r['context_length']}")
        arr_rmse.append(pd.to_numeric(df["RMSE"], errors="coerce").values)
        arr_r2.append(pd.to_numeric(df["R2"], errors="coerce").values)
    
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), constrained_layout=True)
    
    boxplot(ax1, arr_rmse, labels, "RMSE", color=COLORS['rmse'])
    boxplot(ax2, arr_r2, labels, "R²", color=COLORS['r2'])
    add_mean_median_legend(ax2)
    
    save(fig, out_name)

def fig_hourly_cross_level(tracker, out_name):
    """2-column layout: Cross-level comparison."""
    order = ["institutions","institution_subnets","ip_addresses_sample"]
    labels_map = {"institutions":"Institutions","institution_subnets":"Institution\nSubnets","ip_addresses_sample":"IP Sample"}
    rows = [r for r in tracker
            if r["method"]=="TTM_zero_shot" and r["exogenous"]=="off"
            and r["aggregation_level"]=="agg_1_hour" and int(r["context_length"])==1024
            and int(r["prediction_length"])==96 and int(r["fewshot_percent"])==0
            and r["data_group"] in order]
    rows = sorted(rows, key=lambda x: order.index(x["data_group"]))

    labels, arr_rmse, arr_r2 = [], [], []
    for r in rows:
        df = clean(load_results(r["result_directory"]), fewshot=0)
        labels.append(labels_map[r["data_group"]])
        arr_rmse.append(pd.to_numeric(df["RMSE"], errors="coerce").values)
        arr_r2.append(pd.to_numeric(df["R2"], errors="coerce").values)
    
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), constrained_layout=True)
    
    boxplot(ax1, arr_rmse, labels, "RMSE", color=COLORS['rmse'])
    boxplot(ax2, arr_r2, labels, "R²", color=COLORS['r2'])
    add_mean_median_legend(ax2)
    
    save(fig, out_name)

def fig_hourly_fewshot_curve(tracker, out_name):
    """Side-by-side few-shot curves with 0% baseline."""
    fs = [0, 10, 30, 50]  # Added 0% few-shot
    
    # Collect both few-shot experiments and zero-shot baseline
    rows = []
    
    # Add few-shot experiments (10%, 30%, 50%)
    for r in tracker:
        if (r["method"] == "TTM_few_shot" and r["exogenous"] == "off"
            and r["aggregation_level"] == "agg_1_hour" and r["data_group"] == "institutions"
            and int(r["context_length"]) == 1024 and int(r["prediction_length"]) == 96
            and int(r["fewshot_percent"]) in [10, 30, 50]):
            rows.append(r)
    
    # Add zero-shot experiment as 0% few-shot baseline
    for r in tracker:
        if (r["method"] == "TTM_zero_shot" and r["exogenous"] == "off"
            and r["aggregation_level"] == "agg_1_hour" and r["data_group"] == "institutions"
            and int(r["context_length"]) == 1024 and int(r["prediction_length"]) == 96
            and int(r["fewshot_percent"]) == 0):
            rows.append(r)
    
    rows = sorted(rows, key=lambda x: int(x["fewshot_percent"]))

    x = []
    rmse_mean, rmse_med, rmse_std = [], [], []
    r2_mean,   r2_med,   r2_std   = [], [], []

    for r in rows:
        fewshot_val = int(r["fewshot_percent"])
        df = clean(load_results(r["result_directory"]), fewshot=fewshot_val)
        x.append(fewshot_val)
        m, md, sd = summarize_metric(df, "RMSE")
        rmse_mean.append(m)
        rmse_med.append(md)
        rmse_std.append(sd)
        m, md, sd = summarize_metric(df, "R2")
        r2_mean.append(m)
        r2_med.append(md)
        r2_std.append(sd)

    if not x:
        print("Skip hourly few-shot curve: experiments not found.")
        return

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 4), constrained_layout=True)
    
    line_with_err(ax1, x, np.array(rmse_mean), np.array(rmse_med), np.array(rmse_std),
                          ylabel="RMSE", xlabel="Few-shot fraction (%)")
    line_with_err(ax2, x, np.array(r2_mean), np.array(r2_med), np.array(r2_std),
                          ylabel="R²", xlabel="Few-shot fraction (%)")

    save(fig, out_name)

def fig_hourly_exogenous_toggle(tracker, out_name):
    """Side-by-side exogenous on/off comparison."""
    rows_off = [r for r in tracker if r["method"]=="TTM_zero_shot" and r["exogenous"]=="off"
                and r["aggregation_level"]=="agg_1_hour" and r["data_group"]=="institutions"
                and int(r["context_length"])==1024 and int(r["prediction_length"])==96 and int(r["fewshot_percent"])==0]
    rows_on  = [r for r in tracker if r["method"]=="TTM_zero_shot" and r["exogenous"]=="on"
                and r["aggregation_level"]=="agg_1_hour" and r["data_group"]=="institutions"
                and int(r["context_length"])==1024 and int(r["prediction_length"])==96 and int(r["fewshot_percent"])==0]
    if not rows_off or not rows_on:
        print("Skip hourly exogenous toggle: need both on and off.")
        return

    df_off = clean(load_results(rows_off[0]["result_directory"]), fewshot=0)
    df_on  = clean(load_results(rows_on[0]["result_directory"]),  fewshot=0)

    labels = ["Off","On"]
    rmse_arrays = [pd.to_numeric(df_off["RMSE"], errors="coerce").values,
                   pd.to_numeric(df_on["RMSE"],  errors="coerce").values]
    r2_arrays   = [pd.to_numeric(df_off["R2"], errors="coerce").values,
                   pd.to_numeric(df_on["R2"],  errors="coerce").values]

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), constrained_layout=True)
    
    boxplot(ax1, rmse_arrays, labels, "RMSE", color=COLORS['rmse'], xlabel="Exogenous Features")
    boxplot(ax2, r2_arrays, labels, "R²", color=COLORS['r2'], xlabel="Exogenous Features")
    add_mean_median_legend(ax2)
    
    save(fig, out_name)

def fig_10min_horizon_scaling(tracker, out_name):
    """2-column layout: Horizon scaling."""
    Hs = [96,336,720]
    rows = [r for r in tracker if r["method"]=="TTM_zero_shot" and r["exogenous"]=="off"
            and r["aggregation_level"]=="agg_10_minutes" and r["data_group"]=="institutions"
            and int(r["context_length"])==1024 and int(r["prediction_length"]) in Hs
            and int(r["fewshot_percent"])==0]
    rows = sorted(rows, key=lambda x:int(x["prediction_length"]))

    labels, arr_rmse, arr_r2 = [], [], []
    for r in rows:
        df = clean(load_results(r["result_directory"]), fewshot=0)
        labels.append(f"H={r['prediction_length']}")
        arr_rmse.append(pd.to_numeric(df["RMSE"], errors="coerce").values)
        arr_r2.append(pd.to_numeric(df["R2"],   errors="coerce").values)
    
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), constrained_layout=True)
    
    boxplot(ax1, arr_rmse, labels, "RMSE", color=COLORS['rmse'])
    boxplot(ax2, arr_r2, labels, "R²", color=COLORS['r2'])
    add_mean_median_legend(ax2)
    
    save(fig, out_name)

def fig_10min_context_sensitivity_h336(tracker, out_name):
    """2-column layout: Context sensitivity at H=336."""
    rows = [r for r in tracker if r["method"]=="TTM_zero_shot" and r["exogenous"]=="off"
            and r["aggregation_level"]=="agg_10_minutes" and r["data_group"]=="institutions"
            and int(r["prediction_length"])==336 and int(r["fewshot_percent"])==0
            and int(r["context_length"]) in (512,1024,1536)]
    rows = sorted(rows, key=lambda x:int(x["context_length"]))

    labels, arr_rmse, arr_r2 = [], [], []
    for r in rows:
        df = clean(load_results(r["result_directory"]), fewshot=0)
        labels.append(f"L={r['context_length']}")
        arr_rmse.append(pd.to_numeric(df["RMSE"], errors="coerce").values)
        arr_r2.append(pd.to_numeric(df["R2"], errors="coerce").values)

    if not labels:
        print("Skip 10-min context sensitivity (H=336): experiments not found.")
        return
    
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), constrained_layout=True)
    
    boxplot(ax1, arr_rmse, labels, "RMSE", color=COLORS['rmse'])
    boxplot(ax2, arr_r2, labels, "R²", color=COLORS['r2'])
    add_mean_median_legend(ax2)
    
    save(fig, out_name)

def fig_10min_fewshot_curve_h336(tracker, out_name):
    """Side-by-side few-shot curves for 10-minute data."""
    fs = [10,30,50]
    rows = [r for r in tracker if r["method"]=="TTM_few_shot" and r["exogenous"]=="off"
            and r["aggregation_level"]=="agg_10_minutes" and r["data_group"]=="institutions"
            and int(r["context_length"])==1024 and int(r["prediction_length"])==336
            and int(r["fewshot_percent"]) in fs]
    rows = sorted(rows, key=lambda x:int(x["fewshot_percent"]))

    x = []
    rmse_mean, rmse_med, rmse_std = [], [], []
    r2_mean,   r2_med,   r2_std   = [], [], []

    for r in rows:
        df = clean(load_results(r["result_directory"]), fewshot=int(r["fewshot_percent"]))
        x.append(int(r["fewshot_percent"]))
        m, md, sd = summarize_metric(df, "RMSE"); rmse_mean.append(m); rmse_med.append(md); rmse_std.append(sd)
        m, md, sd = summarize_metric(df, "R2");   r2_mean.append(m);   r2_med.append(md);   r2_std.append(sd)

    if not x:
        print("Skip 10-min few-shot curve (H=336): experiments not found.")
        return

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 4), constrained_layout=True)
    
    line_with_err(ax1, x, np.array(rmse_mean), np.array(rmse_med), np.array(rmse_std),
                          ylabel="RMSE", xlabel="Few-shot fraction (%)")
    line_with_err(ax2, x, np.array(r2_mean), np.array(r2_med), np.array(r2_std),
                          ylabel="R²", xlabel="Few-shot fraction (%)")

    save(fig, out_name)

def fig_10min_exogenous_toggle_h192(tracker, out_name):
    """Side-by-side exogenous toggle for 10-minute data."""
    rows_off = [r for r in tracker if r["method"]=="TTM_zero_shot" and r["exogenous"]=="off"
                and r["aggregation_level"]=="agg_10_minutes" and r["data_group"]=="institutions"
                and int(r["context_length"])==1024 and int(r["prediction_length"])==192 and int(r["fewshot_percent"])==0]
    rows_on  = [r for r in tracker if r["method"]=="TTM_zero_shot" and r["exogenous"]=="on"
                and r["aggregation_level"]=="agg_10_minutes" and r["data_group"]=="institutions"
                and int(r["context_length"])==1024 and int(r["prediction_length"])==192 and int(r["fewshot_percent"])==0]
    if not rows_off or not rows_on:
        print("Skip 10-min exogenous toggle (H=192): need both on and off.")
        return

    df_off = clean(load_results(rows_off[0]["result_directory"]), fewshot=0)
    df_on  = clean(load_results(rows_on[0]["result_directory"]),  fewshot=0)

    labels = ["Off","On"]
    rmse_arrays = [pd.to_numeric(df_off["RMSE"], errors="coerce").values,
                   pd.to_numeric(df_on["RMSE"],  errors="coerce").values]
    r2_arrays   = [pd.to_numeric(df_off["R2"], errors="coerce").values,
                   pd.to_numeric(df_on["R2"],  errors="coerce").values]

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), constrained_layout=True)
    
    boxplot(ax1, rmse_arrays, labels, "RMSE", color=COLORS['rmse'], xlabel="Exogenous Features")
    boxplot(ax2, r2_arrays, labels, "R²", color=COLORS['r2'], xlabel="Exogenous Features")
    add_mean_median_legend(ax2)
    
    save(fig, out_name)

# =========================
# Efficiency table
# =========================
def generate_efficiency_table(tracker):
    """Generate timing and efficiency metrics table."""
    timing_rows = []
    
    # Helper function to extract timing data
    def extract_timing(df, config_name):
        if df is None or df.empty:
            return None
        dft = drop_first_eval_for_timing(df)
        
        # Extract timing metrics
        eval_per_100pts = pd.to_numeric(dft["EVAL_TIME_PER100_POINTS_S"], errors="coerce")
        eval_per_100win = pd.to_numeric(dft["EVAL_TIME_PER100_WINDOWS_S"], errors="coerce")
        
        # Calculate throughput (samples/second)
        eval_total = pd.to_numeric(dft["EVAL_TIME"], errors="coerce")
        test_samples = pd.to_numeric(dft["TEST_SAMPLES"], errors="coerce")
        throughput = (test_samples / eval_total).replace([np.inf, -np.inf], np.nan)
        
        # Training time (for few-shot only)
        train_per_100pts = pd.to_numeric(dft["TRAIN_TIME_PER100_POINTS_S"], errors="coerce")
        
        return {
            "config": config_name,
            "eval_per_100pts_mean": f"{eval_per_100pts.mean():.4f}",
            "eval_per_100pts_std": f"{eval_per_100pts.std():.4f}",
            "eval_per_100win_mean": f"{eval_per_100win.mean():.4f}",
            "eval_per_100win_std": f"{eval_per_100win.std():.4f}",
            "throughput_mean": f"{throughput.mean():.1f}" if not throughput.isna().all() else "N/A",
            "throughput_std": f"{throughput.std():.1f}" if not throughput.isna().all() else "N/A",
            "train_per_100pts_mean": f"{train_per_100pts.mean():.4f}" if not train_per_100pts.isna().all() else "N/A",
            "train_per_100pts_std": f"{train_per_100pts.std():.4f}" if not train_per_100pts.isna().all() else "N/A",
        }
    
    # 1. Hourly context sensitivity (L=512, 1024, 1536, H=96)
    for L in [512, 1024, 1536]:
        r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_1_hour" and x["data_group"]=="institutions"
             and int(x["prediction_length"])==96 and int(x["fewshot_percent"])==0
             and int(x["context_length"])==L]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=0)
            result = extract_timing(df, f"Hourly L={L}, H=96")
            if result:
                timing_rows.append(result)
    
    # 2. Cross-level (institutions, subnets, IPs)
    level_map = {
        "institutions": "Institutions",
        "institution_subnets": "Subnets",
        "ip_addresses_sample": "IP Sample"
    }
    for level_key, level_name in level_map.items():
        r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_1_hour" and int(x["context_length"])==1024
             and int(x["prediction_length"])==96 and int(x["fewshot_percent"])==0
             and x["data_group"]==level_key]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=0)
            result = extract_timing(df, f"Hourly {level_name} (L=1024, H=96)")
            if result:
                timing_rows.append(result)
    
    # 3. 10-minute horizon scaling (H=96, 336, 720, L=1024)
    for H in [96, 336, 720]:
        r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_10_minutes" and x["data_group"]=="institutions"
             and int(x["context_length"])==1024 and int(x["prediction_length"])==H
             and int(x["fewshot_percent"])==0]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=0)
            result = extract_timing(df, f"10-min L=1024, H={H}")
            if result:
                timing_rows.append(result)
    
    # 4. Few-shot experiments (10%, 30%, 50%)
    for fs_pct in [10, 30, 50]:
        r = [x for x in tracker if x["method"]=="TTM_few_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_1_hour" and x["data_group"]=="institutions"
             and int(x["context_length"])==1024 and int(x["prediction_length"])==96
             and int(x["fewshot_percent"])==fs_pct]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=fs_pct)
            result = extract_timing(df, f"Few-shot {fs_pct}% (Hourly, L=1024, H=96)")
            if result:
                timing_rows.append(result)
    
    # Create DataFrame and save
    if timing_rows:
        df_timing = pd.DataFrame(timing_rows)
        # Reorder columns for better readability
        column_order = [
            "config",
            "eval_per_100pts_mean",
            "eval_per_100pts_std",
            "eval_per_100win_mean",
            "eval_per_100win_std",
            "throughput_mean",
            "throughput_std",
            "train_per_100pts_mean",
            "train_per_100pts_std"
        ]
        df_timing = df_timing[column_order]
        
        df_timing.columns = [
            "Configuration",
            "Eval Time/100pts (s) - Mean",
            "Eval Time/100pts (s) - Std",
            "Eval Time/100win (s) - Mean",
            "Eval Time/100win (s) - Std",
            "Throughput (samples/s) - Mean",
            "Throughput (samples/s) - Std",
            "Train Time/100pts (s) - Mean",
            "Train Time/100pts (s) - Std"
        ]
        
        df_timing.to_csv(os.path.join(OUTPUT_DIR, "efficiency_metrics_table.csv"), index=False)
        print("Saved efficiency_metrics_table.csv")
        
        create_latex_efficiency_table(df_timing)
    else:
        print("No timing data found for efficiency table")

def create_latex_efficiency_table(df_timing):
    """Generate a LaTeX-formatted version of the efficiency table."""
    latex_rows = []
    
    for _, row in df_timing.iterrows():
        config = row["Configuration"]
        eval_pts = f"{row['Eval Time/100pts (s) - Mean']} ± {row['Eval Time/100pts (s) - Std']}"
        eval_win = f"{row['Eval Time/100win (s) - Mean']} ± {row['Eval Time/100win (s) - Std']}"
        throughput = f"{row['Throughput (samples/s) - Mean']} ± {row['Throughput (samples/s) - Std']}"
        train = f"{row['Train Time/100pts (s) - Mean']} ± {row['Train Time/100pts (s) - Std']}"
        
        # Skip training time if N/A
        if train.startswith("N/A"):
            latex_rows.append({
                "Configuration": config,
                "Eval Time/100pts (s)": eval_pts,
                "Eval Time/100win (s)": eval_win,
                "Throughput (samples/s)": throughput
            })
        else:
            latex_rows.append({
                "Configuration": config,
                "Eval Time/100pts (s)": eval_pts,
                "Eval Time/100win (s)": eval_win,
                "Throughput (samples/s)": throughput,
                "Train Time/100pts (s)": train
            })
    
    df_latex = pd.DataFrame(latex_rows)
    
    # Save LaTeX table
    with open(os.path.join(OUTPUT_DIR, "efficiency_metrics_table.tex"), "w") as f:
        f.write("% Efficiency Metrics Table - LaTeX Format\n")
        f.write(df_latex.to_latex(index=False, escape=False, 
                                   column_format='l' + 'c' * (len(df_latex.columns) - 1)))
    
    print("Saved efficiency_metrics_table.tex")

def create_latex_accuracy_table(df_summary):
    """Generate a LaTeX-formatted version of the accuracy summary table."""
    with open(os.path.join(OUTPUT_DIR, "accuracy_summary_table.tex"), "w") as f:
        f.write("% Accuracy Summary Table - LaTeX Format\n")
        f.write("\\begin{table*}[t]\n")
        f.write("\\normalsize\n")
        f.write("\\centering\n")
        f.write("\\caption{Forecasting Accuracy Summary Across All Experimental Configurations. ")
        f.write("Values reported as mean ± standard deviation after removing top/bottom 5\\% outliers.}\n")
        f.write("\\label{tab:accuracy_summary}\n")
        f.write("\\begin{tabular}{llccp{3cm}p{3cm}}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Experiment} & \\textbf{Context L} & \\textbf{Horizon H} & ")
        f.write("\\textbf{Few-shot \\%} & \\textbf{RMSE} & \\textbf{R²} \\\\\n")
        f.write("\\midrule\n")
        
        # Group by experiment type
        prev_category = None
        for _, row in df_summary.iterrows():
            exp_name = row["Experiment"]
            
            # Detect category changes and add section headers
            if exp_name.startswith("Hourly L="):
                current_category = "context"
            elif exp_name.startswith("Cross:"):
                current_category = "cross"
            elif exp_name.startswith("10-min H="):
                current_category = "10min_horizon"
            elif exp_name.startswith("Few-shot:") and not "10-min" in exp_name:
                current_category = "fewshot_hourly"
            elif exp_name.startswith("10-min Few-shot:"):
                current_category = "fewshot_10min"
            else:
                current_category = None
            
            # Add category headers
            if current_category != prev_category and current_category is not None:
                if prev_category is not None:
                    f.write("\\midrule\n")
                
                category_names = {
                    "context": "\\multicolumn{6}{l}{\\textit{Context Length Sensitivity (Hourly, Institutions)}} \\\\\n",
                    "cross": "\\multicolumn{6}{l}{\\textit{Cross-Level Generalization (Hourly, L=1024, H=96)}} \\\\\n",
                    "10min_horizon": "\\multicolumn{6}{l}{\\textit{Horizon Scaling (10-minute, Institutions, L=1024)}} \\\\\n",
                    "fewshot_hourly": "\\multicolumn{6}{l}{\\textit{Few-Shot Learning (Hourly, Institutions, L=1024, H=96)}} \\\\\n",
                    "fewshot_10min": "\\multicolumn{6}{l}{\\textit{Few-Shot Learning (10-minute, Institutions, L=1024, H=336)}} \\\\\n",
                }
                if current_category in category_names:
                    f.write(category_names[current_category])
            
            prev_category = current_category
            
            # Write data row
            context_l = str(int(row["Context_L"])) if not pd.isna(row["Context_L"]) else "—"
            horizon_h = str(int(row["Horizon_H"])) if not pd.isna(row["Horizon_H"]) else "—"
            fewshot = str(int(row["Few-shot_%"])) if not pd.isna(row["Few-shot_%"]) else "—"
            
            f.write(f"{exp_name} & {context_l} & {horizon_h} & {fewshot} & ")
            f.write(f"{row['RMSE (mean±std)']} & {row['R² (mean±std)']} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table*}\n")
    
    print(" Saved accuracy_summary_table.tex")

# =========================
# Summary table
# =========================

def summarize_metric_clean(df, metric):
    """Mean ± std after removing top/bottom 5% outliers."""
    s = pd.to_numeric(df[metric], errors="coerce").dropna()
    if len(s) == 0:
        return np.nan, np.nan
    q_low, q_high = s.quantile([0.05, 0.95])
    s_filt = s[(s >= q_low) & (s <= q_high)]
    return float(s_filt.mean()), float(s_filt.std())

def add_summary_row(rows, label, df, context_length=None, horizon_length=None, fewshot_percent=None):

    if df is None or df.empty:
        return

    rmse_mean, rmse_std = summarize_metric_clean(df, "RMSE")
    r2_mean,   r2_std   = summarize_metric_clean(df, "R2")

    rows.append({
        "Experiment": label,
        "Context_L": context_length if context_length is not None else df.get("CONTEXT_LENGTH", [None])[0],
        "Horizon_H": horizon_length if horizon_length is not None else df.get("PREDICTION_LENGTH", [None])[0],
        "Few-shot_%": fewshot_percent if fewshot_percent is not None else 0,
        "RMSE (mean±std)": f"{rmse_mean:.4f} ± {rmse_std:.4f}",
        "R² (mean±std)": f"{r2_mean:.4f} ± {r2_std:.4f}",
    })

# =========================
# Main
# =========================

def main():
    tracker = read_tracker(EXPERIMENT_TRACKER)
    
    print("Generating figures...")
    
    # Hourly figures
    fig_hourly_context_sensitivity(tracker, "fig_hourly_context_sensitivity")
    fig_hourly_cross_level(tracker,        "fig_hourly_cross_level")
    fig_hourly_fewshot_curve(tracker,      "fig_hourly_fewshot_curve")
    fig_hourly_exogenous_toggle(tracker,   "fig_hourly_exogenous_toggle")

    # 10-minute figures
    fig_10min_horizon_scaling(tracker,           "fig_10min_horizon_scaling")
    fig_10min_context_sensitivity_h336(tracker,  "fig_10min_context_sensitivity_h336")
    fig_10min_fewshot_curve_h336(tracker,        "fig_10min_fewshot_curve_h336")
    fig_10min_exogenous_toggle_h192(tracker,     "fig_10min_exogenous_toggle_h192")

    print("\nGenerating efficiency metrics table...")
    generate_efficiency_table(tracker)

    # Generate accuracy summary table (WITH few-shot data)
    print("\nGenerating accuracy summary table...")
    rows = []
    
    # ========================================
    # ZERO-SHOT EXPERIMENTS
    # ========================================
    
    # Hourly L sweep (zero-shot)
    for L in (512,1024,1536):
        r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_1_hour" and x["data_group"]=="institutions"
             and int(x["prediction_length"])==96 and int(x["fewshot_percent"])==0
             and int(x["context_length"])==L]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=0)
            add_summary_row(rows, f"Hourly L={L}", df, context_length=L, horizon_length=96, fewshot_percent=0)
    
    # Cross-level @ hourly (zero-shot)
    for g in ["institutions","institution_subnets","ip_addresses_sample"]:
        r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_1_hour" and int(x["context_length"])==1024
             and int(x["prediction_length"])==96 and int(x["fewshot_percent"])==0
             and x["data_group"]==g]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=0)
            label_map = {
                "institutions": "Cross: Institutions",
                "institution_subnets": "Cross: Subnets", 
                "ip_addresses_sample": "Cross: IPs"
            }
            add_summary_row(rows, label_map[g], df, context_length=1024, horizon_length=96, fewshot_percent=0)
    
    # 10-min horizon scaling (zero-shot)
    for H in (96,336,720):
        r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_10_minutes" and x["data_group"]=="institutions"
             and int(x["context_length"])==1024 and int(x["prediction_length"])==H
             and int(x["fewshot_percent"])==0]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=0)
            add_summary_row(rows, f"10-min H={H}", df, context_length=1024, horizon_length=H, fewshot_percent=0)
    
    # ========================================
    # FEW-SHOT EXPERIMENTS - HOURLY
    # ========================================
    
    # Add zero-shot baseline for comparison (same as L=1024 above, but labeled differently)
    r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
         and x["aggregation_level"]=="agg_1_hour" and x["data_group"]=="institutions"
         and int(x["context_length"])==1024 and int(x["prediction_length"])==96
         and int(x["fewshot_percent"])==0]
    if r:
        df = clean(load_results(r[0]["result_directory"]), fewshot=0)
        add_summary_row(rows, "Few-shot: 0% (zero-shot baseline)", df, 
                       context_length=1024, horizon_length=96, fewshot_percent=0)
    
    # Few-shot experiments: 10%, 30%, 50%
    for fs_pct in [10, 30, 50]:
        r = [x for x in tracker if x["method"]=="TTM_few_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_1_hour" and x["data_group"]=="institutions"
             and int(x["context_length"])==1024 and int(x["prediction_length"])==96
             and int(x["fewshot_percent"])==fs_pct]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=fs_pct)
            add_summary_row(rows, f"Few-shot: {fs_pct}%", df, 
                           context_length=1024, horizon_length=96, fewshot_percent=fs_pct)
    
    # ========================================
    # FEW-SHOT EXPERIMENTS - 10-MINUTE
    # ========================================
    
    # Add zero-shot baseline for 10-minute
    r = [x for x in tracker if x["method"]=="TTM_zero_shot" and x["exogenous"]=="off"
         and x["aggregation_level"]=="agg_10_minutes" and x["data_group"]=="institutions"
         and int(x["context_length"])==1024 and int(x["prediction_length"])==336
         and int(x["fewshot_percent"])==0]
    if r:
        df = clean(load_results(r[0]["result_directory"]), fewshot=0)
        add_summary_row(rows, "10-min Few-shot: 0% (zero-shot baseline)", df, 
                       context_length=1024, horizon_length=336, fewshot_percent=0)
    
    # Few-shot experiments: 10%, 30%, 50% at 10-minute resolution
    for fs_pct in [10, 30, 50]:
        r = [x for x in tracker if x["method"]=="TTM_few_shot" and x["exogenous"]=="off"
             and x["aggregation_level"]=="agg_10_minutes" and x["data_group"]=="institutions"
             and int(x["context_length"])==1024 and int(x["prediction_length"])==336
             and int(x["fewshot_percent"])==fs_pct]
        if r:
            df = clean(load_results(r[0]["result_directory"]), fewshot=fs_pct)
            add_summary_row(rows, f"10-min Few-shot: {fs_pct}%", df, 
                           context_length=1024, horizon_length=336, fewshot_percent=fs_pct)

    # Save accuracy summary CSV
    if rows:
        df_summary = pd.DataFrame(rows)
        # Reorder columns for better readability
        column_order = ["Experiment", "Context_L", "Horizon_H", "Few-shot_%", 
                       "RMSE (mean±std)", "R² (mean±std)"]
        df_summary = df_summary[column_order]
        df_summary.to_csv(os.path.join(OUTPUT_DIR, "accuracy_summary_table.csv"), index=False)
        print("Saved accuracy_summary_table.csv")
        
        # Also create a LaTeX version
        create_latex_accuracy_table(df_summary)
    
    print("\n" + "="*60)
    print("All figures and tables generated successfully!")
    print("="*60)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  Figures (PNG + PDF):")
    print("     - fig_hourly_context_sensitivity.*")
    print("     - fig_hourly_cross_level.*")
    print("     - fig_hourly_fewshot_curve.*")
    print("     - fig_hourly_exogenous_toggle.*")
    print("     - fig_10min_horizon_scaling.*")
    print("     - fig_10min_context_sensitivity_h336.*")
    print("     - fig_10min_fewshot_curve_h336.*")
    print("     - fig_10min_exogenous_toggle_h192.*")
    print("\n  Tables (CSV + LaTeX):")
    print("     - efficiency_metrics_table.csv")
    print("     - efficiency_metrics_table.tex")
    print("     - accuracy_summary_table.csv")
    print("     - accuracy_summary_table.tex")
    print("="*60)

if __name__ == "__main__":
    main()
