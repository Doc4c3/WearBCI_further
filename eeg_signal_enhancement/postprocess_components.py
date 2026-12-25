"""Full 2^3 ablation of clipping, median filtering, and Savitzky-Golay smoothing.

This script reuses the saved raw reconstructions from postprocess_ablation; no
model is retrained. The operation order is fixed to the official order:
clip -> median -> Savitzky-Golay. Any subset can be enabled.

Clipping uses each signal's own evaluation-segment 2nd/98th percentiles to
reproduce the official rule. Therefore arms containing clipping are diagnostic
and evaluation-adaptive, not strict deployment results. Arms without clipping
do not estimate any parameter from the evaluation distribution.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.signal import medfilt, savgol_filter, welch

from config import FS_EEG, SG_WIN, SG_POLY, BP_LOW, BP_HIGH, WALKING_FILES
from core.data_loader import load_eeg
from core.evaluate import eval_losses
from paper_proxy_metrics import proxy_metrics

HERE = Path(__file__).resolve().parent
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
SOURCE = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
OUT = HERE / "results" / ("corrected_postprocess_components" if ROBUST_SECONDS else "postprocess_components")
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "raw",
    "per_window_ridge_adam",
    "per_window_ridge_only",
    "global_ridge_train_only",
    "global_ridge_adam_train_only",
]
STATE_DEFS = [
    ("none", False, False, False),
    ("clip", True, False, False),
    ("median", False, True, False),
    ("sg", False, False, True),
    ("clip_median", True, True, False),
    ("clip_sg", True, False, True),
    ("median_sg", False, True, True),
    ("clip_median_sg", True, True, True),
]
STATE_LABELS = {
    "none": "none", "clip": "C", "median": "M", "sg": "S",
    "clip_median": "C+M", "clip_sg": "C+S", "median_sg": "M+S",
    "clip_median_sg": "C+M+S",
}
METRIC_KEYS = ["temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index"]
COLORS = {
    "raw": "tomato",
    "per_window_ridge_adam": "steelblue",
    "per_window_ridge_only": "darkorange",
    "global_ridge_train_only": "darkviolet",
    "global_ridge_adam_train_only": "crimson",
}


def apply_components(signal, clip_bounds, use_median, use_sg):
    """Apply the selected operations in the fixed official order."""
    result = np.asarray(signal, dtype=np.float64).copy()
    if clip_bounds is not None:
        result = np.clip(result, clip_bounds[0], clip_bounds[1])
    if use_median:
        result = medfilt(result, kernel_size=5)
    if use_sg:
        window = min(SG_WIN, len(result))
        if window % 2 == 0:
            window -= 1
        if window <= SG_POLY:
            raise ValueError("Signal is too short for Savitzky-Golay filtering")
        result = savgol_filter(result, window_length=window, polyorder=SG_POLY)
    return result


def component_effects(metrics_df):
    rows = []
    grouped = metrics_df.groupby(["task", "method"], sort=False)
    for (task, method), group in grouped:
        for metric in METRIC_KEYS:
            for component in ("clip", "median", "sg"):
                without = group[group[component] == 0][metric].to_numpy()
                with_component = group[group[component] == 1][metric].to_numpy()
                assert len(without) == len(with_component) == 4
                mean_without = float(np.mean(without))
                mean_with = float(np.mean(with_component))
                change = mean_with - mean_without
                rows.append({
                    "task": task,
                    "method": method,
                    "metric": metric,
                    "component": component,
                    "mean_without": mean_without,
                    "mean_with": mean_with,
                    "absolute_change": change,
                    "change_pct": 100.0 * change / (abs(mean_without) + 1e-20),
                    "interpretation": "average main effect over four combinations of the other two components",
                })
    return pd.DataFrame(rows)


def sequential_effects(metrics_df):
    """Exact incremental effects along the official and no-clip filter paths."""
    rows = []
    paths = {
        "official_clip_median_sg": ["none", "clip", "clip_median", "clip_median_sg"],
        "no_clip_median_sg": ["none", "median", "median_sg"],
    }
    lookup = metrics_df.set_index(["task", "method", "state"])
    for task in metrics_df.task.unique():
        for method in METHODS:
            for path_name, states in paths.items():
                for from_state, to_state in zip(states[:-1], states[1:]):
                    for metric in METRIC_KEYS:
                        before = float(lookup.loc[(task, method, from_state), metric])
                        after = float(lookup.loc[(task, method, to_state), metric])
                        rows.append({
                            "task": task,
                            "method": method,
                            "path": path_name,
                            "from_state": from_state,
                            "to_state": to_state,
                            "metric": metric,
                            "before": before,
                            "after": after,
                            "absolute_change": after - before,
                            "change_pct": 100.0 * (after - before) / (abs(before) + 1e-20),
                        })
    return pd.DataFrame(rows)


def plot_task(task, metrics_df, signal_columns, baseline, path):
    """Plot metric profiles for all methods and raw-signal PSDs for key states."""
    task_metrics = metrics_df[metrics_df.task == task]
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), constrained_layout=True)
    fig.suptitle(f"{task}: clipping / median / Savitzky-Golay factorial ablation", fontsize=14)

    ax = axes[0]
    x = np.arange(len(STATE_DEFS))
    for method in METHODS:
        method_metrics = task_metrics[task_metrics.method == method].set_index("state")
        values = [method_metrics.loc[state, "frequency_loss"] for state, *_ in STATE_DEFS]
        ax.semilogy(x, values, marker="o", ms=4, lw=1.25,
                    color=COLORS[method], label=method)
    ax.set_xticks(x, [STATE_LABELS[state] for state, *_ in STATE_DEFS])
    ax.set_ylabel("Official Frequency loss (log scale)")
    ax.set_xlabel("C = evaluation-adaptive clipping; M = median; S = Savitzky-Golay")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    raw_states = ["none", "clip", "median", "sg", "median_sg", "clip_median_sg"]
    raw_colors = ["tomato", "darkred", "darkorange", "royalblue", "purple", "black"]
    for state, color in zip(raw_states, raw_colors):
        signal = signal_columns[f"raw__{state}"]
        f, p = welch(signal, fs=FS_EEG, window="hann", nperseg=1024,
                     noverlap=512, scaling="density")
        band = (f >= BP_LOW) & (f <= BP_HIGH)
        ax.semilogy(f[band], p[band] + 1e-20, lw=1.15, color=color,
                    label=f"Raw: {STATE_LABELS[state]}")
    f, p = welch(baseline, fs=FS_EEG, window="hann", nperseg=1024,
                 noverlap=512, scaling="density")
    band = (f >= BP_LOW) & (f <= BP_HIGH)
    ax.semilogy(f[band], p[band] + 1e-20, lw=1.4, color="seagreen",
                label="Quiet reference")
    ax.set_ylabel("Raw-signal Welch PSD (uV^2/Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend(fontsize=8, ncol=2)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def process_task(walk_file, baseline):
    task = walk_file.replace(".csv", "")
    started = time.perf_counter()
    print(f"\n=== {task}: eight post-processing states ===", flush=True)
    source_path = SOURCE / f"{task}_signals.csv"
    source_df = pd.read_csv(source_path)
    signal_columns = {
        "eval_sample": source_df.eval_sample.to_numpy(),
        "source_sample": source_df.source_sample.to_numpy(),
        "time_s": source_df.time_s.to_numpy(),
    }
    rows = []
    threshold_rows = []
    for method in METHODS:
        raw = source_df[f"{method}__none"].to_numpy()
        clip_lo, clip_hi = np.percentile(raw, [2, 98])
        threshold_rows.append({
            "task": task, "method": method,
            "clip_lo_eval_diagnostic": float(clip_lo),
            "clip_hi_eval_diagnostic": float(clip_hi),
        })
        for state, use_clip, use_median, use_sg in STATE_DEFS:
            result = apply_components(
                raw, (clip_lo, clip_hi) if use_clip else None, use_median, use_sg,
            )
            signal_columns[f"{method}__{state}"] = result
            rows.append({
                "task": task,
                "method": method,
                "state": state,
                "clip": int(use_clip),
                "median": int(use_median),
                "sg": int(use_sg),
                **eval_losses(result, baseline),
                **proxy_metrics(result, baseline),
            })
    pd.DataFrame(signal_columns).to_csv(
        OUT / f"{task}_signals.csv", index=False, float_format="%.17g",
    )
    elapsed = time.perf_counter() - started
    diagnostics = {
        "source_file": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "n_eval": int(len(source_df)),
        "method_count": len(METHODS),
        "state_count": len(STATE_DEFS),
        "metric_row_count": len(rows),
        "elapsed_seconds": elapsed,
    }
    print(pd.DataFrame(rows).query("method == 'per_window_ridge_adam'")[[
        "state", "temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index",
    ]].to_string(index=False), flush=True)
    print(f"  elapsed={elapsed:.2f}s", flush=True)
    return rows, threshold_rows, diagnostics, signal_columns


def main():
    started = time.perf_counter()
    baseline = load_eeg("baseline_quiet.csv")
    all_rows = []
    all_thresholds = []
    metadata = {
        "protocol": "full 2^3 factorial of clip -> median -> Savitzky-Golay; no retraining",
        "source": f"saved raw reconstructions from {SOURCE}",
        "imu_time_alignment": "corrected seconds loader" if ROBUST_SECONDS else "official pandas conversion (legacy diagnostic)",
        "operation_order": "clip, then median(kernel=5), then Savitzky-Golay(window=51, poly=3)",
        "states": [
            {"state": state, "clip": clip, "median": median, "sg": sg}
            for state, clip, median, sg in STATE_DEFS
        ],
        "clipping_rule": "each signal's own evaluation-segment 2nd/98th percentiles",
        "clipping_warning": (
            "All states containing clipping are evaluation-adaptive diagnostics, not strict "
            "deployment metrics. No-clip states do not estimate evaluation-distribution parameters."
        ),
        "main_effect_definition": (
            "Mean metric with component enabled minus mean with it disabled, averaging over "
            "the four combinations of the other two components; effects need not be additive."
        ),
        "reference": "baseline_quiet.csv; quiet reference only, eyes-closed status unverified",
        "proxy_metric_notice": "Local proxies; absolute values are not comparable with paper Table 2",
        "packages": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "tasks": {},
    }
    signals_by_task = {}
    for walk_file in WALKING_FILES:
        rows, thresholds, diagnostics, signal_columns = process_task(walk_file, baseline)
        task = walk_file.replace(".csv", "")
        all_rows.extend(rows)
        all_thresholds.extend(thresholds)
        metadata["tasks"][task] = diagnostics
        signals_by_task[task] = signal_columns

    metrics_df = pd.DataFrame(all_rows)
    effects_df = component_effects(metrics_df)
    sequential_df = sequential_effects(metrics_df)
    metrics_df.to_csv(OUT / "metrics.csv", index=False, float_format="%.17g")
    effects_df.to_csv(OUT / "component_effects.csv", index=False, float_format="%.17g")
    sequential_df.to_csv(OUT / "sequential_effects.csv", index=False, float_format="%.17g")
    pd.DataFrame(all_thresholds).to_csv(
        OUT / "clip_thresholds.csv", index=False, float_format="%.17g",
    )
    for task, signal_columns in signals_by_task.items():
        plot_task(task, metrics_df, signal_columns, baseline,
                  OUT / f"{task}_components.png")
    metadata["total_elapsed_seconds"] = time.perf_counter() - started
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"\nSaved {len(metrics_df)} metric rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
