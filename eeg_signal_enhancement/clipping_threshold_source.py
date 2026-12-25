"""Compare train-only and evaluation-adaptive clipping thresholds.

The same saved evaluation reconstructions are used in both arms. Train-only
thresholds are estimated from reconstructions using complete windows fully
inside the first 70%; no evaluation sample participates. Evaluation-adaptive
thresholds reproduce the official per-signal 2nd/98th percentile rule.
"""
from __future__ import annotations

from pathlib import Path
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
import sklearn
import torch
from scipy.signal import medfilt, savgol_filter
from sklearn.linear_model import Ridge

from config import (
    FS_EEG, WIN_SEC, HOP_SEC, TRAIN_RATIO, RIDGE_ALPHA, WALKING_FILES,
)
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
if ROBUST_SECONDS:
    from core.data_loader_seconds import load_data_seconds as load_data
else:
    from core.data_loader import load_data
from core.evaluate import eval_losses
from core.losses import compute_ref_psd
from core.model import lag_features
from ablation_postprocess import adam_from_ridge
from paper_proxy_metrics import proxy_metrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
OUT = HERE / "results" / ("corrected_clipping_threshold_source" if ROBUST_SECONDS else "clipping_threshold_source")
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "raw", "per_window_ridge_adam", "per_window_ridge_only",
    "global_ridge_train_only", "global_ridge_adam_train_only",
]
STATE_DEFS = [
    ("none", None, False, False),
    ("clip_train", "train", False, False),
    ("clip_eval", "eval", False, False),
    ("median_sg", None, True, True),
    ("full_train", "train", True, True),
    ("full_eval", "eval", True, True),
]
METRIC_KEYS = ["temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index"]
METHOD_LABELS = {
    "raw": "Raw", "per_window_ridge_adam": "PW Ridge+A",
    "per_window_ridge_only": "PW Ridge", "global_ridge_train_only": "Global Ridge",
    "global_ridge_adam_train_only": "Global Ridge+A",
}
STATE_COLORS = {
    "none": "grey", "clip_train": "seagreen", "clip_eval": "darkred",
    "median_sg": "royalblue", "full_train": "purple", "full_eval": "black",
}


def scale_features(x, mean, scale):
    return ((x - mean) / scale).astype(np.float32)


def overlap_add_train(eeg_noisy, imu_all, train_starts, win, models):
    """Reconstruct only complete training windows; no evaluation window is read."""
    n_train = len(eeg_noisy)
    hann = np.hanning(win)
    out_sum = {name: np.zeros(n_train, dtype=np.float64) for name in models}
    weight_sum = np.zeros(n_train, dtype=np.float64)
    for start in train_starts:
        end = start + win
        assert end <= n_train
        x_w = lag_features(imu_all[start:end]).astype(np.float32)
        for name, (mean, scale, coef, intercept) in models.items():
            x_s = scale_features(x_w, mean, scale)
            predicted_artifact = x_s @ coef + intercept
            cleaned = eeg_noisy[start:end] - predicted_artifact
            out_sum[name][start:end] += cleaned * hann
        weight_sum[start:end] += hann
    valid = weight_sum > 1e-10
    output = {}
    for name, values in out_sum.items():
        reconstructed = np.zeros(n_train, dtype=np.float64)
        np.divide(values, weight_sum, out=reconstructed, where=valid)
        output[name] = reconstructed
    return output, valid


def reconstruct_global_train(eeg_noisy, imu_all, train_starts, win, model_path):
    saved = np.load(model_path)
    mean = saved["scaler_mean"]
    scale = saved["scaler_scale"]
    models = {
        "global_ridge_train_only": (
            mean, scale, saved["ridge_coef"], float(saved["ridge_intercept"]),
        ),
        "global_ridge_adam_train_only": (
            mean, scale, saved["adam_coef"], float(saved["adam_intercept"]),
        ),
    }
    return overlap_add_train(eeg_noisy[:len(eeg_noisy)], imu_all, train_starts, win, models)


def reconstruct_per_window_train(eeg_noisy, imu_all, eeg_ref, train_starts, win,
                                 scaler_mean, scaler_scale):
    """Fit per-window models only inside training windows for threshold estimation."""
    artifact = eeg_noisy - eeg_ref
    ref_rms = float(np.sqrt(np.mean(eeg_ref ** 2)))
    ref_psd = compute_ref_psd(eeg_ref)
    hann = np.hanning(win)
    names = ["per_window_ridge_adam", "per_window_ridge_only"]
    out_sum = {name: np.zeros(len(eeg_noisy), dtype=np.float64) for name in names}
    weight_sum = np.zeros(len(eeg_noisy), dtype=np.float64)
    cpu = torch.device("cpu")
    for index, start in enumerate(train_starts):
        end = start + win
        x_w = lag_features(imu_all[start:end]).astype(np.float32)
        x_s = scale_features(x_w, scaler_mean, scaler_scale)
        ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
        ridge.fit(x_s, artifact[start:end])
        w_adam, b_adam = adam_from_ridge(
            x_s, eeg_noisy[start:end], ridge, ref_rms, ref_psd, cpu,
        )
        cleaned_ridge = eeg_noisy[start:end] - (x_s @ ridge.coef_ + ridge.intercept_)
        cleaned_adam = eeg_noisy[start:end] - (x_s @ w_adam + b_adam)
        out_sum["per_window_ridge_only"][start:end] += cleaned_ridge * hann
        out_sum["per_window_ridge_adam"][start:end] += cleaned_adam * hann
        weight_sum[start:end] += hann
        if (index + 1) % 30 == 0 or index + 1 == len(train_starts):
            print(f"    train-only per-window: {index + 1}/{len(train_starts)}", flush=True)
    valid = weight_sum > 1e-10
    output = {}
    for name, values in out_sum.items():
        reconstructed = np.zeros(len(eeg_noisy), dtype=np.float64)
        np.divide(values, weight_sum, out=reconstructed, where=valid)
        output[name] = reconstructed
    return output, valid


def apply_state(signal, threshold, use_median, use_sg):
    result = np.asarray(signal, dtype=np.float64).copy()
    if threshold is not None:
        result = np.clip(result, threshold[0], threshold[1])
    if use_median:
        result = medfilt(result, kernel_size=5)
    if use_sg:
        result = savgol_filter(result, window_length=51, polyorder=3)
    return result


def derive_optimism(metrics_df):
    """Positive optimism means eval-adaptive clipping gives a lower metric."""
    lookup = metrics_df.set_index(["task", "method", "state"])
    rows = []
    for task in metrics_df.task.unique():
        for method in METHODS:
            for train_state, eval_state in (("clip_train", "clip_eval"),
                                            ("full_train", "full_eval")):
                for metric in METRIC_KEYS:
                    train_value = float(lookup.loc[(task, method, train_state), metric])
                    eval_value = float(lookup.loc[(task, method, eval_state), metric])
                    rows.append({
                        "task": task, "method": method,
                        "comparison": f"{eval_state}_vs_{train_state}", "metric": metric,
                        "train_threshold_value": train_value,
                        "eval_threshold_value": eval_value,
                        "optimism_absolute": train_value - eval_value,
                        "optimism_pct_of_train": 100.0 * (train_value - eval_value) / (abs(train_value) + 1e-20),
                        "direction": "positive means evaluation-adaptive metric is lower",
                    })
    return pd.DataFrame(rows)


def plot_task(task, metrics_df, path):
    task_metrics = metrics_df[metrics_df.task == task]
    x = np.arange(len(METHODS))
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), constrained_layout=True)
    fig.suptitle(f"{task}: train-only vs evaluation-adaptive clipping thresholds", fontsize=14)
    for ax, metric, ylabel in (
        (axes[0], "frequency_loss", "Official Frequency loss (log scale)"),
        (axes[1], "emg_index", "EMG index (log scale)"),
    ):
        for state, *_ in STATE_DEFS:
            values = []
            for method in METHODS:
                row = task_metrics[(task_metrics.method == method) &
                                   (task_metrics.state == state)].iloc[0]
                values.append(row[metric])
            ax.semilogy(x, values, marker="o", ms=4, lw=1.25,
                        color=STATE_COLORS[state], label=state)
        ax.set_xticks(x, [METHOD_LABELS[method] for method in METHODS])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if ax is axes[0]:
            ax.legend(fontsize=8, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 0.80))
        else:
            ax.legend(fontsize=8, ncol=3, loc="center right", bbox_to_anchor=(1.0, 0.55))
    axes[1].set_xlabel("Input reconstruction")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def process_task(walk_file):
    task = walk_file.replace(".csv", "")
    started = time.perf_counter()
    print(f"\n=== {task}: clipping threshold source ===", flush=True)
    eeg_noisy, imu_all, eeg_ref, baseline = load_data(walk_file)
    n = len(eeg_noisy)
    n_train = int(n * TRAIN_RATIO)
    win = int(WIN_SEC * FS_EEG)
    hop = int(HOP_SEC * FS_EEG)
    train_starts = list(range(0, n_train - win + 1, hop))
    assert train_starts and max(train_starts) + win <= n_train

    model_path = SOURCE / f"{task}_global_models.npz"
    saved_models = np.load(model_path)
    scaler_mean = saved_models["scaler_mean"]
    scaler_scale = saved_models["scaler_scale"]

    global_train, global_valid = reconstruct_global_train(
        eeg_noisy[:n_train], imu_all[:n_train], train_starts, win, model_path,
    )
    per_window_train, per_window_valid = reconstruct_per_window_train(
        eeg_noisy[:n_train], imu_all[:n_train], eeg_ref[:n_train],
        train_starts, win, scaler_mean, scaler_scale,
    )
    if not np.array_equal(global_valid, per_window_valid):
        raise AssertionError("Training reconstruction masks differ")
    train_signals = {
        "raw": eeg_noisy[:n_train].astype(np.float64),
        **per_window_train,
        **global_train,
    }
    train_masks = {
        "raw": np.ones(n_train, dtype=bool),
        **{name: per_window_valid for name in per_window_train},
        **{name: global_valid for name in global_train},
    }
    np.savez_compressed(
        OUT / f"{task}_train_reconstruction.npz",
        sample_index=np.arange(n_train),
        model_valid_mask=per_window_valid,
        raw=train_signals["raw"],
        **{name: train_signals[name] for name in METHODS if name != "raw"},
    )

    source_eval = pd.read_csv(SOURCE / f"{task}_signals.csv")
    signal_columns = {
        "eval_sample": source_eval.eval_sample.to_numpy(),
        "source_sample": source_eval.source_sample.to_numpy(),
        "time_s": source_eval.time_s.to_numpy(),
    }
    rows = []
    threshold_rows = []
    for method in METHODS:
        eval_raw = source_eval[f"{method}__none"].to_numpy()
        train_values = train_signals[method][train_masks[method]]
        if len(train_values) == 0 or not np.isfinite(train_values).all():
            raise ValueError(f"Invalid training reconstruction for {task}/{method}")
        train_lo, train_hi = np.percentile(train_values, [2, 98])
        eval_lo, eval_hi = np.percentile(eval_raw, [2, 98])
        thresholds = {"train": (train_lo, train_hi), "eval": (eval_lo, eval_hi)}
        for source_name, values in (("train", train_values), ("eval", eval_raw)):
            lo, hi = thresholds[source_name]
            threshold_rows.append({
                "task": task, "method": method, "threshold_source": source_name,
                "clip_lo": float(lo), "clip_hi": float(hi),
                "clip_width": float(hi - lo), "threshold_sample_count": int(len(values)),
                "eval_clipped_sample_count": int(np.count_nonzero((eval_raw < lo) | (eval_raw > hi))),
                "eval_clip_fraction": float(np.mean((eval_raw < lo) | (eval_raw > hi))),
                "train_window_count": len(train_starts) if source_name == "train" and method != "raw" else 0,
            })
        for state, threshold_source, use_median, use_sg in STATE_DEFS:
            threshold = thresholds[threshold_source] if threshold_source else None
            result = apply_state(eval_raw, threshold, use_median, use_sg)
            signal_columns[f"{method}__{state}"] = result
            rows.append({
                "task": task, "method": method, "state": state,
                "threshold_source": threshold_source or "none",
                "uses_median": int(use_median), "uses_sg": int(use_sg),
                **eval_losses(result, baseline), **proxy_metrics(result, baseline),
            })

    pd.DataFrame(signal_columns).to_csv(
        OUT / f"{task}_signals.csv", index=False, float_format="%.17g",
    )
    elapsed = time.perf_counter() - started
    diagnostics = {
        "n_samples": int(n), "n_train": int(n_train), "n_eval": int(n - n_train),
        "train_window_count": len(train_starts),
        "train_start_max": int(max(train_starts)),
        "train_end_max": int(max(train_starts) + win),
        "evaluation_start": int(n_train),
        "model_threshold_valid_samples": int(np.count_nonzero(per_window_valid)),
        "raw_threshold_samples": int(n_train),
        "train_threshold_protocol": (
            "2nd/98th percentiles of OLA reconstruction from complete train-only windows; "
            "zero-Hann-weight samples excluded; raw uses all training samples"
        ),
        "evaluation_reconstruction": f"reused unchanged from {SOURCE}",
        "elapsed_seconds": elapsed,
    }
    print(pd.DataFrame(rows).query("method == 'per_window_ridge_adam'")[[
        "state", "temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index",
    ]].to_string(index=False), flush=True)
    print(f"  elapsed={elapsed:.2f}s", flush=True)
    return rows, threshold_rows, diagnostics


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    started = time.perf_counter()
    all_rows = []
    all_thresholds = []
    metadata = {
        "protocol": "same evaluation reconstruction; train-only vs evaluation-adaptive 2nd/98th clipping",
        "imu_time_alignment": "datetime.total_seconds" if ROBUST_SECONDS else "official pandas conversion (legacy diagnostic)",
        "source_results": str(SOURCE),
        "states": [
            {"state": state, "threshold_source": source or "none", "median": median, "sg": sg}
            for state, source, median, sg in STATE_DEFS
        ],
        "train_threshold_protocol": (
            "Complete 2-second windows fully inside first 70%; Hann overlap-add; "
            "only valid positive-weight training samples used for percentiles"
        ),
        "eval_threshold_protocol": "Each saved evaluation reconstruction's own 2nd/98th percentiles",
        "no_leak_scope": (
            "Train thresholds use no evaluation samples. Evaluation-adaptive arms are diagnostic "
            "and not strict deployment results."
        ),
        "optimism_definition": (
            "train-threshold metric minus eval-threshold metric; positive means eval-adaptive "
            "clipping gives a lower (apparently better) value"
        ),
        "reference": "baseline_quiet.csv; quiet reference only, eyes-closed status unverified",
        "proxy_metric_notice": "Local proxies; absolute values not comparable with paper Table 2",
        "random_seed": 0,
        "packages": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "torch": torch.__version__,
        },
        "tasks": {},
    }
    for walk_file in WALKING_FILES:
        rows, thresholds, diagnostics = process_task(walk_file)
        task = walk_file.replace(".csv", "")
        all_rows.extend(rows)
        all_thresholds.extend(thresholds)
        metadata["tasks"][task] = diagnostics

    metrics_df = pd.DataFrame(all_rows)
    optimism_df = derive_optimism(metrics_df)
    thresholds_df = pd.DataFrame(all_thresholds)
    threshold_lookup = thresholds_df.set_index(["task", "method", "threshold_source"])
    shifts = []
    for task in metrics_df.task.unique():
        for method in METHODS:
            train = threshold_lookup.loc[(task, method, "train")]
            evaluation = threshold_lookup.loc[(task, method, "eval")]
            shifts.append({
                "task": task, "method": method,
                "train_lo": train.clip_lo, "train_hi": train.clip_hi,
                "eval_lo": evaluation.clip_lo, "eval_hi": evaluation.clip_hi,
                "train_width": train.clip_width, "eval_width": evaluation.clip_width,
                "clip_fraction_with_train_threshold": train.eval_clip_fraction,
                "clip_fraction_with_eval_threshold": evaluation.eval_clip_fraction,
                "clip_fraction_difference_train_minus_eval": train.eval_clip_fraction - evaluation.eval_clip_fraction,
                "width_change_pct_eval_vs_train": 100.0 * (evaluation.clip_width - train.clip_width) / (abs(train.clip_width) + 1e-20),
            })
    metrics_df.to_csv(OUT / "metrics.csv", index=False, float_format="%.17g")
    optimism_df.to_csv(OUT / "optimism_comparisons.csv", index=False, float_format="%.17g")
    thresholds_df.to_csv(OUT / "thresholds.csv", index=False, float_format="%.17g")
    pd.DataFrame(shifts).to_csv(OUT / "threshold_shifts.csv", index=False, float_format="%.17g")
    for task in metrics_df.task.unique():
        plot_task(task, metrics_df, OUT / f"{task}_threshold_source.png")
    metadata["total_elapsed_seconds"] = time.perf_counter() - started
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"\nSaved {len(metrics_df)} metric rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
