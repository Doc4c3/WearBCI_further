"""Controlled ablation of np.roll boundary wrap versus zero-padded IMU lags.

Ridge-only models are used because earlier experiments showed negligible Adam
impact. Per-window and strict global training scopes are both tested. All methods
share the same windows, overlap-add, and no-clipping median+SG post-processing.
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
from scipy.signal import medfilt, savgol_filter, welch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from config import (
    FS_EEG, WIN_SEC, HOP_SEC, TRAIN_RATIO, RIDGE_ALPHA, WALKING_FILES,
    LAG_MS, LAG_STEP, SG_WIN, SG_POLY, BP_LOW, BP_HIGH,
)
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
if ROBUST_SECONDS:
    from core.data_loader_seconds import load_data_seconds as load_data
else:
    from core.data_loader import load_data
from core.evaluate import eval_losses
from core.model import lag_features
from paper_proxy_metrics import proxy_metrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
OUT = HERE / "results" / ("lag_boundary_corrected" if ROBUST_SECONDS else "lag_boundary_ablation")
OUT.mkdir(parents=True, exist_ok=True)

FEATURE_MODES = {"roll": lag_features, "zero": None}  # assigned below
SCOPES = ["per_window", "global"]
METHODS = [f"{scope}_{mode}_ridge" for scope in SCOPES for mode in FEATURE_MODES]
METRIC_KEYS = ["temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index"]
COLORS = {
    "raw": "grey", "per_window_roll_ridge": "steelblue",
    "per_window_zero_ridge": "darkorange", "global_roll_ridge": "darkviolet",
    "global_zero_ridge": "crimson",
}


def lag_features_zero(imu_window, fs=FS_EEG):
    """Match np.roll feature ordering but use zeros instead of wrapped samples."""
    x = np.asarray(imu_window)
    n = len(x)
    lag_max = int(LAG_MS * fs / 1000)
    step = max(1, int(LAG_STEP * fs / 1000))
    features = []
    for lag in range(-lag_max, lag_max + 1, step):
        shifted = np.zeros_like(x)
        if lag > 0:
            shifted[lag:] = x[:n - lag]
        elif lag < 0:
            shifted[:n + lag] = x[-lag:]
        else:
            shifted[:] = x
        features.append(shifted)
    return np.hstack(features)


FEATURE_MODES["zero"] = lag_features_zero


def unified_post(signal):
    return savgol_filter(medfilt(signal, kernel_size=5), window_length=SG_WIN, polyorder=SG_POLY)


def fit_global(feature_fn, eeg_noisy, eeg_ref, imu_all, train_starts, win):
    artifact = eeg_noisy - eeg_ref
    x_raw = np.vstack([
        feature_fn(imu_all[start:start + win]).astype(np.float32)
        for start in train_starts
    ])
    y_train = np.concatenate([
        artifact[start:start + win] for start in train_starts
    ]).astype(np.float32)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_raw).astype(np.float32)
    del x_raw
    ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    ridge.fit(x_train, y_train)
    return scaler, ridge


def reconstruct_global(eeg_noisy, imu_all, scaler, ridge, feature_fn, starts, win):
    n = len(eeg_noisy)
    hann = np.hanning(win)
    out_sum = np.zeros(n, dtype=np.float64)
    weight_sum = np.zeros(n, dtype=np.float64)
    for start in starts:
        end = start + win
        x = scaler.transform(feature_fn(imu_all[start:end])).astype(np.float32)
        cleaned = eeg_noisy[start:end] - (x @ ridge.coef_ + ridge.intercept_)
        out_sum[start:end] += cleaned * hann
        weight_sum[start:end] += hann
    valid = weight_sum > 1e-10
    output = eeg_noisy.astype(np.float64, copy=True)
    np.divide(out_sum, weight_sum, out=output, where=valid)
    return output


def reconstruct_per_window(eeg_noisy, imu_all, eeg_ref, scalers, starts, win):
    artifact = eeg_noisy - eeg_ref
    hann = np.hanning(win)
    names = [f"per_window_{mode}_ridge" for mode in FEATURE_MODES]
    out_sum = {name: np.zeros(len(eeg_noisy), dtype=np.float64) for name in names}
    weight_sum = np.zeros(len(eeg_noisy), dtype=np.float64)
    for index, start in enumerate(starts):
        end = start + win
        for mode, feature_fn in FEATURE_MODES.items():
            name = f"per_window_{mode}_ridge"
            x = scalers[mode].transform(feature_fn(imu_all[start:end])).astype(np.float32)
            ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
            ridge.fit(x, artifact[start:end])
            cleaned = eeg_noisy[start:end] - (x @ ridge.coef_ + ridge.intercept_)
            out_sum[name][start:end] += cleaned * hann
        weight_sum[start:end] += hann
        if (index + 1) % 40 == 0 or index + 1 == len(starts):
            print(f"    per-window lag modes: {index + 1}/{len(starts)}", flush=True)
    valid = weight_sum > 1e-10
    output = {}
    for name, values in out_sum.items():
        reconstructed = eeg_noisy.astype(np.float64, copy=True)
        np.divide(values, weight_sum, out=reconstructed, where=valid)
        output[name] = reconstructed
    return output


def derive_comparisons(metrics_df):
    lookup = metrics_df.set_index(["task", "method", "postprocess"])
    rows = []
    for task in metrics_df.task.unique():
        for scope in SCOPES:
            for postprocess in ("none", "unified"):
                for metric in METRIC_KEYS:
                    roll = float(lookup.loc[(task, f"{scope}_roll_ridge", postprocess), metric])
                    zero = float(lookup.loc[(task, f"{scope}_zero_ridge", postprocess), metric])
                    rows.append({
                        "task": task, "training_scope": scope, "postprocess": postprocess,
                        "metric": metric, "roll_value": roll, "zero_value": zero,
                        "absolute_change_zero_minus_roll": zero - roll,
                        "change_pct_zero_vs_roll": 100.0 * (zero - roll) / (abs(roll) + 1e-20),
                    })
    return pd.DataFrame(rows)


def plot_task(task, columns, baseline, path):
    n_view = min(int(10 * FS_EEG), len(columns["raw__none"]))
    t = np.arange(n_view) / FS_EEG
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), constrained_layout=True)
    fig.suptitle(f"{task}: wrapped versus zero-padded IMU lag features", fontsize=14)

    ax = axes[0]
    for method in METHODS:
        signal = columns[f"{method}__unified"][:n_view]
        ax.plot(t, signal - np.mean(signal), lw=1.0, color=COLORS[method], label=method)
    base = baseline[:n_view]
    ax.plot(np.arange(len(base)) / FS_EEG, base - np.mean(base), color="seagreen",
            lw=1.1, label="Quiet reference")
    ax.set_ylabel("Zero-centred amplitude (uV)")
    ax.set_xlabel("Time (s; first 10 s, unified post-processing)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    for method in METHODS:
        f, p = welch(columns[f"{method}__unified"], fs=FS_EEG, window="hann",
                     nperseg=1024, noverlap=512, scaling="density")
        band = (f >= BP_LOW) & (f <= BP_HIGH)
        ax.semilogy(f[band], p[band] + 1e-20, lw=1.1, color=COLORS[method], label=method)
    f, p = welch(baseline, fs=FS_EEG, window="hann", nperseg=1024,
                 noverlap=512, scaling="density")
    band = (f >= BP_LOW) & (f <= BP_HIGH)
    ax.semilogy(f[band], p[band] + 1e-20, color="seagreen", lw=1.3, label="Quiet reference")
    ax.set_ylabel("Welch PSD (uV^2/Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[2]
    for scope, color in (("per_window", "darkorange"), ("global", "crimson")):
        difference = (columns[f"{scope}_zero_ridge__none"]
                      - columns[f"{scope}_roll_ridge__none"])
        ax.plot(np.arange(len(difference)) / FS_EEG, difference, lw=0.8,
                color=color, label=f"{scope}: zero - roll")
    ax.set_ylabel("Raw reconstruction difference (uV)")
    ax.set_xlabel("Evaluation time (s)")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def self_test():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 30))
    rolled = lag_features(x)
    padded = lag_features_zero(x)
    assert rolled.shape == padded.shape == (500, 1260)
    assert np.isfinite(padded).all()
    # Interior samples unaffected by ±250 ms lags must be identical.
    assert np.allclose(rolled[70:-70], padded[70:-70])
    assert not np.allclose(rolled[:70], padded[:70])
    assert not np.allclose(rolled[-70:], padded[-70:])
    print("Lag-feature self-test passed: shape, interior identity, and boundary differences.")


def process_task(walk_file):
    task = walk_file.replace(".csv", "")
    started = time.perf_counter()
    print(f"\n=== {task}: lag boundary ablation ===", flush=True)
    eeg_noisy, imu_all, eeg_ref, baseline = load_data(walk_file)
    n = len(eeg_noisy)
    n_train = int(n * TRAIN_RATIO)
    win = int(WIN_SEC * FS_EEG)
    hop = int(HOP_SEC * FS_EEG)
    train_starts = list(range(0, n_train - win + 1, hop))
    all_starts = list(range(0, n - win + 1, hop))
    assert max(train_starts) + win <= n_train

    scalers = {}
    global_models = {}
    for mode, feature_fn in FEATURE_MODES.items():
        print(f"  fitting global {mode} Ridge", flush=True)
        scaler, ridge = fit_global(feature_fn, eeg_noisy, eeg_ref, imu_all, train_starts, win)
        scalers[mode] = scaler
        global_models[mode] = ridge

    full_signals = {"raw": eeg_noisy.astype(np.float64)}
    for mode, feature_fn in FEATURE_MODES.items():
        full_signals[f"global_{mode}_ridge"] = reconstruct_global(
            eeg_noisy, imu_all, scalers[mode], global_models[mode], feature_fn, all_starts, win,
        )
    full_signals.update(reconstruct_per_window(
        eeg_noisy, imu_all, eeg_ref, scalers, all_starts, win,
    ))

    n_eval = n - n_train
    columns = {
        "eval_sample": np.arange(n_eval),
        "source_sample": np.arange(n_train, n),
        "time_s": np.arange(n_eval) / FS_EEG,
    }
    rows = []
    signal_diagnostics = []
    for method in ["raw", *METHODS]:
        raw_eval = full_signals[method][n_train:]
        for postprocess, signal in (("none", raw_eval), ("unified", unified_post(raw_eval))):
            columns[f"{method}__{postprocess}"] = signal
            rows.append({
                "task": task, "method": method, "postprocess": postprocess,
                "feature_mode": "not_applicable" if method == "raw" else ("roll" if "_roll_" in method else "zero"),
                "training_scope": "not_applicable" if method == "raw" else ("per_window" if method.startswith("per_window") else "global"),
                **eval_losses(signal, baseline), **proxy_metrics(signal, baseline),
            })
    for scope in SCOPES:
        difference = (full_signals[f"{scope}_zero_ridge"][n_train:]
                      - full_signals[f"{scope}_roll_ridge"][n_train:])
        signal_diagnostics.append({
            "task": task, "training_scope": scope,
            "difference_rms_zero_minus_roll": float(np.sqrt(np.mean(difference ** 2))),
            "difference_max_abs": float(np.max(np.abs(difference))),
            "difference_mean": float(np.mean(difference)),
        })

    pd.DataFrame(columns).to_csv(OUT / f"{task}_signals.csv", index=False, float_format="%.17g")
    model_blob = {}
    for mode in FEATURE_MODES:
        model_blob[f"{mode}_coef"] = global_models[mode].coef_
        model_blob[f"{mode}_intercept"] = np.asarray(global_models[mode].intercept_)
        model_blob[f"{mode}_mean"] = scalers[mode].mean_
        model_blob[f"{mode}_scale"] = scalers[mode].scale_
    np.savez_compressed(OUT / f"{task}_global_models.npz", **model_blob)
    plot_task(task, columns, baseline, OUT / f"{task}_lag_boundary.png")
    elapsed = time.perf_counter() - started
    diagnostics = {
        "n_samples": int(n), "n_train": int(n_train), "n_eval": int(n_eval),
        "train_window_count": len(train_starts), "all_window_count": len(all_starts),
        "train_end_max": int(max(train_starts) + win), "evaluation_start": int(n_train),
        "window_samples": int(win), "hop_samples": int(hop),
        "lag_min_samples": -int(LAG_MS * FS_EEG / 1000),
        "lag_max_samples": int(LAG_MS * FS_EEG / 1000),
        "lag_step_samples": max(1, int(LAG_STEP * FS_EEG / 1000)),
        "feature_count": 1260, "elapsed_seconds": elapsed,
    }
    print(pd.DataFrame(rows).query("method != 'raw'")[[
        "method", "postprocess", "temporal_loss", "frequency_loss", "d_psd_proxy", "emg_index",
    ]].to_string(index=False), flush=True)
    print(f"  elapsed={elapsed:.2f}s", flush=True)
    return rows, signal_diagnostics, diagnostics


def main():
    self_test()
    started = time.perf_counter()
    all_rows = []
    all_diagnostics = []
    metadata = {
        "protocol": "Ridge-only roll versus zero-pad lag ablation; per-window and strict global scopes",
        "imu_time_alignment": "datetime.total_seconds" if ROBUST_SECONDS else "official pandas conversion (legacy diagnostic)",
        "source_results": str(SOURCE),
        "lag_definition": "same LAG_MS=250, LAG_STEP=15 and feature ordering; only boundary values differ",
        "roll_boundary": "np.roll wraps samples from the opposite end of each 2-second window",
        "zero_boundary": "zeros replace samples that would otherwise wrap; interior shifted samples identical",
        "postprocess": "none and median(kernel=5) -> Savitzky-Golay(51,3); no clipping",
        "adam": "omitted because prior controlled experiment showed negligible impact",
        "reference": "baseline_quiet.csv; quiet reference only, eyes-closed status unverified",
        "proxy_metric_notice": "Local proxies; absolute values not comparable with paper Table 2",
        "packages": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "tasks": {},
    }
    for walk_file in WALKING_FILES:
        rows, diagnostics, task_metadata = process_task(walk_file)
        task = walk_file.replace(".csv", "")
        all_rows.extend(rows)
        all_diagnostics.extend(diagnostics)
        metadata["tasks"][task] = task_metadata
    metrics_df = pd.DataFrame(all_rows)
    derived_df = derive_comparisons(metrics_df)
    metrics_df.to_csv(OUT / "metrics.csv", index=False, float_format="%.17g")
    derived_df.to_csv(OUT / "derived_comparisons.csv", index=False, float_format="%.17g")
    pd.DataFrame(all_diagnostics).to_csv(OUT / "signal_diagnostics.csv", index=False, float_format="%.17g")
    metadata["total_elapsed_seconds"] = time.perf_counter() - started
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(metrics_df)} metric rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
