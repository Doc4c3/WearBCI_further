"""Strict train-only global Ridge baseline for the WearBCI walking example.

The official implementation fits a separate model for every window, including
windows in the evaluation segment. This script fits one Ridge model using only
windows fully contained in the first TRAIN_RATIO of each recording. The last
segment is used exclusively for inference and evaluation. Post-processing
clipping thresholds are also estimated from the training segment only.
"""
from pathlib import Path
import json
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
    RESULTS_DIR, WALKING_FILES, TRAIN_RATIO, RIDGE_ALPHA, FS_EEG,
    WIN_SEC, HOP_SEC, SG_WIN, SG_POLY, BP_LOW, BP_HIGH,
)
from core.data_loader import load_data
from core.evaluate import eval_losses
from core.model import lag_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "no_leak_ridge"
OUT.mkdir(parents=True, exist_ok=True)


def strict_post_process(train_signal, eval_signal):
    """Apply official filters, with clipping bounds learned from train only."""
    p_lo, p_hi = np.percentile(train_signal, [2, 98])
    sig = medfilt(np.clip(eval_signal, p_lo, p_hi), kernel_size=5)
    w = min(SG_WIN, len(sig))
    if w % 2 == 0:
        w -= 1
    cleaned = savgol_filter(sig, w, SG_POLY)
    return cleaned, float(p_lo), float(p_hi)


def fit_global_ridge(eeg_noisy, imu_all, eeg_ref):
    n = len(eeg_noisy)
    n_train = int(n * TRAIN_RATIO)
    win = int(WIN_SEC * FS_EEG)
    hop = int(HOP_SEC * FS_EEG)
    artifact = eeg_noisy - eeg_ref

    train_starts = list(range(0, n_train - win + 1, hop))
    if not train_starts:
        raise ValueError("No complete training windows")

    x_raw = np.vstack([
        lag_features(imu_all[start:start + win]) for start in train_starts
    ]).astype(np.float32)
    y_train = np.concatenate([
        artifact[start:start + win] for start in train_starts
    ]).astype(np.float32)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_raw).astype(np.float32)
    del x_raw

    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    model.fit(x_train, y_train)
    del x_train, y_train

    hann = np.hanning(win)
    out_sum = np.zeros(n, dtype=np.float64)
    wgt_sum = np.zeros(n, dtype=np.float64)
    all_starts = list(range(0, n - win + 1, hop))
    for start in all_starts:
        end = start + win
        x_w = scaler.transform(lag_features(imu_all[start:end])).astype(np.float32)
        predicted_artifact = model.predict(x_w)
        cleaned_w = eeg_noisy[start:end] - predicted_artifact
        out_sum[start:end] += cleaned_w * hann
        wgt_sum[start:end] += hann

    mask = wgt_sum > 1e-10
    eeg_full = eeg_noisy.astype(np.float64, copy=True)
    np.divide(out_sum, wgt_sum, out=eeg_full, where=mask)
    cleaned_eval, p_lo, p_hi = strict_post_process(
        eeg_full[:n_train], eeg_full[n_train:]
    )
    diagnostics = {
        "train_windows": len(train_starts),
        "all_reconstruction_windows": len(all_starts),
        "train_samples_with_overlap": int(len(train_starts) * win),
        "features": int(model.n_features_in_),
        "n_train": int(n_train),
        "n_eval": int(n - n_train),
        "clip_lo_from_train": p_lo,
        "clip_hi_from_train": p_hi,
    }
    model_blob = {
        "coef": model.coef_,
        "intercept": np.asarray(model.intercept_),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "clip_lo": np.asarray(p_lo),
        "clip_hi": np.asarray(p_hi),
    }
    return eeg_noisy[n_train:], cleaned_eval, diagnostics, model_blob


def plot_comparison(task, noisy, official, global_clean, baseline, path):
    n_eval = min(len(noisy), len(official), len(global_clean))
    noisy, official, global_clean = noisy[:n_eval], official[:n_eval], global_clean[:n_eval]
    n_view = min(int(10 * FS_EEG), n_eval)
    t = np.arange(n_view) / FS_EEG
    n_base = min(len(baseline), n_view)
    base = baseline[:n_base]

    fig, axes = plt.subplots(3, 1, figsize=(14, 13), constrained_layout=True)
    fig.suptitle(f"{task}: official per-window vs strict train-only global Ridge", fontsize=13)

    ax = axes[0]
    ax.plot(t, noisy[:n_view], color="tomato", lw=1.0, alpha=0.65, label="Noisy")
    ax.plot(t, official[:n_view], color="steelblue", lw=1.0, alpha=0.8, label="Official")
    ax.plot(t, global_clean[:n_view], color="darkviolet", lw=1.0, alpha=0.8, label="Global Ridge")
    ax.plot(np.arange(n_base) / FS_EEG, base - np.mean(base), color="seagreen", lw=1.0, label="Baseline")
    ax.set_ylim(np.percentile(noisy[:n_view], 0.5), np.percentile(noisy[:n_view], 99.5))
    ax.set_ylabel("Amplitude (uV)")
    ax.set_xlabel("Time (s)")
    ax.legend(ncol=4)

    ax = axes[1]
    for signal, label, color in ((official, "Official", "steelblue"),
                                 (global_clean, "Global Ridge", "darkviolet")):
        centered = signal[:n_view] - np.mean(signal[:n_view])
        ax.plot(t, centered, lw=1.1, label=label, color=color)
    ax.plot(np.arange(n_base) / FS_EEG, base - np.mean(base), color="seagreen", lw=1.0, label="Baseline")
    ax.set_ylabel("Zero-centred amplitude (uV)")
    ax.set_xlabel("Time (s)")
    ax.legend()

    ax = axes[2]
    for signal, label, color in ((noisy, "Noisy", "tomato"),
                                 (official, "Official", "steelblue"),
                                 (global_clean, "Global Ridge", "darkviolet"),
                                 (baseline, "Baseline", "seagreen")):
        f, p = welch(signal, fs=FS_EEG, nperseg=min(1024, len(signal)))
        band = (f >= BP_LOW) & (f <= BP_HIGH)
        ax.semilogy(f[band], p[band] + 1e-20, label=label, color=color, lw=1.2)
    ax.set_ylabel("PSD (uV^2/Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend()

    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    np.random.seed(0)
    rows = []
    run_meta = {
        "protocol": "one global Ridge per recording; train windows fully inside first 70%; last 30% inference only",
        "train_ratio": TRAIN_RATIO,
        "ridge_alpha": RIDGE_ALPHA,
        "postprocess_clip_bounds": "2nd/98th percentile of training-segment predictions only",
        "lag_features": "same official np.roll implementation; boundary wrap retained for controlled comparison",
        "packages": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "tasks": {},
    }

    for walk_file in WALKING_FILES:
        task = walk_file.replace(".csv", "")
        started = time.perf_counter()
        print(f"\n=== {task}: strict global Ridge ===", flush=True)
        eeg_noisy, imu_all, eeg_ref, eeg_base = load_data(walk_file)
        noisy_eval, global_eval, diag, model_blob = fit_global_ridge(
            eeg_noisy, imu_all, eeg_ref
        )

        official_df = pd.read_csv(HERE / "results" / f"{task}_denoised.csv")
        n_eval = min(len(noisy_eval), len(global_eval), len(official_df))
        noisy_eval = noisy_eval[:n_eval]
        global_eval = global_eval[:n_eval]
        official_eval = official_df["cleaned"].to_numpy()[:n_eval]
        official_noisy = official_df["noisy"].to_numpy()[:n_eval]
        if not np.allclose(noisy_eval, official_noisy, rtol=1e-6, atol=1e-6):
            raise AssertionError(f"Official/global evaluation signals differ for {task}")

        for method, signal in (("raw", noisy_eval), ("official_per_window", official_eval),
                               ("strict_global_ridge", global_eval)):
            metrics = eval_losses(signal, eeg_base)
            row = {"task": task, "method": method, **metrics}
            rows.append(row)
            print(method, metrics, flush=True)

        elapsed = time.perf_counter() - started
        diag["elapsed_seconds_including_io"] = elapsed
        run_meta["tasks"][task] = diag
        np.savez_compressed(OUT / f"{task}_model.npz", **model_blob)
        pd.DataFrame({
            "noisy": noisy_eval,
            "official_cleaned": official_eval,
            "global_ridge_cleaned": global_eval,
        }).to_csv(OUT / f"{task}_comparison.csv", index=False)
        plot_comparison(task, noisy_eval, official_eval, global_eval, eeg_base,
                        OUT / f"{task}_comparison.png")
        print(f"elapsed={elapsed:.2f}s; saved outputs to {OUT}", flush=True)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT / "metrics.csv", index=False)
    run_meta["metrics"] = rows
    (OUT / "run_metadata.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n", metrics_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
