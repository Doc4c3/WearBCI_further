"""Controlled training-strategy and unified-post-processing ablation.

Four reconstruction variants are compared on the public WearBCI walking sample:
1. per_window_ridge_adam (transductive, official training strategy)
2. per_window_ridge_only (transductive, without Adam)
3. global_ridge_train_only (strict train-only global Ridge)
4. global_ridge_adam_train_only (strict train-only global Ridge + Adam)

Every output is evaluated both before post-processing and after exactly the
same median filter (kernel=5) -> Savitzky-Golay filter (51, poly=3). No
percentile clipping is used in this controlled comparison.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import platform
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy.signal import medfilt, savgol_filter, welch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from config import (
    WALKING_FILES, TRAIN_RATIO, RIDGE_ALPHA, FS_EEG, WIN_SEC, HOP_SEC,
    SG_WIN, SG_POLY, BP_LOW, BP_HIGH, NPERSEG, FINETUNE_STEPS, LR,
    LAMBDA_T, LAMBDA_F, LAMBDA_R,
)
from core.evaluate import eval_losses
from core.losses import compute_ref_psd
from core.model import lag_features
from paper_proxy_metrics import proxy_metrics

ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
if ROBUST_SECONDS:
    from core.data_loader_seconds import load_data_seconds as load_data
else:
    from core.data_loader import load_data

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "per_window_ridge_adam",
    "per_window_ridge_only",
    "global_ridge_train_only",
    "global_ridge_adam_train_only",
]
ALL_METHODS = ["raw", *METHODS]
METRIC_KEYS = [
    "temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index",
]


def apply_unified_post_process(signal):
    """Apply median filter then Savitzky-Golay smoothing, without clipping."""
    sig = medfilt(np.asarray(signal, dtype=np.float64), kernel_size=5)
    window = min(SG_WIN, len(sig))
    if window % 2 == 0:
        window -= 1
    if window <= SG_POLY:
        raise ValueError("Signal is too short for Savitzky-Golay filtering")
    return savgol_filter(sig, window_length=window, polyorder=SG_POLY)


def temporal_loss_device(cleaned, ref_rms):
    rms = torch.sqrt(torch.mean(cleaned ** 2) + 1e-12)
    return torch.abs(rms - ref_rms) / (ref_rms + 1e-10)


def frequency_loss_device(cleaned, ref_psd, fs=FS_EEG):
    """Official frequency loss, with tensors allocated on cleaned's device."""
    n = cleaned.shape[0]
    freqs = torch.fft.rfftfreq(NPERSEG, d=1.0 / fs, device=cleaned.device)
    mask = (freqs >= BP_LOW) & (freqs <= BP_HIGH)
    n_segs = max(1, n // NPERSEG)
    psd_sum = torch.zeros(NPERSEG // 2 + 1, dtype=torch.float32, device=cleaned.device)
    valid = 0
    for i in range(n_segs):
        seg = cleaned[i * NPERSEG:(i + 1) * NPERSEG]
        if seg.shape[0] < NPERSEG:
            break
        fft_v = torch.fft.rfft(seg)
        psd_sum += (fft_v.real ** 2 + fft_v.imag ** 2) / NPERSEG
        valid += 1
    if valid == 0:
        return torch.zeros((), dtype=torch.float32, device=cleaned.device)
    return torch.mean(torch.abs((psd_sum / valid)[mask] - ref_psd[mask]) / (ref_psd[mask] + 1e-20))


def adam_from_ridge(x_scaled, noisy, ridge, ref_rms, ref_psd, device):
    """Fine-tune one linear model from a supplied Ridge initialisation."""
    x_t = torch.from_numpy(np.ascontiguousarray(x_scaled, dtype=np.float32)).to(device)
    noisy_t = torch.from_numpy(np.ascontiguousarray(noisy, dtype=np.float32)).to(device)
    model = torch.nn.Linear(x_scaled.shape[1], 1, bias=True).to(device)
    with torch.no_grad():
        weight = torch.from_numpy(np.asarray(ridge.coef_, dtype=np.float32)).reshape(1, -1).to(device)
        model.weight.copy_(weight)
        model.bias.fill_(float(ridge.intercept_))
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(FINETUNE_STEPS):
        optimiser.zero_grad()
        cleaned = noisy_t - model(x_t).squeeze()
        loss = (
            LAMBDA_T * temporal_loss_device(cleaned, ref_rms)
            + LAMBDA_F * frequency_loss_device(cleaned, ref_psd)
            + LAMBDA_R * torch.sum(model.weight ** 2)
        )
        loss.backward()
        optimiser.step()
    weights = model.weight.detach().cpu().numpy().flatten()
    bias = float(model.bias.detach().cpu())
    del x_t, noisy_t, model, optimiser
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return weights, bias


def reconstruct_per_window(eeg_noisy, imu_all, artifact, scaler, all_starts,
                           win, ref_rms, ref_psd_cpu):
    """Fit Ridge and Ridge+Adam independently in every reconstruction window."""
    n = len(eeg_noisy)
    hann = np.hanning(win)
    out_sum = {name: np.zeros(n, dtype=np.float64) for name in (
        "per_window_ridge_adam", "per_window_ridge_only")}
    weight_sum = np.zeros(n, dtype=np.float64)
    cpu = torch.device("cpu")
    for index, start in enumerate(all_starts):
        end = start + win
        x_w = lag_features(imu_all[start:end]).astype(np.float32)
        x_s = scaler.transform(x_w).astype(np.float32)
        ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
        ridge.fit(x_s, artifact[start:end])
        w_adam, b_adam = adam_from_ridge(
            x_s, eeg_noisy[start:end], ridge, ref_rms, ref_psd_cpu, cpu,
        )
        cleaned_ridge = eeg_noisy[start:end] - (x_s @ ridge.coef_ + ridge.intercept_)
        cleaned_adam = eeg_noisy[start:end] - (x_s @ w_adam + b_adam)
        out_sum["per_window_ridge_only"][start:end] += cleaned_ridge * hann
        out_sum["per_window_ridge_adam"][start:end] += cleaned_adam * hann
        weight_sum[start:end] += hann
        if (index + 1) % 30 == 0 or index + 1 == len(all_starts):
            print(f"    per-window models: {index + 1}/{len(all_starts)}", flush=True)
    mask = weight_sum > 1e-10
    output = {}
    for name, values in out_sum.items():
        reconstructed = eeg_noisy.astype(np.float64, copy=True)
        np.divide(values, weight_sum, out=reconstructed, where=mask)
        output[name] = reconstructed
    return output


def reconstruct_global_pair(eeg_noisy, imu_all, scaler, all_starts, win,
                            ridge, adam_weights, adam_bias):
    """Reconstruct two fixed global models using identical overlap-add."""
    n = len(eeg_noisy)
    hann = np.hanning(win)
    names = ["global_ridge_train_only", "global_ridge_adam_train_only"]
    out_sum = {name: np.zeros(n, dtype=np.float64) for name in names}
    weight_sum = np.zeros(n, dtype=np.float64)
    for start in all_starts:
        end = start + win
        x_w = lag_features(imu_all[start:end]).astype(np.float32)
        x_s = scaler.transform(x_w).astype(np.float32)
        pred_ridge = x_s @ ridge.coef_ + ridge.intercept_
        pred_adam = x_s @ adam_weights + adam_bias
        out_sum[names[0]][start:end] += (eeg_noisy[start:end] - pred_ridge) * hann
        out_sum[names[1]][start:end] += (eeg_noisy[start:end] - pred_adam) * hann
        weight_sum[start:end] += hann
    mask = weight_sum > 1e-10
    output = {}
    for name, values in out_sum.items():
        reconstructed = eeg_noisy.astype(np.float64, copy=True)
        np.divide(values, weight_sum, out=reconstructed, where=mask)
        output[name] = reconstructed
    return output


def plot_task(task, signal_columns, baseline, path):
    """Plot only unified outputs for a readable controlled comparison."""
    n_eval = len(signal_columns["raw__none"])
    n_view = min(int(10 * FS_EEG), n_eval)
    t = np.arange(n_view) / FS_EEG
    base_n = min(n_view, len(baseline))
    colors = {
        "per_window_ridge_adam": "steelblue",
        "per_window_ridge_only": "darkorange",
        "global_ridge_train_only": "darkviolet",
        "global_ridge_adam_train_only": "crimson",
    }
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), constrained_layout=True)
    fig.suptitle(f"{task}: unified post-processing ablation", fontsize=14)

    ax = axes[0]
    ax.plot(t, signal_columns["raw__none"][:n_view], color="tomato", lw=1.0,
            alpha=0.75, label="Raw EEG")
    ax.plot(np.arange(base_n) / FS_EEG,
            baseline[:base_n] - np.mean(baseline[:base_n]),
            color="seagreen", lw=1.0, label="Quiet reference (centred)")
    ax.set_ylabel("Amplitude (uV)")
    ax.set_xlabel("Time (s; first 10 s of evaluation segment)")
    ax.legend()

    ax = axes[1]
    for method in METHODS:
        signal = signal_columns[f"{method}__unified"][:n_view]
        ax.plot(t, signal - np.mean(signal), lw=1.0, alpha=0.85,
                color=colors[method], label=method)
    ax.plot(np.arange(base_n) / FS_EEG,
            baseline[:base_n] - np.mean(baseline[:base_n]),
            color="seagreen", lw=1.1, label="Quiet reference")
    ax.set_ylabel("Zero-centred amplitude (uV)")
    ax.set_xlabel("Time (s; first 10 s of evaluation segment)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[2]
    spectra = [("raw__none", "Raw EEG", "tomato")]
    spectra += [(f"{method}__unified", method, colors[method]) for method in METHODS]
    for column, label, color in spectra:
        f, p = welch(signal_columns[column], fs=FS_EEG, window="hann",
                     nperseg=1024, noverlap=512, scaling="density")
        band = (f >= BP_LOW) & (f <= BP_HIGH)
        ax.semilogy(f[band], p[band] + 1e-20, label=label, color=color, lw=1.15)
    f, p = welch(baseline, fs=FS_EEG, window="hann", nperseg=1024,
                 noverlap=512, scaling="density")
    band = (f >= BP_LOW) & (f <= BP_HIGH)
    ax.semilogy(f[band], p[band] + 1e-20, label="Quiet reference",
                color="seagreen", lw=1.4)
    ax.set_ylabel("Welch PSD (uV^2/Hz; full evaluation segment)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend(fontsize=8, ncol=2)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def derive_comparisons(metrics_df):
    rows = []
    for task in metrics_df["task"].unique():
        task_df = metrics_df[metrics_df.task == task]
        lookup = task_df.set_index(["method", "postprocess"])
        for method in ALL_METHODS:
            for metric in METRIC_KEYS:
                before = float(lookup.loc[(method, "none"), metric])
                after = float(lookup.loc[(method, "unified"), metric])
                rows.append({
                    "comparison_type": "postprocess",
                    "task": task,
                    "postprocess": "none_to_unified",
                    "reference_method": method,
                    "comparison_method": method,
                    "metric": metric,
                    "reference_value": before,
                    "comparison_value": after,
                    "change_pct": 100.0 * (after - before) / (abs(before) + 1e-20),
                })
        method_pairs = [
            ("per_window_ridge_only", "per_window_ridge_adam"),
            ("global_ridge_train_only", "global_ridge_adam_train_only"),
            ("per_window_ridge_only", "global_ridge_train_only"),
            ("per_window_ridge_adam", "global_ridge_adam_train_only"),
        ]
        for reference_method, comparison_method in method_pairs:
            for postprocess in ("none", "unified"):
                for metric in METRIC_KEYS:
                    reference = float(lookup.loc[(reference_method, postprocess), metric])
                    comparison = float(lookup.loc[(comparison_method, postprocess), metric])
                    rows.append({
                        "comparison_type": "method",
                        "task": task,
                        "postprocess": postprocess,
                        "reference_method": reference_method,
                        "comparison_method": comparison_method,
                        "metric": metric,
                        "reference_value": reference,
                        "comparison_value": comparison,
                        "change_pct": 100.0 * (comparison - reference) / (abs(reference) + 1e-20),
                    })
    return pd.DataFrame(rows)


def process_task(walk_file, global_device):
    task = walk_file.replace(".csv", "")
    started = time.perf_counter()
    print(f"\n=== {task}: controlled ablation ===", flush=True)
    eeg_noisy, imu_all, eeg_ref, eeg_base = load_data(walk_file)
    n = len(eeg_noisy)
    n_train = int(n * TRAIN_RATIO)
    win = int(WIN_SEC * FS_EEG)
    hop = int(HOP_SEC * FS_EEG)
    train_starts = list(range(0, n_train - win + 1, hop))
    all_starts = list(range(0, n - win + 1, hop))
    if not train_starts or max(train_starts) + win > n_train:
        raise AssertionError("A global training window crosses the training boundary")

    artifact = eeg_noisy - eeg_ref
    x_train_raw = np.vstack([
        lag_features(imu_all[start:start + win]).astype(np.float32)
        for start in train_starts
    ])
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
    del x_train_raw
    y_train = np.concatenate([
        artifact[start:start + win] for start in train_starts
    ]).astype(np.float32)
    noisy_train = np.concatenate([
        eeg_noisy[start:start + win] for start in train_starts
    ]).astype(np.float32)

    ref_rms = float(np.sqrt(np.mean(eeg_ref ** 2)))
    ref_psd_cpu = compute_ref_psd(eeg_ref)
    print("  fitting one strict global Ridge", flush=True)
    global_ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    global_ridge.fit(x_train, y_train)

    print(f"  fine-tuning one global model on {global_device}", flush=True)
    global_adam_weights, global_adam_bias = adam_from_ridge(
        x_train, noisy_train, global_ridge, ref_rms,
        ref_psd_cpu.to(global_device), global_device,
    )
    full_signals = reconstruct_global_pair(
        eeg_noisy, imu_all, scaler, all_starts, win, global_ridge,
        global_adam_weights, global_adam_bias,
    )
    del x_train, y_train, noisy_train

    print("  fitting per-window variants on CPU (including evaluation windows)", flush=True)
    full_signals.update(reconstruct_per_window(
        eeg_noisy, imu_all, artifact, scaler, all_starts, win, ref_rms, ref_psd_cpu,
    ))

    full_signals["raw"] = eeg_noisy.astype(np.float64)
    signal_columns = {
        "eval_sample": np.arange(n - n_train, dtype=np.int64),
        "source_sample": np.arange(n_train, n, dtype=np.int64),
        "time_s": np.arange(n - n_train, dtype=np.float64) / FS_EEG,
    }
    rows = []
    for method in ALL_METHODS:
        raw_eval = full_signals[method][n_train:]
        processed_eval = apply_unified_post_process(raw_eval)
        variants = {"none": raw_eval, "unified": processed_eval}
        fit_scope = "not_applicable"
        uses_adam = False
        if method.startswith("per_window"):
            fit_scope = "each_window_including_evaluation"
            uses_adam = method.endswith("adam")
        elif method.startswith("global"):
            fit_scope = "first_70pct_complete_windows_only"
            uses_adam = method.endswith("train_only") and "adam" in method
        for postprocess, signal in variants.items():
            signal_columns[f"{method}__{postprocess}"] = signal
            losses = eval_losses(signal, eeg_base)
            proxies = proxy_metrics(signal, eeg_base)
            rows.append({
                "task": task,
                "method": method,
                "postprocess": postprocess,
                "fit_scope": fit_scope,
                "uses_adam": bool(uses_adam),
                **losses,
                **proxies,
            })

    signal_path = OUT / f"{task}_signals.csv"
    pd.DataFrame(signal_columns).to_csv(signal_path, index=False, float_format="%.17g")
    plot_task(task, signal_columns, eeg_base, OUT / f"{task}_comparison.png")
    np.savez_compressed(
        OUT / f"{task}_global_models.npz",
        ridge_coef=global_ridge.coef_,
        ridge_intercept=np.asarray(global_ridge.intercept_),
        adam_coef=global_adam_weights,
        adam_intercept=np.asarray(global_adam_bias),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
    )
    elapsed = time.perf_counter() - started
    diagnostics = {
        "n_samples": int(n),
        "n_train": int(n_train),
        "n_eval": int(n - n_train),
        "window_samples": int(win),
        "hop_samples": int(hop),
        "train_window_count": len(train_starts),
        "all_reconstruction_window_count": len(all_starts),
        "train_start_min": int(min(train_starts)),
        "train_start_max": int(max(train_starts)),
        "train_end_max": int(max(train_starts) + win),
        "evaluation_start": int(n_train),
        "train_samples_with_overlap": int(len(train_starts) * win),
        "features": int(global_ridge.n_features_in_),
        "global_adam_training_loss_signal": "concatenated overlapping training windows",
        "per_window_adam_device": "cpu",
        "global_adam_device": str(global_device),
        "postprocess": "median(kernel=5) -> Savitzky-Golay(window=51, poly=3); no clipping",
        "elapsed_seconds": elapsed,
    }
    summary = pd.DataFrame(rows)
    print(summary[["method", "postprocess", "temporal_loss", "frequency_loss",
                   "d_psd_proxy", "d_alpha_proxy", "emg_index"]].to_string(index=False), flush=True)
    print(f"  elapsed={elapsed:.2f}s", flush=True)
    return rows, diagnostics


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    global_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True,
        ).strip()
    except Exception:
        git_commit = "unknown"

    all_rows = []
    metadata = {
        "protocol": "controlled four-method ablation; unified no-clipping post-processing",
        "imu_time_alignment": "robust pandas total_seconds" if ROBUST_SECONDS else "official integer datetime divided by 1e9",
        "train_ratio": TRAIN_RATIO,
        "ridge_alpha": RIDGE_ALPHA,
        "finetune_steps": FINETUNE_STEPS,
        "learning_rate": LR,
        "loss_weights": {"temporal": LAMBDA_T, "frequency": LAMBDA_F, "ridge": LAMBDA_R},
        "random_seed": 0,
        "global_adam_device": str(global_device),
        "global_adam_training_assumption": (
            "Temporal and frequency losses are computed on concatenated, overlapping "
            "2-second training windows; evaluation windows are excluded."
        ),
        "lag_features": "official np.roll boundary wrap retained; not changed in this ablation",
        "reference": (
            "baseline_quiet.csv, called quiet reference only; eyes-closed status unverified"
        ),
        "proxy_metric_notice": (
            "Local explicit proxies, not official paper implementations; do not compare "
            "absolute values with WearBCI Table 2."
        ),
        "proxy_metrics": {
            "welch": "Hann; nperseg=1024; 50% overlap; density; fs=250 Hz",
            "d_psd_proxy": (
                "sqrt(sum(w*(P-Pref)^2))/sqrt(sum(w*Pref^2)); 1--45 Hz; "
                "w=2 for alpha 8--13 and beta 13--30 Hz, otherwise 1"
            ),
            "d_alpha_proxy": "abs(max(P_alpha)-max(Pref_alpha))/(max(Pref_alpha)+1e-20)",
            "emg_index": "integrated PSD 30--45 Hz divided by integrated PSD 8--30 Hz",
        },
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "git_commit": git_commit,
        "tasks": {},
    }
    for walk_file in WALKING_FILES:
        rows, diagnostics = process_task(walk_file, global_device)
        all_rows.extend(rows)
        metadata["tasks"][walk_file.replace(".csv", "")] = diagnostics

    metrics_df = pd.DataFrame(all_rows)
    derived_df = derive_comparisons(metrics_df)
    metrics_df.to_csv(OUT / "metrics.csv", index=False, float_format="%.17g")
    derived_df.to_csv(OUT / "derived_comparisons.csv", index=False, float_format="%.17g")
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"\nSaved controlled ablation outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
