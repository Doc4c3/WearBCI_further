"""Train-calibrated motion-intensity gating for strict global EEG enhancement.

Activity is computed from training-standardised IMU channels and a one-second
smoothing window. All gate thresholds come from the first 70% only. The global
zero-padded Ridge reconstruction is reused; no evaluation data fit the model or
thresholds. Output gating is tested separately from artifact-subtraction gating.
"""
from __future__ import annotations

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
from scipy.ndimage import uniform_filter1d
from scipy.signal import medfilt, savgol_filter

from config import FS_EEG, TRAIN_RATIO, WALKING_FILES
from core.data_loader_seconds import load_data_seconds as load_data
from core.evaluate import eval_losses
from paper_proxy_metrics import proxy_metrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / "lag_boundary_corrected"
OUT = HERE / "results" / "motion_gating_corrected"
OUT.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ["temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index"]
FINAL_VARIANTS = ["raw", "model_soft", "model_hard", "output_soft", "output_hard"]


def unified_post(signal):
    return savgol_filter(medfilt(signal, kernel_size=5), window_length=51, polyorder=3)


def motion_activity(imu_all, n_train):
    """RMS of per-channel training-standardised IMU energy, smoothed one second."""
    scale = np.std(imu_all[:n_train], axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardised = imu_all / scale
    instantaneous_energy = np.mean(standardised ** 2, axis=1)
    smoothed = uniform_filter1d(instantaneous_energy, size=FS_EEG, mode="nearest")
    return np.sqrt(np.maximum(smoothed, 0.0)), scale


def preservation(signal, raw, low_mask):
    difference = signal - raw
    high_mask = ~low_mask
    return {
        "change_rms_vs_raw": float(np.sqrt(np.mean(difference ** 2))),
        "change_max_abs_vs_raw": float(np.max(np.abs(difference))),
        "change_rms_low_motion": float(np.sqrt(np.mean(difference[low_mask] ** 2))),
        "change_rms_high_motion": float(np.sqrt(np.mean(difference[high_mask] ** 2))),
    }


def derive_comparisons(metrics_df):
    lookup = metrics_df.set_index(["task", "variant", "postprocess"])
    rows = []
    targets = {
        "raw": ("raw", "none"),
        "model_soft": ("model_soft", "unified"),
        "model_hard": ("model_hard", "unified"),
        "output_soft": ("output_soft", "unified_blend"),
        "output_hard": ("output_hard", "unified_blend"),
    }
    for task in metrics_df.task.unique():
        for variant, (name, postprocess) in targets.items():
            for metric in METRIC_KEYS:
                always = float(lookup.loc[(task, "always_on", "unified"), metric])
                value = float(lookup.loc[(task, name, postprocess), metric])
                rows.append({
                    "task": task, "variant": variant, "metric": metric,
                    "always_unified_value": always, "variant_value": value,
                    "absolute_change_variant_minus_always": value - always,
                    "change_pct_variant_vs_always": 100.0 * (value - always) / (abs(always) + 1e-20),
                })
    return pd.DataFrame(rows)


def plot_task(task, columns, metrics_df, baseline, quantiles, path):
    activity = columns["activity"]
    gate_soft = columns["gate_soft"]
    gate_hard = columns["gate_hard"]
    t = np.arange(len(activity)) / FS_EEG
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), constrained_layout=True)
    fig.suptitle(f"{task}: train-calibrated motion-intensity gating", fontsize=14)

    ax = axes[0]
    ax.plot(t, activity, color="darkslategray", lw=1.0, label="IMU activity")
    for name, value, color in (("q25", quantiles[0], "steelblue"),
                               ("q50", quantiles[1], "darkorange"),
                               ("q75", quantiles[2], "purple")):
        ax.axhline(value, color=color, ls="--", lw=0.9, label=f"Train {name}")
    ax.set_ylabel("Training-standardised IMU activity")
    ax.set_xlabel("Evaluation time (s)")
    gate_ax = ax.twinx()
    gate_ax.plot(t, gate_soft, color="seagreen", lw=1.0, label="Soft gate")
    gate_ax.plot(t, gate_hard, color="crimson", lw=0.8, alpha=0.65, label="Hard gate")
    gate_ax.set_ylabel("Gate value")
    gate_ax.set_ylim(-0.05, 1.05)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = gate_ax.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, ncol=3)

    ax = axes[1]
    n_view = min(int(10 * FS_EEG), len(t))
    view_t = t[:n_view]
    for column, label, color in (
        ("raw_noisy", "Raw", "grey"),
        ("always_on__unified", "Always on", "darkviolet"),
        ("model_soft__unified", "Model soft gate", "darkorange"),
        ("output_soft__unified_blend", "Output soft gate", "seagreen"),
    ):
        signal = columns[column][:n_view]
        ax.plot(view_t, signal - np.mean(signal), lw=1.0, color=color, label=label)
    base = baseline[:n_view]
    ax.plot(np.arange(len(base)) / FS_EEG, base - np.mean(base), color="black",
            lw=1.0, label="Quiet reference")
    ax.set_ylabel("Zero-centred amplitude (uV)")
    ax.set_xlabel("Time (s; first 10 s)")
    ax.legend(fontsize=8, ncol=3)

    ax = axes[2]
    variants = [
        ("always_on", "unified", "Always"),
        ("model_soft", "unified", "Model soft"),
        ("model_hard", "unified", "Model hard"),
        ("output_soft", "unified_blend", "Output soft"),
        ("output_hard", "unified_blend", "Output hard"),
    ]
    task_metrics = metrics_df[metrics_df.task == task]
    x = np.arange(len(variants))
    low_values = []
    high_values = []
    for name, postprocess, _ in variants:
        row = task_metrics[(task_metrics.variant == name) &
                           (task_metrics.postprocess == postprocess)].iloc[0]
        low_values.append(row.change_rms_low_motion)
        high_values.append(row.change_rms_high_motion)
    ax.bar(x - 0.18, low_values, width=0.36, color="steelblue", label="Low motion")
    ax.bar(x + 0.18, high_values, width=0.36, color="darkorange", label="High motion")
    ax.set_xticks(x, [label for _, _, label in variants])
    ax.set_ylabel("RMS change from raw EEG (uV; lower preserves raw)")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def process_task(walk_file):
    task = walk_file.replace(".csv", "")
    started = time.perf_counter()
    print(f"\n=== {task}: motion gating ===", flush=True)
    eeg_noisy, imu_all, _, baseline = load_data(walk_file)
    n = len(eeg_noisy)
    n_train = int(n * TRAIN_RATIO)
    activity_full, imu_scale = motion_activity(imu_all, n_train)
    quantiles = np.percentile(activity_full[:n_train], [25, 50, 75, 90])
    q25, q50, q75, q90 = quantiles
    soft_full = np.clip((activity_full - q25) / (q75 - q25 + 1e-20), 0.0, 1.0)
    hard_full = (activity_full >= q50).astype(np.float64)

    source = pd.read_csv(SOURCE / f"{task}_signals.csv")
    raw = source["raw__none"].to_numpy()
    always_raw = source["global_zero_ridge__none"].to_numpy()
    always_unified = source["global_zero_ridge__unified"].to_numpy()
    artifact = raw - always_raw
    activity = activity_full[n_train:]
    soft = soft_full[n_train:]
    hard = hard_full[n_train:]
    # Gate thresholds remain train-only. Evaluation-median stratification is
    # used solely for post-hoc preservation reporting when activity shifts.
    low_mask = activity < np.median(activity)
    if not low_mask.any() or low_mask.all():
        raise ValueError("Low/high motion split is empty")

    model_soft_raw = raw - soft * artifact
    model_hard_raw = raw - hard * artifact
    model_soft_unified = unified_post(model_soft_raw)
    model_hard_unified = unified_post(model_hard_raw)
    output_soft = raw + soft * (always_unified - raw)
    output_hard = raw + hard * (always_unified - raw)

    columns = {
        "eval_sample": source.eval_sample.to_numpy(),
        "source_sample": source.source_sample.to_numpy(),
        "time_s": source.time_s.to_numpy(),
        "raw_noisy": raw,
        "activity": activity,
        "gate_soft": soft,
        "gate_hard": hard,
        "always_on__none": always_raw,
        "always_on__unified": always_unified,
        "model_soft__none": model_soft_raw,
        "model_soft__unified": model_soft_unified,
        "model_hard__none": model_hard_raw,
        "model_hard__unified": model_hard_unified,
        "output_soft__unified_blend": output_soft,
        "output_hard__unified_blend": output_hard,
    }
    variants = [
        ("raw", "none", raw),
        ("always_on", "none", always_raw),
        ("always_on", "unified", always_unified),
        ("model_soft", "none", model_soft_raw),
        ("model_soft", "unified", model_soft_unified),
        ("model_hard", "none", model_hard_raw),
        ("model_hard", "unified", model_hard_unified),
        ("output_soft", "unified_blend", output_soft),
        ("output_hard", "unified_blend", output_hard),
    ]
    rows = []
    for name, postprocess, signal in variants:
        rows.append({
            "task": task, "variant": name, "postprocess": postprocess,
            "low_motion_fraction": float(np.mean(low_mask)),
            "gate_soft_mean": float(np.mean(soft)), "gate_hard_mean": float(np.mean(hard)),
            **preservation(signal, raw, low_mask),
            **eval_losses(signal, baseline), **proxy_metrics(signal, baseline),
        })
    pd.DataFrame(columns).to_csv(OUT / f"{task}_signals.csv", index=False, float_format="%.17g")
    np.savez_compressed(
        OUT / f"{task}_gate_model.npz", imu_train_scale=imu_scale,
        activity_train_quantiles=quantiles,
    )
    gate_row = {
        "task": task, "train_q25": q25, "train_q50": q50,
        "train_q75": q75, "train_q90": q90,
        "eval_activity_median": float(np.median(activity)),
        "eval_low_motion_fraction": float(np.mean(low_mask)),
        "eval_below_train_q25_fraction": float(np.mean(activity < q25)),
        "eval_below_train_q50_fraction": float(np.mean(activity < q50)),
        "eval_above_train_q75_fraction": float(np.mean(activity >= q75)),
        "eval_soft_gate_mean": float(np.mean(soft)),
        "eval_soft_gate_zero_fraction": float(np.mean(soft == 0.0)),
        "eval_soft_gate_one_fraction": float(np.mean(soft == 1.0)),
        "eval_hard_gate_on_fraction": float(np.mean(hard)),
    }
    plot_task(task, columns, pd.DataFrame(rows), baseline, quantiles,
              OUT / f"{task}_motion_gating.png")
    elapsed = time.perf_counter() - started
    diagnostics = {
        "n_samples": int(n), "n_train": int(n_train), "n_eval": int(n - n_train),
        "activity_training_range": "first 70% only",
        "activity_smoothing_samples": int(FS_EEG),
        "gate_quantiles_train": quantiles.tolist(),
        "evaluation_start": int(n_train), "elapsed_seconds": elapsed,
    }
    print(pd.DataFrame(rows)[[
        "variant", "postprocess", "frequency_loss", "d_psd_proxy", "emg_index",
        "change_rms_low_motion", "change_rms_high_motion",
    ]].to_string(index=False), flush=True)
    print(f"  elapsed={elapsed:.2f}s", flush=True)
    return rows, gate_row, diagnostics


def main():
    started = time.perf_counter()
    all_rows = []
    gate_rows = []
    metadata = {
        "protocol": "strict global zero-padded Ridge with train-calibrated motion gates",
        "imu_time_alignment": "corrected datetime.total_seconds loader",
        "source_results": str(SOURCE),
        "activity": (
            "IMU channels divided by training-only per-channel STD; mean squared across channels; "
            "one-second uniform smoothing; square root"
        ),
        "soft_gate": "clip((activity - train_q25)/(train_q75 - train_q25), 0, 1)",
        "hard_gate": "1 when activity >= train_q50, otherwise 0",
        "model_gate": "raw - gate * predicted_artifact, followed by median+SG everywhere",
        "output_gate": "raw + gate * (always_on_unified - raw); bypasses full enhancement at gate=0",
        "low_high_stratification": "post-hoc split at evaluation activity median; never used to fit gates",
        "reference": "baseline_quiet.csv; quiet reference only, eyes-closed status unverified",
        "proxy_metric_notice": "Local proxies; absolute values not comparable with paper Table 2",
        "packages": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "tasks": {},
    }
    for walk_file in WALKING_FILES:
        rows, gate_row, diagnostics = process_task(walk_file)
        task = walk_file.replace(".csv", "")
        all_rows.extend(rows)
        gate_rows.append(gate_row)
        metadata["tasks"][task] = diagnostics
    metrics_df = pd.DataFrame(all_rows)
    derived_df = derive_comparisons(metrics_df)
    metrics_df.to_csv(OUT / "metrics.csv", index=False, float_format="%.17g")
    derived_df.to_csv(OUT / "derived_comparisons.csv", index=False, float_format="%.17g")
    pd.DataFrame(gate_rows).to_csv(OUT / "gate_summary.csv", index=False, float_format="%.17g")
    metadata["total_elapsed_seconds"] = time.perf_counter() - started
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(metrics_df)} metric rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
