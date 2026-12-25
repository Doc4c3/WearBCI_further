"""Independent validation for corrected-alignment motion-intensity gating."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter1d
from scipy.signal import medfilt, savgol_filter

from config import FS_EEG, TRAIN_RATIO, WALKING_FILES
from core.data_loader import load_eeg
from core.data_loader_seconds import load_data_seconds
from validate_ablation import independent_metrics

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "motion_gating_corrected"
SOURCE = HERE / "results" / "lag_boundary_corrected"
METRIC_KEYS = ["temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index"]
TARGETS = {
    "raw": ("raw", "none"),
    "model_soft": ("model_soft", "unified"),
    "model_hard": ("model_hard", "unified"),
    "output_soft": ("output_soft", "unified_blend"),
    "output_hard": ("output_hard", "unified_blend"),
}


def postprocess(signal):
    return savgol_filter(medfilt(signal, kernel_size=5), window_length=51, polyorder=3)


def change_statistics(signal, raw, low_mask):
    delta = signal - raw
    return {
        "change_rms_vs_raw": float(np.sqrt(np.mean(delta ** 2))),
        "change_max_abs_vs_raw": float(np.max(np.abs(delta))),
        "change_rms_low_motion": float(np.sqrt(np.mean(delta[low_mask] ** 2))),
        "change_rms_high_motion": float(np.sqrt(np.mean(delta[~low_mask] ** 2))),
    }


def main():
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUT / "metrics.csv")
    derived = pd.read_csv(OUT / "derived_comparisons.csv")
    gate_summary = pd.read_csv(OUT / "gate_summary.csv").set_index("task")
    baseline = load_eeg("baseline_quiet.csv")
    tasks = [name.replace(".csv", "") for name in WALKING_FILES]
    assert len(metrics) == 27 and len(derived) == 75 and len(gate_summary) == 3
    assert set(metrics.task) == set(tasks)
    assert not metrics.isna().any().any()
    lookup = metrics.set_index(["task", "variant", "postprocess"])

    for task in tasks:
        eeg, imu, _, _ = load_data_seconds(f"{task}.csv")
        n = len(eeg)
        n_train = int(n * TRAIN_RATIO)
        assert imu.shape == (n, 30)
        assert np.all(np.std(imu[n_train + FS_EEG:], axis=0) > 0)
        source = pd.read_csv(SOURCE / f"{task}_signals.csv")
        saved = pd.read_csv(OUT / f"{task}_signals.csv")
        models = np.load(OUT / f"{task}_gate_model.npz")
        assert len(saved) == len(source) == n - n_train
        assert not saved.isna().any().any()
        assert np.allclose(saved.raw_noisy, eeg[n_train:], rtol=1e-12, atol=1e-10)
        assert np.allclose(saved["always_on__none"], source["global_zero_ridge__none"], rtol=1e-12, atol=1e-10)
        assert np.allclose(saved["always_on__unified"], source["global_zero_ridge__unified"], rtol=1e-12, atol=1e-10)

        # Recompute activity and every gate from the corrected IMU, without using
        # any function from the experiment implementation.
        scale = np.std(imu[:n_train], axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        energy = np.mean((imu / scale) ** 2, axis=1)
        activity_full = np.sqrt(np.maximum(
            uniform_filter1d(energy, size=FS_EEG, mode="nearest"), 0.0,
        ))
        quantiles = np.percentile(activity_full[:n_train], [25, 50, 75, 90])
        q25, q50, q75, q90 = quantiles
        activity = activity_full[n_train:]
        soft = np.clip((activity - q25) / (q75 - q25 + 1e-20), 0.0, 1.0)
        hard = (activity >= q50).astype(np.float64)
        assert np.allclose(saved.activity, activity, rtol=1e-11, atol=1e-11)
        assert np.allclose(saved.gate_soft, soft, rtol=1e-11, atol=1e-11)
        assert np.array_equal(saved.gate_hard.to_numpy(), hard)
        assert np.allclose(models["imu_train_scale"], scale, rtol=1e-11, atol=1e-11)
        assert np.allclose(models["activity_train_quantiles"], quantiles, rtol=1e-11, atol=1e-11)
        assert np.std(activity) > 0 and np.any(soft > 0) and np.any(soft < 1)

        low_mask = activity < np.median(activity)
        assert low_mask.any() and not low_mask.all()
        raw = saved.raw_noisy.to_numpy()
        always_raw = saved["always_on__none"].to_numpy()
        always_unified = saved["always_on__unified"].to_numpy()
        artifact = raw - always_raw
        model_soft_raw = raw - soft * artifact
        model_hard_raw = raw - hard * artifact
        expected_signals = {
            ("raw", "none"): raw,
            ("always_on", "none"): always_raw,
            ("always_on", "unified"): always_unified,
            ("model_soft", "none"): model_soft_raw,
            ("model_soft", "unified"): postprocess(model_soft_raw),
            ("model_hard", "none"): model_hard_raw,
            ("model_hard", "unified"): postprocess(model_hard_raw),
            ("output_soft", "unified_blend"): raw + soft * (always_unified - raw),
            ("output_hard", "unified_blend"): raw + hard * (always_unified - raw),
        }
        for key, expected in expected_signals.items():
            variant, post = key
            column = "raw_noisy" if key == ("raw", "none") else f"{variant}__{post}"
            signal = saved[column].to_numpy()
            assert np.isfinite(signal).all()
            assert np.allclose(signal, expected, rtol=1e-11, atol=1e-9), (task, key)
            stored = lookup.loc[(task, variant, post)]
            recalculated_metrics = independent_metrics(signal, baseline)
            for metric, value in recalculated_metrics.items():
                assert np.isclose(value, stored[metric], rtol=1e-9, atol=1e-9), (task, key, metric)
            for name, value in change_statistics(signal, raw, low_mask).items():
                assert np.isclose(value, stored[name], rtol=1e-9, atol=1e-9), (task, key, name)
            assert np.isclose(stored.low_motion_fraction, np.mean(low_mask), rtol=1e-10, atol=1e-12)
            assert np.isclose(stored.gate_soft_mean, np.mean(soft), rtol=1e-10, atol=1e-12)
            assert np.isclose(stored.gate_hard_mean, np.mean(hard), rtol=1e-10, atol=1e-12)

        summary = gate_summary.loc[task]
        expected_summary = {
            "train_q25": q25, "train_q50": q50, "train_q75": q75, "train_q90": q90,
            "eval_activity_median": np.median(activity),
            "eval_low_motion_fraction": np.mean(low_mask),
            "eval_below_train_q25_fraction": np.mean(activity < q25),
            "eval_below_train_q50_fraction": np.mean(activity < q50),
            "eval_above_train_q75_fraction": np.mean(activity >= q75),
            "eval_soft_gate_mean": np.mean(soft),
            "eval_soft_gate_zero_fraction": np.mean(soft == 0.0),
            "eval_soft_gate_one_fraction": np.mean(soft == 1.0),
            "eval_hard_gate_on_fraction": np.mean(hard),
        }
        for name, value in expected_summary.items():
            assert np.isclose(value, summary[name], rtol=1e-10, atol=1e-12), (task, name)
        diag = metadata["tasks"][task]
        assert diag["n_train"] == n_train and diag["evaluation_start"] == n_train
        assert diag["activity_smoothing_samples"] == FS_EEG
        image = Image.open(OUT / f"{task}_motion_gating.png")
        assert image.size == (2100, 1950)
        image.verify()

    for row in derived.itertuples(index=False):
        variant, post = TARGETS[row.variant]
        always = float(lookup.loc[(row.task, "always_on", "unified"), row.metric])
        value = float(lookup.loc[(row.task, variant, post), row.metric])
        change = value - always
        pct = 100.0 * change / (abs(always) + 1e-20)
        assert np.isclose(always, row.always_unified_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(value, row.variant_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(change, row.absolute_change_variant_minus_always, rtol=1e-9, atol=1e-9)
        assert np.isclose(pct, row.change_pct_variant_vs_always, rtol=1e-9, atol=1e-9)

    print("QA passed:")
    print("- corrected IMU has nonzero evaluation variance in all 30 channels per task")
    print("- train-only activity scales, quantiles, soft/hard gates independently recomputed")
    print("- all 27 metric rows and preservation statistics recomputed from saved signals")
    print("- model-gating and output-gating formulas independently reproduced")
    print("- low/high-motion splits, 75 derived comparisons, model arrays and figures valid")


if __name__ == "__main__":
    main()
