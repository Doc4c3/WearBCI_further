"""Independent validation of the controlled post-processing ablation outputs."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import medfilt, savgol_filter, welch

from config import FS_EEG, TRAIN_RATIO, WALKING_FILES
from core.data_loader import load_eeg

HERE = Path(__file__).resolve().parent
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
OUT = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
METHODS = [
    "raw",
    "per_window_ridge_adam",
    "per_window_ridge_only",
    "global_ridge_train_only",
    "global_ridge_adam_train_only",
]


def independent_metrics(signal, reference):
    """Recompute official losses and proxy metrics without importing their modules."""
    signal = np.asarray(signal, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    rms_signal = float(np.sqrt(np.mean(signal ** 2)))
    rms_reference = float(np.sqrt(np.mean(reference ** 2)))
    temporal = abs(rms_signal - rms_reference) / (rms_reference + 1e-10)

    official_nperseg = min(1024, min(len(signal), len(reference)) // 4)
    f_official, p_official = welch(signal, fs=FS_EEG, nperseg=official_nperseg)
    _, p_ref_official = welch(reference, fs=FS_EEG, nperseg=official_nperseg)
    official_band = (f_official >= 1.0) & (f_official <= 45.0)
    frequency = float(np.mean(np.abs(
        p_official[official_band] - p_ref_official[official_band]
    ) / (p_ref_official[official_band] + 1e-20)))

    nperseg = min(1024, len(signal), len(reference))
    kwargs = dict(fs=FS_EEG, window="hann", nperseg=nperseg,
                  noverlap=nperseg // 2, detrend="constant", scaling="density")
    f, p = welch(signal, **kwargs)
    f_ref, p_ref = welch(reference, **kwargs)
    assert np.array_equal(f, f_ref)
    passband = (f >= 1.0) & (f <= 45.0)
    alpha = (f >= 8.0) & (f <= 13.0)
    beta = (f >= 13.0) & (f <= 30.0)
    weights = np.ones_like(f)
    weights[alpha | beta] = 2.0
    d_psd = float(
        np.sqrt(np.sum(weights[passband] * (p[passband] - p_ref[passband]) ** 2))
        / (np.sqrt(np.sum(weights[passband] * p_ref[passband] ** 2)) + 1e-20)
    )
    alpha_peak = float(np.max(p[alpha]))
    alpha_peak_ref = float(np.max(p_ref[alpha]))
    d_alpha = abs(alpha_peak - alpha_peak_ref) / (alpha_peak_ref + 1e-20)

    emg_band = (f >= 30.0) & (f <= 45.0)
    low_band = (f >= 8.0) & (f <= 30.0)
    emg_power = float(np.trapezoid(p[emg_band], f[emg_band]))
    low_power = float(np.trapezoid(p[low_band], f[low_band]))
    emg_index = emg_power / (low_power + 1e-20)
    return {
        "temporal_loss": temporal,
        "frequency_loss": frequency,
        "rms_cleaned": rms_signal,
        "rms_baseline": rms_reference,
        "d_psd_proxy": d_psd,
        "d_alpha_proxy": d_alpha,
        "emg_index": emg_index,
        "alpha_peak": alpha_peak,
        "alpha_peak_reference": alpha_peak_ref,
        "emg_power_30_45": emg_power,
        "power_8_30": low_power,
    }


def independent_postprocess(signal):
    filtered = medfilt(signal, kernel_size=5)
    return savgol_filter(filtered, window_length=51, polyorder=3)


def main():
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUT / "metrics.csv")
    derived = pd.read_csv(OUT / "derived_comparisons.csv")
    baseline = load_eeg("baseline_quiet.csv")
    expected_tasks = [name.replace(".csv", "") for name in WALKING_FILES]
    assert set(metrics.task) == set(expected_tasks)
    assert len(metrics) == len(expected_tasks) * len(METHODS) * 2
    assert not metrics.isna().any().any()
    assert set(metrics.method) == set(METHODS)
    assert set(metrics.postprocess) == {"none", "unified"}
    lookup = metrics.set_index(["task", "method", "postprocess"])
    signal_diagnostics = []
    clipping_bridge = []

    for task in expected_tasks:
        df = pd.read_csv(OUT / f"{task}_signals.csv")
        assert len(df) == metadata["tasks"][task]["n_eval"]
        assert not df.isna().any().any()
        assert np.array_equal(df.eval_sample.to_numpy(), np.arange(len(df)))
        source = load_eeg(f"{task}.csv")
        n_train = int(len(source) * TRAIN_RATIO)
        assert n_train == metadata["tasks"][task]["n_train"]
        assert np.array_equal(df.source_sample.to_numpy(), np.arange(n_train, len(source)))
        assert np.allclose(df.time_s.to_numpy(), np.arange(len(df)) / FS_EEG,
                           rtol=0.0, atol=1e-12)
        assert np.allclose(df["raw__none"].to_numpy(), source[n_train:],
                           rtol=1e-12, atol=1e-10)

        diag = metadata["tasks"][task]
        assert diag["train_end_max"] <= diag["n_train"]
        assert diag["evaluation_start"] == diag["n_train"]
        assert diag["train_window_count"] > 0
        assert diag["features"] == 1260
        assert diag["postprocess"] == (
            "median(kernel=5) -> Savitzky-Golay(window=51, poly=3); no clipping"
        )

        for method in METHODS:
            before = df[f"{method}__none"].to_numpy()
            after = df[f"{method}__unified"].to_numpy()
            assert np.isfinite(before).all() and np.isfinite(after).all()
            if method != "raw":
                difference = before - df["raw__none"].to_numpy()
                signal_diagnostics.append({
                    "task": task,
                    "method": method,
                    "difference_rms_vs_raw": float(np.sqrt(np.mean(difference ** 2))),
                    "difference_max_abs_vs_raw": float(np.max(np.abs(difference))),
                })
            recomputed_after = independent_postprocess(before)
            assert np.allclose(after, recomputed_after, rtol=1e-11, atol=1e-9), (
                task, method, "unified postprocess mismatch"
            )
            for postprocess, signal in (("none", before), ("unified", after)):
                stored = lookup.loc[(task, method, postprocess)]
                recalculated = independent_metrics(signal, baseline)
                for key, value in recalculated.items():
                    assert np.isclose(value, stored[key], rtol=1e-9, atol=1e-9), (
                        task, method, postprocess, key, value, stored[key]
                    )
                if method == "raw":
                    assert stored.fit_scope == "not_applicable"
                elif method.startswith("global"):
                    assert stored.fit_scope == "first_70pct_complete_windows_only"
                else:
                    assert stored.fit_scope == "each_window_including_evaluation"

        if not ROBUST_SECONDS:
            # External diagnostic only: reproduce the original official output by
            # adding its evaluation-segment 2nd/98th percentile clipping back.
            per_window_raw = df["per_window_ridge_adam__none"].to_numpy()
            p_lo, p_hi = np.percentile(per_window_raw, [2, 98])
            official_reconstructed = savgol_filter(
                medfilt(np.clip(per_window_raw, p_lo, p_hi), kernel_size=5),
                window_length=51, polyorder=3,
            )
            official_saved = pd.read_csv(
                HERE / "results" / f"{task}_denoised.csv"
            ).cleaned.to_numpy()
            official_difference = official_reconstructed - official_saved
            max_abs_difference = float(np.max(np.abs(official_difference)))
            rms_difference = float(np.sqrt(np.mean(official_difference ** 2)))
            assert max_abs_difference < 1e-3
            clipping_bridge.append({
                "task": task,
                "description": "per-window raw reconstruction + official evaluation-segment clipping + median + Savitzky-Golay",
                "max_abs_difference_vs_saved_official": max_abs_difference,
                "rms_difference_vs_saved_official": rms_difference,
                "clip_lo_diagnostic_only": float(p_lo),
                "clip_hi_diagnostic_only": float(p_hi),
            })

        models = np.load(OUT / f"{task}_global_models.npz")
        for array in models.values():
            assert np.isfinite(array).all()
        assert len(models["ridge_coef"]) == len(models["adam_coef"]) == 1260
        assert not np.allclose(models["ridge_coef"], models["adam_coef"])
        image = Image.open(OUT / f"{task}_comparison.png")
        assert image.size == (2100, 1950), image.size
        image.verify()

    for row in derived.itertuples(index=False):
        if row.comparison_type == "postprocess":
            reference = lookup.loc[(row.task, row.reference_method, "none"), row.metric]
            comparison = lookup.loc[(row.task, row.comparison_method, "unified"), row.metric]
        else:
            reference = lookup.loc[
                (row.task, row.reference_method, row.postprocess), row.metric
            ]
            comparison = lookup.loc[
                (row.task, row.comparison_method, row.postprocess), row.metric
            ]
        change = 100.0 * (comparison - reference) / (abs(reference) + 1e-20)
        assert np.isclose(reference, row.reference_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(comparison, row.comparison_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(change, row.change_pct, rtol=1e-9, atol=1e-9)

    assert np.isfinite(derived[["reference_value", "comparison_value", "change_pct"]]).all().all()
    pd.DataFrame(signal_diagnostics).to_csv(
        OUT / "signal_diagnostics.csv", index=False, float_format="%.17g"
    )
    if not ROBUST_SECONDS:
        pd.DataFrame(clipping_bridge).to_csv(
            OUT / "official_clipping_bridge.csv", index=False, float_format="%.17g"
        )
    print("QA passed:")
    print("- all 30 metric rows independently recomputed from saved signals")
    print("- unified post-processing independently reproduced for every method")
    print("- global training-window bounds end at or before the evaluation boundary")
    print("- raw evaluation signals match the source files")
    print("- derived comparisons, model arrays, finite values, and figure dimensions valid")
    if not ROBUST_SECONDS:
        print("- original official signals reproduced within 0.001 uV after adding clipping back")


if __name__ == "__main__":
    main()
