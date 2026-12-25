"""Independent validation for train-only vs evaluation-adaptive clipping."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import medfilt, savgol_filter

from config import WALKING_FILES, TRAIN_RATIO
from core.data_loader import load_eeg
from validate_ablation import independent_metrics

HERE = Path(__file__).resolve().parent
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
OUT = HERE / "results" / ("corrected_clipping_threshold_source" if ROBUST_SECONDS else "clipping_threshold_source")
SOURCE = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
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


def independent_state(signal, threshold, use_median, use_sg):
    result = signal.copy()
    if threshold is not None:
        result = np.minimum(np.maximum(result, threshold[0]), threshold[1])
    if use_median:
        result = medfilt(result, kernel_size=5)
    if use_sg:
        result = savgol_filter(result, window_length=51, polyorder=3)
    return result


def main():
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUT / "metrics.csv")
    thresholds = pd.read_csv(OUT / "thresholds.csv")
    optimism = pd.read_csv(OUT / "optimism_comparisons.csv")
    shifts = pd.read_csv(OUT / "threshold_shifts.csv")
    baseline = load_eeg("baseline_quiet.csv")
    expected_tasks = [name.replace(".csv", "") for name in WALKING_FILES]
    assert len(metrics) == 90
    assert len(thresholds) == 30
    assert len(optimism) == 150
    assert len(shifts) == 15
    assert not metrics.isna().any().any()
    assert set(metrics.task) == set(expected_tasks)
    lookup = metrics.set_index(["task", "method", "state"])
    threshold_lookup = thresholds.set_index(["task", "method", "threshold_source"])

    for task in expected_tasks:
        df = pd.read_csv(OUT / f"{task}_signals.csv")
        previous = pd.read_csv(SOURCE / f"{task}_signals.csv")
        train_data = np.load(OUT / f"{task}_train_reconstruction.npz")
        source_eeg = load_eeg(f"{task}.csv")
        n_train = int(len(source_eeg) * TRAIN_RATIO)
        diag = metadata["tasks"][task]
        assert n_train == diag["n_train"] == len(train_data["sample_index"])
        assert np.array_equal(train_data["sample_index"], np.arange(n_train))
        assert int(train_data["sample_index"][-1]) < diag["evaluation_start"]
        assert diag["train_end_max"] <= diag["n_train"]
        model_valid = train_data["model_valid_mask"]
        assert np.count_nonzero(model_valid) == diag["model_threshold_valid_samples"]
        assert np.allclose(train_data["raw"], source_eeg[:n_train], rtol=1e-12, atol=1e-10)
        assert not df.isna().any().any()

        for method in METHODS:
            train_signal = train_data[method]
            assert np.isfinite(train_signal).all()
            train_values = train_signal if method == "raw" else train_signal[model_valid]
            eval_raw = previous[f"{method}__none"].to_numpy()
            train_lo, train_hi = np.percentile(train_values, [2, 98])
            eval_lo, eval_hi = np.percentile(eval_raw, [2, 98])
            for source_name, lo, hi, count in (
                ("train", train_lo, train_hi, len(train_values)),
                ("eval", eval_lo, eval_hi, len(eval_raw)),
            ):
                stored = threshold_lookup.loc[(task, method, source_name)]
                assert np.isclose(lo, stored.clip_lo, rtol=1e-10, atol=1e-10)
                assert np.isclose(hi, stored.clip_hi, rtol=1e-10, atol=1e-10)
                assert np.isclose(hi - lo, stored.clip_width, rtol=1e-10, atol=1e-10)
                assert count == stored.threshold_sample_count
                clipped_count = int(np.count_nonzero((eval_raw < lo) | (eval_raw > hi)))
                assert clipped_count == stored.eval_clipped_sample_count
                assert np.isclose(clipped_count / len(eval_raw), stored.eval_clip_fraction,
                                  rtol=1e-10, atol=1e-12)

            for state, source_name, use_median, use_sg in STATE_DEFS:
                threshold = None
                if source_name == "train":
                    threshold = (train_lo, train_hi)
                elif source_name == "eval":
                    threshold = (eval_lo, eval_hi)
                expected = independent_state(eval_raw, threshold, use_median, use_sg)
                saved = df[f"{method}__{state}"].to_numpy()
                assert np.isfinite(saved).all()
                assert np.allclose(saved, expected, rtol=1e-11, atol=1e-9), (
                    task, method, state, "signal mismatch"
                )
                stored_metrics = lookup.loc[(task, method, state)]
                recalculated = independent_metrics(saved, baseline)
                for key, value in recalculated.items():
                    assert np.isclose(value, stored_metrics[key], rtol=1e-9, atol=1e-9), (
                        task, method, state, key, value, stored_metrics[key]
                    )
            assert np.allclose(df[f"{method}__median_sg"], previous[f"{method}__unified"],
                               rtol=1e-11, atol=1e-9)
            assert np.allclose(df[f"{method}__none"], eval_raw, rtol=1e-12, atol=1e-10)

        if not ROBUST_SECONDS:
            official_saved = pd.read_csv(HERE / "results" / f"{task}_denoised.csv").cleaned.to_numpy()
            official_reconstructed = df["per_window_ridge_adam__full_eval"].to_numpy()
            assert np.max(np.abs(official_reconstructed - official_saved)) < 1e-3
        image = Image.open(OUT / f"{task}_threshold_source.png")
        assert image.size == (2100, 1650), image.size
        image.verify()

    for row in optimism.itertuples(index=False):
        train_state, eval_state = ("clip_train", "clip_eval") if row.comparison.startswith("clip_") else ("full_train", "full_eval")
        train_value = float(lookup.loc[(row.task, row.method, train_state), row.metric])
        eval_value = float(lookup.loc[(row.task, row.method, eval_state), row.metric])
        absolute = train_value - eval_value
        pct = 100.0 * absolute / (abs(train_value) + 1e-20)
        assert np.isclose(train_value, row.train_threshold_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(eval_value, row.eval_threshold_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(absolute, row.optimism_absolute, rtol=1e-9, atol=1e-9)
        assert np.isclose(pct, row.optimism_pct_of_train, rtol=1e-9, atol=1e-9)

    shift_lookup = shifts.set_index(["task", "method"])
    for task in expected_tasks:
        for method in METHODS:
            train = threshold_lookup.loc[(task, method, "train")]
            evaluation = threshold_lookup.loc[(task, method, "eval")]
            stored = shift_lookup.loc[(task, method)]
            width_pct = 100.0 * (evaluation.clip_width - train.clip_width) / (abs(train.clip_width) + 1e-20)
            assert np.isclose(width_pct, stored.width_change_pct_eval_vs_train, rtol=1e-9, atol=1e-9)
            assert np.isclose(train.eval_clip_fraction, stored.clip_fraction_with_train_threshold,
                              rtol=1e-10, atol=1e-12)
            assert np.isclose(evaluation.eval_clip_fraction, stored.clip_fraction_with_eval_threshold,
                              rtol=1e-10, atol=1e-12)
            assert np.isclose(train.eval_clip_fraction - evaluation.eval_clip_fraction,
                              stored.clip_fraction_difference_train_minus_eval,
                              rtol=1e-10, atol=1e-12)

    assert np.isfinite(optimism[["train_threshold_value", "eval_threshold_value",
                                 "optimism_absolute", "optimism_pct_of_train"]]).all().all()
    print("QA passed:")
    print("- all 90 metric rows independently recomputed from saved evaluation signals")
    print("- all 30 train/eval threshold pairs recomputed from saved reconstructions")
    print("- training reconstruction indices and window bounds precede evaluation")
    print("- no-clip and evaluation-adaptive outputs match preceding experiments")
    print("- 150 optimism rows and 15 threshold-width shifts independently verified")
    if not ROBUST_SECONDS:
        print("- official bridge verified against legacy saved signals")
    print("- finite values and figure dimensions valid")


if __name__ == "__main__":
    main()
