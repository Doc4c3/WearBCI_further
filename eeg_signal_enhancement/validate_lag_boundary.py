"""Independent validation for the lag-boundary ablation."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import medfilt, savgol_filter

from config import FS_EEG, LAG_MS, LAG_STEP, TRAIN_RATIO, WALKING_FILES
from core.data_loader import load_eeg
from core.model import lag_features
from validate_ablation import independent_metrics

HERE = Path(__file__).resolve().parent
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
OUT = HERE / "results" / ("lag_boundary_corrected" if ROBUST_SECONDS else "lag_boundary_ablation")
SOURCE = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
METHODS = [
    "raw", "per_window_roll_ridge", "per_window_zero_ridge",
    "global_roll_ridge", "global_zero_ridge",
]
SCOPES = ["per_window", "global"]


def independent_zero_lags(x):
    n = len(x)
    lag_max = int(LAG_MS * FS_EEG / 1000)
    step = max(1, int(LAG_STEP * FS_EEG / 1000))
    blocks = []
    for lag in range(-lag_max, lag_max + 1, step):
        block = np.zeros_like(x)
        if lag > 0:
            block[lag:] = x[:-lag]
        elif lag < 0:
            block[:lag] = x[-lag:]
        else:
            block[:] = x
        blocks.append(block)
    return np.hstack(blocks)


def main():
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUT / "metrics.csv")
    derived = pd.read_csv(OUT / "derived_comparisons.csv")
    diagnostics = pd.read_csv(OUT / "signal_diagnostics.csv")
    baseline = load_eeg("baseline_quiet.csv")
    expected_tasks = [name.replace(".csv", "") for name in WALKING_FILES]
    assert len(metrics) == 30 and len(derived) == 60 and len(diagnostics) == 6
    assert not metrics.isna().any().any()
    lookup = metrics.set_index(["task", "method", "postprocess"])

    rng = np.random.default_rng(123)
    test_x = rng.normal(size=(500, 30))
    roll_test = lag_features(test_x)
    zero_test = independent_zero_lags(test_x)
    assert zero_test.shape == (500, 1260)
    assert np.allclose(roll_test[70:-70], zero_test[70:-70])
    assert not np.allclose(roll_test[:70], zero_test[:70])

    for task in expected_tasks:
        df = pd.read_csv(OUT / f"{task}_signals.csv")
        previous = pd.read_csv(SOURCE / f"{task}_signals.csv")
        source = load_eeg(f"{task}.csv")
        n_train = int(len(source) * TRAIN_RATIO)
        diag = metadata["tasks"][task]
        assert diag["train_end_max"] <= diag["n_train"] == n_train
        assert diag["evaluation_start"] == n_train
        assert not df.isna().any().any()
        assert np.allclose(df["raw__none"], source[n_train:], rtol=1e-12, atol=1e-10)

        for method in METHODS:
            for postprocess in ("none", "unified"):
                signal = df[f"{method}__{postprocess}"].to_numpy()
                assert np.isfinite(signal).all()
                if postprocess == "unified":
                    expected = savgol_filter(
                        medfilt(df[f"{method}__none"].to_numpy(), kernel_size=5),
                        window_length=51, polyorder=3,
                    )
                    assert np.allclose(signal, expected, rtol=1e-11, atol=1e-9)
                stored = lookup.loc[(task, method, postprocess)]
                recalculated = independent_metrics(signal, baseline)
                for key, value in recalculated.items():
                    assert np.isclose(value, stored[key], rtol=1e-9, atol=1e-9), (
                        task, method, postprocess, key
                    )
        # Independent float32 Ridge fits can differ slightly with BLAS memory
        # alignment/threading. Require sub-0.02 uV reconstruction agreement,
        # far below the EEG amplitudes and all reported metric differences.
        global_difference = (df["global_roll_ridge__none"].to_numpy()
                             - previous["global_ridge_train_only__none"].to_numpy())
        window_difference = (df["per_window_roll_ridge__none"].to_numpy()
                             - previous["per_window_ridge_only__none"].to_numpy())
        assert np.max(np.abs(global_difference)) < 1e-3
        assert np.sqrt(np.mean(global_difference ** 2)) < 2e-4
        assert np.max(np.abs(window_difference)) < 2e-2
        assert np.sqrt(np.mean(window_difference ** 2)) < 2e-3

        for scope in SCOPES:
            difference = (df[f"{scope}_zero_ridge__none"].to_numpy()
                          - df[f"{scope}_roll_ridge__none"].to_numpy())
            stored_diag = diagnostics[(diagnostics.task == task) &
                                      (diagnostics.training_scope == scope)].iloc[0]
            assert np.isclose(np.sqrt(np.mean(difference ** 2)),
                              stored_diag.difference_rms_zero_minus_roll, rtol=1e-9, atol=1e-9)
            assert np.isclose(np.max(np.abs(difference)), stored_diag.difference_max_abs,
                              rtol=1e-9, atol=1e-9)
        models = np.load(OUT / f"{task}_global_models.npz")
        for array in models.values():
            assert np.isfinite(array).all()
        assert len(models["roll_coef"]) == len(models["zero_coef"]) == 1260
        image = Image.open(OUT / f"{task}_lag_boundary.png")
        assert image.size == (2100, 1950)
        image.verify()

    for row in derived.itertuples(index=False):
        roll = float(lookup.loc[(row.task, f"{row.training_scope}_roll_ridge", row.postprocess), row.metric])
        zero = float(lookup.loc[(row.task, f"{row.training_scope}_zero_ridge", row.postprocess), row.metric])
        change = zero - roll
        pct = 100.0 * change / (abs(roll) + 1e-20)
        assert np.isclose(roll, row.roll_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(zero, row.zero_value, rtol=1e-9, atol=1e-9)
        assert np.isclose(change, row.absolute_change_zero_minus_roll, rtol=1e-9, atol=1e-9)
        assert np.isclose(pct, row.change_pct_zero_vs_roll, rtol=1e-9, atol=1e-9)
    print("QA passed:")
    print("- zero-padded lag features independently checked against np.roll interiors/boundaries")
    print("- all 30 metric rows recomputed from saved signals")
    print("- roll models match preceding reconstructions within explicit float32 tolerances")
    print("- 60 derived comparisons and six signal-difference rows verified")
    print("- global training boundaries, model arrays, finite values, and figures valid")


if __name__ == "__main__":
    main()
