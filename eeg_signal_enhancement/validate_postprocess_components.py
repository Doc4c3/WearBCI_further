"""Independent validation for the eight-state post-processing component ablation."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import medfilt, savgol_filter

from config import WALKING_FILES
from core.data_loader import load_eeg
from validate_ablation import independent_metrics

HERE = Path(__file__).resolve().parent
ROBUST_SECONDS = os.environ.get("WEARBCI_ROBUST_SECONDS") == "1"
OUT = HERE / "results" / ("corrected_postprocess_components" if ROBUST_SECONDS else "postprocess_components")
SOURCE = HERE / "results" / ("corrected_alignment_ablation" if ROBUST_SECONDS else "postprocess_ablation")
METHODS = [
    "raw", "per_window_ridge_adam", "per_window_ridge_only",
    "global_ridge_train_only", "global_ridge_adam_train_only",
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
METRIC_KEYS = ["temporal_loss", "frequency_loss", "d_psd_proxy", "d_alpha_proxy", "emg_index"]


def independent_components(signal, clip_bounds, use_median, use_sg):
    result = signal.copy()
    if clip_bounds is not None:
        lo, hi = clip_bounds
        result = np.minimum(np.maximum(result, lo), hi)
    if use_median:
        result = medfilt(result, kernel_size=5)
    if use_sg:
        result = savgol_filter(result, window_length=51, polyorder=3)
    return result


def main():
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUT / "metrics.csv")
    effects = pd.read_csv(OUT / "component_effects.csv")
    sequential = pd.read_csv(OUT / "sequential_effects.csv")
    thresholds = pd.read_csv(OUT / "clip_thresholds.csv").set_index(["task", "method"])
    baseline = load_eeg("baseline_quiet.csv")
    expected_tasks = [name.replace(".csv", "") for name in WALKING_FILES]
    assert len(metrics) == 120
    assert not metrics.isna().any().any()
    assert len(effects) == 225
    assert len(sequential) == 375
    assert set(metrics.task) == set(expected_tasks)
    assert set(metrics.method) == set(METHODS)
    assert set(metrics.state) == {state for state, *_ in STATE_DEFS}
    lookup = metrics.set_index(["task", "method", "state"])

    for task in expected_tasks:
        df = pd.read_csv(OUT / f"{task}_signals.csv")
        previous = pd.read_csv(SOURCE / f"{task}_signals.csv")
        assert len(df) == len(previous) == metadata["tasks"][task]["n_eval"]
        assert not df.isna().any().any()
        source_eeg = load_eeg(f"{task}.csv")
        n_train = len(source_eeg) - len(df)
        assert np.allclose(df["raw__none"], source_eeg[n_train:], rtol=1e-12, atol=1e-10)

        for method in METHODS:
            raw = df[f"{method}__none"].to_numpy()
            assert np.allclose(raw, previous[f"{method}__none"], rtol=1e-12, atol=1e-10)
            p_lo, p_hi = np.percentile(raw, [2, 98])
            stored_threshold = thresholds.loc[(task, method)]
            assert np.isclose(p_lo, stored_threshold.clip_lo_eval_diagnostic, rtol=1e-10, atol=1e-10)
            assert np.isclose(p_hi, stored_threshold.clip_hi_eval_diagnostic, rtol=1e-10, atol=1e-10)
            for state, use_clip, use_median, use_sg in STATE_DEFS:
                saved = df[f"{method}__{state}"].to_numpy()
                assert np.isfinite(saved).all()
                recalculated_signal = independent_components(
                    raw, (p_lo, p_hi) if use_clip else None, use_median, use_sg,
                )
                assert np.allclose(saved, recalculated_signal, rtol=1e-11, atol=1e-9), (
                    task, method, state, "signal mismatch"
                )
                stored_metrics = lookup.loc[(task, method, state)]
                assert int(stored_metrics["clip"]) == int(use_clip)
                assert int(stored_metrics["median"]) == int(use_median)
                assert int(stored_metrics["sg"]) == int(use_sg)
                recalculated_metrics = independent_metrics(saved, baseline)
                for key, value in recalculated_metrics.items():
                    assert np.isclose(value, stored_metrics[key], rtol=1e-9, atol=1e-9), (
                        task, method, state, key, value, stored_metrics[key]
                    )
            assert np.allclose(
                df[f"{method}__median_sg"], previous[f"{method}__unified"],
                rtol=1e-11, atol=1e-9,
            )

        if not ROBUST_SECONDS:
            official_saved = pd.read_csv(HERE / "results" / f"{task}_denoised.csv").cleaned.to_numpy()
            official_full = df["per_window_ridge_adam__clip_median_sg"].to_numpy()
            assert np.max(np.abs(official_full - official_saved)) < 1e-3
        image = Image.open(OUT / f"{task}_components.png")
        assert image.size == (2100, 1650), image.size
        image.verify()

    for row in effects.itertuples(index=False):
        group = metrics[(metrics.task == row.task) & (metrics.method == row.method)]
        without = group[group[row.component] == 0][row.metric].to_numpy()
        with_component = group[group[row.component] == 1][row.metric].to_numpy()
        mean_without = float(np.mean(without))
        mean_with = float(np.mean(with_component))
        change = mean_with - mean_without
        pct = 100.0 * change / (abs(mean_without) + 1e-20)
        assert np.isclose(mean_without, row.mean_without, rtol=1e-9, atol=1e-9)
        assert np.isclose(mean_with, row.mean_with, rtol=1e-9, atol=1e-9)
        assert np.isclose(change, row.absolute_change, rtol=1e-9, atol=1e-9)
        assert np.isclose(pct, row.change_pct, rtol=1e-9, atol=1e-9)

    for row in sequential.itertuples(index=False):
        before = float(lookup.loc[(row.task, row.method, row.from_state), row.metric])
        after = float(lookup.loc[(row.task, row.method, row.to_state), row.metric])
        pct = 100.0 * (after - before) / (abs(before) + 1e-20)
        assert np.isclose(before, row.before, rtol=1e-9, atol=1e-9)
        assert np.isclose(after, row.after, rtol=1e-9, atol=1e-9)
        assert np.isclose(pct, row.change_pct, rtol=1e-9, atol=1e-9)

    numeric_derived = effects[["mean_without", "mean_with", "absolute_change", "change_pct"]]
    assert np.isfinite(numeric_derived).all().all()
    assert np.isfinite(sequential[["before", "after", "absolute_change", "change_pct"]]).all().all()
    print("QA passed:")
    print("- all 120 metric rows independently recomputed from 40 saved signals per task")
    print("- all eight component states and clipping thresholds independently reproduced")
    print("- no-clip median+SG states match the preceding unified-ablation outputs")
    if not ROBUST_SECONDS:
        print("- full per-window pipeline matches saved official signals within 0.001 uV")
    print("- 225 main effects and 375 sequential effects independently verified")
    print("- source alignment, finite values, and figure dimensions valid")


if __name__ == "__main__":
    main()
