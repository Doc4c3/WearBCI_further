"""Validate no-leak outputs and derive controlled comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from core.data_loader import load_eeg
from core.evaluate import eval_losses

here = Path(__file__).resolve().parent
out = here / "results" / "no_leak_ridge"
metrics = pd.read_csv(out / "metrics.csv")
assert len(metrics) == 9
assert not metrics.isna().any().any()
assert set(metrics["method"]) == {"raw", "official_per_window", "strict_global_ridge"}
baseline = load_eeg("baseline_quiet.csv")
derived = []

for task in metrics["task"].unique():
    df = pd.read_csv(out / f"{task}_comparison.csv")
    assert len(df) > 0 and not df.isna().any().any()
    signals = {
        "raw": df["noisy"].to_numpy(),
        "official_per_window": df["official_cleaned"].to_numpy(),
        "strict_global_ridge": df["global_ridge_cleaned"].to_numpy(),
    }
    for method, signal in signals.items():
        assert np.isfinite(signal).all()
        recalculated = eval_losses(signal, baseline)
        stored = metrics[(metrics.task == task) & (metrics.method == method)].iloc[0]
        for key, value in recalculated.items():
            assert np.isclose(value, stored[key], rtol=1e-9, atol=1e-9), (task, method, key)

    model = np.load(out / f"{task}_model.npz")
    for array in model.values():
        assert np.isfinite(array).all()
    image = Image.open(out / f"{task}_comparison.png")
    assert image.size == (2100, 1950), image.size

    pivot = metrics[metrics.task == task].set_index("method")
    official_t = pivot.loc["official_per_window", "temporal_loss"]
    global_t = pivot.loc["strict_global_ridge", "temporal_loss"]
    official_f = pivot.loc["official_per_window", "frequency_loss"]
    global_f = pivot.loc["strict_global_ridge", "frequency_loss"]
    raw_f = pivot.loc["raw", "frequency_loss"]
    derived.append({
        "task": task,
        "temporal_change_pct_global_vs_official": 100 * (global_t - official_t) / official_t,
        "frequency_change_pct_global_vs_official": 100 * (global_f - official_f) / official_f,
        "frequency_reduction_pct_global_vs_raw": 100 * (raw_f - global_f) / raw_f,
        "eval_rows": len(df),
        "features": len(model["coef"]),
    })

derived_df = pd.DataFrame(derived)
derived_df.to_csv(out / "derived_comparisons.csv", index=False)
print(derived_df.to_string(index=False))
print("QA: metrics recomputed from saved signals; all values finite; model files and figures valid.")
