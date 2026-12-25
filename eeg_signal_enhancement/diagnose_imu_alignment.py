"""Reproducible diagnostic for pandas datetime-unit-sensitive IMU alignment."""
from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FS_EEG, IMU_DIR, IMU_PARTS, WALKING_FILES
from core.data_loader import load_eeg

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "imu_time_alignment_diagnostic"
OUT.mkdir(parents=True, exist_ok=True)


def raw_imu(part, walk_file):
    df = pd.read_csv(os.path.join(IMU_DIR, part, walk_file))
    df.columns = df.columns.str.strip()
    timestamps = pd.to_datetime(df["时间"], errors="raise")
    acc = [c for c in df.columns if "加速度" in c][:3]
    gyro = [c for c in df.columns if "角速度" in c][:3]
    return df, timestamps, df[acc + gyro].to_numpy(dtype=np.float64)


def main():
    rows = []
    official_by_task = {}
    corrected_by_task = {}
    first_example = None
    for walk_file in WALKING_FILES:
        task = walk_file.replace(".csv", "")
        n = len(load_eeg(walk_file))
        t_eeg = np.arange(n, dtype=np.float64) / FS_EEG
        official_parts = []
        corrected_parts = []
        for part in IMU_PARTS:
            _, timestamps, raw = raw_imu(part, walk_file)
            datetime_values = pd.to_datetime(timestamps).values
            official = datetime_values.astype(np.int64).astype(np.float64) / 1e9
            official -= official[0]
            corrected = (timestamps - timestamps.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
            assert np.all(np.diff(corrected) >= 0)
            official_up = np.column_stack([
                np.interp(t_eeg, official, raw[:, channel]) for channel in range(6)
            ])
            corrected_up = np.column_stack([
                np.interp(t_eeg, corrected, raw[:, channel]) for channel in range(6)
            ])
            tail = slice(FS_EEG, None)
            official_std = np.std(official_up[tail], axis=0)
            corrected_std = np.std(corrected_up[tail], axis=0)
            rows.append({
                "task": task,
                "imu_part": part,
                "datetime_dtype": str(datetime_values.dtype),
                "raw_duration_seconds": float(corrected[-1]),
                "official_converted_duration_seconds": float(official[-1]),
                "corrected_duration_seconds": float(corrected[-1]),
                "official_nonzero_std_channels_after_1s": int(np.count_nonzero(official_std > 1e-8)),
                "corrected_nonzero_std_channels_after_1s": int(np.count_nonzero(corrected_std > 1e-8)),
                "official_max_channel_std_after_1s": float(np.max(official_std)),
                "corrected_min_channel_std_after_1s": float(np.min(corrected_std)),
                "official_max_channel_std_full": float(np.max(np.std(official_up, axis=0))),
                "corrected_min_channel_std_full": float(np.min(np.std(corrected_up, axis=0))),
            })
            official_parts.append(official_up)
            corrected_parts.append(corrected_up)
            if first_example is None:
                first_example = (t_eeg, official_up[:, 0], corrected_up[:, 0], str(datetime_values.dtype))
        official_by_task[task] = np.hstack(official_parts)
        corrected_by_task[task] = np.hstack(corrected_parts)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "diagnostics.csv", index=False, float_format="%.17g")
    assert len(frame) == 15
    assert (frame.raw_duration_seconds > 100).all()
    assert (frame.official_converted_duration_seconds < 1).all()
    assert (frame.official_nonzero_std_channels_after_1s == 0).all()
    assert (frame.corrected_nonzero_std_channels_after_1s == 6).all()
    for task in WALKING_FILES:
        name = task.replace(".csv", "")
        assert official_by_task[name].shape == corrected_by_task[name].shape
        assert corrected_by_task[name].shape[1] == 30
        assert np.all(np.std(corrected_by_task[name][FS_EEG:], axis=0) > 0)

    t, official, corrected, dtype = first_example
    n_view = 10 * FS_EEG
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    fig.suptitle(f"IMU timestamp-unit compatibility ({dtype} divided by 1e9)", fontsize=15)
    axes[0].plot(t[:n_view], official[:n_view], color="tomato", lw=1.2,
                 label="Official conversion: interpolation flat after 0.12 s")
    axes[0].plot(t[:n_view], corrected[:n_view], color="steelblue", lw=1.0,
                 alpha=0.85, label="Corrected total_seconds conversion")
    axes[0].set_xlabel("EEG time (s; first 10 s)")
    axes[0].set_ylabel("Raw head acceleration (a.u.)")
    axes[0].legend()
    counts = [int(np.count_nonzero(np.std(official_by_task[task][FS_EEG:], axis=0) > 1e-8))
              for task in official_by_task]
    corrected_counts = [int(np.count_nonzero(np.std(corrected_by_task[task][FS_EEG:], axis=0) > 1e-8))
                        for task in corrected_by_task]
    x = np.arange(3)
    axes[1].bar(x - 0.18, counts, width=0.36, color="tomato", label="Official conversion")
    axes[1].bar(x + 0.18, corrected_counts, width=0.36, color="steelblue", label="Corrected conversion")
    axes[1].set_xticks(x, list(official_by_task))
    axes[1].set_ylim(0, 33)
    axes[1].set_ylabel("IMU channels with nonzero STD after 1 s")
    axes[1].legend()
    fig.savefig(OUT / "imu_time_alignment_diagnostic.png", dpi=150)
    plt.close(fig)

    summary = {
        "pandas_version": pd.__version__,
        "row_count": len(frame),
        "raw_duration_range_seconds": [float(frame.raw_duration_seconds.min()), float(frame.raw_duration_seconds.max())],
        "official_duration_range_seconds": [float(frame.official_converted_duration_seconds.min()), float(frame.official_converted_duration_seconds.max())],
        "official_nonzero_channels_after_1s": sorted(frame.official_nonzero_std_channels_after_1s.unique().tolist()),
        "corrected_nonzero_channels_after_1s_per_six_channel_imu": sorted(frame.corrected_nonzero_std_channels_after_1s.unique().tolist()),
        "nonzero_std_threshold": 1e-8,
        "notice": "Compatibility issue observed in this environment; not asserted to occur in the authors' original environment.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
