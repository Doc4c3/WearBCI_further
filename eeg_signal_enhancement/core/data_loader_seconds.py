"""Robust WearBCI IMU loading with unit-independent timestamp conversion.

The official loader divides integer datetime values by 1e9. Under pandas 3 the
parsed datetime values may be datetime64[us], compressing a 120 s recording to
0.12 s. This module uses pandas' total_seconds() instead of assuming units.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from config import IMU_DIR, IMU_PARTS, FS_EEG
from core.data_loader import bandpass, load_eeg


def load_imu_seconds(part, filename, eeg_len, fs=FS_EEG):
    df = pd.read_csv(os.path.join(IMU_DIR, part, filename))
    df.columns = df.columns.str.strip()
    timestamps = pd.to_datetime(df["时间"], errors="raise")
    times = (timestamps - timestamps.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError(f"Non-finite or non-monotonic IMU timestamps: {part}/{filename}")
    if times[-1] <= 1.0:
        raise ValueError(f"Unexpectedly short IMU duration: {part}/{filename}: {times[-1]} s")
    t_eeg = np.arange(eeg_len, dtype=np.float64) / fs
    acc_cols = [c for c in df.columns if "加速度" in c][:3]
    gyro_cols = [c for c in df.columns if "角速度" in c][:3]
    raw = df[acc_cols + gyro_cols].to_numpy(dtype=np.float64)
    imu_up = np.column_stack([np.interp(t_eeg, times, raw[:, i]) for i in range(raw.shape[1])])
    return np.column_stack([bandpass(imu_up[:, i]) for i in range(6)])


def load_data_seconds(walk_file):
    """Load EEG and all five IMUs with robust timestamp-unit handling."""
    eeg_noisy = load_eeg(walk_file)
    n = len(eeg_noisy)
    imu_list = []
    for part in IMU_PARTS:
        imu_list.append(load_imu_seconds(part, walk_file, n))
    imu_all = np.hstack(imu_list)
    eeg_ref = load_eeg("walking_static_0.csv")
    eeg_ref = np.tile(eeg_ref, n // len(eeg_ref) + 1)[:n]
    eeg_base = load_eeg("baseline_quiet.csv")
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    print(f"  robust-seconds IMU: noisy RMS={rms(eeg_noisy):.1f}  "
          f"baseline RMS={rms(eeg_base):.1f}  IMU={imu_all.shape}", flush=True)
    return eeg_noisy, imu_all, eeg_ref, eeg_base
