"""Local proxy metrics inspired by WearBCI's evaluation description.

These are NOT the paper's official implementations. The paper describes the
metrics but does not provide a complete formula for the alpha/beta weighting or
alpha-peak normalisation. The explicit definitions below make this experiment
reproducible and must not be compared directly with Table 2 absolute values.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from config import FS_EEG

NPERSEG_PROXY = 1024
NOVERLAP_PROXY = NPERSEG_PROXY // 2
EPS = 1e-20


def paired_welch(signal, reference, fs=FS_EEG):
    """Return matched, fixed-resolution Welch PSDs for signal and reference."""
    signal = np.asarray(signal, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if signal.ndim != 1 or reference.ndim != 1:
        raise ValueError("signal and reference must be one-dimensional")
    nperseg = min(NPERSEG_PROXY, len(signal), len(reference))
    if nperseg < 8:
        raise ValueError("signals are too short for a stable PSD estimate")
    kwargs = dict(
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=min(NOVERLAP_PROXY, nperseg // 2),
        detrend="constant",
        return_onesided=True,
        scaling="density",
    )
    f, p = welch(signal, **kwargs)
    f_ref, p_ref = welch(reference, **kwargs)
    if not np.array_equal(f, f_ref):
        raise AssertionError("Welch frequency grids differ")
    return f, p, p_ref


def band_power(f, p, low, high):
    """Integrate a PSD over an inclusive frequency band."""
    mask = (f >= low) & (f <= high)
    if np.count_nonzero(mask) < 2:
        raise ValueError(f"Not enough PSD bins in {low}--{high} Hz")
    return float(np.trapezoid(p[mask], f[mask]))


def proxy_metrics(signal, reference, fs=FS_EEG):
    """Compute explicit local proxies for D_PSD, D_alpha, and the EMG index.

    D_PSD_proxy = sqrt(sum(w * (P - Pref)^2)) / sqrt(sum(w * Pref^2))
    over 1--45 Hz, with w=2 in alpha (8--13 Hz) and beta (13--30 Hz), else 1.

    D_alpha_proxy = abs(max(P_alpha) - max(Pref_alpha)) /
                    (max(Pref_alpha) + EPS).

    EMG_index = integral(PSD, 30--45 Hz) / integral(PSD, 8--30 Hz).
    """
    f, p, p_ref = paired_welch(signal, reference, fs=fs)
    passband = (f >= 1.0) & (f <= 45.0)
    alpha = (f >= 8.0) & (f <= 13.0)
    beta = (f >= 13.0) & (f <= 30.0)
    weights = np.ones_like(f)
    weights[alpha | beta] = 2.0

    numerator = np.sqrt(np.sum(weights[passband] * (p[passband] - p_ref[passband]) ** 2))
    denominator = np.sqrt(np.sum(weights[passband] * p_ref[passband] ** 2))
    d_psd = float(numerator / (denominator + EPS))

    alpha_peak = float(np.max(p[alpha]))
    alpha_peak_ref = float(np.max(p_ref[alpha]))
    d_alpha = float(abs(alpha_peak - alpha_peak_ref) / (alpha_peak_ref + EPS))

    emg_power = band_power(f, p, 30.0, 45.0)
    low_power = band_power(f, p, 8.0, 30.0)
    emg_index = float(emg_power / (low_power + EPS))
    values = {
        "d_psd_proxy": d_psd,
        "d_alpha_proxy": d_alpha,
        "emg_index": emg_index,
        "alpha_peak": alpha_peak,
        "alpha_peak_reference": alpha_peak_ref,
        "emg_power_30_45": emg_power,
        "power_8_30": low_power,
    }
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite proxy metric")
    return values


def self_test():
    """Check identities and the correct PSD/amplitude scaling relationship."""
    rng = np.random.default_rng(0)
    t = np.arange(4096) / FS_EEG
    reference = (
        4.0 * np.sin(2 * np.pi * 10.0 * t)
        + 2.0 * np.sin(2 * np.pi * 20.0 * t)
        + 1.0 * np.sin(2 * np.pi * 38.0 * t)
        + 0.05 * rng.standard_normal(t.size)
    )

    same = proxy_metrics(reference, reference)
    assert np.isclose(same["d_psd_proxy"], 0.0, atol=1e-12)
    assert np.isclose(same["d_alpha_proxy"], 0.0, atol=1e-12)

    # Multiplying amplitude by sqrt(2) multiplies PSD and alpha peak by 2.
    psd_double = proxy_metrics(np.sqrt(2.0) * reference, reference)
    assert np.isclose(psd_double["d_psd_proxy"], 1.0, rtol=1e-10, atol=1e-10)
    assert np.isclose(psd_double["d_alpha_proxy"], 1.0, rtol=1e-10, atol=1e-10)
    assert np.isclose(psd_double["emg_index"], same["emg_index"], rtol=1e-10, atol=1e-10)

    # Amplitude x2 means PSD x4, hence relative PSD/peak deviation is 3, not 1.
    amplitude_double = proxy_metrics(2.0 * reference, reference)
    assert np.isclose(amplitude_double["d_psd_proxy"], 3.0, rtol=1e-10, atol=1e-10)
    assert np.isclose(amplitude_double["d_alpha_proxy"], 3.0, rtol=1e-10, atol=1e-10)
    assert np.isclose(amplitude_double["emg_index"], same["emg_index"], rtol=1e-10, atol=1e-10)
    print("Proxy-metric self-tests passed: identity, PSD scaling, and EMG scale invariance.")


if __name__ == "__main__":
    self_test()
