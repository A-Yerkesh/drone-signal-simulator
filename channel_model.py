"""Channel model: clean baseband IQ (raw complex64) -> AWGN at a given SNR -> SigMF for detector.py.

Pipeline: modulator.py (clean.cf32) -> channel_model.py (noisy SigMF) -> detector.py
usage: channel_model.py clean.cf32 [--snr 30] [--fs 60e6] [--out synthetic_phantom]
"""
import argparse
import json
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")  # headless: we only save PNGs
import matplotlib.pyplot as plt

# --- Defaults ---
SAMPLE_RATE = 60e6             # raw .cf32 has no metadata, so the rate is given here (= modulator.py)
SNR_DB = 30.0                  # ~30 dB above noise, as in real drone recordings
CENTER_FREQ = 0.0              # Hz; baseband, everything centered at 0
OUT_BASE = "synthetic_phantom"  # -> .sigmf-data + .sigmf-meta
ENV_WIN_S = 1e-6               # envelope averaging: smooths QAM ripple, still resolves µs ramps
SEED = 1

_rng = np.random.default_rng(SEED)


def load_iq(path):
    """Read raw interleaved complex64 samples (the modulator's clean output)."""
    return np.fromfile(path, dtype="<c8")


def add_awgn(x, snr_db, sample_rate):
    """Channel + receiver: complex white Gaussian noise on every sample, burst-off gaps included."""
    # SNR definition: SNR = P_ref / P_noise, where
    #   P_ref   = 1 = power of a gain-1 channel while on (modulator's unit-power convention),
    #   P_noise = total noise power across the whole sampled band, ±sample_rate/2.
    # Noise is white over sample_rate, so a B-wide block's in-band SNR is higher by 10·log10(fs/B).
    noise_power = 1 / 10 ** (snr_db / 10)
    sigma = np.sqrt(noise_power / 2)                       # split equally between I and Q
    noise = sigma * (_rng.standard_normal(x.size) + 1j * _rng.standard_normal(x.size))
    return (x + noise).astype(np.complex64)                # gaps become noise floor, never exact 0


def save_sigmf(x, base, sample_rate, center_freq=CENTER_FREQ, description=""):
    """Write base.sigmf-data (cf32_le) + base.sigmf-meta so detector.load_sigmf can read it."""
    np.asarray(x, dtype="<c8").tofile(base + ".sigmf-data")
    meta = {
        "global": {"core:version": "1.0.0", "core:datatype": "cf32_le",
                   "core:sample_rate": sample_rate, "core:description": description},
        "captures": [{"core:frequency": center_freq, "core:sample_start": 0}],
        "annotations": [],
    }
    with open(base + ".sigmf-meta", "w") as f:
        json.dump(meta, f, indent=2)


def plot_spectrum(x, sample_rate, path, title="Averaged power spectrum"):
    """Save Welch-averaged PSD (dB relative to peak vs MHz)."""
    f, p = signal.welch(x, fs=sample_rate, window="blackmanharris", nperseg=4096,
                        return_onesided=False, detrend=False)  # detrend would notch DC
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    p_db = 10 * np.log10(p / p.max() + 1e-20)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(f / 1e6, p_db, lw=0.8)
    ax.set(xlabel="Frequency [MHz]", ylabel="Relative power [dB]", title=title,
           xlim=(-sample_rate / 2e6, sample_rate / 2e6), ylim=(p_db.min() - 10, 5))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_envelope_db(x, sample_rate, path, snr_db, win_s=ENV_WIN_S, title="Power envelope"):
    """Save win_s-averaged power in dB vs time (ms): dB shows gaps as noise floor, not as zero."""
    n = max(1, round(win_s * sample_rate))
    k = x.size // n
    p_db = 10 * np.log10((np.abs(x[:k * n]) ** 2).reshape(k, n).mean(axis=1))
    t_ms = (np.arange(k) + 0.5) * n / sample_rate * 1e3
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_ms, p_db, lw=0.6)
    ax.axhline(0, color="C1", ls="--", lw=0.8, label="unit signal (0 dB)")
    ax.axhline(-snr_db, color="C2", ls="--", lw=0.8, label=f"noise ({-snr_db:g} dB)")
    ax.set(xlabel="Time [ms]", ylabel=f"Power, {win_s * 1e6:g} µs avg [dB]", title=title,
           xlim=(0, t_ms[-1]), ylim=(p_db.min() - 3, p_db.max() + 8))  # headroom for legend
    ax.legend(loc="upper right", ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("input", help="clean raw complex64 file from modulator.py")
    ap.add_argument("--snr", type=float, default=SNR_DB, help="SNR in dB (see add_awgn)")
    ap.add_argument("--fs", type=float, default=SAMPLE_RATE, help="sample rate of the input, Hz")
    ap.add_argument("--out", default=OUT_BASE, help="output SigMF base name")
    a = ap.parse_args()

    # 1. Input: clean transmitter output
    clean = load_iq(a.input)
    # 2. Channel: add receiver noise
    rx = add_awgn(clean, a.snr, a.fs)
    # 3. Save for the detector
    save_sigmf(rx, a.out, a.fs, description=f"synthetic drone, AWGN SNR {a.snr:g} dB from {a.input}")

    # Sanity check: noise measured in the gaps (clean == 0) vs burst-on power
    gaps = clean == 0
    p_sig = np.mean(np.abs(clean[~gaps]) ** 2)
    print(f"samples={rx.size}  duration={rx.size / a.fs * 1e3:.2f} ms  signal power while on={p_sig:.3f}")
    if gaps.any():
        p_noise = np.mean(np.abs(rx[gaps]) ** 2)
        print(f"noise power in gaps={10 * np.log10(p_noise):.2f} dB  "
              f"measured SNR={10 * np.log10(p_sig / p_noise):.2f} dB (target {a.snr:g})")
    print(f"exact zeros left: {np.count_nonzero(rx == 0)}  ->  {a.out}.sigmf-data/.sigmf-meta")

    plot_spectrum(rx, a.fs, "spectrum_noisy.png", f"Received spectrum, SNR {a.snr:g} dB")
    plot_envelope_db(rx, a.fs, "envelope_noisy.png", a.snr, title=f"Received power envelope, SNR {a.snr:g} dB")
