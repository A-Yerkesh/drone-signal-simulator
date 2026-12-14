"""Drone RF-signature generator: clean complex baseband channels (port of Modulator.grc).

Output is loop-safe: its end joins its start seamlessly, so an SDR can play it once or on repeat.
usage: modulator.py [--preset NAME] [--bw 9.5M --on 10.22m ...] [--duration 100m] [--out FILE]  (-h for all)"""
import argparse
import json
import os
import numpy as np
from scipy import fft, signal
import matplotlib
matplotlib.use("Agg")  # headless: we only save PNGs
import matplotlib.pyplot as plt

# --- Parameters (Modulator.grc values, Phantom-like) ---
SAMPLE_RATE = 60e6
BANDWIDTH = 11e6
ROLLOFF = 0.05        # very sharp edges, like a real Phantom
GAIN = 1.0
OFFSET = 0.0          # Hz from center
ON_TIME = 0.5e-3      # s burst on
OFF_TIME = 0.5e-3     # s burst off (asymmetric is fine)
RAMP_TIME = 2e-6      # s raised-cosine on/off edge (0 = hard switch, broadband splatter)
DURATION = 20e-3      # s

SEED = 0              # reproducible runs; successive channels still get different data
OUT_BASE = "clean"    # default output clean.<format> + clean.sigmf-meta (cf32 -> channel_model.py)

# --format -> (SigMF datatype, numpy type of one I or Q value, full scale = DAC clip level in file units)
FORMATS = {"cf32": ("cf32_le", "<f4", 1.0),      # GNU Radio, UHD --type float, SoapySDR CF32
           "cs16": ("ci16_le", "<i2", 32767),    # USRP --type short; bladeRF SC16Q11 needs --full-scale 2047
           "cs8":  ("ci8", "i1", 127)}           # HackRF
TX_PEAK_DBFS = -1.0   # integer formats: loop's highest sample 1 dB below full scale (PAPR ~9 dB: unit power clips)

_rng = np.random.default_rng(SEED)

# GR constellation_16qam: index = (I bits << 2) | Q bits, Gray-ordered levels, unit avg power
_GRAY_LEVELS = np.array([-3, -1, 3, 1])
QAM16 = (_GRAY_LEVELS[np.arange(16) >> 2] + 1j * _GRAY_LEVELS[np.arange(16) & 3]) / np.sqrt(10)


def rrc_spectrum(a, rolloff):
    """Root-raised-cosine amplitude response at frequency `a` in symbol rates: 1 up to (1-β)/2, cosine edge
    to (1+β)/2, 0 beyond. Exact (no truncated taps); β = 0 gives a brick wall."""
    a = np.abs(a)
    lo, hi = (1 - rolloff) / 2, (1 + rolloff) / 2
    with np.errstate(divide="ignore", invalid="ignore"):   # β = 0: edge band is empty, never used
        edge = np.cos(np.pi / (2 * np.float64(rolloff)) * (a - lo))  # numpy float: /0 -> inf, not an error
    return np.where(a <= lo, 1.0, np.where(a <= hi, edge, 0.0))


def burst_mask(on_time, off_time, sample_rate, n, ramp_time=0.0):
    """Gate: on_time s on, off_time s off, repeating; raised-cosine edges of ramp_time s (0 = hard)."""
    on_n = int(round(on_time * sample_rate))
    period_n = on_n + int(round(off_time * sample_rate))
    ramp_n = int(round(ramp_time * sample_rate))
    if period_n == on_n:
        return np.ones(n, np.float32)                     # no off time: continuous, no ramp dips
    if 2 * ramp_n > on_n:
        raise ValueError("ramp_time must be <= on_time / 2")
    p = np.arange(n) % period_n                           # integer samples: no float drift
    if ramp_n == 0:
        return (p < on_n).astype(np.float32)
    # Distance to nearest burst edge in ramp units (<0 when off); ramps sit inside the on-window
    d = np.clip(np.minimum(p + 0.5, on_n - p - 0.5) / ramp_n, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * d)).astype(np.float32)


def loop_length(duration, on_time, off_time, sample_rate):
    """Samples for at least `duration` s that loop seamlessly: rounded up to whole burst periods."""
    period_n = int(round(on_time * sample_rate)) + int(round(off_time * sample_rate))  # = burst_mask's
    if off_time <= 0:
        period_n = 1                                        # continuous: no burst period to respect
    return max(1, -(-int(round(duration * sample_rate)) // period_n)) * period_n


def make_channel(bandwidth, offset, gain, on_time, off_time, rolloff, sample_rate, duration,
                 ramp_time=RAMP_TIME):
    """One loop-safe clean baseband channel: diff-16QAM -> RRC -> gain -> offset -> bursts. Returns complex64.
    Length rounded up by loop_length; symbol rate and offset snapped to whole symbols/cycles per loop (<= 1/length Hz)."""
    if bandwidth >= sample_rate:
        raise ValueError(f"bandwidth {bandwidth / 1e6:g} MHz must be below the sample rate {sample_rate / 1e6:g} MS/s")
    n = loop_length(duration, on_time, off_time, sample_rate)
    symbol_rate = bandwidth / (1 + rolloff)                 # occupied width = Rs·(1+β)
    n_sym = max(1, round(n * symbol_rate / sample_rate))    # whole symbols per loop; any fs/Rs ratio works

    # 1. Random bytes -> 4-bit symbols (MSB nibble first, like GR packed_to_unpacked)
    data = _rng.integers(0, 256, -(-n_sym // 2), dtype=np.uint8)
    nibbles = np.stack([data >> 4, data & 0xF], axis=1).ravel()[:n_sym]
    # Differential encoding (GR diff_encoder, modulus 16): y[k] = (x[k] + y[k-1]) mod 16
    idx = np.cumsum(nibbles, dtype=np.int64) % 16
    syms = QAM16[idx]

    # 2. Pulse shaping in the frequency domain, around the loop: the last symbol blends into the first like
    # any other neighbour (no start-up transient, no seam). The loop's symbol spectrum has n_sym bins spaced
    # Rs/n_sym = fs/n, the same spacing as the n-sample output, and it repeats every Rs: output bin k takes
    # symbol bin k mod n_sym times the RRC response. Only bins inside the RRC's support are filled.
    kmax = int((1 + rolloff) / 2 * n_sym)                   # last bin inside ±Rs(1+β)/2
    k = np.arange(-kmax, kmax + 1)
    h = rrc_spectrum(k / n_sym, rolloff)                    # bin k sits at k/n_sym symbol rates
    # 3. Gain (scale keeps unit average power for unit-power symbols, by Parseval),
    # 4. Frequency offset as a shift by whole bins = whole cycles per loop, so the carrier phase joins too
    cycles = round(offset * n / sample_rate)
    spec = np.zeros(n, np.complex128)
    spec[(k + cycles) % n] = fft.fft(syms, workers=-1)[k % n_sym] * h
    x = fft.ifft(spec, workers=-1) * (gain * n / np.sqrt(n_sym * np.sum(h ** 2)))

    # 5. Bursting: gate with smooth edges (off_time=0 -> continuous, ramp_time=0 -> hard switch)
    x = x * burst_mask(on_time, off_time, sample_rate, n, ramp_time)
    return x.astype(np.complex64)


def save_iq(x, path):
    """Write samples as raw interleaved complex64 (GNU Radio / detector compatible)."""
    np.asarray(x, dtype=np.complex64).tofile(path)


def to_format(x, fmt, peak_dbfs=None, full_scale=None):
    """Interleaved I/Q in SDR format `fmt` (see FORMATS). peak_dbfs None keeps x's scale (1.0 -> full scale),
    else the loop's highest sample lands peak_dbfs re full scale. Returns (array, resulting peak in dBFS)."""
    _, dtype, full = FORMATS[fmt]
    full = full_scale or full
    peak = float(np.max(np.abs(x)))
    scale = full * 10 ** (peak_dbfs / 20) / peak if peak_dbfs is not None and peak > 0 else full
    iq = np.asarray(x, np.complex64).view(np.float32) * np.float32(scale)  # complex64 = (I, Q) float pairs
    if np.dtype(dtype).kind == "i":
        info = np.iinfo(dtype)
        iq = np.clip(np.rint(iq), info.min, info.max)
    return iq.astype(dtype), (20 * np.log10(peak * scale / full) if peak > 0 else -np.inf)


def save_sigmf_meta(data_path, datatype, sample_rate, center_freq=0.0, description=""):
    """Write SigMF metadata beside a raw IQ file: <data_path minus extension>.sigmf-meta; returns its path.
    Name the data BASE.sigmf-data for a standard pair (detector.load_sigmf needs that); else core:dataset points to it."""
    base = data_path.removesuffix(".sigmf-data")
    g = {"core:version": "1.0.0", "core:datatype": datatype, "core:sample_rate": sample_rate,
         "core:recorder": "modulator.py", "core:description": description}
    if base == data_path:                                   # non-standard name, e.g. phantom.cs8
        base = os.path.splitext(data_path)[0]
        g["core:dataset"] = os.path.basename(data_path)
    meta = {"global": g, "captures": [{"core:sample_start": 0, "core:frequency": center_freq}],
            "annotations": []}
    with open(base + ".sigmf-meta", "w") as f:
        json.dump(meta, f, indent=2)
    return base + ".sigmf-meta"


def plot_spectrum(x, sample_rate, path, title="Averaged power spectrum"):
    """Save Welch-averaged PSD (dB vs MHz) and return it as (freq_Hz, psd_dB)."""
    f, p = signal.welch(x, fs=sample_rate, window="blackmanharris", nperseg=4096,
                        return_onesided=False, scaling="density",
                        detrend=False)                      # default detrend notches the DC bin
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    p_db = 10 * np.log10(p / p.max() + 1e-20)               # relative to peak, like GRC sink
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(f / 1e6, p_db, lw=0.8)
    ax.set(xlabel="Frequency [MHz]", ylabel="Relative power [dB]", title=title,
           xlim=(-sample_rate / 2e6, sample_rate / 2e6), ylim=(-120, 5))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return f, p_db


def plot_envelope(x, sample_rate, path, title="Time-domain power envelope"):
    """Save instantaneous power |x|² vs time (ms) to show the bursts."""
    t_ms = np.arange(x.size) / sample_rate * 1e3
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_ms, np.abs(x) ** 2, lw=0.3, rasterized=True)  # rasterized: 1M+ points stay light
    ax.set(xlabel="Time [ms]", ylabel="|x|² [linear]", title=title, xlim=(0, t_ms[-1]))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def width_at(f, p_db, level_db):
    """Span (Hz) between outermost PSD bins above `level_db` relative to peak."""
    above = f[p_db >= level_db]
    return above.max() - above.min()


# --- Command line ---
SIGNATURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signatures.json")  # extract_params.py output
DEFAULTS = dict(sample_rate=SAMPLE_RATE, bandwidth=BANDWIDTH, rolloff=ROLLOFF, gain=GAIN, offset=OFFSET,
                on_time=ON_TIME, off_time=OFF_TIME, ramp_time=RAMP_TIME, duration=DURATION)
_SUFFIX = {"G": 1e9, "M": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9}
EXAMPLES = """examples:
  modulator.py --preset "DJI Phantom 4 Pro+" --fs 20M --duration 1 --format cs8 --out phantom.cs8
  modulator.py --bw 9.5M --rolloff 0.01 --on 10.22m --off 3.78m --offset -5M --out custom.cf32
  modulator.py --preset list
numbers take SI suffixes: G M k m u n  (M = mega, m = milli)

playing the file: once, or on repeat for a continuous signal (the file is loop-safe)
  HackRF     --format cs8   hackrf_transfer -t FILE -f FC -s FS -x TXGAIN        [-R = repeat]
  bladeRF    --format cs16 --full-scale 2047
             bladeRF-cli: set frequency tx FC; set samplerate tx FS;
                          tx config file=FILE format=bin repeat=1 (0 = until stopped); tx start
  USRP       --format cs16  tx_samples_from_file --file FILE --type short --rate FS --freq FC [--repeat]
  GNU Radio  --format cf32 --peak -1   File Source (Repeat: No/Yes) -> UHD / Soapy / IIO sink
FC = the "tune to" frequency printed at the end (from the preset or --fc), FS = --fs"""


def si(text):
    """Number with an optional engineering suffix: '9.5M' -> 9.5e6, '10.22m' -> 0.01022, '2u' -> 2e-6."""
    scale = _SUFFIX.get(text[-1:])
    try:
        return float(text[:-1]) * scale if scale else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r} (suffixes: G M k m u n)") from None


def load_presets(path=SIGNATURES):
    """make_channel params (SI) of each drone's main link in signatures.json (strongest non-environment emitter),
    plus "center_freq": its RF centre in Hz (0 for hoppers). Offset 0 = SDR tuned there; only that emitter is modelled."""
    with open(path) as f:
        sigs = json.load(f)
    presets = {}
    for name, sig in sigs.items():
        e = next(e for e in sig["emitters"] if not e.get("environment"))  # emitters are strongest first
        presets[name] = dict(bandwidth=e["bandwidth_hz"], rolloff=e["rolloff"] or ROLLOFF, gain=1.0,
                             offset=0.0, on_time=e["on_time_s"], off_time=e["off_time_s"],
                             center_freq=e.get("center_freq_hz") or 0.0)
    return presets


def parse_args(argv=None):
    """Command line -> (make_channel params, args). Precedence: built-in defaults < --preset < explicit flags."""
    ap = argparse.ArgumentParser(description=__doc__.split("\nusage")[0], epilog=EXAMPLES,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", help='drone from signatures.json, e.g. "DJI Phantom 4 Pro+"; "list" shows all')
    sig = ap.add_argument_group("signal (SI units; default = built-in, or the preset's value)")
    sig.add_argument("--fs", dest="sample_rate", type=si, help=f"sample rate, Hz [{SAMPLE_RATE:g}]")
    sig.add_argument("--bw", dest="bandwidth", type=si, help=f"occupied bandwidth, Hz [{BANDWIDTH:g}]")
    sig.add_argument("--rolloff", type=si, help=f"RRC rolloff, 0 < β <= 1 [{ROLLOFF:g}]")
    sig.add_argument("--gain", type=si, help=f"amplitude gain; 1 = unit power while on [{GAIN:g}]")
    sig.add_argument("--offset", type=si, help=f"centre offset from the SDR's tuning, Hz [{OFFSET:g}]")
    sig.add_argument("--on", dest="on_time", type=si, help=f"burst on time, s [{ON_TIME:g}]")
    sig.add_argument("--off", dest="off_time", type=si, help=f"burst off time, s; 0 = continuous [{OFF_TIME:g}]")
    sig.add_argument("--ramp", dest="ramp_time", type=si, help=f"burst edge ramp, s; 0 = hard [{RAMP_TIME:g}]")
    out = ap.add_argument_group("output")
    out.add_argument("--duration", type=si, help=f"seconds, rounded up to a seamless loop [{DURATION:g}]")
    out.add_argument("--format", choices=FORMATS, default="cf32",
                     help="sample format: cf32 float, cs16 / cs8 integer I/Q pairs [%(default)s]")
    out.add_argument("--peak", type=si, metavar="DBFS",
                     help=f"scale so the highest sample sits DBFS re full scale (negative = headroom). "
                          f"[cf32: none, keeps unit power for channel_model.py; integers: {TX_PEAK_DBFS:g}]")
    out.add_argument("--full-scale", type=si, help="file value of the DAC's clip level "
                     "[cf32 1, cs16 32767, cs8 127; bladeRF SC16Q11: 2047]")
    out.add_argument("--fc", type=si, help="RF centre frequency for the metadata, Hz [preset's link, else 0]")
    out.add_argument("--out", help=f"output IQ file [{OUT_BASE}.<format>]; metadata goes to <name>.sigmf-meta")
    out.add_argument("--seed", type=int, default=SEED, help="random data seed [%(default)s]")
    out.add_argument("--plot", action="store_true", help="also save spectrum.png and envelope.png")
    a = ap.parse_args(argv)

    p = dict(DEFAULTS)
    fc = 0.0
    if a.preset:
        presets = load_presets()
        if a.preset not in presets:
            ap.exit(0 if a.preset == "list" else 2, "presets:\n  " + "\n  ".join(presets) + "\n")
        p.update(presets[a.preset])
        fc = p.pop("center_freq")
    p.update({k: getattr(a, k) for k in DEFAULTS if getattr(a, k) is not None})
    a.fc = fc if a.fc is None else a.fc
    a.out = a.out or f"{OUT_BASE}.{a.format}"
    if a.peak is None and a.format != "cf32":
        a.peak = TX_PEAK_DBFS                               # unit power would clip an integer file hard
    if abs(p["offset"]) + p["bandwidth"] / 2 > p["sample_rate"] / 2:
        ap.error("signal does not fit: |offset| + bw/2 must be <= fs/2 (it would wrap around the band)")
    return p, a


if __name__ == "__main__":
    p, a = parse_args()
    _rng = np.random.default_rng(a.seed)
    fs = p["sample_rate"]
    try:
        sig = make_channel(**p)
    except ValueError as e:
        raise SystemExit(f"error: {e}")

    rs = max(1, round(sig.size * p["bandwidth"] / (1 + p["rolloff"]) / fs)) * fs / sig.size  # = make_channel's
    sps = fs / rs
    on = sig != 0
    edges = np.flatnonzero(np.diff(on.astype(np.int8)) == 1) + 1   # off->on transitions
    period = f"{np.mean(np.diff(edges)) / fs * 1e3:.3f} ms" if edges.size > 1 else "-"
    print(f"{a.preset or 'custom'}: fs={fs / 1e6:g} MS/s  sps={sps:.3f}  symbol rate={rs / 1e6:.3f} MHz  "
          f"width={rs * (1 + p['rolloff']) / 1e6:.3f} MHz  "
          f"offset={round(p['offset'] * sig.size / fs) * fs / sig.size / 1e6:.6f} MHz")
    print(f"duty cycle={on.mean():.3f}  bursts={edges.size + on[0]}  burst period={period}  "
          f"power while on={np.mean(np.abs(sig[on]) ** 2):.3f}")

    if a.plot:
        f, p_db = plot_spectrum(sig, fs, "spectrum.png")
        for lvl in (-3, -20, -40):
            print(f"width at {lvl:>3} dB: {width_at(f, p_db, lvl) / 1e6:.3f} MHz")
        plot_envelope(sig, fs, "envelope.png")

    iq, peak_db = to_format(sig, a.format, a.peak, a.full_scale)
    iq.tofile(a.out)
    papr_db = 10 * np.log10(np.max(np.abs(sig)) ** 2 / np.mean(np.abs(sig[on]) ** 2)) if on.any() else 0.0
    desc = (f"{a.preset or 'custom'}, loop-safe (play once or on repeat): "
            + " ".join(f"{k}={v:g}" for k, v in p.items() if k != "duration")
            + f" seed={a.seed} peak={peak_db:.1f}dBFS")
    meta = save_sigmf_meta(a.out, FORMATS[a.format][0], fs, a.fc, desc)
    print(f"-> {a.out} + {meta}: {sig.size} samples = {sig.size / fs * 1e3:.2f} ms "
          f"(asked {p['duration'] * 1e3:g} ms), {iq.nbytes / 1e6:.1f} MB {a.format}")
    print(f"   level: peak {peak_db:+.1f} dBFS, average while on {peak_db - papr_db:+.1f} dBFS (PAPR {papr_db:.1f} dB)")
    if peak_db > 0:
        print(f"   warning: peaks exceed full scale by {peak_db:.1f} dB, an SDR would clip them: "
              f"add --peak -1 for transmitting")
    print(f"   SDR: tune to {a.fc / 1e6:.4f} MHz" if a.fc else "   SDR: tune anywhere (no --fc / preset frequency)",
          f"at {fs / 1e6:g} MS/s; the file is loop-safe: play once, or on repeat for a continuous signal")
