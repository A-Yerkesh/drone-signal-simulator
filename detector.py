import json
import sys
import numpy as np

WIN_S = 50e-6  # half of the shortest drone packets (~100 us), so a packet fills at least one window
EDGE_HZ = 0.5e6  # plateau on each side of an edge: half the narrowest (~1 MHz) drone channel, so it fits inside
EDGE_FULL_DB = 20.0  # edge 100x the noise floor's own roughness counts as fully channel-like
ABOVE_RIPPLES = 10  # "signal" = this many times the empty spectrum's own wobble above the floor
BW_DRONE_HZ = 20e6  # widest common drone link: channels up to this are drone-sized
BW_SMEAR_HZ = 40e6  # twice that: no drone link is this wide, so it's a smear
W_PERIODICITY = 1 / 3
W_ESCARPMENT = 1 / 3
W_BANDWIDTH = 1 / 3


def load_sigmf(path):
    """Load a SigMF recording (path with or without .sigmf-* suffix).
    Returns complex64 samples, sample rate (Hz), center freq (Hz), datatype string."""
    base = path.removesuffix(".sigmf-meta").removesuffix(".sigmf-data")
    with open(base + ".sigmf-meta") as f:
        meta = json.load(f)
    g = meta["global"]
    dtype = g["core:datatype"]
    fs = float(g["core:sample_rate"])
    fc = float(meta["captures"][0]["core:frequency"])

    raw = np.fromfile(base + ".sigmf-data", dtype=numpy_dtype(dtype)).astype(np.float32)
    bits = int(dtype[2:].split("_")[0])
    if dtype[1] == "u":
        raw -= 2 ** (bits - 1)  # unsigned samples are offset-binary, centre on zero
    if dtype[1] in "iu":
        raw /= 2 ** (bits - 1)  # full scale -> about +/-1
    # float32 (I, Q) pairs have the same memory layout as complex64, so view instead of copying
    x = raw.view(np.complex64) if dtype[0] == "c" else raw.astype(np.complex64)
    return x, fs, fc, dtype


def numpy_dtype(dtype):
    """SigMF datatype (e.g. 'ci16_le', 'rf32_be', 'cu8') -> numpy dtype of one I or Q value."""
    kind, bits = dtype[1], dtype[2:].split("_")[0]
    if dtype[0] not in "cr" or kind not in "fiu" or bits not in ("8", "16", "32", "64"):
        raise ValueError(f"unsupported datatype {dtype}")
    endian = ">" if dtype.endswith("_be") else "<"
    return np.dtype(endian + kind + str(int(bits) // 8))


def power(x):
    """Instantaneous power |x|^2 of each complex sample."""
    # avoids the sqrt that np.abs would do
    return x.real**2 + x.imag**2


def db(p):
    """Linear power -> dB (offset keeps log10 finite for zero power)."""
    return 10 * np.log10(p + 1e-20)


def envelope(x, fs, win_s=WIN_S):
    """Power envelope: mean power in consecutive win_s-long windows (one value per window).
    All-zero windows are dropped samples, returned as NaN so later windows keep their time."""
    n = max(1, round(win_s * fs))
    k = len(x) // n
    pw = power(x[:k * n]).reshape(k, n).mean(axis=1)
    # a receiver always sees noise, so exact zero means dropped samples / padding, not RF
    pw[pw == 0] = np.nan
    return pw


def autocorr(env_db):
    """Normalized autocorrelation of the dB envelope (1.0 at lag 0), for lags up to half the recording.
    Index k = shift of k windows, i.e. k * WIN_S seconds."""
    e = np.nan_to_num(env_db - np.nanmean(env_db))  # dropouts count as average: neither burst nor gap
    n = len(e)
    f = np.fft.rfft(e, 2 * n)  # zero-padded, so the FFT's wrap-around doesn't mix the ends
    r = np.fft.irfft(f * np.conj(f))[:n // 2 + 1]  # half: beyond that too little overlap to trust
    return r / r[0]


def periodicity(r):
    """The feature: strongest repeat in the envelope.
    Returns (score = autocorrelation at the peak, 0..1; period in seconds, NaN if none)."""
    # skip the lobe around lag 0, where a burst only overlaps itself; it ends where r first goes negative
    start = np.argmax(r < 0)
    if start == 0:
        return 0.0, np.nan
    k = start + np.argmax(r[start:])
    return max(r[k], 0.0), k * WIN_S


def avg_spectrum(x, fs, win_s=WIN_S):
    """Power spectrum averaged over all win_s windows, DC in the middle. Bin width = 1/win_s.
    All-zero (dropout) windows are skipped."""
    n = max(1, round(win_s * fs))
    k = len(x) // n
    win = np.hanning(n).astype(np.float32)  # stops strong channels leaking into the gaps
    acc, used = np.zeros(n), 0
    for i in range(0, k, 1000):  # in chunks: an FFT of a whole 480 MB file doesn't fit in RAM
        frames = x[i * n:min(i + 1000, k) * n].reshape(-1, n)
        frames = frames[np.any(frames != 0, axis=1)]
        acc += power(np.fft.fft(frames * win, axis=1)).sum(axis=0)
        used += len(frames)
    return np.fft.fftshift(acc / used)


def plateau_steps(spec_db, m):
    """At each point: mean dB over the next m bins minus the previous m bins, in dB/MHz."""
    c = np.concatenate([[0], np.cumsum(spec_db)])
    # a one-bin noise spike is diluted by the plateau average; a real border isn't
    return (c[2 * m:] - 2 * c[m:-m] + c[:-2 * m]) / m / (EDGE_HZ / 1e6)


def edges(spec, win_s=WIN_S):
    """Steepest sustained rise and fall of the spectrum, in dB/MHz (plateaus of EDGE_HZ).
    Returns (up, down, noise): noise is the largest step found where the spectrum is empty,
    i.e. what the noise floor alone produces; NaN if no empty stretch is wide enough."""
    s = db(spec)
    m = max(1, round(EDGE_HZ * win_s))  # bins per plateau; bin width is 1/win_s Hz
    step = plateau_steps(s, m)
    # empty = near the floor; the band's quietest tenth is taken as the floor
    empty = np.abs(s - np.percentile(s, 10)) < 3
    c = np.concatenate([[0], np.cumsum(empty)])
    both_sides_empty = (c[2 * m:] - c[:-2 * m]) == 2 * m
    noise = np.abs(step[both_sides_empty]).max() if both_sides_empty.any() else np.nan
    return step.max(), -step.min(), noise


def widest_channel(spec, win_s=WIN_S):
    """Width in Hz of the widest unbroken stretch of spectrum standing above the noise floor (0 if none).
    Only the widest counts, so separate narrow channels don't merge into one wide span."""
    s = db(spec)
    floor = np.percentile(s, 10)  # same floor as edges()
    ripple = s[np.abs(s - floor) < 3].std()  # threshold scales with this file's own noise, not a fixed dB
    above = s > floor + ABOVE_RIPPLES * ripple
    z = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
    widths = np.flatnonzero(z == -1) - np.flatnonzero(z == 1)
    return widths.max() / win_s if len(widths) else 0.0  # bin width is 1/win_s Hz


def analyze(path):
    """Score one recording. Returns (final, periodicity, escarpment, bandwidth), each 0..1."""
    x, fs, _, _ = load_sigmf(path)
    return score(x, fs)


def score(x, fs):
    """Score in-memory complex samples at fs Hz. Returns (final, periodicity, escarpment, bandwidth), each 0..1."""
    env_db = db(envelope(x, fs))
    periodic, _ = periodicity(autocorr(env_db))
    spec = avg_spectrum(x, fs)
    width = widest_channel(spec)
    # 1 up to drone-sized, falling linearly to 0 at smear width; nothing above noise -> 0
    bandwidth = float(np.clip((BW_SMEAR_HZ - width) / (BW_SMEAR_HZ - BW_DRONE_HZ), 0, 1)) if width else 0.0
    up, down, noise = edges(spec)
    edge = min(up, down)  # a channel must both enter and exit steeply, so the weaker edge decides
    # edge-to-noise ratio in dB: units cancel, and the log spreads ratios spanning 4x..100x evenly.
    # No empty spectrum to compare against -> no evidence of edges
    escarpment = 0.0 if np.isnan(noise) else float(np.clip(db(edge / noise) / EDGE_FULL_DB, 0, 1))
    final = W_PERIODICITY * periodic + W_ESCARPMENT * escarpment + W_BANDWIDTH * bandwidth
    return final, periodic, escarpment, bandwidth


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: detector.py <recording>[.sigmf-meta|.sigmf-data] ...")
    results = [(path, *analyze(path)) for path in sys.argv[1:]]
    for path, final, periodic, escarpment, bandwidth in sorted(results, key=lambda r: -r[1]):
        print(f"{path} - {final:.2f} (periodicity: {periodic:.2f}, escarpment: {escarpment:.2f}, "
              f"bandwidth: {bandwidth:.2f})")
