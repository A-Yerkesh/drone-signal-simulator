"""Live demo UI: knobs drive the real modulator -> channel -> detector chain in one window.

Runs as a stream: every frame modulator.make_channel -> channel_model.add_awgn makes a fresh chunk
with the current knobs, it rolls into a 60 ms receive buffer, detector.score rates all of it,
and the plots show its newest 20 ms.
Space pauses / resumes. The "Drone preset" menu sets every knob to a measured drone link (signatures.json).
usage: .venv/bin/python gui.py
"""
import json
import os
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.widgets import Slider

import modulator as mod        # both modules pick the headless Agg backend on import,
import channel_model as chan   # so __main__ switches to a GUI backend afterwards
import detector as det
import matplotlib.pyplot as plt

FS = mod.SAMPLE_RATE
DURATION = mod.DURATION        # 20 ms shown in the time-domain plot
N_WIN = round(DURATION * FS)   # displayed window, in samples
# Detector scores a longer window than it shows: autocorrelation spans half of it, and 30 ms holds 2 Phantom
# frames (14 ms). Periodicity of the Phantom preset: 20 ms 0.00, 40 ms 0.66, 60 ms 0.78. Cost: a knob change
# takes 60/CHUNK_S = 12 frames (~4.8 s) to fully reach the score
DET_DURATION = 60e-3
N_DET = round(DET_DURATION * FS)
FRAME_MS = 400                 # 2.5 fps: under WCAG 2.3.1's 3 changes/s limit, easy on the eyes
CHUNK_S = 5e-3                 # new signal per frame: a knob change fills the 20 ms plot in ~1.6 s
ENV_WIN_S = chan.ENV_WIN_S     # 1 µs display envelope shows the ramps; the detector uses its own 50 µs

# key: (label, min, max, initial in slider units, slider unit in SI)
KNOBS = {
    "bandwidth": ("Bandwidth [MHz]", 1, 40, mod.BANDWIDTH / 1e6, 1e6),   # must stay below FS (60 MHz)
    "rolloff":   ("Rolloff", 0.01, 1, mod.ROLLOFF, 1),                  # 0 works (brick wall) but rings hard
    "gain":      ("Gain", 0, 2, mod.GAIN, 1),
    "offset":    ("Offset [MHz]", -25, 25, mod.OFFSET / 1e6, 1e6),
    # on to 12 ms fits the Phantom preset (10.22 ms video burst); on+off <= 15 ms keeps 2+ periods
    # inside the detector's autocorrelation span (half of its 60 ms window)
    "on_time":   ("Time signal on [ms]", 0.05, 12, mod.ON_TIME * 1e3, 1e-3),
    "off_time":  ("Time signal off [ms]", 0, 4, mod.OFF_TIME * 1e3, 1e-3),  # 0 = continuous carrier
    "snr":       ("SNR [dB]", -10, 40, chan.SNR_DB, 1),
}

SIGNATURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signatures.json")  # extract_params.py output
PRESET_BOX = [0.13, 0.235, 0.18, 0.035]  # drone menu: above the first knob column, same left edge and width
CUSTOM = "Custom"                        # menu entry shown once a knob is moved by hand

N_FFT = max(1, round(det.WIN_S * FS))                    # avg_spectrum's frame length
FREQ_MHZ = np.fft.fftshift(np.fft.fftfreq(N_FFT, 1 / FS)) / 1e6
# avg_spectrum = mean |FFT(frame·hann)|²; white noise of power P gives P·Σw², so this scales it to dB/MHz
SPEC_PER_MHZ = 1 / (np.sum(np.hanning(N_FFT) ** 2) * FS / 1e6)

# Detector panel: dark radar scope, phosphor green; light side = modulator, dark side = detector
PANEL_X = 0.70                 # detector panel takes the window from here to the right edge
RADAR_BG, RADAR_GRID = "#04100a", "#0f3320"
RADAR_FG, RADAR_DIM = "#39ff7a", "#1d8a4c"
CONF_CMAP = LinearSegmentedColormap.from_list("conf", ["#ff3b3b", "#ffb000", RADAR_FG])  # alert -> lock


def generate(p, min_s):
    """Real chain on SI params (clean channel -> AWGN) for at least min_s seconds of received IQ.
    Cut at whole burst periods: each chunk starts with a burst and ends in its off gap, so chunks join seamlessly."""
    period_n = round(p["on_time"] * FS) + round(p["off_time"] * FS)   # burst_mask's integer period
    n = -(-round(min_s * FS) // period_n) * period_n                   # round up to whole periods
    clean = mod.make_channel(p["bandwidth"], p["offset"], p["gain"], p["on_time"], p["off_time"],
                             p["rolloff"], FS, n / FS)
    return chan.add_awgn(clean, p["snr"], FS)


def load_presets(path=SIGNATURES):
    """Knob values (SI) for each drone in signatures.json, from its main link (strongest non-lab emitter).
    Offset 0 = receiver tuned to the link; values outside a knob's range are clipped to it."""
    with open(path) as f:
        sigs = json.load(f)
    presets = {}
    for name, sig in sigs.items():
        e = next(e for e in sig["emitters"] if not e.get("environment"))  # emitters are strongest first
        p = dict(bandwidth=e["bandwidth_hz"], rolloff=e["rolloff"] or mod.ROLLOFF, gain=1.0, offset=0.0,
                 on_time=e["on_time_s"], off_time=e["off_time_s"],
                 # measured SNR is in-band (PSD over noise); add_awgn's SNR counts noise over all of FS
                 snr=e["snr_db"] - 10 * np.log10(FS / e["bandwidth_hz"]))
        presets[name] = {k: float(np.clip(v, KNOBS[k][1] * KNOBS[k][4], KNOBS[k][2] * KNOBS[k][4]))
                         for k, v in p.items()}
    return presets


def add_preset_menu(fig, sliders, presets):
    """Drone dropdown (Qt combo box, needs the QtAgg backend) above the knobs: picking a drone sets every knob,
    moving a knob by hand switches it back to Custom. Returns the combo box; keep it referenced."""
    from matplotlib.backends.qt_compat import QtWidgets
    ax = fig.add_axes(PRESET_BOX)              # invisible placeholder: holds the label, positions the box
    ax.set_axis_off()
    ax.text(-0.02, 0.5, "Drone preset", transform=ax.transAxes, ha="right", va="center")  # like Slider labels
    combo = QtWidgets.QComboBox(fig.canvas)
    combo.addItems([CUSTOM, *presets])
    applying = False                           # True while a preset moves the knobs

    def place(*_):
        """Keep the box over its placeholder axes (matplotlib: px from bottom; Qt: logical px from top)."""
        dpr = fig.canvas.device_pixel_ratio
        x0, y0, x1, y1 = ax.get_window_extent().extents / dpr
        top = fig.bbox.height / dpr - y1
        combo.setGeometry(round(x0), round(top), round(x1 - x0), round(y1 - y0))

    def pick(_):
        """Set every knob to the chosen drone; the stream picks them up on its next frame."""
        nonlocal applying
        if combo.currentText() == CUSTOM:
            return
        applying = True
        for key, value in presets[combo.currentText()].items():
            sliders[key].set_val(value / KNOBS[key][4])  # SI -> slider units; moves the handle too
        applying = False

    def by_hand(_):
        """A knob moved by hand: the settings no longer match the drone, so show Custom."""
        if not applying:
            combo.blockSignals(True)           # showing Custom must not re-run pick
            combo.setCurrentIndex(0)
            combo.blockSignals(False)

    combo.currentIndexChanged.connect(pick)
    for s in sliders.values():
        s.on_changed(by_hand)
    fig.canvas.mpl_connect("resize_event", place)
    place()
    combo.show()
    return combo


def build():
    """Create the window, draw the first frame and start the live stream.
    Returns (fig, sliders, step); keep sliders referenced or their mouse handlers are dropped."""
    fig = plt.figure(figsize=(16, 9))              # 16:9 fills a video frame
    fig.canvas.manager.set_window_title("Drone signal modulator — live detector")
    # Modulator header mirrors the detector's: same font, size and rule, dark ink on the light side
    fig.text(PANEL_X / 2, 0.96, "MODULATOR", ha="center", va="top", family="monospace",
             fontsize=26, weight="bold", color="0.15")
    fig.add_artist(plt.Line2D([0.12 * PANEL_X, 0.88 * PANEL_X], [0.88, 0.88], color="0.6", lw=1))
    gs = fig.add_gridspec(2, 1, left=0.06, right=PANEL_X - 0.03, top=0.83, bottom=0.34, hspace=0.4)
    ax_env, ax_spec = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax_txt = fig.add_axes([PANEL_X, 0, 1 - PANEL_X, 1])  # full-height detector panel

    # Fixed axes limits: absolute dB, so gain and SNR changes visibly move the traces
    env_line, = ax_env.plot([], [], lw=0.6)
    ax_env.axhline(0, color="C1", ls="--", lw=0.8, label="unit signal (0 dB)")
    env_noise = ax_env.axhline(0, color="C2", ls="--", lw=0.8, label="noise floor")
    ax_env.set(title="Time domain", xlabel="Time [ms]",
               ylabel="Power [dB]", xlim=(0, DURATION * 1e3), ylim=(-50, 14))
    ax_env.legend(loc="upper right", ncol=2)

    spec_line, = ax_spec.plot(FREQ_MHZ, np.zeros(N_FFT), lw=0.7)
    spec_noise = ax_spec.axhline(0, color="C2", ls="--", lw=0.8, label="noise floor")
    ax_spec.set(title="Frequency domain", xlabel="Frequency [MHz]", ylabel="PSD [dB/MHz]",
                xlim=(-FS / 2e6, FS / 2e6), ylim=(-75, 12))
    ax_spec.legend(loc="upper right")
    for ax in (ax_env, ax_spec):
        ax.grid(alpha=0.3)

    # Detector readout on a dark scope: confidence big on top, the three features below.
    # Hidden ticks still drive a faint grid, the radar graticule.
    ax_txt.set(facecolor=RADAR_BG, xlim=(0, 1), ylim=(0, 1),
               xticks=np.linspace(0, 1, 9), yticks=np.linspace(0, 1, 17))
    ax_txt.tick_params(length=0, labelbottom=False, labelleft=False)
    ax_txt.grid(color=RADAR_GRID, lw=0.6)
    for s in ax_txt.spines.values():
        s.set_visible(False)
    mono = dict(ha="center", va="top", family="monospace")
    ax_txt.text(0.5, 0.96, "DETECTOR", fontsize=26, weight="bold", color=RADAR_FG, **mono)
    ax_txt.axhline(0.88, xmin=0.12, xmax=0.88, color=RADAR_DIM, lw=1)
    ax_txt.text(0.5, 0.83, "CONFIDENCE", fontsize=16, color=RADAR_DIM, **mono)
    conf_txt = ax_txt.text(0.5, 0.78, "", fontsize=54, weight="bold", **mono)
    feat_txt = ax_txt.text(0.5, 0.56, "", fontsize=18, color=RADAR_FG, linespacing=1.8, **mono)
    status = ax_txt.text(0.5, 0.06, "", fontsize=12, color=RADAR_DIM, **mono)

    rx = None                                     # rolling receive buffer (detector window), newest samples last

    def step(*_):
        """One live frame: make the next chunk with the current knobs, roll it in, score and redraw."""
        nonlocal rx
        p = {k: s.val * KNOBS[k][4] for k, s in sliders.items()}
        try:
            new = generate(p, CHUNK_S if rx is not None else DET_DURATION)  # first frame fills the buffer
        except ValueError as e:                   # make_channel rejecting a knob combination
            status.set_text(f"⚠ {e}")
            fig.canvas.draw_idle()
            return
        # Old signal scrolls out after a knob change, as in a real receiver's buffer:
        # off the plot in ~1.6 s, out of the detector's longer window in ~4.8 s
        rx = (new if rx is None else np.concatenate([rx, new]))[-N_DET:]
        final, periodic, escarp, bandwidth = det.score(rx, FS)
        env_db = det.db(det.envelope(rx[-N_WIN:], FS, ENV_WIN_S))  # plot only the newest 20 ms
        env_line.set_data((np.arange(env_db.size) + 0.5) * ENV_WIN_S * 1e3, env_db)
        # Spectrum of the newest chunk only: fewer averages, so it wiggles live like a GNU Radio sink
        spec_line.set_ydata(det.db(det.avg_spectrum(new, FS) * SPEC_PER_MHZ))
        env_noise.set_ydata([-p["snr"]] * 2)      # add_awgn: noise power = 10^(-SNR/10) over all of FS
        spec_noise.set_ydata([-p["snr"] - 10 * np.log10(FS / 1e6)] * 2)

        conf_txt.set_text(f"{final:.2f}")
        conf_txt.set_color(CONF_CMAP(final))
        feat_txt.set_text(f"Periodicity  {periodic:.2f}\nBandwidth    {bandwidth:.2f}\n"
                          f"Escarpment   {escarp:.2f}")
        status.set_text("")
        fig.canvas.draw_idle()

    # Knobs need no callbacks: every frame reads their current values
    sliders = {}
    for i, (key, (label, lo, hi, init, _)) in enumerate(KNOBS.items()):
        col, row = divmod(i, 4)                   # two knob columns under the plots, left of the panel
        ax = fig.add_axes([0.13 + 0.33 * col, 0.19 - 0.05 * row, 0.18, 0.03])  # below the drone menu
        sliders[key] = Slider(ax, label, lo, hi, valinit=init)

    # Frame clock; frames slower than FRAME_MS just run back to back
    timer = fig.canvas.new_timer(interval=FRAME_MS)
    timer.add_callback(step)
    live = True

    def on_key(e):
        """Space freezes / resumes the stream (a still frame for the video)."""
        nonlocal live
        if e.key != " ":
            return
        live = not live
        timer.start() if live else timer.stop()
        status.set_text("" if live else "■ PAUSED — space to resume")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)  # holds on_key, and through it the timer
    step()
    timer.start()
    return fig, sliders, step


if __name__ == "__main__":
    plt.switch_backend("QtAgg")
    fig, sliders, _ = build()
    menu = add_preset_menu(fig, sliders, load_presets())  # Qt widget: after the switch to QtAgg
    plt.show()
