"""Export a left and a right correction for Equalizer APO, a system-wide equaliser for Windows.

Equalizer APO sits in the Windows audio engine and filters everything that is
played to a device in shared mode, so a correction loaded there applies to any
player and to streaming, with no corrected files. This module writes what it
needs; it does not install or configure Equalizer APO itself.

Two forms of the same correction are written:

* a stereo impulse response per sample rate (left channel = the left speaker's
  filter, right = the right's), for Equalizer APO's Convolution command. This
  is the very filter the corrected song files are made with.
* the gain curve of each speaker as a GraphicEQ line, which does not depend on
  the sample rate. The main configuration uses it at any rate for which no
  impulse response was written.

Format facts used here, from Equalizer APO's configuration reference:
Convolution needs a file at exactly the device's sample rate and assigns a
stereo file to the selected channels in order; GraphicEQ interpolates the
gains linearly on a logarithmic frequency scale and is flat outside its
points; `If: sampleRate == N` selects by the device's rate; Channel selects
the channels the following filters act on; a Device line limits what follows
to matching devices; Delay holds the selected channels back. Lines it does not understand are ignored without a
message, so the files are kept to plain ASCII.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .correct import Correction

RATES = (44100, 48000, 88200, 96000)
EQ_PER_OCTAVE = 24
EQ_LO, EQ_HI = 20.0, 20000.0
DELAY_MARK = "# It corrects timing as well as level, and delays the sound by"  # apo_live.py reads the figure after this


def safe_name(name: str) -> str:
    """A file name that cannot trip a configuration parser: letters, digits, dot, hyphen, underscore."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return s or "speakercal"


def device_pattern(display_name: str) -> str:
    """Words for a Device line, from a playback device's name as Windows lists it.

    Windows shows "Speakers (RR2160 MkII)"; Equalizer APO matches words against
    "RR2160 MkII Speakers". A leading "2- " that Windows adds to a second
    device of the same kind is not part of the name and is dropped.
    """
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", display_name.strip())
    if not m:
        return display_name.strip()
    inner = re.sub(r"^\d+-\s*", "", m.group(2).strip())
    return f"{inner} {m.group(1).strip()}".strip()


def graphic_eq_points(c: Correction, per_octave: int = EQ_PER_OCTAVE) -> tuple[np.ndarray, np.ndarray]:
    """Frequency and gain pairs that describe the correction to a graphic equaliser.

    Points are spaced evenly in octaves across the part of the range where the
    correction does anything, with one point of 0 dB on either side, so that
    the flat response Equalizer APO applies outside the points is 0 dB.
    """
    n = int(round(np.log2(EQ_HI / EQ_LO) * per_octave)) + 1
    f = EQ_LO * 2.0 ** (np.arange(n) / per_octave)
    g = c.gain_at(f)
    active = np.flatnonzero(np.abs(g) > 0.005)
    if len(active) == 0:
        return np.array([EQ_LO, EQ_HI]), np.zeros(2)
    a, b = max(active[0] - 1, 0), min(active[-1] + 1, n - 1)
    f, g = f[a : b + 1].copy(), g[a : b + 1].copy()
    g[0] = g[-1] = 0.0
    return f, g


def graphic_eq_line(c: Correction, per_octave: int = EQ_PER_OCTAVE) -> str:
    f, g = graphic_eq_points(c, per_octave)
    return "GraphicEQ: " + "; ".join(f"{fi:.1f} {gi:.2f}" for fi, gi in zip(f, g))


def parse_graphic_eq(line: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a GraphicEQ line back. Used to check what was written."""
    body = line.split(":", 1)[1]
    pairs = [p.split() for p in body.split(";") if p.strip()]
    return np.array([float(p[0]) for p in pairs]), np.array([float(p[1]) for p in pairs])


def graphic_eq_gain(line: str, freqs: np.ndarray) -> np.ndarray:
    """The gain a GraphicEQ line gives at each frequency, by Equalizer APO's stated rule."""
    f, g = parse_graphic_eq(line)
    return np.interp(np.log(np.maximum(freqs, 1e-3)), np.log(f), g, left=g[0], right=g[-1])


def headroom_db(left: Correction, right: Correction) -> float:
    """How far everything must be turned down so that the largest boost cannot overload: a whole half decibel."""
    boost = max(left.peak_gain_db, right.peak_gain_db, 0.0)
    return float(np.ceil(boost * 2.0 - 1e-9) / 2.0)


def impulse_pair(left: Correction, right: Correction, fs: int) -> np.ndarray:
    """The two correction filters at one sample rate, as the columns of a stereo impulse response.

    Filters that delay the sound by different amounts are lined up, by
    holding the quicker one back: a pair must not play one speaker late.
    """
    late = pair_delay_s(left, right)
    cols = [np.concatenate([np.zeros(int(round((late - c.delay_s) * fs))), c.fir(fs)]) for c in (left, right)]
    n = max(len(h) for h in cols)
    return np.stack([np.pad(h, (0, n - len(h))) for h in cols], axis=1).astype(np.float32)


def pair_delay_s(left: Correction, right: Correction) -> float:
    """How much later everything plays through the pair."""
    return max(left.delay_s, right.delay_s)


def _header(title: str, left: Correction, right: Correction) -> list[str]:
    return [
        f"# {title}",
        f"# Written by speakercal on {datetime.now().strftime('%Y-%m-%d %H:%M')}.",
        f"# Left speaker:  {left.title}  [{left.name}]",
        f"# Right speaker: {right.title}  [{right.name}]",
        "# Measured at one microphone position: measure again if the speakers or the seat move.",
        *([f"{DELAY_MARK} {1e3 * pair_delay_s(left, right):.0f} ms"] if pair_delay_s(left, right) > 0 else []),
        "#",
    ]


def config_text(stem: str, left: Correction, right: Correction, rates=RATES, device: str = "",
                preamp_db: float | None = None) -> str:
    """The main configuration: the exact filter at the listed sample rates, the graphic equaliser at any other."""
    pre = headroom_db(left, right) if preamp_db is None else abs(float(preamp_db))
    lines = _header("Speaker correction for Equalizer APO: exact filter", left, right)
    if device.strip():
        lines += ["# Only for this playback device. What follows is ignored on any other.", f"Device: {device.strip()}"]
    lines += [
        "# Headroom for the largest boost. Make it up with the amplifier's volume control.",
        f"Preamp: -{pre:.1f} dB",
    ]
    geq = ["Channel: L", graphic_eq_line(left), "Channel: R", graphic_eq_line(right)]
    if rates:
        # A stereo file on channels L R: its left channel filters L, its right channel filters R.
        lines.append("Channel: L R")
        for k, fs in enumerate(rates):
            lines += [f"{'If' if k == 0 else 'ElseIf'}: sampleRate == {int(fs)}", f"    Convolution: {stem}_{int(fs)}.wav"]
        lines += ["Else:", "    # Another sample rate: the same curves as a graphic equaliser."
                  + (" Level only, no timing." if pair_delay_s(left, right) > 0 else "")]
        lines += ["    " + ln for ln in geq]
        lines.append("EndIf:")
    else:
        lines += geq
    lines += ["Channel: all"]
    if device.strip():
        lines += ["# Whatever comes after this file in config.txt applies to every device again.", "Device: all"]
    return "\n".join(lines) + "\n"


def graphic_eq_text(left: Correction, right: Correction, device: str = "", preamp_db: float | None = None) -> str:
    """The alternative configuration: the graphic equaliser at every sample rate."""
    pre = headroom_db(left, right) if preamp_db is None else abs(float(preamp_db))
    lines = _header("Speaker correction for Equalizer APO: graphic equaliser at every sample rate", left, right)
    if device.strip():
        lines += [f"Device: {device.strip()}"]
    lines += [f"Preamp: -{pre:.1f} dB", "Channel: L", graphic_eq_line(left), "Channel: R", graphic_eq_line(right), "Channel: all"]
    if device.strip():
        lines += ["Device: all"]
    return "\n".join(lines) + "\n"


def _delay_note(left: Correction, right: Correction) -> str:
    ms = 1e3 * pair_delay_s(left, right)
    if ms <= 0:
        return "none"
    return (f"{ms:.0f} ms. This pair corrects timing as well as level, and has to wait for the late frequencies."
            + (" In films, lips will be ahead of the sound." if ms > 45 else ""))


def readme_text(stem: str, left: Correction, right: Correction, rates, device: str, preamp: float) -> str:
    rate_list = ", ".join(f"{fs / 1000:g} kHz" for fs in rates) or "none"
    return f"""Speaker correction for Equalizer APO
====================================

Left speaker:   {left.title}
Right speaker:  {right.title}
Device line:    {device.strip() or "none (applies to every device Equalizer APO is installed on)"}
Headroom:       -{preamp:.1f} dB
Delay:          {_delay_note(left, right)}
Exact filter at: {rate_list}; the graphic equaliser version at any other rate

What is in this folder
----------------------
{stem}.txt              the configuration to include: exact filter, chosen by sample rate
{stem}_graphic_eq.txt   the same curves as a graphic equaliser, at every sample rate
{stem}_<rate>.wav       the filter itself for one sample rate, left and right
README.txt              this file

To use it
---------
1. Install Equalizer APO. In its Device Selector (Configurator in older
   versions), tick the playback device the speakers are on, and restart when
   asked. The device must be connected and switched on to be listed.
2. Copy this whole folder into Equalizer APO's config folder, normally
   C:\\Program Files\\EqualizerAPO\\config
3. Open config.txt in that folder and add the line
       Include: {stem}\\{stem}.txt
   Put a # in front of any other line that does something, to switch it off.
   The exception: an Include line for another correction made this way stays,
   if both have a Device line and the devices are different. The change
   takes effect as soon as the file is saved.
4. Play something. To hear the difference, open Tools > Live correction in
   speakercal: its button switches the correction in and out while music
   plays. By hand: put a # in front of the Include line, save, then take it
   out again.

To check it by measurement
--------------------------
speakercal normally plays in exclusive mode, which goes around Equalizer APO,
so an ordinary run still measures the speaker as it is. Untick "WASAPI
exclusive" and run a sweep or a music run: that goes through Equalizer APO
and measures the corrected result. Flatness in band should drop to about what
the correction predicted.

Do not design a new correction from such a run: it would be a correction on
top of a correction. And with Equalizer APO active, play the original songs,
not the corrected copies, or the correction is applied twice.

Things that switch the correction off without a message
-------------------------------------------------------
- A player that uses exclusive mode (or ASIO) goes around Equalizer APO.
- The device line not matching: it must be words from the device's name as
  Windows shows it. Equalizer APO's Configurator can write the line for you.
- A mistyped line in config.txt is ignored silently.

When to replace it
------------------
The correction belongs to this pair of speakers, this room and this seat.
After moving any of them, measure again in speakercal, export again, and
copy the new folder over the old one.
"""


def export_apo(left: Correction, right: Correction, out_dir: Path, name: str, device: str = "", rates=RATES,
               preamp_db: float | None = None) -> dict:
    """Write the folder Equalizer APO needs. Returns what was written.

    The folder is <out_dir>/<safe name>; anything in it with the same name is
    replaced. Nothing outside it is touched.
    """
    stem = safe_name(name)
    folder = Path(out_dir) / stem
    folder.mkdir(parents=True, exist_ok=True)
    rates = tuple(int(r) for r in rates)
    pre = headroom_db(left, right) if preamp_db is None else abs(float(preamp_db))
    files = []
    for fs in rates:
        p = folder / f"{stem}_{fs}.wav"
        wavfile.write(str(p), fs, impulse_pair(left, right, fs))
        files.append(p)
    main = folder / f"{stem}.txt"
    main.write_text(config_text(stem, left, right, rates, device, pre), encoding="ascii", errors="replace", newline="\r\n")
    geq = folder / f"{stem}_graphic_eq.txt"
    geq.write_text(graphic_eq_text(left, right, device, pre), encoding="ascii", errors="replace", newline="\r\n")
    readme = folder / "README.txt"
    readme.write_text(readme_text(stem, left, right, rates, device, pre), encoding="ascii", errors="replace", newline="\r\n")
    return {"folder": folder, "stem": stem, "config": main, "graphic_eq": geq, "readme": readme, "impulses": files,
            "preamp_db": -pre, "delay_ms": 1e3 * pair_delay_s(left, right), "rates": rates, "device": device.strip(), "include": f"Include: {stem}\\{stem}.txt"}
