"""Switch a correction that is installed in Equalizer APO on and off, for listening.

Equalizer APO reads `config.txt` in its config folder and reads it again
whenever it changes. A correction exported by `apo.py` is brought in by one
line there:

    Include: <name>\\<name>.txt

This module finds that line and rewrites it, and nothing else in the file:

* on      the line as above;
* bypass  the line points at `<name>_bypass.txt`, which holds no filter, only
          a level. The level is the correction's headroom plus the average
          change in loudness the correction makes, so that switching compares
          the sound and not the volume. A louder sound is easily taken for a
          better one;
* off     the line is commented out. Nothing of the correction is left, and
          the sound is louder by the headroom.

It does not install Equalizer APO or the correction; see `apo.py`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .apo import graphic_eq_gain

ON, BYPASS, OFF, ABSENT = "on", "bypass", "off", "absent"
MAIN_MARK = "# Speaker correction for Equalizer APO"
BYPASS_MARK = "# Speaker correction bypass for Equalizer APO"
_INCLUDE = re.compile(r"^(\s*)(#\s*)?Include:\s*(.+?)\s*$", re.IGNORECASE)


def find_config_dir() -> Path | None:
    """Equalizer APO's config folder, as its installer recorded it. None if it is not installed."""
    try:
        import winreg
    except ImportError:  # not Windows
        return None
    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EqualizerAPO", 0, winreg.KEY_READ | view) as key:
                path = Path(winreg.QueryValueEx(key, "ConfigPath")[0])
        except OSError:
            continue
        if path.is_dir():
            return path
    return None


@dataclass
class LiveState:
    config: Path  # config.txt
    state: str = ABSENT  # ON, BYPASS, OFF or ABSENT
    stem: str = ""  # the installed correction's name: the folder and the file in it
    line_no: int = -1  # which line of config.txt brings it in
    device: str = ""  # its Device line, if it has one
    headroom_db: float = 0.0  # its Preamp, a negative number
    loudness_db: float = 0.0  # average change in loudness the correction makes, both speakers
    left: str = ""
    right: str = ""
    other_active: int = 0  # other lines in config.txt that do something; they act in every state
    problem: str = ""  # why there is nothing to switch, when state is ABSENT

    @property
    def main_file(self) -> Path:
        return self.config.parent / self.stem / f"{self.stem}.txt"

    @property
    def bypass_file(self) -> Path:
        return self.config.parent / self.stem / f"{self.stem}_bypass.txt"

    @property
    def bypass_db(self) -> float:
        """The level the bypass plays at: as loud as the corrected sound."""
        return self.headroom_db + self.loudness_db


def _read_lines(path: Path) -> list[str]:
    """Lines with their line ends kept, so that the file can be written back unchanged around one line."""
    return path.read_bytes().decode("utf-8", errors="surrogateescape").splitlines(keepends=True)


def _first_line(path: Path) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.readline().strip()
    except OSError:
        return ""


def average_loudness_change_db(main_text: str) -> float:
    """How much louder the correction makes the sound on average, from the gain curves in its file.

    The power gain averaged with every octave from 20 Hz to 20 kHz counted
    equally, then over the two speakers. For the LRS+ pair it gave +0.7 dB
    where a song measured +0.3 dB (left) and +1.2 dB (right).
    """
    lines = [ln.strip() for ln in main_text.splitlines() if ln.strip().startswith("GraphicEQ:")]
    if not lines:
        return 0.0
    f = np.geomspace(20.0, 20000.0, 2000)
    power = [float(np.mean(10.0 ** (graphic_eq_gain(ln, f) / 10.0))) for ln in lines]
    return float(10.0 * np.log10(np.mean(power)))


def _describe_main(path: Path) -> dict:
    """What the Live window shows about an installed correction, read from its own file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {"device": "", "headroom_db": 0.0, "left": "", "right": "", "loudness_db": average_loudness_change_db(text)}
    for raw in text.splitlines():
        ln = raw.strip()
        low = ln.lower()
        if low.startswith("# left speaker:"):
            out["left"] = ln.split(":", 1)[1].split("[")[0].strip()
        elif low.startswith("# right speaker:"):
            out["right"] = ln.split(":", 1)[1].split("[")[0].strip()
        elif low.startswith("device:") and not out["device"] and ln.split(":", 1)[1].strip().lower() != "all":
            out["device"] = ln.split(":", 1)[1].strip()
        elif low.startswith("preamp:"):
            m = re.search(r"-?\d+(?:\.\d+)?", ln.split(":", 1)[1])
            if m and out["headroom_db"] == 0.0:
                out["headroom_db"] = float(m.group(0))
    return out


def read_state(config_dir: Path | None) -> LiveState:
    """Find the correction that config.txt brings in, and whether it is on, bypassed or off."""
    if config_dir is None:
        return LiveState(Path("config.txt"), problem="Equalizer APO is not installed on this computer.")
    config = Path(config_dir) / "config.txt"
    if not config.is_file():
        return LiveState(config, problem=f"There is no config.txt in {config_dir}.")
    lines = _read_lines(config)
    found = None
    for i, raw in enumerate(lines):
        m = _INCLUDE.match(raw.rstrip("\r\n"))
        if not m:
            continue
        target = Path(config_dir) / m.group(3).replace("\\", "/")
        mark = _first_line(target)
        if mark.startswith(BYPASS_MARK):
            stem = target.name[: -len("_bypass.txt")] if target.name.endswith("_bypass.txt") else target.stem
            kind = BYPASS
        elif mark.startswith(MAIN_MARK) and target.name == f"{target.parent.name}.txt":
            stem, kind = target.stem, ON
        else:
            continue
        commented = bool(m.group(2))
        # An active line wins over a commented one; otherwise the first one found.
        if found is None or (found[2] and not commented):
            found = (i, stem, commented, kind)
    if found is None:
        return LiveState(config, problem="config.txt does not include a correction exported by speakercal.")
    i, stem, commented, kind = found
    st = LiveState(config, OFF if commented else kind, stem, i)
    if not st.main_file.is_file():
        return LiveState(config, problem=f"{stem}\\{stem}.txt is missing from the config folder.")
    for k, v in _describe_main(st.main_file).items():
        setattr(st, k, v)
    st.other_active = sum(1 for j, raw in enumerate(lines)
                          if j != i and raw.strip() and not raw.lstrip().startswith("#"))
    return st


def bypass_text(st: LiveState) -> str:
    """The file the bypass state includes: the level of the corrected sound and no filter."""
    lines = [
        f"{BYPASS_MARK}: level only, no filter",
        f"# Written by speakercal for the Live correction switch. It belongs to {st.stem}.txt.",
        f"# Headroom of the correction {st.headroom_db:+.1f} dB, its average change in loudness {st.loudness_db:+.1f} dB:",
        "# with this level the uncorrected sound is as loud as the corrected sound.",
    ]
    if st.device:
        lines.append(f"Device: {st.device}")
    lines += ["Channel: all", f"Preamp: {st.bypass_db:.1f} dB"]
    if st.device:
        lines.append("Device: all")
    return "\n".join(lines) + "\n"


def set_state(config_dir: Path, state: str) -> LiveState:
    """Put the installed correction on, in bypass or off, by rewriting its one line in config.txt."""
    if state not in (ON, BYPASS, OFF):
        raise ValueError(f"unknown state {state!r}")
    st = read_state(config_dir)
    if st.state == ABSENT:
        raise ValueError(st.problem)
    if state == BYPASS:
        # Written every time, so that it always matches the correction now in the folder.
        st.bypass_file.write_text(bypass_text(st), encoding="ascii", errors="replace", newline="\r\n")
    target = f"{st.stem}\\{st.stem}_bypass.txt" if state == BYPASS else f"{st.stem}\\{st.stem}.txt"
    lines = _read_lines(st.config)
    old = lines[st.line_no]
    body = old.rstrip("\r\n")
    ending = old[len(body):] or "\r\n"
    indent = _INCLUDE.match(body).group(1)
    lines[st.line_no] = f"{indent}{'# ' if state == OFF else ''}Include: {target}{ending}"
    if lines[st.line_no] != old:
        st.config.write_bytes("".join(lines).encode("utf-8", errors="surrogateescape"))
    return read_state(config_dir)
