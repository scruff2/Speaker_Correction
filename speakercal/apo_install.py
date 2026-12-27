"""Put a session's corrections into Equalizer APO, and tell whether they act on the speakers they were made for.

Installing writes one new folder in Equalizer APO's config folder and then
changes one line of config.txt, in that order, so a failure on the way leaves
everything as it was. No correction that is there already is written over.
The files are those of `apo.py`, the line is handled by `apo_live.py`.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .apo import device_pattern, export_apo, graphic_eq_line, headroom_db, safe_name
from .apo_live import ABSENT, OFF, ON, LiveState, _acts_together, available, average_loudness_change_db, for_device, read_all, set_state, use
from .correct import Correction
from .setup_state import nice, plain

BEFORE = "config_before.txt"  # in the new folder: config.txt as it was
_APO_CLASSES = ("eacd2258-fcac-4ff4-b36d-419e924a6d79", "ec1cc9ce-faed-4822-828a-82a81a6f018f")
_RENDER = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render"


@dataclass(frozen=True)
class Plan:
    stem: str  # the new folder's name
    device: str  # its Device line
    replaces: tuple  # LiveState of each correction that will no longer be brought in
    louder_db: float  # by how much the sound will be louder than now, on average. Negative: quieter


@dataclass(frozen=True)
class Now:
    """How things stand for the speakers a session is about."""

    device: str  # as Windows lists them
    folder: Path | None  # Equalizer APO's config folder
    live: LiveState | None = None  # the correction brought in for them
    mine: bool = False  # and it is this session's
    attached: bool | None = None  # whether Equalizer APO is attached to them. None: cannot be told
    playing: str = ""  # what Windows plays to just now

    @property
    def on(self) -> bool:
        return self.live is not None and self.live.state == ON


def plan(config_dir: Path, output_name: str, left: Correction, right: Correction, today: date | None = None) -> Plan:
    """What installing for this playback device will do. Changes nothing."""
    device = device_pattern(output_name)
    if not device:
        raise ValueError("it is not known which speakers this session was measured on")
    base = safe_name(f"{nice(output_name)}_{today or date.today()}")
    stem, k = base, 1
    while (Path(config_dir) / stem).exists():
        k += 1
        stem = f"{base}_{k}"
    replaces = tuple(st for st in read_all(config_dir) if st.state != OFF and _acts_together(st.device, device))
    new = average_loudness_change_db("\n".join((graphic_eq_line(left), graphic_eq_line(right)))) - headroom_db(left, right)
    return Plan(stem, device, replaces, new - sum(st.bypass_db for st in replaces))  # bypassed or on, they are as loud


def in_words(p: Plan, device: str) -> str:
    """What installing will do, for the one who has to agree to it."""
    lines = [f"Equalizer APO's settings will be changed, for {nice(device)} only:", "", f"•  A new folder is added: {p.stem}"]
    for st in p.replaces:
        lines.append(f"•  {st.stem} is no longer used" + ("" if st.device else ", and it acted on every playback device") + ". Its folder stays, and you can go back to it.")
    n = round(p.louder_db)
    lines += ["•  The new correction is switched on.", "",
              "Whatever is playing changes at once, " + (f"and gets about {abs(n)} dB {'louder' if n > 0 else 'quieter'}." if n else "and stays about as loud.")]
    return "\n".join(lines)


def warnings(now: Now) -> list[str]:
    """Why switching the correction may do nothing, or not what is expected."""
    name = nice(now.device) if now.device else ""
    if now.folder is None:
        return ["Equalizer APO is not installed on this computer. It is a free program that corrects everything Windows plays; the manual tells how to set it up. "
                "Until then, Correct songs makes corrected copies."]
    out = []
    if now.device and now.attached is False:
        out.append(f"Equalizer APO is not attached to {name}, so nothing here has any effect on it. Open Equalizer APO's Device Selector, tick it, and restart the computer. "
                   "A Windows update can undo the tick.")
    if now.playing and now.device and plain(now.playing) != plain(now.device):
        out.append(f"Windows is playing to {nice(now.playing)}, not to {name}. Choose {name} as the output in Windows' sound settings.")
    if now.live is not None and now.live.other_active:
        n = now.live.other_active
        out.append(f"Equalizer APO's config.txt has {n} other active line{'s' if n > 1 else ''}, which act{'' if n > 1 else 's'} with the correction and without it.")
    return out


def pretend_folder(root: Path) -> Path:
    """A config folder for simulated sessions, among their own files. One for all of them, so that the next one finds the last."""
    folder = Path(root) / "equalizer_apo"
    if not folder.is_dir():
        folder.mkdir(parents=True)
        (folder / "config.txt").write_text("# A pretend Equalizer APO\n", encoding="ascii")
    return folder


def install(config_dir: Path, left: Correction, right: Correction, p: Plan) -> LiveState:
    """Write the correction, have config.txt bring it in instead of those in the plan, and switch it on."""
    config, folder = Path(config_dir) / "config.txt", Path(config_dir) / p.stem
    if not config.is_file():
        raise ValueError(f"there is no config.txt in {config_dir}")
    if folder.exists():
        raise ValueError(f"{folder} exists already")
    before = config.read_bytes()
    try:
        export_apo(left, right, config_dir, p.stem, p.device)
        (folder / BEFORE).write_bytes(before)
        if not holds(folder / f"{p.stem}.txt", left, right):
            raise ValueError("the files did not read back as written")
        use(config_dir, p.stem)
    except (OSError, ValueError):
        if config.read_bytes() == before:  # nothing points at the new folder
            shutil.rmtree(folder, ignore_errors=True)
        raise
    return set_state(config_dir, ON, p.stem)


def holds(main: Path, left: Correction, right: Correction) -> bool:
    """Whether an installed file is this very pair, by its curves. A name would not tell: a pair can be made again."""
    try:
        text = Path(main).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return [ln.strip() for ln in text.splitlines() if ln.strip().startswith("GraphicEQ:")] == [graphic_eq_line(left), graphic_eq_line(right)]


def look(config_dir: Path | None, device: str, pair: tuple | None, attached: bool | None, playing: str) -> Now:
    """`pair`: the session's two corrections, if it has them."""
    live = for_device(read_all(config_dir), device) if device else None
    mine = live is not None and pair is not None and holds(live.main_file, *pair)
    return Now(device, config_dir, live, mine, attached, playing)


def go_back(config_dir: Path, stem: str) -> LiveState:
    """Bring in another correction that is still in the config folder, and switch it on."""
    use(config_dir, stem)
    return set_state(config_dir, ON, stem)


def still_there(config_dir: Path | None, stem: str, device: str) -> bool:
    """Whether a correction can be gone back to: in the folder, for these speakers, and not the one in use."""
    return bool(stem) and any(st.stem == stem and st.state in (ABSENT, OFF) and _acts_together(st.device, device_pattern(device))
                              for st in available(config_dir))


def attached(output_name: str) -> bool | None:
    """Whether Equalizer APO is attached to a playback device, as its Device Selector leaves it in the registry.

    Without that a correction in config.txt does nothing, and nothing says so.
    A Windows update or a new driver can detach it. None: it cannot be told,
    for one because Windows does not know the device.
    """
    try:
        import winreg
    except ImportError:
        return None
    seen = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _RENDER, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as render:
            for k in range(winreg.QueryInfoKey(render)[0]):
                guid = winreg.EnumKey(render, k)
                props = _values(winreg, render, rf"{guid}\Properties")
                name = f"{props.get('{a45c254e-df1c-4efd-8020-67d146a850e0},2', '')} ({props.get('{b3f8fa53-0004-438e-9003-51a46e139bfc},6', '')})"
                if plain(name) == plain(output_name):
                    fx = " ".join(str(v).lower() for v in _values(winreg, render, rf"{guid}\FxProperties").values())
                    active = _values(winreg, render, guid).get("DeviceState", 0) & 0xF == 1
                    seen.append((active, any(c in fx for c in _APO_CLASSES)))
    except OSError:
        return None
    return max(seen)[1] if seen else None  # the one that is connected, if a device is listed more than once


def _values(winreg, root, path: str) -> dict:
    try:
        with winreg.OpenKey(root, path) as key:
            return {name: value for name, value, _ in (winreg.EnumValue(key, i) for i in range(winreg.QueryInfoKey(key)[1]))}
    except OSError:
        return {}
