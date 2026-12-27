"""Guided session: the whole measurement of a pair of speakers, step by step, each step checked before the next.

    setup      what is connected and how it is set. No sound
    clock      the two clocks against each other, and whether the audio arrives intact
    close_*    the distortion test with the microphone close to one speaker, at three levels
    spot_1..5  at each place around the seat, a sweep from the left speaker and one from the right
    correct    the sweeps averaged into one correction for each speaker. No sound
    verify     both speakers plain and corrected, one after the other, with the microphone at a new place
    walls      which surfaces reflect most, worked out from the sweeps at the five places. No sound

The microphone moves once a step, never within one. A step gives an Outcome:
lines that say what was found, each passed, warned about or failed, and the
curves the report draws. The session keeps every outcome in one file as it
comes, so that it can be put down and taken up again on another day.

The sound goes through a rig: `Rig` is the real devices, `SimRig` a simulated
room with two panel speakers, for trying the session and for testing it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .average import SAME_SPOT_DB, average_captures
from .correct import Correction, log_grid, minimum_phase_fir, smoothed_response_db
from .decay import of_sweep as decay_of_sweep
from .distortion import BANDS, MAX_SWEEP_DBFS, DistortionModel, TestSpec, hardware_player, run_levels, save_recording
from .reflections import LEAST_PLACES, Speaker, early_level, find, merge
from .session import analyze, save_capture, schedule_params
from .signals import MarkerSpec, Schedule, build_sync_schedule, db_to_lin
from .spl import SplScale
from .sweep import SweepSpec, _build, analyze_sweep, build_sweep_schedule, load_sweep_capture, save_sweep_capture
from .target import FLAT, Target

FS = 48000
SIDES = ("Left", "Right")
N_SPOTS = 5
LEVEL_STEP_DB = 3.0
MAX_RAISE_DB = 15.0  # with the test at its limit that is still 5 dB below a song's peaks
CLOCK_MARKER_DBFS, CLOCK_TONE_DBFS = -20.0, -26.0  # no louder than a sweep may be
GOOD_SNR_DB, LOW_SNR_DB = 40.0, 25.0  # direct sound over noise, as in Sweep mode
LOW_EXPLAINED_PCT = 90.0  # as in Sweep mode. Of 24 real sweeps the sound ones had 97 % or more, two spoilt ones 80 and 85 %
PASS, WARN, FAIL, NOTE = "pass", "warn", "fail", "note"
RANK = {NOTE: 0, PASS: 0, WARN: 1, FAIL: 2}

# Where the microphone goes, in cm from the middle of the listener's head: right, forward, up. The
# heights differ so that a reflection's direction can be told in all three dimensions: with all five
# within 10 cm of one height, the walls were found a third as often in simulated rooms.
SPOTS = (((0, 0, 0), "at the seat, where the middle of your head is when you listen"),
         ((-30, 0, -15), "30 cm to the left of the first place and 15 cm lower"),
         ((30, 0, -15), "30 cm to the right of the first place and 15 cm lower"),
         ((0, 35, 15), "35 cm in front of the first place and 15 cm higher"),
         ((0, -20, 15), "20 cm behind the first place and 15 cm higher"))
VERIFY_AT = (15, 15, 5)


@dataclass
class Room:
    """What only a tape measure can tell, in cm. Left and right are from the middle line of the seat."""

    forward: float = 260.0  # from the middle of the head to the line through the speakers
    left: float = 120.0  # from the middle line to the middle of the left speaker
    right: float = 120.0
    low: float = 5.0  # the speakers' lower and upper ends above the floor. An LRS+ is about 122 cm tall
    high: float = 127.0
    ear: float = 105.0  # the first place above the floor

    def speaker(self, side: str) -> Speaker:
        return Speaker((-self.left if side == "Left" else self.right) / 100.0, self.forward / 100.0,
                       (self.low - self.ear) / 100.0, (self.high - self.ear) / 100.0)


SIM_ROOM = Room(260.0, 120.0, 120.0, 95.0, 115.0, 105.0)


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    do: str  # what the user does first
    sound: str = ""  # what will be heard; empty for a step without sound
    angle: int | None = None  # which of the microphone's calibration files holds, degrees
    seconds: float = 0.0  # about how long it plays


@dataclass
class Settings:
    """What the steps are done with. Taken from Sweep mode's controls when the session starts, and kept."""

    sweep: SweepSpec = field(default_factory=SweepSpec)
    band: tuple = (200.0, 8000.0)
    max_boost_db: float = 6.0
    target: Target = FLAT
    leave_dips: bool = False
    loudest_dbfs: float = -26.0  # of the distortion test
    # The test stops at -20 dBFS and songs peak near 0. To move the speaker as far as music does, the
    # volume control is turned up by this much for the test, and back afterwards.
    raise_db: float = 10.0

    def __post_init__(self):
        if not 0.0 <= self.raise_db <= MAX_RAISE_DB:
            raise ValueError(f"the volume can be raised by 0 to {MAX_RAISE_DB:.0f} dB for the distortion test")
        if self.loudest_dbfs > MAX_SWEEP_DBFS + 1e-9:
            raise ValueError(f"the distortion test cannot go above {MAX_SWEEP_DBFS:.0f} dBFS")

    def levels(self) -> list[TestSpec]:
        return [TestSpec(level_dbfs=self.loudest_dbfs - k * LEVEL_STEP_DB, lead_in_s=self.sweep.lead_in_s) for k in (2, 1, 0)]

    def to_dict(self) -> dict:
        return {**{k: getattr(self, k) for k in ("max_boost_db", "leave_dips", "loudest_dbfs", "raise_db")}, "band": list(self.band),
                "sweep": asdict(self.sweep),
                "target": asdict(self.target)}

    @staticmethod
    def from_dict(d: dict) -> "Settings":
        t = {k: tuple(v) if isinstance(v, list) else v for k, v in d["target"].items()}
        return Settings(SweepSpec(**d["sweep"]), tuple(d["band"]), d["max_boost_db"], Target(**t), d["leave_dips"], d["loudest_dbfs"], d["raise_db"])


def steps(s: Settings) -> list[Step]:
    sweep_s = s.sweep.dur + s.sweep.lead_in_s + 5.0
    level = f"{s.sweep.level_dbfs:.0f} dBFS"
    close_s = 4 * (s.levels()[0].dur + s.sweep.lead_in_s + 18.0)
    out = [
        Step("setup", "Equipment",
             "Connect everything, choose the devices on the front panel, and set the volume with Level check: "
             "the loudest you normally listen at. After this, change it only where a step says so."),
        Step("clock", "Clock check", "Put the microphone at the seat.",
             f"About 13 s of chirps and a steady tone from the left speaker, at {CLOCK_TONE_DBFS:.0f} dBFS.", 90, 14.0),
    ]
    raised = (f"Turn the volume up by {s.raise_db:.0f} dB from where you listen. ", f"Leave the volume turned up by {s.raise_db:.0f} dB. ") if s.raise_db else ("", "")
    for side, volume in zip(SIDES, raised):
        out.append(Step(f"close_{side.lower()}", f"Distortion, {side.lower()} speaker",
                        volume + f"Put the microphone about 30 cm in front of the middle of the {side.lower()} speaker, "
                        "pointed straight at it, on a stand or something heavy. Keep it out of anything that shakes.",
                        f"Bass sweeps and pairs of bass tones from the {side.lower()} speaker at "
                        f"{', '.join(f'{v.level_dbfs:.0f}' for v in s.levels())} dBFS, quietest first, then the loudest once more. "
                        f"About {close_s / 60:.0f} minutes.", 0, close_s))
    for k, (_, where) in enumerate(SPOTS):
        out.append(Step(f"spot_{k + 1}", f"Seat, place {k + 1} of {N_SPOTS}",
                        ("Turn the volume back down to where you listen. " if s.raise_db and k == 0 else "")
                        + f"Put the microphone {where}, pointing at the ceiling. Then move away from it.",
                        f"One sweep from the left speaker and one from the right, at {level}. About {2 * sweep_s:.0f} s.", 90, 2 * sweep_s))
    out += [
        Step("correct", "Corrections", "Nothing to set up. The sweeps are averaged into one correction for each speaker, "
             f"{s.band[0]:.0f} to {s.band[1]:.0f} Hz, target {s.target.title}."),
        Step("verify", "Before and after", "Put the microphone near the seat at a place you have not used, for example 15 cm to the right "
             "of the first and 15 cm forward, pointing at the ceiling. Then move away from it.",
             f"Four sweeps at {level}: left plain, left corrected, right plain, right corrected. About {4 * sweep_s:.0f} s.", 90, 4 * sweep_s),
        Step("walls", "Reflections", "Which walls reflect most, and where on them a panel would act. Nothing is played: this uses the sweeps "
             "from the seat. Measure these with a tape, to 2 or 3 cm:"),
    ]
    return out


@dataclass
class Outcome:
    lines: list  # of (PASS, WARN, FAIL or NOTE, text)
    data: dict = field(default_factory=dict)  # numbers and curves for the report; plain lists only

    @property
    def status(self) -> str:
        worst = max((RANK[k] for k, _ in self.lines), default=0)
        return (PASS, WARN, FAIL)[worst]


def _plain(v):
    """Numbers as JSON can keep them: rounded, and None for what was not measured."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4) if np.isfinite(v) else None
    return v if v is None else str(v)


# ------------------------------------------------------------------ the session
class Session:
    """One session: its settings, what it was measured with, and every step's outcome. All of it in `folder`."""

    def __init__(self, folder: Path, settings: Settings, simulated: bool = False, created: str = "", equipment: dict | None = None,
                 results: dict | None = None, room: Room | None = None, places: list | None = None):
        self.folder, self.settings, self.simulated = Path(folder), settings, simulated
        self.created = created or datetime.now().strftime("%Y-%m-%d %H:%M")
        self.equipment = equipment or {}
        self.results = results or {}
        self.room = room or (replace(SIM_ROOM) if simulated else Room())
        self.places = [tuple(p) for p in places] if places else [p for p, _ in SPOTS]  # as they were when it was measured
        # A simulated session keeps its recordings and corrections to itself.
        root = self.folder.parent.parent
        self.captures = self.folder if simulated else root / "captures"
        self.corrections = self.folder if simulated else root / "corrections"
        self.steps = steps(settings)

    # ---- keeping it
    @property
    def file(self) -> Path:
        return self.folder / "session.json"

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"created": self.created, "simulated": self.simulated, "settings": self.settings.to_dict(),
                           "room": asdict(self.room), "places": self.places, "equipment": self.equipment, "results": self.results}, indent=1)
        new = self.file.with_suffix(".new")
        new.write_text(text, encoding="utf-8")
        new.replace(self.file)  # an interrupted write leaves the old file

    @staticmethod
    def load(folder: Path) -> "Session":
        d = json.loads((Path(folder) / "session.json").read_text(encoding="utf-8"))
        return Session(folder, Settings.from_dict(d["settings"]), d["simulated"], d["created"], d["equipment"], d["results"],
                       Room(**d["room"]), d["places"])

    @staticmethod
    def new(root: Path, settings: Settings, simulated: bool = False) -> "Session":
        return Session(Path(root) / "sessions" / datetime.now().strftime("%Y%m%d_%H%M%S"), settings, simulated)

    # ---- its steps
    def step(self, key: str) -> Step:
        return next(s for s in self.steps if s.key == key)

    def status(self, key: str) -> str:
        """pass, warn, fail, skipped, old (something it rests on was done again) or an empty string."""
        r = self.results.get(key)
        return "" if r is None else "old" if r.get("old") else r["status"]

    def usable(self, key: str) -> bool:
        return self.status(key) in (PASS, WARN)

    def spots(self) -> list[str]:
        return [f"spot_{k + 1}" for k in range(N_SPOTS) if self.usable(f"spot_{k + 1}")]

    def record(self, key: str, out: Outcome) -> None:
        self.results[key] = {"status": out.status, "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
                             "lines": [list(v) for v in out.lines], "data": _plain(out.data)}
        self._age(key)
        if self.usable("setup"):  # until then there is nothing worth keeping
            self.save()

    def skip(self, key: str) -> None:
        if key not in self.results:
            self.results[key] = {"status": "skipped", "when": "", "lines": [], "data": {}}
            if self.usable("setup"):
                self.save()

    def _age(self, key: str) -> None:
        rests_on_it = ("correct", "verify", "walls") if key.startswith("spot_") else ("verify",) if key == "correct" else ()
        for other in rests_on_it:
            if other in self.results:
                self.results[other]["old"] = True

    def why_not(self, key: str) -> str:
        """What has to be done before this step can be. Empty if nothing."""
        if key != "setup" and not self.usable("setup"):
            return "Do the Equipment step first."
        if key == "correct" and len(self.spots()) < 2:
            return "At least two places at the seat have to be measured first."
        if key == "verify" and not self.usable("correct"):
            return "Make the corrections first."
        if key == "walls" and len(self.spots()) < LEAST_PLACES:
            return f"At least {LEAST_PLACES} places at the seat have to be measured first."
        return ""

    def data(self, key: str) -> dict:
        return self.results.get(key, {}).get("data", {}) if self.usable(key) else {}


def list_sessions(root: Path, simulated: bool = False) -> list[Path]:
    """Folders of the real sessions, or of the simulated ones, newest first."""
    out = []
    for p in sorted((Path(root) / "sessions").glob("*/session.json"), reverse=True):
        try:
            if json.loads(p.read_text(encoding="utf-8"))["simulated"] == simulated:
                out.append(p.parent)
        except (OSError, ValueError, KeyError):
            continue
    return out


# ---------------------------------------------------------------- what plays it
class Rig:
    """The real devices. `mic_info(angle)` gives a run's info on the microphone when it is used at that angle."""

    simulated = False

    def __init__(self, out_dev, in_dev, exclusive: bool, mic_info):
        self.out_dev, self.in_dev, self.exclusive, self.mic_info = out_dev, in_dev, exclusive, mic_info

    def player(self, side: str, angle: int, place):
        return hardware_player(self.out_dev, self.in_dev, FS, SIDES.index(side), self.exclusive, self.mic_info(angle))


def simulated_room(side: str, place, panels: float = 1.0) -> np.ndarray:
    """Impulse response from a speaker to a place at the seat: the speaker's own unevenness, reflections, and a tail."""
    g, x = log_grid(), 0.0
    s = 1.0 if side == "Left" else -1.0
    for hz, width, db in ((420.0, 0.5, 5.0), (1300.0, 0.4, -4.0 + s), (3600.0, 0.5, 4.0 - 0.5 * s)):
        x = x + db * np.exp(-0.5 * (np.log2(g / hz) / width) ** 2)
    speaker = minimum_phase_fir(g, x, FS)[:8192]
    at = np.array(place, dtype=np.float64) / 100.0
    room = np.zeros(int(0.7 * FS))

    def path(source):
        return float(np.linalg.norm(np.asarray(source, dtype=np.float64) - at))

    direct = path((-1.2 * s, 2.6, 0.0))
    # Itself, then its mirror images in the floor, the near side wall, the far one, the wall behind it, the one behind the seat and the ceiling.
    images = (((-1.2 * s, 2.6, 0.0), 1.0), ((-1.2 * s, 2.6, -2.1), 0.35), ((-4.4 * s, 2.6, 0.0), 0.3), ((6.8 * s, 2.6, 0.0), 0.3),
              ((-1.2 * s, 4.4, 0.0), 0.3), ((-1.2 * s, -5.0, 0.0), 0.3), ((-1.2 * s, 2.6, 2.8), 0.3))
    for k, (source, gain) in enumerate(images):
        gain *= panels if k else 1.0
        d = path(source)
        i = (d - direct) / 343.0 * FS
        k = int(i)
        room[k] += gain * direct / d * (1 - (i - k))
        room[k + 1] += gain * direct / d * (i - k)
    rng = np.random.default_rng(abs(hash((SIDES.index(side), *(int(round(10 * v)) for v in place)))) % 2**32)
    t = np.arange(len(room)) / FS
    room += 0.012 * rng.normal(size=len(room)) * 10.0 ** (-3.0 * t / (0.2 + 0.15 * panels)) * (t > 0.004)
    return np.convolve(speaker, room)[: len(room)]


class SimRig:
    """Two simulated panel speakers in a simulated room. No sound.

    `panels` is what absorbing panels leave of the reflections. The microphone is put `placing_cm` rms off
    in each direction, differently for each `seed`: nobody puts it back exactly."""

    simulated = True

    def __init__(self, panels: float = 1.0, placing_cm: float = 0.0, seed: int = 0):
        self.panels, self.placing_cm, self.seed = panels, placing_cm, seed

    def really_at(self, place) -> np.ndarray:
        rng = np.random.default_rng([self.seed, *(int(v) + 1000 for v in place)])  # the same for both speakers
        return np.asarray(place, dtype=np.float64) + rng.normal(0.0, 1.0, 3) * self.placing_cm

    def player(self, side: str, angle: int, place):
        from scipy.signal import fftconvolve

        from .sim import panel_speaker, simulate_chain

        def play(x):
            y = panel_speaker(x, FS) if place is None else 0.5 * fftconvolve(x, simulated_room(side, self.really_at(place), self.panels))[: len(x) + FS // 2]
            rec, _ = simulate_chain(y, FS, FS, ppm=60.0, channel=False, nonlinearity=0.0, noise_dbfs=-70.0 if place is None else -85.0)
            return rec, FS, {"source": "simulated room, +60.0 ppm", "channel": side}

        return play


# ------------------------------------------------------------------- the steps
def check_setup(now: dict) -> Outcome:
    """`now` as the window gathers it: out, in, exclusive, angles (of the calibration files), volume, scale, pilot, snr."""
    lines = []
    if now.get("simulated"):
        return Outcome([(NOTE, "Simulated session: nothing is played, and nothing it makes can be used on real speakers.")], now)
    lines.append((PASS, f"Output: {now['out']}") if now.get("out") else (FAIL, "No output device is chosen on the front panel."))
    if not now.get("in"):
        lines.append((FAIL, "No input device is chosen on the front panel."))
    elif "umik" not in now["in"].lower():
        lines.append((FAIL, f"The input is {now['in']}. The session needs the UMIK-1: a microphone without a calibration file would put its own errors into the corrections."))
    else:
        missing = [a for a in (0, 90) if a not in now["angles"]]
        lines.append((PASS, f"Microphone: {now['in']}, calibration files for 0 and 90 degrees") if not missing else
                     (FAIL, f"The microphone's calibration file for {' and '.join(map(str, missing))} degrees was not found in the Microphone folder."))
        v = now.get("volume")
        if v is None:
            lines.append((WARN, "The microphone's volume in Windows could not be read, so levels will not be shown in dB SPL."))
        elif v["muted"]:
            lines.append((FAIL, "The microphone is muted in Windows."))
        else:
            lines.append((NOTE, f"Microphone volume in Windows: {v['percent']:.0f} % ({v['level_db']:+.1f} dB). Leave it there."))
            s = now.get("scale")
            lines.append((PASS, "Loudness scale: measured") if s and s["measured"] else
                         (NOTE, "Loudness scale: worked out from Windows' setting, so dB SPL can be several dB off. "
                                "To measure it, open Level check, press START, then Measure the loudness scale."))
    if not now["exclusive"]:
        lines.append((WARN, "WASAPI exclusive is off: the sound goes through the Windows mixer, and through any correction installed in Equalizer APO."))
    else:
        lines.append((PASS, "Exclusive mode: no Equalizer APO, no Windows effects"))
    if not now["pilot"]:
        lines.append((WARN, "The timing pilot is off in Sweep mode. Without it a sample lost by the microphone spoils a sweep."))
    return Outcome(lines, now)


def equipment_changed(session: Session, now: dict) -> str:
    """Why a step cannot follow on the ones already done, or an empty string."""
    was = session.equipment
    for key, name in (("out", "the output device"), ("in", "the microphone"), ("exclusive", "WASAPI exclusive")):
        if was.get(key) != now.get(key):
            show = {True: "on", False: "off"}
            return (f"{name[0].upper() + name[1:]} is not what this session began with ({show.get(was.get(key), was.get(key))}). "
                    "Put it back, or start a new session.")
    return ""


def _volume_line(session: Session, info: dict) -> list:
    was, scale = (session.equipment.get("volume") or {}).get("level_db"), SplScale.from_info(info)
    if was is not None and scale is not None and scale.level_db is not None and abs(scale.level_db - was) > 0.3:
        return [(WARN, f"The microphone's volume in Windows is {scale.level_db:+.1f} dB. It was {was:+.1f} dB when the session began.")]
    return []


def run_clock(session: Session, rig, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    spec = MarkerSpec(level_dbfs=CLOCK_MARKER_DBFS)
    kw = dict(n_markers=12, interval=1.0, tone_hz=1000.0, tone_level_dbfs=CLOCK_TONE_DBFS)
    sched = build_sync_schedule(fs=FS, marker_spec=spec, **kw)
    # A speaker on Bluetooth plays nothing at first. The silence is taken off again before the analysis.
    lead = max(0.0, session.settings.sweep.lead_in_s - 0.5)
    say("Playing the clock check ...")
    rec, fs_rec, info = rig.player("Left", 90, SPOTS[0][0])(np.concatenate([np.zeros(int(lead * FS)), sched.samples]))
    rec = np.asarray(rec)[int(lead * fs_rec):]
    rep = analyze(sched, rec, fs_rec, info)
    s = rep.summary()
    saved = save_capture(session.captures, schedule_params(FS, spec=spec, **kw), rec, fs_rec, s, info)
    return Outcome(judge_clock(s, session.settings.sweep.pilot_hz > 0) + _volume_line(session, info),
                   {"drift_ppm": s["drift_ppm"], "resid_rms_us": s["resid_rms_us"], "capture": saved.name})


def judge_clock(s: dict, pilot: bool) -> list:
    lines = []
    if s["clipped"]:
        lines.append((FAIL, "The recording is clipped: turn the volume down."))
    found, total = s["markers_found"], s["markers_total"]
    lines.append((PASS, f"All {total} timing markers found") if found == total else
                 (FAIL if found < 0.75 * total else WARN, f"Only {found} of {total} timing markers were found: the sound is too quiet, or it was interrupted."))
    if s.get("integrity_ok") is False:
        lines.append((FAIL, "The audio did not arrive as it was sent. Try another USB port or cable, close other programs, and repeat."))
    breaks, sizes = s["discontinuities"], [abs(v) for v in s["discontinuity_samples"]]
    if not breaks:
        lines.append((PASS, "No samples lost"))
    elif max(sizes) <= 3.5 and pilot:
        lines.append((NOTE, f"{breaks} single samples lost by the microphone. The sweeps' timing pilot finds and repairs these."))
    else:
        lines.append((FAIL, f"Samples were lost at {breaks} places, up to {max(sizes):.0f} at a time: close other programs and repeat."))
    ppm = s["drift_ppm"]
    lines.append((PASS if abs(ppm) < 500 else WARN, f"The microphone's clock runs {abs(ppm):.1f} ppm {'fast' if ppm > 0 else 'slow'}. That is taken out of every run."))
    if s["resid_rms_us"] > 20.0:
        lines.append((WARN, f"The timing wanders by {s['resid_rms_us']:.0f} us rms, as over Bluetooth. The sweeps follow it with the pilot."))
    return lines


def _total(rep, after=None) -> float:
    """All the distortion that stands clear of the noise in `rep`, bands and pairs of tones together, dB; the same places in `after`."""
    use = after or rep
    parts = []
    for lo, hi in BANDS:
        sel = (rep.f >= lo) & (rep.f < hi)
        noise = rep.noise_db[sel]
        noise = float(np.median(noise[np.isfinite(noise)])) if np.any(np.isfinite(noise)) else np.inf
        parts += [use.band(lo, hi, n) for n in (2, 3) if rep.band(lo, hi, n) > noise + 6.0]
    parts += [p[2] for p in use.products_db]
    parts = [p for p in parts if np.isfinite(p)]
    return float(10.0 * np.log10(np.mean(10.0 ** (np.array(parts) / 10.0)))) if parts else float("nan")


def run_close(session: Session, rig, side: str, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    specs = session.settings.levels()
    by_level, last = iter(specs), [None]

    def keep(kind, rec, fs_rec, info):
        last[0] = next(by_level, last[0]) if kind == "plain" else last[0]
        save_recording(session.captures, f"{side.lower()}_{kind}", last[0], FS, rec, fs_rec, info)

    run = run_levels(rig.player(side, 0, None), FS, specs, side, say, keep, should_stop)
    if should_stop():
        raise ValueError("stopped by hand")
    lines, res = [], run.result
    if run.stopped:
        lines.append((WARN, run.stopped[0].upper() + run.stopped[1:] + "."))
    loud, corrected = run.plain[-1], res.corrected if res else None
    data = {"levels": [d.spec.level_dbfs for d in run.plain], "f": loud.f, "noise": loud.noise_db,
            "hd": {n: [d.hd_db[n] for d in run.plain] for n in (2, 3)},
            "after": {n: corrected.hd_db[n] for n in (2, 3)} if corrected else None,
            "spl": [d.tone_spl(60.0, 200.0) for d in run.plain], "spl_measured": bool(loud.scale and loud.scale.measured),
            "rows": [[r["what"], r["before"], r["after"]] for r in res.rows()] if res else [], "model": None}
    for n, name in ((2, "2nd"), (3, "3rd")):
        lines.append((NOTE, f"{name} harmonic at {loud.spec.level_dbfs:.0f} dBFS: {loud.band(40, 100, n):.0f} dB from 40 to 100 Hz, "
                            f"{loud.band(100, 500, n):.0f} dB from 100 to 500 Hz"))
    if corrected is None:
        lines.append((WARN, "No distortion correction: the model does not explain what was heard. There may be too little distortion to "
                            "measure at this level, or it comes from the microphone or the amplifier. The rest of the session does not need it."))
    else:
        before, after = _total(loud), _total(loud, corrected)
        data.update(total_before=before, total_after=after)
        if after < before - 1.0:
            path = session.folder / f"{side.lower()}_distortion.npz"
            _write_model(res.model, path)
            data["model"] = path.name
            lines.append((PASS, f"The correction, measured: distortion {before - after:.0f} dB lower ({before:.0f} dB before, {after:.0f} dB after)"))
        else:
            lines.append((WARN, f"The correction was tried and did not lower the distortion ({before:.0f} dB before, {after:.0f} dB after), so it is not kept."))
    return Outcome(lines + _volume_line(session, loud_info(res)), data)


def loud_info(res) -> dict:
    return res.model.info if res else {}


def _write_model(model: DistortionModel, path: Path) -> None:
    """Save a model under a name of our choosing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    made = model.save(path.parent)
    made.replace(path)
    model.path = str(path)


def _sweep(session: Session, play, name: str, say, correction: Correction | None = None):
    """One sweep, played, saved under `name` and analysed. Returns (report, file)."""
    s = session.settings
    sched = build = build_sweep_schedule(FS, s.sweep)
    trim = 0.0
    if correction is not None:
        build, trim = corrected_schedule(s.sweep, correction)
    rec, fs_rec, info = play(build.samples)
    if correction is not None:
        info = {**info, "played_correction": correction.name, "played_trim_db": trim}
    made = save_sweep_capture(session.captures, s.sweep, FS, rec, fs_rec, {}, info)
    path = made.replace(made.with_name(f"{made.stem}_{name}.npz"))  # two sweeps can end within the same second
    say("Analysing ...")
    return analyze_sweep(sched, s.sweep, rec, fs_rec, info, band=s.band), path


def corrected_schedule(spec: SweepSpec, correction: Correction) -> tuple[Schedule, float]:
    """A sweep's schedule with the sweep, and nothing else in it, put through a correction. Analysed against the
    plain sweep it gives the response with the correction in it. Also returns how much it was turned down to
    stay under the level limit, dB."""
    sched, sweep = _build(FS, spec)
    seg = next(v for v in sched.segments if v.kind == "music")
    span = slice(seg.start, seg.start + seg.length)
    rest = sched.samples.copy()
    rest[span] -= sweep
    limit = max(db_to_lin(MAX_SWEEP_DBFS), float(np.max(np.abs(sched.samples))))
    y, trim = correction.apply(sweep, FS), 0.0
    room = limit - float(np.max(np.abs(rest[span])))
    peak = float(np.max(np.abs(y)))
    if peak > room:
        trim = float(20.0 * np.log10(room / peak))
        y = y * (room / peak)
    out = rest
    out[span] += y
    return Schedule(FS, out, sched.marker, sched.marker_spec, sched.segments), trim


def _curve(rep, band) -> np.ndarray:
    """The response with the room, smoothed, its mean over the band at 0 dB."""
    grid, db = smoothed_response_db(rep.f, rep.h_room)
    inb = (grid >= band[0]) & (grid <= band[1])
    return np.where((grid >= 25.0) & (grid <= 18000.0), db - np.mean(db[inb]), np.nan)


def _apart(a, b, band) -> float:
    """How far two curves on the log grid are from each other in the band, dB rms."""
    g = log_grid()
    sel = (g >= band[0]) & (g <= band[1])
    d = np.asarray(a, dtype=np.float64)[sel] - np.asarray(b, dtype=np.float64)[sel]
    return float(np.sqrt(np.nanmean((d - np.nanmean(d)) ** 2)))


def judge_sweep(side: str, rep) -> list:
    lines = _judge_level(side, rep)
    if lines[0][0] != FAIL and rep.explained_pct < LOW_EXPLAINED_PCT:
        lines.append((WARN, f"{side}: only {rep.explained_pct:.0f} % of what was recorded is the sweep. Audio was lost, the speaker was overdriven, or something else made a sound. Repeat it."))
    return lines


def _judge_level(side: str, rep) -> list:
    scale = SplScale.from_info(rep.info)
    loud = f", {scale.text(rep.tone_dbfs())}" if scale else ""
    snr = rep.snr_db
    if rep.rec_peak >= 0.999:
        return [(FAIL, f"{side}: the recording is clipped. Turn the volume down.")]
    if snr < LOW_SNR_DB:
        return [(FAIL, f"{side}: only {snr:.0f} dB over the noise{loud}. Quieten the room or turn the volume up, and repeat.")]
    if snr < GOOD_SNR_DB:
        return [(WARN, f"{side}: {snr:.0f} dB over the noise{loud}. Usable; {GOOD_SNR_DB:.0f} dB is better.")]
    return [(PASS, f"{side}: {snr:.0f} dB over the noise{loud}")]


def run_spot(session: Session, rig, k: int, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    """Place number k (from 1): a sweep from each speaker."""
    band, key = session.settings.band, f"spot_{k}"
    lines, data = [], {}
    for side in SIDES:
        if should_stop():
            raise ValueError("stopped by hand")
        say(f"Playing the {side.lower()} speaker ...")
        rep, path = _sweep(session, rig.player(side, 90, SPOTS[k - 1][0]), f"{side.lower()}_{key}", say)
        lines += judge_sweep(side, rep)
        dec = decay_of_sweep(rep)
        level = 10.0 * np.log10(np.mean(np.abs(rep.h_room[(rep.f >= band[0]) & (rep.f <= band[1])]) ** 2))
        data[side] = {"capture": path.name, "curve": _curve(rep, band), "snr_db": rep.snr_db, "level_db": level,
                      "t_f": dec.f, "t20": dec.t20, "early_db": early_level(rep.ir_full, rep.i0, rep.fs)}
    others = [o for o in session.spots() if o != key]
    for side in SIDES:
        mine = data[side]
        same = [o for o in others if _apart(mine["curve"], _floats(session.data(o)[side]["curve"]), band) < SAME_SPOT_DB]
        if same:
            lines.append((WARN, f"{side}: the same response as at place {same[0][-1]}. Was the microphone moved?"))
        levels = [session.data(o)[side]["level_db"] for o in others]
        if levels and abs(mine["level_db"] - np.median(levels)) > 6.0:
            lines.append((WARN, f"{side}: {mine['level_db'] - np.median(levels):+.0f} dB from the other places. Was the volume changed?"))
    if _apart(data["Left"]["curve"], data["Right"]["curve"], band) < SAME_SPOT_DB:
        lines.append((WARN, "Left and right measure the same: both speakers may be playing both channels. Check the balance and the mono switch."))
    return Outcome(lines + _volume_line(session, rep.info), data)


def _floats(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=np.float64)


def run_correct(session: Session, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    """One averaged correction for each speaker, saved. Doing it again replaces the ones it made before."""
    s, spots = session.settings, session.spots()
    lines, data = [], {}
    made = {}
    for side in SIDES:
        paths = [session.captures / session.data(k)[side]["capture"] for k in spots]
        made[side] = average_captures(paths, s.band, lambda text, side=side: say(f"{side}: {text}"), max_boost_db=s.max_boost_db,
                                      target=s.target, leave_dips=s.leave_dips, label=f"{side}, seat, {len(spots)} places, {session.created[:10]}")
    stamp = session.folder.name
    session.corrections.mkdir(parents=True, exist_ok=True)
    for side, avg in made.items():
        c = avg.correction
        path = c.write(session.corrections / f"correction_{stamp}_{side.lower()}.npz")
        inb = (c.f >= s.band[0]) & (c.f <= s.band[1])
        mean = avg.db - np.mean(avg.db[inb])
        data[side] = {"file": path.name, "title": c.title, "before": avg.before, "after": avg.after, "fair": avg.fair, "average": mean,
                      "gain": c.gain_db, "distortion": None}
        lines.append((PASS if avg.fair < avg.before else WARN,
                      f"{side}: unevenness {avg.before:.1f} dB rms as it is, {avg.fair:.1f} dB expected at a place that was not measured"))
        lines += [(WARN, f"{side}: {w}.") for w in avg.warnings()]
        model = session.data(f"close_{side.lower()}").get("model")
        if model:
            m = DistortionModel.load(session.folder / model)
            m.label = f"{side}, {session.created[:10]}"
            to = session.corrections / f"distortion_{stamp}_{side.lower()}.npz"
            _write_model(m, to)
            data[side]["distortion"] = to.name
    if s.raise_db and any(d["distortion"] for d in data.values()):
        lines.append((NOTE, f"The distortion corrections were measured with the volume turned up. In Correct songs, set Volume against the test to {-s.raise_db:.0f} dB."))
    lines.append((NOTE, f"Saved, one for each speaker, from {len(spots)} places. Choose them in Correct songs."
                  if not session.simulated else "Simulated: kept in the session's own folder, not among the real corrections."))
    return Outcome(lines, data)


def run_verify(session: Session, rig, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    """Each speaker plain and corrected, with the microphone in one place for all four."""
    band = session.settings.band
    lines, data = [], {}
    for side in SIDES:
        d = session.data("correct")[side]
        c = Correction.load(session.corrections / d["file"])
        play = rig.player(side, 90, VERIFY_AT)
        got = {}
        for kind, corr in (("plain", None), ("corrected", c)):
            if should_stop():
                raise ValueError("stopped by hand")
            say(f"Playing the {side.lower()} speaker, {kind} ...")
            rep, _ = _sweep(session, play, f"{side.lower()}_{kind}", say, corr)
            lines += [v for v in judge_sweep(f"{side}, {kind}", rep) if v[0] != PASS]
            got[kind] = _curve(rep, band)
        before, after = (c.unevenness(np.nan_to_num(got[k])) for k in ("plain", "corrected"))
        data[side] = {"plain": got["plain"], "corrected": got["corrected"], "before": before, "after": after}
        ok = after < before - 0.2
        lines.append((PASS if ok else WARN, f"{side}, measured: unevenness {before:.1f} dB rms before, {after:.1f} dB rms after"
                                            + ("" if ok else ". The correction does not help here: repeat the places at the seat")))
    return Outcome(lines, data)


def run_walls(session: Session, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    """The surfaces behind the strongest reflections, from the sweeps at the seat."""
    s, room, found = session.settings, session.room, {}
    spots = session.spots()
    places = np.array([session.places[int(k[5:]) - 1] for k in spots]) / 100.0
    for side in SIDES:
        irs = []
        for k in spots:
            say(f"{side} speaker, place {k[5:]} ...")
            rep = load_sweep_capture(session.captures / session.data(k)[side]["capture"], band=s.band)
            irs.append((rep.ir_full, rep.i0, rep.fs))
        say(f"{side} speaker: looking for directions ...")
        found[side] = find(irs, places, room.speaker(side))
    surfaces, lines = merge(found), []
    for v in surfaces:
        levels = ", ".join(f"{r.level_db:.0f} dB from the {side.lower()} speaker" for side, r in v.sides.items())
        lines.append((PASS if v.agreed else NOTE, f"{v.name[0].upper() + v.name[1:]}, {v.distance:.2f} m from the seat: {levels}"
                      + ("" if v.agreed else ". Not confirmed: " + ("the two speakers put it at different distances" if len(v.sides) == 2 else "only one speaker shows it"))))
    if not surfaces:
        lines.append((WARN, "No surface stands out. Either the reflections are weak, or the microphone's places or the tape's figures are off by more than a few cm."))
    else:
        lines.append((NOTE, "Check the distances with the tape: where one is right, so is the reflection. The report shows where a panel would go."))
    if room.speaker("Left").tall:
        lines.append((NOTE, "The floor and the ceiling cannot be judged with speakers this tall."))
    return Outcome(lines, {"surfaces": [{"name": v.name, "distance": v.distance, "agreed": v.agreed, "sides": {k: r.to_dict() for k, r in v.sides.items()}}
                                        for v in surfaces],
                           "all": {side: [r.to_dict() for r in rs] for side, rs in found.items()}, "room": asdict(room)})


def run_step(session: Session, rig, key: str, say=lambda text: None, should_stop=lambda: False) -> Outcome:
    """Any step but setup, by its key."""
    why = session.why_not(key)
    if why:
        raise ValueError(why)
    if key == "clock":
        return run_clock(session, rig, say, should_stop)
    if key.startswith("close_"):
        return run_close(session, rig, key[6:].title(), say, should_stop)
    if key.startswith("spot_"):
        return run_spot(session, rig, int(key[5:]), say, should_stop)
    if key == "walls":
        return run_walls(session, say, should_stop)
    return run_correct(session, say, should_stop) if key == "correct" else run_verify(session, rig, say, should_stop)
