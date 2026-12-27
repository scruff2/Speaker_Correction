"""The program for an AI assistant: every job as a command, every answer as JSON.

    python -m speakercal.ai status            how things stand, and what comes next
    python -m speakercal.ai step clock --sim  one step of a simulated session: no sound
    python -m speakercal.ai guide             the rules, the commands and what the figures mean

It works on the same sessions, through the same functions and with the same
limits as the window. Exactly one JSON object is printed on stdout; progress
goes to stderr. Whatever makes a sound, or changes what Windows plays, is
refused until --user-agreed says that the user has said yes to it. One yes
covers a whole session: `run` then does everything that needs no hands, and
stops only where the microphone has to be moved.
AGENTS.md in the project's folder is the introduction to read first.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import apo_install, apo_live, batch, guided, journey, mic_volume, single, ui_common
from .correct import Correction, log_grid
from .guided import FAIL, SIDES, Session, Settings
from .setup_state import find, judge, plain
from .sweep import SweepSpec

ROOT = Path(__file__).resolve().parent.parent
SIM_ROOT = Path(tempfile.gettempdir()) / "speakercal_ai_simulated"
STOP_FILE = Path(tempfile.gettempdir()) / "speakercal_ai_stop"
SIM_DEVICE = "Speakers (Simulated speakers)"
DONE, WRONG, ASK = 0, 2, 3  # exit codes
THIRDS = (31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000)
RUN = ".venv/Scripts/python.exe -m speakercal.ai"  # from the project's folder; PowerShell and Git Bash both take it

TAPE = ["from the seat forward to the line through the speakers", "from the seat's middle line to the left speaker", "the same to the right speaker",
        "lower end of the speakers above the floor", "upper end", "microphone's first place above the floor"]
YES_HOLDS = timedelta(hours=4)  # a session takes one. Another day, or another evening, is asked about again
PLACE = {"clock": "spot_1"}  # the microphone is where it is for that step
_keeping = threading.Lock()  # held while something is written, so that a stop cannot come in the middle

RULES = [
    "Trouble the user as little as possible. Ask once, at the start, with what `run` gives you to ask; that yes covers every sound of the session, the installing and the report, for four hours. "
    "After it, only say where the microphone goes, wait for `ready`, and run on. Decide the rest yourself and tell the result at the end.",
    "Never play without that yes: the sound comes from the user's real speakers, and other people may be in the house. Pass --user-agreed only when the user has said yes, "
    "or has asked for the very thing, such as `switch the correction off`.",
    "If the user says stop, run `stop` at once: the sound ends within a second, and the yes is used up.",
    "Only the user can move the microphone, turn the volume control, plug things in and listen. Never say that the microphone is in place (--at) before the user has.",
    "Never raise a level to get a better result unless the user asks for it. The limits that protect the speakers are in the program and cannot be passed.",
    "Anything can be tried with --sim: simulated speakers in a simulated room, a pretend Equalizer APO, no sound, nothing real changed. Never report simulated figures as the user's.",
    "Report warnings and failures as they are. A figure marked expected is a calculation; only the verify step measures what the correction did.",
    "The correction is for the tone and bass of the speakers. Room echo is for sound-absorbing panels; do not offer to correct it.",
]
FIGURES = {
    "status of a step": "pass, warn (usable, read why), fail (do it again), skipped, old (something it rests on was measured again: do it again), empty (not done)",
    "before, after": "unevenness: how far the response strays from the target within the corrected band, dB rms. Lower is better. About 1 dB is very even, 3 dB is usual in a room",
    "expected_where_measured, expected_elsewhere": "in the step correct: the unevenness calculated for the places that were measured, and for one that was not. The second is the honest forecast; "
                                                   "verify measures it",
    "settings.band": "what the correction acts on, Hz. By default 200 to 8000, so the bass below 200 Hz is not corrected; `new --band` changes it",
    "dBFS": "level of the signal in the computer. 0 is the largest there is; measurements stay at or below -20",
    "dB SPL": "loudness in the air. Only given when the microphone's scale is known",
    "snr_db": "direct sound over noise. 40 dB or more is good, under 25 is not usable",
    "distortion, hd2, hd3": "dB relative to the tone. -40 dB is 1 %. Lower is better",
    "explained_pct": "how much of the recording follows from what was played. 97 or more is sound, under 90 is spoilt",
    "timing_steps": "places where the microphone lost or repeated samples. Harmless when timing_steps_unresolved is 0: they were repaired",
    "pilot_...": "the quiet steady tone those are found with. arrival_...: how the sound's arrival wandered, large over Bluetooth and taken out with the pilot",
    "flatness_db": "unevenness of the speaker alone, without the room, dB rms", "gate_ms": "how much of the sound counts as the speaker alone; valid_from_hz: from where on that can be judged",
    "attached_to_these_speakers": "whether Equalizer APO acts on them. null: it cannot be told, for one because no speakers were chosen",
    "drift_ppm": "how much faster the microphone's clock runs than the player's. Taken out of every run; up to a few hundred is harmless",
    "T20": "time the room takes to fall silent, s. No correction changes it",
    "curves": "dB at third-octave frequencies in Hz, with the room, smoothed over 1/6 octave, the average over the corrected band at 0",
}


class Refused(Exception):
    """An answer that is not a result: what is wrong, and what to do about it."""

    def __init__(self, code: str, message: str, fix: str = "", exit_code: int = WRONG, **more):
        super().__init__(message)
        self.code, self.message, self.fix, self.exit_code, self.more = code, message, fix, exit_code, more


def ask(what: str, command: str, more: str = "") -> Refused:
    return Refused("needs_user_yes", "The user has to agree to this first.", ("Tell the user what `ask_the_user` says and wait for the answer. After a yes run `then_run`. " + more).strip(),
                   ASK, ask_the_user=what, then_run=command)


# ------------------------------------------------------------------- what is there
def root(sim: bool) -> Path:
    return SIM_ROOT if sim else ROOT


def settings_file(sim: bool) -> Path:
    """What the window remembers. Simulated sessions have their own."""
    return SIM_ROOT / "settings.json" if sim else ui_common.SETTINGS


def remembered(sim: bool, key: str) -> dict:
    v = batch.load_settings(settings_file(sim)).get(key)
    return v if isinstance(v, dict) else {}


def remember(sim: bool, key: str, value) -> None:
    f = settings_file(sim)
    batch.save_settings(f, {**batch.load_settings(f), key: value})


def the_session(args, must: bool = True) -> Session | None:
    """The one named, else the newest."""
    folders = guided.list_sessions(root(args.sim), args.sim)
    if args.session:
        folders = [p for p in folders if p.name == args.session]
        if not folders:
            raise Refused("no_such_session", f"There is no {'simulated ' if args.sim else ''}session {args.session}.", f"`{RUN} sessions` lists them.")
    if folders:
        return Session.load(folders[0])
    if must:
        raise Refused("no_session", f"There is no {'simulated ' if args.sim else ''}session yet.", f"Begin one: `{RUN} new{' --sim' if args.sim else ''}`.")
    return None


def devices() -> list:
    from .audio_io import list_devices

    return list_devices()


def pick(devs: list, name: str, inputs: bool):
    """A device by the name it had, else by a part of its name."""
    fits = [d for d in devs if (d.max_in if inputs else d.max_out) > 0]
    k = find(name, [d.name for d in fits]) if name else None
    if k is None and name:
        k = next((i for i, d in enumerate(fits) if name.lower() in d.name.lower()), None)
    return None if k is None else fits[k]


def calibrations() -> dict:
    """The measurement microphone's files by angle, all of one microphone."""
    from .mic_cal import default_for_device, find_calibrations

    cals = find_calibrations()
    first = default_for_device("umik", cals)
    return {c.angle: c for c in reversed(cals) if first is not None and c.serial == first.serial}


def mic_info(in_name: str, cal, exclusive: bool) -> dict:
    from . import mic_cal, spl

    scale = spl.for_device(in_name, cal.sens_db if cal else None, exclusive, batch.load_settings(settings_file(False)))
    return {**({mic_cal.INFO_KEY: cal.to_info()} if cal else {}), **({spl.INFO_KEY: scale.to_info()} if scale else {})}


def gather(out, inp, exclusive: bool, settings: Settings) -> dict:
    """What check_setup wants to know of the real devices."""
    from . import spl

    cals = calibrations()
    volume = mic_volume.read_or_none(inp.name) if inp else None
    scale = spl.for_device(inp.name, cals[0].sens_db if 0 in cals else None, exclusive, batch.load_settings(settings_file(False))) if inp else None
    return {"out": out.name if out else "", "in": inp.name if inp else "", "exclusive": exclusive, "angles": sorted(cals),
            "volume": volume.to_info() if volume else None, "scale": scale.to_info() if scale else None, "pilot": settings.sweep.pilot_hz > 0}


def chosen(devs: list, s: Session | None) -> tuple:
    """The speakers and the microphone to measure with: the session's, else those last chosen. None for one that is missing."""
    e, r = s.equipment if s else {}, remembered(False, "setup")
    return (pick(devs, e.get("out") or r.get("out", ""), False), pick(devs, e.get("in") or r.get("in", "") or "umik", True), e.get("exclusive", r.get("exclusive", True)))


def agreed(s: Session | None) -> bool:
    """Whether the user's yes to this session still holds."""
    if s is None:
        return False
    try:
        return s.simulated or timedelta(0) <= datetime.now() - datetime.fromisoformat(s.equipment["agreed"]) < YES_HOLDS
    except (KeyError, TypeError, ValueError):
        return False


def pair_of(s: Session | None) -> tuple | None:
    if s is None or not s.usable("correct"):
        return None
    try:
        return tuple(Correction.load(s.corrections / s.data("correct")[side]["file"]) for side in SIDES)
    except (OSError, ValueError, KeyError):
        return None


def listening(s: Session | None, sim: bool) -> apo_install.Now:
    pair = pair_of(s)
    if sim:
        return apo_install.look(apo_install.pretend_folder(SIM_ROOT), SIM_DEVICE, pair, True, SIM_DEVICE)
    device = (s.equipment.get("out", "") if s and pair else "") or remembered(False, "setup").get("out", "")
    return apo_install.look(apo_live.find_config_dir(), device, pair, apo_install.attached(device) if device else None, mic_volume.playing_to())


# --------------------------------------------------------------- telling it shortly
def thirds(curve) -> dict:
    f, y = log_grid(), guided._floats(curve)
    ok = np.isfinite(y)
    return {f"{hz:g}": round(float(np.interp(np.log(hz), np.log(f[ok]), y[ok])), 1) for hz in THIRDS if ok.any() and f[ok][0] <= hz <= f[ok][-1]}


def short(v):
    """A result without its long curves: those on the usual grid become a table, others are only counted."""
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        if len(v) == len(log_grid()):
            return {"db_at_hz": thirds(v)}
        return f"{len(v)} values, shown with --full" if len(v) > 12 else [short(x) for x in v]
    return v


def without_curves(v):
    """For a whole session at a time."""
    if isinstance(v, dict):
        return {k: without_curves(x) for k, x in v.items() if not (isinstance(x, dict) and "db_at_hz" in x) and not (isinstance(x, str) and x.endswith("--full"))}
    return v


def findings(lines) -> list:
    return [{"kind": k, "text": t} for k, t in lines]


def tell_step(s: Session, key: str, full: bool = False) -> dict:
    st, r, v = s.step(key), s.results.get(key), journey.verdict(s, key)
    out = {"key": key, "title": st.title, "status": s.status(key)}
    if r is None:
        why = s.why_not(key)
        return {**out, **({"cannot_yet": why} if why else {}), "plays_sound": bool(st.sound)}
    return {**out, "headline": v.headline if v else "", "when": r["when"], "findings": findings(r["lines"]), "figures": figures(key, r["data"], full)}


def figures(key: str, data: dict, full: bool) -> dict:
    d = dict(data)
    if key == "correct":  # named here for what they are: calculated, not measured
        names = {"after": "expected_where_measured", "fair": "expected_elsewhere"}
        d = {side: {names.get(k, k): x for k, x in v.items()} for side, v in d.items()}
    if key == "walls" and not full:
        d.pop("all", None)  # every reflection, before the two speakers were compared
    if key == "setup":
        d.pop("panels", None)
    return d if full else short(d)


def tell_live(now: apo_install.Now) -> dict:
    return {"speakers": now.device, "equalizer_apo_folder": str(now.folder) if now.folder else None, "installed": now.live.stem if now.live else None,
            "heard": ("corrected" if now.on else "uncorrected" if now.live else "no correction installed"), "is_this_sessions_correction": now.mine,
            "attached_to_these_speakers": now.attached, "windows_plays_to": now.playing, "warnings": apo_install.warnings(now)}


def flags(args, *more) -> str:
    return " ".join((*(("--sim",) if args.sim else ()), *((f"--session {args.session}",) if args.session else ()), *more))


def hands(s: Session, key: str) -> str:
    """What the user does before a step. The clock check and the first place are measured in one go, so the first asks for what the second needs."""
    turn = "Turn the volume back down to where you listen. "
    if key == "clock" and s.status("spot_1") in ("", FAIL, "old"):
        return s.step("spot_1").do.removeprefix(turn)
    raised = any(s.status(f"close_{side.lower()}") not in ("", "skipped") for side in SIDES)
    return s.step(key).do if raised else s.step(key).do.removeprefix(turn)


def pending(s: Session) -> str:
    """The next step to do, or an empty string when the correction is made and checked."""
    made = s.status("correct") in (guided.PASS, guided.WARN)
    return ("" if made else journey.next_of(s, journey.MEASURE)) or journey.next_of(s, ("correct", "verify"))


def next_action(args, s: Session | None, items: list, now: apo_install.Now) -> dict:
    """The one thing to do next: who does it, what, and the command."""
    sim, extra = args.sim, flags(args)

    def do(who, what, command="", **more):
        return {"who": who, "what": what, **({"command": f"{RUN} {command} {extra}".strip()} if command else {}), **more}

    if not sim and (bad := [i for i in items if i.status == FAIL]):
        volume = [i.text for i in items if i.key == "volume" and i.status != guided.PASS]  # said now, so that the user can do it all at once
        return do("user", " ".join(i.text.replace("press Look again", "run status again") for i in bad)
                  + " The speakers are chosen in the window, on the Set up page, or named with `new --out`." + "".join(f" Before anything plays: {t}" for t in volume), "status")
    if s is None or not s.usable("setup"):
        return do("ai", "Begin a session. No sound." + ("" if sim else " Ask the user first whether these are the right speakers: " + next(i.value for i in items if i.key == "out")), "new")
    if key := pending(s):
        st, yes = s.step(key), agreed(s)
        what = f"{st.title}, and on from there until the microphone has to be moved." if not sim else "Everything that is left, in one go."
        return do("user, then ai" if st.sound and not sim else "ai", what, f"run --at {PLACE.get(key, key)}" if st.sound and not sim else "run", needs_user_yes=not yes,
                  **({"user_does_first": hands(s, key), "will_be_heard": st.sound, "seconds": round(st.seconds)} if st.sound and not sim else {}))
    more = [{"what": "Which walls reflect most. The user measures six distances with a tape first" if not sim else "Which walls reflect most.", "command": f"{RUN} step walls {extra}".strip()}] \
        if s.status("walls") in ("", FAIL, "old") and not s.why_not("walls") else []
    more.append({"what": "The before-and-after report, a page for the user.", "command": f"{RUN} report {extra}".strip()})
    if not now.mine:
        return do("ai", "Install the correction, so that everything Windows plays is corrected.", "listen install", needs_user_yes=not agreed(s), also_possible=more)
    return do("user", "Listen, with the correction and without it. `listen off` and `listen on` switch at the same loudness.", also_possible=more)


# --------------------------------------------------------------------- commands
def cmd_guide(args) -> dict:
    return {"about": "Measures a pair of loudspeakers with a USB measurement microphone, makes a correction for each, and puts it into Equalizer APO.",
            "order_of_work": ["status", "new", "run, again after each move of the microphone, until next says that the user can listen"],
            "steps_in_order": [*journey.MEASURE, "correct", "verify", "walls"],
            "rules": RULES, "commands": {name: text for name, (_, text) in COMMANDS.items()},
            "answers": {"ok": "true: `result` holds the answer. false: `error` holds code, message and fix", "exit codes": {"0": "done", "2": "refused or failed, see error", "3": "the user has to agree first"},
                        "next": "in the answers of status, new, run, step and listen: the one thing to do next, with who does it and the command",
                        "progress": "is printed on stderr; keep it apart from stdout, which holds the one JSON object"},
            "figures": FIGURES,
            "steps": [{"key": st.key, "title": st.title, "user_does_first": st.do, "will_be_heard": st.sound, "seconds": round(st.seconds),
                       **({"tape_measurements_cm": TAPE, "pass_them_with": "--room, in this order. A simulated session knows its own"} if st.key == "walls" else {})} for st in guided.steps(defaults())]}


def cmd_status(args) -> dict:
    s, sim = the_session(args, must=False), args.sim
    items, out = [], {"simulated": sim, "window_open": single.held(single.WINDOW), "measuring_now": single.held(single.AI)}
    if not sim:
        devs = devices()
        o, i, exclusive = chosen(devs, s)
        cals, volume = calibrations(), mic_volume.read_or_none(i.name) if i else None
        items = judge(o.name if o else "", i.name if i else "", cals[0].title if i and "umik" in i.name.lower() and 0 in cals else "", exclusive,
                      remembered(False, "setup"), bool(volume and volume.muted), remembered(False, "volume"))
        out["equipment"] = [{"what": v.title, "value": v.value, "status": v.status, "text": v.text} for v in items]
        out["connected"] = {"playback": [d.name for d in devs if d.max_out > 0], "recording": [d.name for d in devs if d.max_in > 0]}
    now = listening(s, sim)
    out["session"] = None if s is None else {"id": s.folder.name, "begun": s.created, "steps": {st.key: s.status(st.key) or "not done" for st in s.steps}}
    placed = remembered(sim, "placed")
    out["speaker_placement"] = journey.placed_text(placed) if placed else "not done. The user does it in the window, on the Place page: it is optional, and worth doing before measuring"
    out["listening"] = tell_live(now)
    return {"result": out, "next": next_action(args, s, items, now)}


def defaults(**sweep) -> Settings:
    """As the window starts with: the timing pilot on, and dips that reflections make left alone."""
    return Settings(sweep=SweepSpec(**{"pilot_hz": 12000.0, **sweep}), leave_dips=True)


def cmd_new(args) -> dict:
    st = defaults(dur=args.dur, level_dbfs=args.level, lead_in_s=args.lead_in)
    st = Settings(st.sweep, tuple(args.band), args.max_boost, leave_dips=not args.fill_dips, raise_db=args.raise_db)
    if args.sim:
        s = Session.new(SIM_ROOT, st, True)
        s.equipment = {"simulated": True, "panels": 1.0}
    else:
        only_one_writes()
        devs, r = devices(), remembered(False, "setup")
        want = args.out or r.get("out", "")
        if not want:
            raise Refused("no_speakers", "It is not known which device the user's speakers are on.", "Ask the user, then add --out with a part of its name.",
                          playback=[d.name for d in devs if d.max_out > 0])
        o, i = pick(devs, want, False), pick(devs, args.input or r.get("in", "") or "umik", True)
        if o is None:
            raise Refused("speakers_missing", f"{want} is not connected.", "Ask the user to switch it on, or to name another.", playback=[d.name for d in devs if d.max_out > 0])
        if i is None:
            raise Refused("microphone_missing", "The UMIK-1 is not connected.", "Ask the user to plug it into a USB port, then run `new` again.", recording=[d.name for d in devs if d.max_in > 0])
        s = Session.new(ROOT, st)
        s.equipment = gather(o, i, not args.shared, st)
    out = guided.check_setup(s.equipment)
    if out.status == FAIL:
        raise Refused("not_ready", " ".join(t for k, t in out.lines if k == FAIL), "Put this right, then run `new` again.", findings=findings(out.lines))
    while s.folder.exists():  # named by the second
        time.sleep(0.2)
        s = Session(Session.new(root(args.sim), st).folder, st, s.simulated, s.created, s.equipment)
    s.record("setup", out)
    leave_out(s, args.without)
    s.save()
    return after(args, s, {"session": s.folder.name, "step": tell_step(s, "setup")})


def after(args, s: Session, result: dict) -> dict:
    return {"result": result, "next": next_action(args, s, [], listening(s, args.sim))}


def only_one_writes() -> None:
    if single.held(single.WINDOW):
        raise Refused("window_open", "The program's window is open. It keeps its own copy of the session, and one of the two would be lost.",
                      "Ask the user to close it, or let the user do this step in the window.")


def cmd_step(args) -> dict:
    s, key = the_session(args), args.key
    st = s.step(key)
    if why := s.why_not(key):
        raise Refused("not_yet", why, f"`{RUN} status {flags(args)}` tells what comes next.")
    if key == "setup":
        raise Refused("not_a_step", "Equipment is checked by `new`.", f"Begin a new session: `{RUN} new`.")
    if args.skip:
        if not args.sim:
            only_one_writes()
        s.skip(key)
        return after(args, s, {"step": tell_step(s, key)})
    if key == "walls" and not args.sim and not args.room:
        raise Refused("needs_tape_measure", "The reflections need distances that only a tape measure can tell.", "Ask the user for these and pass them, in cm and in this order, with --room.",
                      room=TAPE)
    if args.room:
        s.room = guided.Room(*args.room)
    if s.simulated:
        rig = guided.SimRig(s.equipment.get("panels", 1.0), 1.0, int(s.folder.name.replace("_", "")))
        return perform(args, s, rig, key)
    only_one_writes()
    if st.sound and not (args.user_agreed or agreed(s)):
        raise ask(f"{hands(s, key)} What will be heard: {st.sound} Tell me when the microphone is in place, the volume is right and I may play it.",
                  f"{RUN} step {key} {flags(args, '--user-agreed')}")
    rig = real_rig(s) if st.sound else None
    with measuring():
        return perform(args, s, rig, key)


@contextlib.contextmanager
def measuring():
    """Nobody else measures meanwhile, and `stop` is heard."""
    handle, over = single.hold(single.AI), threading.Event()
    if handle is None:
        raise Refused("busy", "Another command is measuring.", "Wait for it, or run `stop`.")
    try:
        STOP_FILE.unlink(missing_ok=True)
        threading.Thread(target=watch_for_stop, args=(over,), daemon=True).start()
        yield
    finally:
        over.set()
        single.let_go(handle)


def cmd_run(args) -> dict:
    """All that can be done without the user's hands."""
    s = the_session(args)
    leave_out(s, args.without)
    sim, key = s.simulated, pending(s)
    if not sim:
        only_one_writes()
        if not agreed(s):
            if not args.user_agreed:
                raise ask(whole(s), f"{RUN} run {f'--at {PLACE.get(key, key)} ' if key and s.step(key).sound else ''}{flags(args, '--user-agreed', *(('--without', *args.without) if args.without else ()))}",
                          "Should the user want no distortion test, or nothing installed, add --without distortion, or --without install.")
            s.equipment["agreed"] = datetime.now().isoformat(timespec="seconds")
            s.save()
        if key and s.step(key).sound and args.at != PLACE.get(key, key):
            raise Refused("needs_microphone", f"The next step is {s.step(key).title}.", "Tell the user where the microphone goes, wait until it is there, then run `then_run`.", ASK,
                          tell_the_user=hands(s, key), then_run=f"{RUN} run --at {PLACE.get(key, key)} {flags(args)}".strip())
    rig, done, at, tried, extra = None, [], None, set(), {}
    with contextlib.nullcontext() if sim else measuring():
        while key := pending(s):
            place = PLACE.get(key, key) if s.step(key).sound else None
            if place and not sim:
                if at not in (None, place):
                    break  # the microphone has to move
                at = place
            if rig is None and place:
                rig = guided.SimRig(s.equipment.get("panels", 1.0), 1.0, int(s.folder.name.replace("_", ""))) if sim else real_rig(s)
            t = perform(args, s, rig, key)["result"]["step"]
            done.append({k: t[k] for k in ("key", "title", "status", "headline", "findings")})
            if s.status(key) == FAIL:
                if key in tried or "clipped" in str(t["findings"]):
                    break  # not a passing noise: the user has to know
                tried.add(key)
        if not pending(s):
            with _keeping:
                extra = finish(s, sim)
    return after(args, s, {"session": s.folder.name, "done": done, **extra})


def finish(s: Session, sim: bool) -> dict:
    """The correction put in, if it was measured to help both speakers, and the report."""
    from .report import write

    now, pair, checked = listening(s, sim), pair_of(s), s.data("verify")
    help_both = bool(checked) and all(journey.helps(checked[side]) for side in SIDES)
    if now.mine:
        said = "It was installed already."
    elif not s.equipment.get("install", True):
        said = "Not installed, as was asked. `listen install` does it."
    elif not help_both:
        said = "Not installed: the measurement does not show that it helps both speakers. Tell the user, and suggest measuring the places at the seat again."
    elif now.folder is None or pair is None or not now.device:
        said = "Not installed: " + " ".join(apo_install.warnings(now)[:1] or ["its files or the speakers' name are missing."])
    else:
        try:
            now = put_in(now, pair, sim)
            said = f"Installed as {now.live.stem} and on. `listen back` undoes it." if remembered(sim, "previous").get(plain(now.device)) else f"Installed as {now.live.stem} and on. `listen off` takes it out."
        except (OSError, ValueError) as err:
            said = f"Not installed: {err}"
    return {"correction": said, "summary": [{"what": w, "before": b, "after": a, "basis": "measured"} for w, b, a in summary(s)], "report": str(write(s)),
            "warnings": apo_install.warnings(listening(s, sim))}


def put_in(now: apo_install.Now, pair: tuple, sim: bool) -> apo_install.Now:
    p = apo_install.plan(now.folder, now.device, *pair)
    apo_install.install(now.folder, *pair, p)
    if p.replaces:
        remember(sim, "previous", {**remembered(sim, "previous"), plain(now.device): p.replaces[0].stem})
    return apo_install.look(now.folder, now.device, pair, now.attached, now.playing)


def whole(s: Session) -> str:
    """The one question that covers a session: what will be heard, what the user has to do, and what will be changed."""
    st, first = s.settings, pending(s)
    left = [k for k in (*(journey.MEASURE if not s.usable("correct") else ()), "verify") if s.status(k) in ("", FAIL, "old")]
    put = ("If the measurement shows that it helps, I put the correction into Equalizer APO, so that everything Windows plays through these speakers is corrected. That can be undone. "
           if s.equipment.get("install", True) else "")
    if not left:
        return put + "May I go ahead?"
    seconds = sum(s.step(k).seconds for k in left)
    places = [PLACE.get(k, k) for k in left]
    moves = sum(a != b for a, b in zip(places, ["", *places]))
    text = (f"I will measure the {s.equipment.get('out', '')}: chirps and sweeps at {st.sweep.level_dbfs:.0f} dBFS from each speaker in turn, about "
            f"{f'{seconds:.0f} seconds' if seconds < 90 else f'{seconds / 60:.0f} minutes'} of sound in all. You place the microphone {moves} time{'s' if moves > 1 else ''} "
            "and tell me each time when it is there; I do the rest. ")
    if any(k.startswith("close") for k in left):
        text += (f"The distortion test has it close to each speaker, with bass sweeps up to {st.loudest_dbfs:.0f} dBFS" + (f" and the volume turned up by {st.raise_db:.0f} dB" if st.raise_db else "")
                 + ". Without that test it is 3 placements less. ")
    text += f"The correction acts from {st.band[0]:.0f} to {st.band[1]:.0f} Hz. " + put
    if first and s.step(first).sound:
        text += f"To begin: set the volume to the loudest you normally listen at. {hands(s, first)} "
    return text + "Say stop at any time. May I go ahead, and is the microphone in place?"


def leave_out(s: Session, what) -> None:
    if "install" in what:
        s.equipment["install"] = False
    if "distortion" in what:
        for side in SIDES:
            s.skip(f"close_{side.lower()}")


def real_rig(s: Session):
    out, inp, exclusive = chosen(devices(), s)
    if why := guided.equipment_changed(s, {"out": out.name if out else "not connected", "in": inp.name if inp else "not connected", "exclusive": exclusive}):
        raise Refused("equipment_changed", why, "Ask the user to connect what the session began with, or begin a new one.")
    cals = calibrations()
    if missing := [a for a in (0, 90) if a not in cals]:
        raise Refused("no_calibration", f"The microphone's calibration file for {missing[0]} degrees was not found.", "It belongs in the Microphone folder.")
    infos = {a: mic_info(inp.name, cals[a], exclusive) for a in (0, 90)}
    return guided.Rig(out, inp, exclusive, infos.__getitem__)


def perform(args, s: Session, rig, key: str) -> dict:
    def say(text):
        print(text, file=sys.stderr, flush=True)

    try:
        out = guided.run_step(s, rig, key, say)
    except ValueError as err:
        raise Refused("step_failed", str(err), "Nothing was recorded for this step. Put right what the message says, and ask before playing again.") from err
    with _keeping:
        s.record(key, out)
    return after(args, s, {"session": s.folder.name, "step": tell_step(s, key, args.full)})


def watch_for_stop(over: threading.Event) -> None:
    """`stop`, from another process, ends this one: the only way that silences the speakers within a second, whatever is under way."""
    while not STOP_FILE.exists():
        if over.wait(0.1):
            return
    with _keeping:
        show({"ok": False, "command": "", "error": {"code": "stopped", "message": "Stopped on request. What was under way was not recorded; the steps before it were.",
                                                    "fix": "Ask the user before playing anything again."}}, sys.__stdout__)
        os._exit(WRONG)


def cmd_stop(args) -> dict:
    if not single.held(single.AI):
        return {"stopped": False, "text": "No command is measuring." + (" The window is open: the user can stop it there." if single.held(single.WINDOW) else "")}
    STOP_FILE.write_text("stop", encoding="ascii")
    t0 = time.monotonic()
    while single.held(single.AI) and time.monotonic() - t0 < 10.0:
        time.sleep(0.05)
    STOP_FILE.unlink(missing_ok=True)
    if single.held(single.AI):
        raise Refused("still_running", "It did not stop within 10 seconds.", "Tell the user to turn the volume down, and end the process.")
    for p in guided.list_sessions(ROOT)[:1]:  # and nothing plays again without another yes
        s = Session.load(p)
        if s.equipment.pop("agreed", None):
            s.save()
    return {"stopped": True, "text": "The sound has ended. `status` tells whether the step had been finished."}


def cmd_sessions(args) -> dict:
    out = []
    for p in guided.list_sessions(root(args.sim), args.sim):
        s = Session.load(p)
        out.append({"id": p.name, "begun": s.created, "speakers": s.equipment.get("out", ""), "places_at_the_seat": len(s.spots()),
                    "corrected": s.usable("correct"), "checked_by_measurement": s.usable("verify")})
    return {"sessions": out}


def cmd_session(args) -> dict:
    s = the_session(args)
    if args.step:
        return tell_step(s, args.step, args.full)
    steps = [tell_step(s, st.key, args.full) for st in s.steps]
    return {"id": s.folder.name, "begun": s.created, "simulated": s.simulated, "folder": str(s.folder), "equipment": s.equipment, "settings": s.settings.to_dict(),
            "summary": [{"what": w, "before": b, "after": a, "basis": "measured"} for w, b, a in summary(s)],
            "steps": steps if args.full else [{**t, **({"figures": without_curves(t["figures"])} if "figures" in t else {})} for t in steps]}


def summary(s: Session) -> list:
    from .report import summary_rows

    return summary_rows(s)


def cmd_report(args) -> dict:
    from .report import write

    s = the_session(args)
    return {"report": str(write(s)), "text": "A page for the user, to open in a browser. For the figures use `session`."}


def cmd_compare(args) -> dict:
    from . import panels

    s, folders = the_session(args), {p.name: p for p in guided.list_sessions(root(args.sim), args.sim)}
    if args.other not in folders:
        raise Refused("no_such_session", f"There is no session {args.other}.", f"`{RUN} sessions` lists them.")
    a, b = panels.order(s, Session.load(folders[args.other]))
    if why := panels.why_not(a, b):
        raise Refused("not_comparable", why)
    return {"earlier": a.folder.name, "later": b.folder.name, "warnings": panels.warnings(a, b), "text": panels.in_words(panels.compare(a, b)), "report": str(panels.write(a, b))}


def cmd_measurements(args) -> dict:
    files = sorted((ROOT / "captures").glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {"count": len(files), "newest": [{"file": f"captures/{p.name}", "kind": {"sync": "clock"}.get(k := p.name.split("_")[0], k),
                                              "made": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")} for p in files[:args.last]]}


def cmd_measurement(args) -> dict:
    path = args.file if args.file.is_file() else ROOT / args.file if (ROOT / args.file).is_file() else ROOT / "captures" / args.file
    if not path.is_file():
        raise Refused("no_such_file", f"{args.file} was not found.", f"`{RUN} measurements` lists them.")
    try:
        with np.load(path, allow_pickle=False) as z:
            if "rec" not in z.files:
                raise ValueError("it holds no recording")
            kind = str(z["kind"]) if "kind" in z.files else "clock"
            kept, info = json.loads(str(z["summary"])), json.loads(str(z["info"]))
    except (ValueError, KeyError, OSError) as err:
        raise Refused("not_a_measurement", f"{path.name} could not be read: {err}", f"`{RUN} measurements` lists the ones that can.") from err
    lines = []
    out = {"file": str(path), "kind": kind, "status": "", "findings": lines, "made_with": {k: v for k, v in info.items() if not isinstance(v, (dict, list))}, "summary": kept}
    if kind == "sweep":
        from .sweep import load_sweep_capture

        rep = load_sweep_capture(path, band=tuple(args.band))
        lines += guided.judge_sweep(str(info.get("channel", "Sweep")), rep)
        steps, unresolved = rep.timing_steps(), rep.pilot.unresolved if rep.pilot else 0
        if steps:
            lines.append((guided.WARN if unresolved else guided.NOTE, f"Samples were lost or repeated at {len(steps)} place{'s' if len(steps) > 1 else ''}. "
                          + (f"{unresolved} could not be repaired." if unresolved else "Found with the timing pilot and repaired: no harm done.")))
        out.update(summary=rep.summary(), response_db_at_hz=thirds(guided._curve(rep, tuple(args.band))))
    elif kind == "clock":
        lines += guided.judge_clock(kept, True)
    if lines:
        out["status"] = guided.Outcome(lines).status
        out["findings"] = findings(lines)
    else:
        out["findings"] = "No verdict on a music recording: see residual_db and coherence in the summary."
    return out


def cmd_listen(args) -> dict:
    s = the_session(args, must=args.do == "install")
    sim, now = args.sim, listening(s, args.sim)
    if args.do == "status":
        return tell_live(now)
    if now.folder is None:
        raise Refused("no_equalizer_apo", apo_install.warnings(now)[0], "The user installs it. The manual tells how.")
    again = f"{RUN} listen {args.do} {flags(args, '--user-agreed')}"
    try:
        if args.do == "install":
            pair = pair_of(s)
            if pair is None:
                raise Refused("no_correction", "This session has no correction to install.", f"`{RUN} status {flags(args)}` tells what comes next.")
            if now.mine:
                raise Refused("installed_already", f"It is installed, as {now.live.stem}.", "`listen on` and `listen off` switch it.")
            if not (args.user_agreed or agreed(s)):
                raise ask(apo_install.in_words(apo_install.plan(now.folder, now.device, *pair), now.device), again)
            put_in(now, pair, sim)
        else:
            if now.live is None:
                raise Refused("nothing_installed", "No correction is installed for these speakers.", "`listen install` puts this session's in.")
            back = remembered(sim, "previous").get(plain(now.device), "")
            if args.do == "back" and not apo_install.still_there(now.folder, back, now.device):
                raise Refused("nothing_before", "There is no earlier correction to go back to.")
            if not (sim or args.user_agreed or agreed(s)):
                raise ask({"on": f"What Windows plays through these speakers will be corrected, with {now.live.stem}.",
                           "off": "What Windows plays through these speakers will be uncorrected, at the same loudness.",
                           "back": f"{back} will be used instead of {now.live.stem}."}[args.do], again)
            if args.do == "back":
                apo_install.go_back(now.folder, back)
                remember(sim, "previous", {**remembered(sim, "previous"), plain(now.device): now.live.stem})
            else:
                apo_live.set_state(now.folder, apo_live.ON if args.do == "on" else apo_live.BYPASS, now.live.stem)
    except (OSError, ValueError) as err:
        raise Refused("not_changed", str(err), "`listen status` tells how things stand.") from err
    now = listening(s, sim)
    return {"result": tell_live(now), "next": next_action(args, s, [], now)}


COMMANDS = {
    "guide": (cmd_guide, "The rules, the order of work, the steps, and what the figures mean. Read it once."),
    "status": (cmd_status, "How things stand and the one thing to do next. No sound. Start here."),
    "new": (cmd_new, "Begin a session: checks the equipment. No sound."),
    "run": (cmd_run, "Do everything up to the next move of the microphone, and in the end the correction, its check, the installing and the report. One yes covers the session."),
    "step": (cmd_step, "One step alone, by its key, for example to do it again. --skip leaves one out."),
    "stop": (cmd_stop, "Silence a step that is playing, at once."),
    "sessions": (cmd_sessions, "Every session, newest first."),
    "session": (cmd_session, "One session: every step's findings and figures. --step KEY shows one step with its curves."),
    "report": (cmd_report, "Write the before-and-after report, a page for the user."),
    "compare": (cmd_compare, "What changed between two sessions, for example after panels were put up."),
    "listen": (cmd_listen, "status, install, on, off or back: the correction in Equalizer APO. All but status need the user's yes."),
    "measurements": (cmd_measurements, "The recordings that are kept, newest first."),
    "measurement": (cmd_measurement, "One recording, analysed: its quality, and for a sweep the response and the distortion."),
}


# ------------------------------------------------------------------- the frame
class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Refused("bad_command", message, f"`{RUN} guide` lists the commands; `{RUN} <command> --help` tells what one takes.")


def parser() -> Parser:
    p = Parser(prog="python -m speakercal.ai", description=__doc__.split("\n\n")[0] + " AGENTS.md is the introduction.")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=Parser)
    made = {}
    for name, (func, text) in COMMANDS.items():
        c = made[name] = sub.add_parser(name, help=text, description=text)
        c.set_defaults(func=func, sim=False, session="")
        if name not in ("guide", "stop", "measurements", "measurement"):
            c.add_argument("--sim", action="store_true", help="the simulated sessions: no sound, nothing real is changed")
        if name in ("status", "run", "step", "session", "report", "compare", "listen"):
            c.add_argument("--session", default="", help="which one (default: the newest)")
        if name in ("run", "step", "listen"):
            c.add_argument("--user-agreed", action="store_true", help="the user was told what this does and said yes")
        if name in ("run", "step", "session"):
            c.add_argument("--full", action="store_true", help="whole curves instead of third-octave tables")
    made["session"].add_argument("--step", default="", choices=["setup", *journey.MEASURE, *journey.CORRECT], help="only this step, with its curves as third-octave tables")
    for name in ("new", "run"):
        made[name].add_argument("--without", nargs="+", default=[], choices=("distortion", "install"),
                                help="distortion: three placements and a change of volume less. install: do not put the correction in when it is done")
    n = made["new"]
    n.add_argument("--out", default="", help="a part of the name of the speakers' device (default: the one last chosen in the window)")
    n.add_argument("--in", dest="input", default="", help="the same for the microphone (default: the UMIK-1)")
    n.add_argument("--level", type=float, default=-30.0, help="sweeps, dBFS. Not above -20")
    n.add_argument("--dur", type=float, default=8.0, help="length of a sweep, s")
    n.add_argument("--lead-in", type=float, default=0.5, help="silence before each measurement, s. About 10 for a Bluetooth speaker")
    n.add_argument("--band", type=float, nargs=2, default=[200.0, 8000.0], metavar=("LO", "HI"), help="what is corrected, Hz")
    n.add_argument("--max-boost", type=float, default=6.0, help="dB")
    n.add_argument("--raise-db", type=float, default=10.0, help="how much the user turns the volume up for the distortion test, 0 to 15 dB")
    n.add_argument("--fill-dips", action="store_true", help="also boost dips that reflections make")
    n.add_argument("--shared", action="store_true", help="through the Windows mixer, and so through Equalizer APO")
    made["run"].add_argument("--at", default="", choices=[k for k in (*journey.MEASURE, "verify") if k not in PLACE], help="where the user has said the microphone is now")
    made["step"].add_argument("key", choices=[*journey.MEASURE, *journey.CORRECT])
    made["step"].add_argument("--skip", action="store_true", help="leave it out")
    made["step"].add_argument("--room", type=float, nargs=6, metavar=("FORWARD", "LEFT", "RIGHT", "LOW", "HIGH", "EAR"), help="walls: the user's tape measurements, cm")
    made["compare"].add_argument("other", help="the other session")
    made["listen"].add_argument("do", choices=("status", "install", "on", "off", "back"))
    made["measurements"].add_argument("--last", type=int, default=20)
    made["measurement"].add_argument("file", type=Path)
    made["measurement"].add_argument("--band", type=float, nargs=2, default=[200.0, 8000.0], metavar=("LO", "HI"))
    return p


def show(answer: dict, stream) -> None:
    print(json.dumps(guided._plain(answer), indent=1), file=stream, flush=True)  # plain ASCII: safe in any console


def main(argv=None) -> int:
    real, code, name = sys.stdout, DONE, ""
    try:
        args = parser().parse_args(argv)
        name = args.cmd
        with contextlib.redirect_stdout(sys.stderr):  # nothing but the answer on stdout
            got = args.func(args)
        answer = {"ok": True, "command": name, **(got if "result" in got else {"result": got})}
    except Refused as r:
        code = r.exit_code
        answer = {"ok": False, "command": name, "error": {"code": r.code, "message": r.message, "fix": r.fix, **r.more}}
    except Exception as err:  # noqa: BLE001  an AI is helped more by this than by a traceback it cannot parse
        import traceback

        traceback.print_exc()
        code, answer = WRONG, {"ok": False, "command": name, "error": {"code": "unexpected", "message": f"{type(err).__name__}: {err}", "fix": "A fault in the program: the traceback is on stderr."}}
    show(answer, real)
    return code


if __name__ == "__main__":
    sys.exit(main())
