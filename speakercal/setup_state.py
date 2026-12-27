"""Whether what is connected is what should be measured with, said in a few words for the strip at the top of the window.

The devices last chosen by hand are remembered by name. One that is missing
is reported missing: nothing else is taken in its place, since a sweep from
the laptop's own speaker or microphone looks like any other sweep.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from .guided import FAIL, PASS, WARN

BUILT_IN_MIC = re.compile(r"microphone array|smart sound|realtek|internal mic", re.IGNORECASE)
BUILT_IN_OUT = re.compile(r"realtek|high definition audio", re.IGNORECASE)


@dataclass(frozen=True)
class Item:
    key: str  # out, mic, volume or mode
    title: str
    value: str
    status: str
    short: str  # one or two words for the strip
    text: str  # what it means and what to do, for the Set up page


def plain(name: str) -> str:
    """A device's name without the number Windows puts in when it was plugged into another port: '(2- UMIK-1)'."""
    return re.sub(r"\(\d+- ?", "(", name).strip().lower()


def nice(name: str) -> str:
    """The part of a device's name that tells it from others: 'Microphone (2- UMIK-1)' is 'UMIK-1'."""
    if BUILT_IN_MIC.search(name) and re.match(r"mic", name, re.IGNORECASE):
        return "laptop microphone"
    m = re.search(r"\((?:\d+- ?)?(.+)\)\s*$", name)
    return m.group(1).strip() if m else name


def find(name: str, names: list[str]) -> int | None:
    """Where `name` is in `names`: exactly, or but for the port's number."""
    if name in names:
        return names.index(name)
    return next((k for k, v in enumerate(names) if plain(v) == plain(name)), None)


def choose(names: list[str], remembered: str, wants: tuple = (), default: str = "") -> int:
    """The device to start with. -1, none, if the remembered one is missing."""
    if remembered:
        k = find(remembered, names)
        return -1 if k is None else k
    k = next((i for want in wants for i, v in enumerate(names) if want in v.lower()), None)
    if k is None and default:
        k = find(default, names)
    return k if k is not None else 0 if names else -1


def judge(out: str, mic: str, calibration: str, exclusive: bool, remembered: dict, muted: bool = False, volume: dict | None = None,
          now: datetime | None = None) -> list[Item]:
    """`calibration`: the title of the file in use, or empty. `volume`: what the last Level check found."""
    items = []
    was_out, was_mic = remembered.get("out", ""), remembered.get("in", "")
    if not out:
        items.append(Item("out", "Plays through", nice(was_out) or "none", FAIL, "not connected" if was_out else "choose one",
                          f"{nice(was_out)} is not connected. Switch it on and press Look again, or choose another." if was_out
                          else "Choose the device your speakers are connected to, for example a receiver."))
    elif plain(out) == plain(was_out):
        items.append(Item("out", "Plays through", nice(out), PASS, "ready", "The one you chose."))
    else:
        items.append(Item("out", "Plays through", nice(out), WARN, "not confirmed",
                          ("This is the laptop's own sound output. " if BUILT_IN_OUT.search(out) else "") + "Is this the device your speakers are connected to? If so, press Use these."))
    if not mic:
        items.append(Item("mic", "Microphone", nice(was_mic) or "none", FAIL, "not connected" if was_mic else "choose one",
                          f"{nice(was_mic)} is not connected. Plug it in and press Look again." if was_mic else "Plug in the UMIK-1 and press Look again."))
    elif "umik" not in mic.lower():
        own = BUILT_IN_MIC.search(mic)
        items.append(Item("mic", "Microphone", nice(mic), FAIL, "not for measuring" if own else "not calibrated",
                          ("This is the laptop's own microphone. " if own else "This is not the UMIK-1. ")
                          + "Its own errors would go into the corrections. Plug in the UMIK-1 and press Look again."))
    elif muted:
        items.append(Item("mic", "Microphone", nice(mic), FAIL, "muted", "The microphone is muted in Windows."))
    elif not calibration:
        items.append(Item("mic", "Microphone", nice(mic), WARN, "no calibration", "Its calibration file is not in use. Choose it under Calibration."))
    else:
        items.append(Item("mic", "Microphone", nice(mic), PASS, "calibrated", f"Calibration: {calibration}"))
    items.append(_volume(out, volume, now or datetime.now()))
    items.append(Item("mode", "Path", "exclusive", PASS, "direct", "Straight to the speakers: no Windows mixer and no Equalizer APO.") if exclusive else
                 Item("mode", "Path", "shared", WARN, "through Windows", "The sound goes through the Windows mixer, and through any correction in Equalizer APO."))
    return items


def _volume(out: str, v: dict | None, now: datetime) -> Item:
    def item(status, value, short, text):
        return Item("volume", "Volume", value, status, short, text)

    if not v or v.get("when", "")[:10] != now.strftime("%Y-%m-%d") or plain(v.get("out", "")) != plain(out):
        return item(WARN, "", "not set today", "Open Level check, press START with the volume low, and turn it up to the loudest you normally listen at.")
    at = v["when"][11:16]
    if v.get("kind") == "good":
        return item(PASS, v.get("loud", ""), f"set {at}", f"Set with Level check at {at}. Leave it there while you measure.")
    return item(WARN, v.get("loud", ""), "usable" if v.get("kind") == "warn" else "not right yet", f"Level check at {at}: {v.get('text', '')}")


def ready(items: list[Item]) -> bool:
    """Nothing wrong, and the speakers confirmed. The volume and the path are only pointed out."""
    return all(i.status == PASS or (i.status == WARN and i.key != "out") for i in items)
