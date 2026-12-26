"""Correcting several songs in one go: which files, which pair of corrections, and where the copies go.

Nothing here opens a window. The command line (`speakercal.cli export`) and the
front panel's "Correct songs" window both work through these functions, so the
two give the same files.
"""
from __future__ import annotations

import glob
import json
import wave
from dataclasses import dataclass
from pathlib import Path

from .correct import Correction, export_corrected_wav

ALREADY = "(corrected"  # a file with this in its name is a corrected copy, not a song to correct


def is_corrected_copy(path: Path) -> bool:
    return ALREADY in Path(path).stem.lower()


def find_songs(items) -> tuple[list[Path], list[Path]]:
    """The WAV files named by a list of files, folders and wildcards.

    Returns (songs, left out). Each song appears once, in the order given. A
    folder contributes the WAV files at its top level, sorted by name. A file
    that is already a corrected copy, going by its name, is left out, so that a
    folder can be given again without correcting anything twice; so is any
    file that is not a WAV.
    """
    songs: list[Path] = []
    left_out: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            hits = sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() == ".wav")
        elif any(ch in str(item) for ch in "*?"):
            hits = sorted(Path(q) for q in glob.glob(str(item)))
        else:
            hits = [p]
        for q in hits:
            if q.suffix.lower() != ".wav" or is_corrected_copy(q):
                if q not in left_out:
                    left_out.append(q)
            elif q not in songs:
                songs.append(q)
    return songs, left_out


def song_info(path: Path) -> dict | None:
    """Length and format from the file's header, or None if the header cannot be read this way.

    Only the header is read, so this is quick enough to do for every file as
    it is listed. Files it cannot read (some floating-point WAVs) may still be
    correctable; they are simply listed without a format.
    """
    try:
        with wave.open(str(path), "rb") as w:
            frames, rate, channels, bits = w.getnframes(), w.getframerate(), w.getnchannels(), 8 * w.getsampwidth()
    except Exception:
        return None
    if rate <= 0:
        return None
    return {"seconds": frames / rate, "sample_rate": rate, "channels": channels, "bits": bits}


def describe_format(info: dict | None) -> str:
    if info is None:
        return ""
    s = int(round(info["seconds"]))
    ch = {1: "mono", 2: "stereo"}.get(info["channels"], f"{info['channels']} channels")
    return f"{s // 60}:{s % 60:02d}, {info['sample_rate'] / 1000:g} kHz, {info['bits']} bit, {ch}"


def output_path(song: Path, out_dir: Path, suffix: str) -> Path:
    """Where a song's corrected copy goes: <name> (<suffix>).wav in the output folder."""
    suffix = suffix.strip()
    return Path(out_dir) / (f"{Path(song).stem} ({suffix}).wav" if suffix else f"{Path(song).stem}.wav")


@dataclass
class Job:
    song: Path
    out: Path
    problem: str = ""  # why it will not be written, if that is already known
    exists: bool = False  # the copy is already there and would be replaced


def plan(songs, out_dir: Path, suffix: str) -> list[Job]:
    """One job per song, with anything that would go wrong marked before a single file is written."""
    jobs: list[Job] = []
    taken: dict[str, Path] = {}
    for song in songs:
        song = Path(song)
        out = output_path(song, out_dir, suffix)
        job = Job(song, out, exists=out.exists())
        key = str(out.resolve()).lower()
        info = song_info(song)
        if not song.exists():
            job.problem = "the file is not there"
        elif key == str(song.resolve()).lower():
            job.problem = "it would replace the original"
        elif key in taken:
            job.problem = f"same name as {taken[key].name} from another folder"
        elif info is not None and info["channels"] != 2:
            job.problem = f"{describe_format(info).rsplit(', ', 1)[-1]}, and a left and a right correction need stereo"
        if not job.problem:
            taken[key] = song
        jobs.append(job)
    return jobs


def run_job(left: Correction, right: Correction, job: Job, distortion=None, volume_db: float = 0.0) -> dict:
    """Write one corrected copy. Returns {"ok", "message", "info"}; never raises for a bad file."""
    if job.problem:
        return {"ok": False, "message": job.problem, "info": None}
    try:
        info = export_corrected_wav([left, right], job.song, job.out, distortion=distortion, volume_db=volume_db)
    except Exception as err:  # one unreadable file should not stop the rest
        message = str(err) or type(err).__name__
        if "not understood" in message or "RIFF" in message:
            message = "it is not a WAV file that can be read"
        return {"ok": False, "message": message, "info": None}
    return {"ok": True, "message": f"trim {info['trim_db']:.1f} dB", "info": info}


def correct_songs(left: Correction, right: Correction, jobs: list[Job], on_start=None, on_result=None,
                  should_stop=None, distortion=None, volume_db: float = 0.0) -> list[dict | None]:
    """Run the jobs in order. A job not reached because of a stop has None as its result."""
    results: list[dict | None] = [None] * len(jobs)
    for k, job in enumerate(jobs):
        if should_stop is not None and should_stop():
            break
        if on_start is not None:
            on_start(k)
        results[k] = run_job(left, right, job, distortion, volume_db)
        if on_result is not None:
            on_result(k, results[k])
    return results


def pick_pair(corrections: list[Correction]) -> tuple[Correction | None, Correction | None]:
    """The pair to offer first: the newest correction labelled Left, and the Right that goes with it.

    `corrections` is newest first, as `list_corrections` gives it. "Goes with
    it" means the same label with Left changed to Right (so "Left (sweep)"
    pairs with "Right (sweep)"); failing that, the newest labelled Right.
    """
    def starts(c: Correction, word: str) -> bool:
        return c.label.strip().lower().startswith(word)

    left = next((c for c in corrections if starts(c, "left")), None)
    right = None
    if left is not None:
        want = "right" + left.label.strip().lower()[4:]
        right = next((c for c in corrections if c.label.strip().lower() == want), None)
    if right is None:
        right = next((c for c in corrections if starts(c, "right")), None)
    return left, right


def load_settings(path: Path | None) -> dict:
    """What the Correct songs window was last set to. Anything missing or unreadable gives an empty dict."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(path: Path | None, settings: dict) -> None:
    """Remember the window's setup for next time. Failing to write it is not an error worth stopping for."""
    if not path:
        return
    try:
        Path(path).write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except OSError:
        pass
