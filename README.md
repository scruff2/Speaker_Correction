# Speaker_Correction

Loudspeaker measurement and correction with a USB microphone and no shared clock.
The software package is called `speakercal`.

A laptop plays a signal through a playback device (for example a receiver on USB)
and records the result with a USB microphone. The two devices run on separate
clocks, so the software first works out how the clocks relate, then compares
the recording with what was played.

## What it does

- **Home.** One window with a page for each job, in order: set up, place the speakers,
  measure, correct, listen. It shows what is done and what comes next, remembers the
  devices, and refuses to measure with the wrong ones. The full front panel is under
  Instruments.
- **Listen.** Installs a session's correction in Equalizer APO after asking, switches it
  in and out at the same loudness while music plays, and goes back to the previous one.
- **For an AI assistant.** Every job is also a command with a JSON answer
  (`python -m speakercal.ai`), which asks the user once and then runs a session by itself.
  [AGENTS.md](AGENTS.md) is its introduction.
- **Clock check.** Plays marker chirps and tones, fits the two clocks to well under
  a microsecond, and gives a pass or fail verdict on whether the audio arrived intact.
- **Music run.** Plays an excerpt of a song, removes clock drift, dropped samples and
  slow timing wander, and reports how much of the recording a linear model explains.
- **Residual breakdown.** Separates what is left into late reverberation, the part
  that does not repeat between passes, and a repeatable remainder.
- **Linear correction.** Designs an equaliser from a measured run, verifies it by
  measurement, and writes corrected copies of songs, one correction per speaker.
- **Sweep.** Plays a logarithmic sine sweep and works out the impulse response: the
  speaker without the room (gated), the timing of reflections, and harmonic
  distortion. The sweep level is capped in the software at -20 dBFS.
- **Distortion correction.** Measures what the speaker adds of its own in the bass,
  at several levels, fits a model of it, and takes it out of a song beforehand.
  Tested in simulation only so far.
- **Target and dips.** A correction can aim for a gentle slope or a curve of your own
  instead of flat, and leaves alone the dips that reflections make.
- **Compare.** Lays sweeps over each other, and exchanges measurements with REW.
- **Decay.** A map of how each frequency rings in the room, and reverberation time in
  third octaves, for one sweep or two (before and after panels).
- **Guided session.** Leads through the whole measurement of a pair of speakers, checks
  each step, and writes a before-and-after report. Tested in simulation only so far.
- **Reflections.** Works out from the guided session's sweeps which walls reflect most
  and where on them a panel would act, and compares two sessions to tell whether the
  panels helped. Tested in simulation only so far.
- **Live response.** Redraws the response while a speaker is moved, keeps the positions
  worth comparing, and shows where the bass is most even. Tested in simulation only so far.
- **Cursors on every graph**, with a table of levels and differences, and the same
  controls everywhere: undo zoom, fit, axis limits, and saving a picture.
- **Loudness in dB SPL**, with a UMIK-1 and its calibration file.

The full description is in **`speakercal User Manual.html`** (open it in a browser).

## Setup

New to this, or nothing installed? Open this folder in Claude Code and say "Set this program up on my computer."
Section 20 of the manual starts from an empty computer.

Without an assistant: double-click **`Start speakercal.bat`**, and follow section 4 of the manual. The first time it installs Python 3.12 if needed, the
packages (about 900 MB) and a Desktop shortcut, after asking. From a ZIP file, extract it first.

Or by hand, with Python 3.12, from a PowerShell window in this folder:

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## Running

Double-click `Start speakercal.bat` or the Desktop shortcut. From PowerShell:

```powershell
# the program
& ".\.venv\Scripts\python.exe" -m speakercal.scope_ui

# list audio devices
& ".\.venv\Scripts\python.exe" -m speakercal.cli devices

# the tests (simulated chain only, no audio hardware needed)
& ".\.venv\Scripts\python.exe" -m pytest tests -q
```

## Layout

| Path | Contents |
|---|---|
| `speakercal/` | The software: audio I/O, clock sync, music analysis, correction, front panel |
| `tests/` | Automated tests against a simulated speaker, room and clock |
| `docs/`, `tools/` | Source of the manual and the scripts that rebuild it |
| `speakercal User Manual.html` | The built manual, pictures embedded |
| `Microphone/` | Where your microphone's own calibration files go |
| `signal_flow - USB microphone.html` | Diagram of the hardware setup |

## Not in the repository

- `captures/`: the raw recordings of each run. They are large and contain excerpts
  of commercial music.
- `corrected/`: corrected copies of whole songs.
- `corrections/`: the corrections you make. They fit one pair of speakers in one room.
- Calibration files: every microphone has its own.
- `rew/`: sweeps exported for REW.
- `sessions/`: guided sessions and their reports.
- `.venv/`: the Python environment; recreate it with the commands above.

`tools/make_manual_images.py` renders some of the manual's pictures from files in
`captures/`. Without them it skips those pictures and keeps the existing ones.

## State of the project

Made for one system and shared as it is. The clock handling, the sweeps and the linear correction have been used
on real speakers. The distortion correction, the guided session, the search for reflections and the commands for
an AI assistant have so far run on simulated speakers only. Begin with the volume low.

## Licence

[MIT](LICENSE). The packages it uses have their own licences; PySide6 is under the LGPL.

## Hardware used so far

Outlaw RR2160 Mk II receiver on USB with Magnepan LRS+ speakers, and a JBL PartyBox
over Bluetooth. Microphones: a miniDSP UMIK-1 with its calibration files, and before
it a fifine USB microphone, whose response is not known.
