# For an AI assistant working with this project

speakercal measures a pair of loudspeakers with a calibrated USB microphone (UMIK-1), makes a tone and bass
correction for each speaker, and puts it into Equalizer APO so that everything Windows plays is corrected.
By default it corrects 200 to 8000 Hz. Bass below that is left as it is unless `new --band` says otherwise.
It also measures the speakers' distortion and can take it out of copies of songs.

You may be here to **operate** it for the user or to **change** it. Both are below.

## Setting it up on a computer that has nothing

There is no `.venv` folder yet? Then the user is new, and may never have installed a program like this. When they ask you to
set it up, do all of it and tell them in plain words what you are doing. Windows 10 or 11 only.

1. **Python 3.12.** Look for it: `py -3.12 --version`. If it is missing:
   `winget install --id Python.Python.3.12 --exact --accept-source-agreements --accept-package-agreements`.
   It is not on this session's path yet; use `$env:LOCALAPPDATA\Programs\Python\Python312\python.exe`.
   Without winget, ask the user to install Python 3.12 from python.org.
2. **Its packages,** from this folder, several hundred MB:
   `py -3.12 -m venv .venv`, then `.venv/Scripts/python.exe -m pip install -r requirements.txt`.
3. **Check it without sound:** `new --sim --dur 3 --without distortion`, then `run --sim`. Tell the user it works, and how the
   simulated speakers did. Say that those figures are not theirs.
4. **The microphone's calibration files.** Every UMIK-1 has its own, for 0 and for 90 degrees. The user gets them from miniDSP's
   website with the serial number printed on the microphone, and you put them in `Microphone/`. The 90-degree file keeps `90deg`
   in its name. Compare the serial number in the files with the one on the microphone: the wrong files put errors into the
   correction, and nothing in the program can notice.
5. **Equalizer APO** plays the correction. It is needed at the end, not for measuring. The user installs it: ticks the speakers in its
   Device Selector, with the speakers connected and on, and restarts the computer. `status` tells whether it is there and attached.
6. Offer a shortcut on the desktop to `.venv/Scripts/pythonw.exe -m speakercal.scope_ui`, starting in this folder, with the icon
   `speakercal/speakercal.ico`.

The user can also do steps 1, 2 and 6 alone, and later open the window, by double-clicking `Start speakercal.bat`. It asks in its own
window, so do not run it yourself.

Then say what comes next: connect the speakers and the microphone, and "Measure my speakers".

## Operating it

Do not click through the window. Every job is a command that prints one JSON object, run from this folder:

```
.venv/Scripts/python.exe -m speakercal.ai status
```

`status` says how things stand and gives the one thing to do `next`: who does it, what, and the command.
**The user wants to be troubled as little as possible.** A whole session is:

1. `new`, then `run`. It answers with one question for the user. Ask it, and wait for the yes.
2. `run --at PLACE --user-agreed`. It does everything up to the next move of the microphone.
3. Say where the microphone goes (`next.user_does_first`), wait for "ready", and run `next.command`. Repeat.
4. After the last place it makes the correction, checks it by measurement, installs it if it helps, and writes the report.
   Tell the result in a few lines.

Choose what the program or the results can tell you yourself, and do not ask between the steps. `guide` prints the rules, the steps and the meaning
of every figure; read it once. Add `--help` to a command for its options.

| Command | What it does | Sound or change |
|---|---|---|
| `guide` | rules, order of work, steps, meaning of the figures | none |
| `status` | equipment, session, what is installed, what comes next | none |
| `new` | begin a session; `--out` takes a part of the speakers' device name | none |
| `run --at PLACE` | everything up to the next move of the microphone, and at the end the rest; `--without distortion` spares three placements | plays, installs |
| `step KEY` | one step alone, for example again: `clock`, `close_left`, `close_right`, `spot_1` to `spot_5`, `correct`, `verify`, `walls` | all but `correct` and `walls` play |
| `stop` | silence a step that is playing | ends it |
| `sessions`, `session` | the sessions; one of them with all findings | none |
| `report`, `compare OTHER` | pages for the user to read | writes a file |
| `listen status` | what is corrected just now | none |
| `listen install`, `on`, `off`, `back` | install this session's correction, switch it, or go back to the one before | changes what is heard |
| `measurements`, `measurement FILE` | the recordings; one of them analysed | none |

**Learn it without risk:** add `--sim`. The speakers, the room and Equalizer APO are then pretend ones. The whole
way is two commands, `new --sim --dur 3` and `run --sim`: a few minutes, no sound, no questions.

### Rules

1. **One yes covers a session,** for four hours: its sounds, the installing and the report. Without it a command that plays or
   changes something answers `needs_user_yes`. Then tell the user what `ask_the_user` says, and run `then_run` after the yes.
   Never add `--user-agreed` on your own. A request for the very thing, such as "switch the correction off", is a yes to it.
2. **If the user says stop, run `stop` at once.** The sound ends within a second, and the yes is used up.
3. **Do not say that the microphone is in place before the user has.** `--at` states it; a sweep from the wrong place spoils the correction.
4. **Only the user can** move the microphone, turn the volume, plug things in and listen.
5. **Do not raise levels.** The limits that protect the speakers are in the program. Do not work around them.
6. **Never pass off simulated figures as measured ones,** nor a figure marked expected as measured. Report warnings as they are.
7. **Leave the room to panels.** The correction is for the speakers' tone, bass and distortion, not for echo.

### Good to know

- Run a step that plays in the background if your commands have a time limit. `seconds` in `next` is how long the
  next step sounds; the two distortion steps take about two minutes each. Do not start two steps at once.
- Progress lines go to stderr. Keep them apart from stdout, or it is no longer one JSON object.
- `session --step KEY` shows one step with its curves; `--full` prints every value and is long.
- Only one of the window and the commands can measure at a time. `window_open` means the user should close the window
  first, or do the step there. Reading and `listen` work while it is open.
- **Bluetooth speakers** need time to wake: begin with `new --lead-in 10`. A cable is better where there is one.
- An unfinished session is taken up again by `status`, on any day. It asks for the user's yes again.
- Exit code 0: done. 2: refused or failed; `error.fix` says what to do. 3: the user has to agree, or to move the microphone, first.
- Two jobs are done by the user in the window: Level check, which sets the volume, and Place, which finds where the
  speakers stand best. Open it for them with `.venv/Scripts/pythonw.exe -m speakercal.scope_ui --page setup`, or `--page place`.
- Corrected copies of songs, the only way to take out distortion, are made by `-m speakercal.cli export --help`. It makes no
  sound and prints text. The other commands of `speakercal.cli` and the ones named there that play do NOT ask first: do not use them to measure.
- The user's manual is `speakercal User Manual.html`; its source without the pictures, easier to search, is `docs/manual_src.html`.

## Changing it

- Python in `.venv`. The window is PySide6 with pyqtgraph. Files ending in `_ui.py` are windows; the others do the
  work and never import Qt widgets, so that `speakercal/ai.py`, the tests and the window share them.
- `guided.py` holds a session and its steps, `journey.py` what comes next, `setup_state.py` the judgement of the equipment,
  `apo_install.py` and `apo_live.py` Equalizer APO, `sweep.py`, `correct.py` and `distortion.py` the signal processing.
- Put a new job in a file without a window first, then give it a page and a command in `ai.py`. Say it in this file:
  a test checks that every command is named here.
- `Start speakercal.bat` must keep its CRLF line endings; `tools/ready.py` tells it whether the packages are there.
- Tests: `.venv/Scripts/python.exe -m pytest -q tests`. All of it takes many minutes in one process, so run the files that matter
  first. No test may play a sound, or touch the real settings or the real Equalizer APO.
- The manual is built: change `docs/manual_src.html`, then run `tools/build_manual.py`. `tools/make_manual_images.py` redraws the pictures.
- The user is an electrical engineer used to test equipment. Write plainly, with units, and show the figure behind a verdict.
- Never commit `captures/`, `corrections/`, calibration files, `corrected/`, `sessions/`, `equalizer_apo/`, `rew/` or the settings file.
- Commit and push only when the user asks.
