"""Simultaneous playback and recording on two independent audio devices.

The output device and the input device each run on their own clock. This
module only moves samples and reports what the streams did; sync.py deals
with the timing.

On Windows the WASAPI host API is used. Exclusive mode bypasses the system
mixer, its resampler and any enhancement software. Shared mode sends the
signal through that processing, so it is used only when asked for: if
exclusive mode is asked for and refused, the run stops with a message.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd


SILENCE_THRESHOLD = 1e-6  # -120 dBFS; a live microphone's noise floor is far above this


class SilentInputError(RuntimeError):
    """The input delivered digital silence during the pre-roll; nothing was played."""

    friendly = True  # the front panel shows the message without the class name


def input_is_silent(blocks: list[np.ndarray], threshold: float = SILENCE_THRESHOLD) -> bool:
    """True if every sample recorded so far is below the threshold (or nothing arrived)."""
    peaks = [float(np.max(np.abs(b))) for b in blocks if len(b)]
    return not peaks or max(peaks) < threshold


@dataclass
class DeviceInfo:
    index: int
    name: str
    hostapi: str
    max_in: int
    max_out: int
    default_fs: float


@dataclass
class Capture:
    rec: np.ndarray  # shape (frames, in_channels), float32
    fs_in: int
    fs_out: int
    out_device: str
    in_device: str
    out_mode: str  # "exclusive" or "shared"
    in_mode: str
    out_latency_s: float
    in_latency_s: float
    pre_roll_s: float
    events: list[dict] = field(default_factory=list)  # stream status flags with times

    def flags(self) -> dict:
        kinds = [e["kind"] for e in self.events]
        return {
            "input_overflow": kinds.count("input overflow"),
            "output_underflow": kinds.count("output underflow"),
            "other": len([k for k in kinds if k not in ("input overflow", "output underflow")]),
        }


def _hostapi_name(i: int) -> str:
    return sd.query_hostapis(i)["name"]


def rescan() -> None:
    """Have PortAudio look for devices again: it reads them once, when it starts. No stream may be open."""
    sd._terminate()
    sd._initialize()


def list_devices(hostapi: str | None = "Windows WASAPI") -> list[DeviceInfo]:
    """Devices of one host API (all host APIs if `hostapi` is None or absent)."""
    devs = []
    apis = {a["name"] for a in sd.query_hostapis()}
    want = hostapi if hostapi in apis else None
    for i, d in enumerate(sd.query_devices()):
        api = _hostapi_name(d["hostapi"])
        if want and api != want:
            continue
        devs.append(
            DeviceInfo(i, d["name"], api, d["max_input_channels"], d["max_output_channels"], d["default_samplerate"])
        )
    return devs


def find_device(pattern: str, kind: str, hostapi: str | None = "Windows WASAPI") -> DeviceInfo:
    """First device whose name contains `pattern` (case-insensitive). kind: 'input' or 'output'."""
    pat = pattern.lower()
    for d in list_devices(hostapi):
        chans = d.max_in if kind == "input" else d.max_out
        if chans > 0 and pat in d.name.lower():
            return d
    raise LookupError(f"no {kind} device matching '{pattern}'")


@dataclass
class StreamOptions:
    """How a stream is opened.

    latency    suggested buffer length: seconds, or "low" / "high" for the
               device's own defaults
    blocksize  frames handed over per callback; 0 lets the driver choose
    polling    WASAPI only: the stream is fed by polling the device's buffer
               level instead of waiting for its buffer events
    """

    latency: float | str = "high"
    blocksize: int = 0
    polling: bool = False


# Exclusive-mode playback is fed by polling, with a long buffer.
#
# PortAudio's default for a callback stream is event-driven: the device signals
# when it wants its buffer refilled. With the Outlaw RR2160 Mk II's USB input
# that mode loses audio without reporting any error: in every 40 ms the second
# 20 ms did not contain what was sent, and with longer buffers almost nothing
# came through intact. Polling with a 200 ms buffer played cleanly every time
# (tests of 2026-12-19, scored by how much of a recording matched the music).
# Latency does not matter here, because the start delay is measured anyway.
EXCLUSIVE_OUTPUT = StreamOptions(latency=0.2, blocksize=0, polling=True)


class ExclusiveModeError(RuntimeError):
    """Exclusive mode was asked for and refused. Nothing was played."""

    friendly = True


def _wasapi_settings(exclusive: bool, auto_convert: bool, polling: bool):
    settings = sd.WasapiSettings(exclusive=exclusive, auto_convert=auto_convert)
    if polling:
        # sounddevice has no argument for this PortAudio flag, so it is set on the structure it built.
        settings._streaminfo.flags |= sd._lib.paWinWasapiPolling
    return settings


def _open_stream(cls, device: DeviceInfo, fs: int, channels: int, callback, prefer_exclusive: bool,
                 options: StreamOptions | None = None):
    """Open a stream in the mode that was asked for. Returns (stream, mode).

    With `prefer_exclusive` on a WASAPI device the stream is opened in
    exclusive mode or not at all: a refusal raises ExclusiveModeError. It does
    not fall back to shared mode, because that would send the signal through
    the system mixer and its sample-rate converter without anyone having
    chosen that. Shared mode is used only when it is asked for.
    """
    is_wasapi = "WASAPI" in device.hostapi
    exclusive = is_wasapi and prefer_exclusive
    is_output = cls is sd.OutputStream
    if options is not None:
        opt = options
    elif exclusive and is_output:
        opt = EXCLUSIVE_OUTPUT
    else:
        opt = StreamOptions()
    if exclusive:
        mode, extra = "exclusive", _wasapi_settings(True, False, opt.polling)
    elif is_wasapi:
        mode, extra = "shared", _wasapi_settings(False, True, False)
    else:
        mode, extra = "shared", None
    try:
        stream = cls(
            device=device.index,
            samplerate=fs,
            channels=channels,
            dtype="float32",
            callback=callback,
            extra_settings=extra,
            latency=opt.latency,
            blocksize=opt.blocksize,
        )
    except sd.PortAudioError as err:
        if exclusive:
            raise ExclusiveModeError(
                f"'{device.name}' could not be opened in exclusive mode at {fs} Hz, so nothing was played. "
                "Another program may be using it: close that program, or untick WASAPI exclusive "
                f"to go through the Windows mixer instead. ({err})"
            ) from err
        raise RuntimeError(f"could not open {device.name} at {fs} Hz: {err}") from err
    return stream, mode


class LiveLoop:
    """Play one buffer over and over on one output channel, or the same on several, while recording, until stopped.

    For the level check and the live response. The recording starts at once; the sound starts only
    when `sound_on()` is called, and then comes up over `ramp_s`, so the room
    can be listened to first and a volume control is never met by a jump.
    What has been recorded since the last call is collected with `read()`.
    """

    def __init__(self, out_dev: DeviceInfo, in_dev: DeviceInfo, loop: np.ndarray, fs_out: int, fs_in: int,
                 out_channel: int | tuple = 0, prefer_exclusive: bool = True, ramp_s: float = 1.0):
        self.out_dev, self.in_dev = out_dev, in_dev
        self.fs_out, self.fs_in = int(fs_out), int(fs_in)
        channels = (out_channel,) if isinstance(out_channel, int) else tuple(out_channel)
        n_ch = max(2, max(channels) + 1) if out_dev.max_out >= 2 else 1
        self._mono, self._n_ch = np.asarray(loop, dtype=np.float32).reshape(-1), n_ch
        self.play_on(channels)
        self._pos, self._gain, self._target = 0, 0.0, 0.0
        self._step = 1.0 / max(1, int(ramp_s * fs_out))
        self._step_down = 1.0 / max(1, int(0.2 * fs_out))  # off is quicker than on
        self._blocks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self.overflows = self.underflows = 0
        self._in, self.in_mode = _open_stream(sd.InputStream, in_dev, self.fs_in, 1, self._on_input, prefer_exclusive)
        try:
            self._out, self.out_mode = _open_stream(sd.OutputStream, out_dev, self.fs_out, n_ch, self._on_output,
                                                    prefer_exclusive)
        except Exception:
            self._in.close()
            raise
        self._running = False

    def play_on(self, channels: tuple) -> None:
        """Send the sound to these channels from now on. A device with one channel plays it there."""
        loop = np.zeros((len(self._mono), self._n_ch), dtype=np.float32)
        for c in channels:
            loop[:, min(c, self._n_ch - 1)] = self._mono
        self._loop = loop  # in one step: the output callback runs on another thread

    def _on_input(self, indata, frames, t, status):
        if status and status.input_overflow:
            self.overflows += 1
        with self._lock:
            self._blocks.append(indata[:, 0].copy())

    def _on_output(self, outdata, frames, t, status):
        if status and status.output_underflow:
            self.underflows += 1
        n = len(self._loop)
        idx = (self._pos + np.arange(frames)) % n
        self._pos = int((self._pos + frames) % n)
        # The gain moves toward its target a little each sample: up when the sound is switched on, down when off.
        step = self._step if self._target >= self._gain else self._step_down
        ramp = np.clip(self._gain + np.sign(self._target - self._gain) * step * np.arange(1, frames + 1), 0.0, 1.0)
        if self._target >= self._gain:
            ramp = np.minimum(ramp, self._target)
        else:
            ramp = np.maximum(ramp, self._target)
        self._gain = float(ramp[-1])
        outdata[:] = self._loop[idx] * ramp[:, None].astype(np.float32)

    def start(self) -> None:
        self._in.start()
        self._out.start()  # silent until sound_on()
        self._running = True

    def sound_on(self) -> None:
        self._target = 1.0

    def sound_off(self) -> None:
        self._target = 0.0

    @property
    def gain(self) -> float:
        """Where the fade is: 0 silent, 1 full level."""
        return self._gain

    def read(self) -> np.ndarray:
        with self._lock:
            blocks, self._blocks = self._blocks, []
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._target = 0.0
        deadline = time.perf_counter() + 0.4  # let the sound fade rather than cut
        while self._gain > 0.0 and time.perf_counter() < deadline:
            time.sleep(0.02)
        for s in (self._out, self._in):
            try:
                s.stop()
                s.close()
            except Exception:
                pass


def play_record(
    out_dev: DeviceInfo,
    in_dev: DeviceInfo,
    play: np.ndarray,
    fs_out: int,
    fs_in: int,
    out_channel: int = 0,
    in_channels: int = 1,
    pre_roll_s: float = 0.5,
    post_roll_s: float = 0.8,
    prefer_exclusive: bool = True,
    check_input: bool = True,
    out_options: StreamOptions | None = None,
    in_options: StreamOptions | None = None,
) -> Capture:
    """Play a mono buffer on one output channel while recording.

    Recording starts `pre_roll_s` before playback and continues `post_roll_s`
    after it, so the whole schedule is captured whatever the device latency.

    With `check_input`, the samples recorded during the pre-roll are examined
    before playback starts. If they are digital silence (a muted microphone)
    SilentInputError is raised and nothing is played.
    """
    play = np.asarray(play, dtype=np.float32).reshape(-1)
    n_out_ch = max(2, out_channel + 1) if out_dev.max_out >= 2 else 1
    out_buf = np.zeros((len(play), n_out_ch), dtype=np.float32)
    out_buf[:, min(out_channel, n_out_ch - 1)] = play

    blocks: list[np.ndarray] = []
    events: list[dict] = []
    state = {"pos": 0, "in_frames": 0}
    done = threading.Event()
    t0 = time.perf_counter()

    def note(status, where: str):
        if not status:
            return
        for kind, flag in (
            ("input overflow", status.input_overflow),
            ("input underflow", status.input_underflow),
            ("output overflow", status.output_overflow),
            ("output underflow", status.output_underflow),
        ):
            if flag:
                events.append({"kind": kind, "stream": where, "t_s": time.perf_counter() - t0,
                               "in_frame": state["in_frames"], "out_frame": state["pos"]})

    def on_input(indata, frames, t, status):
        note(status, "input")
        blocks.append(indata.copy())
        state["in_frames"] += frames

    def on_output(outdata, frames, t, status):
        note(status, "output")
        p = state["pos"]
        chunk = out_buf[p : p + frames]
        outdata[: len(chunk)] = chunk
        if len(chunk) < frames:
            outdata[len(chunk) :] = 0.0
            done.set()
        state["pos"] = p + len(chunk)

    in_stream, in_mode = _open_stream(sd.InputStream, in_dev, fs_in, in_channels, on_input, prefer_exclusive,
                                      in_options)
    try:
        out_stream, out_mode = _open_stream(sd.OutputStream, out_dev, fs_out, n_out_ch, on_output, prefer_exclusive,
                                            out_options)
    except Exception:
        in_stream.close()
        raise

    try:
        in_stream.start()
        time.sleep(pre_roll_s)
        if check_input:
            # Make sure at least 0.2 s has actually arrived before judging it.
            deadline = time.perf_counter() + 2.0
            while state["in_frames"] < int(0.2 * fs_in) and time.perf_counter() < deadline:
                time.sleep(0.02)
            if state["in_frames"] == 0:
                raise SilentInputError(
                    f"No samples arrived from '{in_dev.name}', so nothing was played. Check its connection."
                )
            if input_is_silent(list(blocks)):
                raise SilentInputError(
                    f"'{in_dev.name}' is delivering digital silence, so nothing was played. "
                    "Check that the microphone is not muted."
                )
        out_stream.start()
        timeout = len(play) / fs_out + 10.0
        if not done.wait(timeout):
            events.append({"kind": "playback timeout", "stream": "output", "t_s": time.perf_counter() - t0,
                           "in_frame": state["in_frames"], "out_frame": state["pos"]})
        time.sleep(post_roll_s + float(out_stream.latency))
        out_lat = float(out_stream.latency)
        in_lat = float(in_stream.latency)
    finally:
        out_stream.stop()
        in_stream.stop()
        out_stream.close()
        in_stream.close()

    rec = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, in_channels), dtype=np.float32)
    return Capture(
        rec=rec,
        fs_in=fs_in,
        fs_out=fs_out,
        out_device=out_dev.name,
        in_device=in_dev.name,
        out_mode=out_mode,
        in_mode=in_mode,
        out_latency_s=out_lat,
        in_latency_s=in_lat,
        pre_roll_s=pre_roll_s,
        events=events,
    )
