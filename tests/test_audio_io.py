"""Tests for the parts of audio_io that do not need audio hardware."""
import numpy as np
import pytest

from speakercal import audio_io
from speakercal.audio_io import DeviceInfo, SilentInputError, input_is_silent


def test_digital_zero_is_silent():
    assert input_is_silent([np.zeros((480, 1), dtype=np.float32)] * 5)


def test_nothing_recorded_counts_as_silent():
    assert input_is_silent([])


def test_shared_mode_residue_is_silent():
    # A muted microphone in shared mode measured about -181 dBFS peak.
    assert input_is_silent([np.full((480, 1), 1e-9, dtype=np.float32)])


def test_quiet_room_is_not_silent():
    # A live microphone's noise floor, about -70 dBFS rms.
    rng = np.random.default_rng(0)
    noise = (rng.normal(0, 10 ** (-70 / 20), size=(4800, 1))).astype(np.float32)
    assert not input_is_silent([noise])


class _FakeStream:
    """Stands in for a PortAudio stream. The input one delivers zeros."""

    started_outputs = 0

    def __init__(self, kind, callback, channels):
        self.kind, self.callback, self.channels = kind, callback, channels
        self.latency = 0.01

    def start(self):
        if self.kind == "in":
            for _ in range(60):  # 0.6 s of digital silence at 48 kHz
                self.callback(np.zeros((480, self.channels), dtype=np.float32), 480, None, None)
        else:
            _FakeStream.started_outputs += 1

    def stop(self):
        pass

    def close(self):
        pass


def test_play_record_refuses_to_play_into_a_muted_microphone(monkeypatch):
    def fake_open(cls, device, fs, channels, callback, prefer_exclusive, options=None):
        kind = "in" if cls is audio_io.sd.InputStream else "out"
        return _FakeStream(kind, callback, channels), "exclusive"

    monkeypatch.setattr(audio_io, "_open_stream", fake_open)
    _FakeStream.started_outputs = 0
    out_dev = DeviceInfo(0, "fake out", "Windows WASAPI", 0, 2, 48000.0)
    in_dev = DeviceInfo(1, "fake mic", "Windows WASAPI", 1, 0, 48000.0)

    with pytest.raises(SilentInputError, match="not muted"):
        audio_io.play_record(out_dev, in_dev, np.zeros(4800), 48000, 48000, pre_roll_s=0.0)
    assert _FakeStream.started_outputs == 0  # playback never started


class _RecordingStream:
    """Stands in for sounddevice's stream classes and records how each was opened."""

    opened: list = []
    refuse_exclusive = False

    def __init__(self, **kw):
        flags = kw["extra_settings"]._streaminfo.flags if kw["extra_settings"] is not None else 0
        exclusive = bool(flags & audio_io.sd._lib.paWinWasapiExclusive)
        type(self).opened.append({"latency": kw["latency"], "exclusive": exclusive,
                                  "polling": bool(flags & audio_io.sd._lib.paWinWasapiPolling)})
        if exclusive and type(self).refuse_exclusive:
            raise audio_io.sd.PortAudioError("device in use")


@pytest.fixture
def fake_streams(monkeypatch):
    _RecordingStream.opened = []
    _RecordingStream.refuse_exclusive = False
    out_cls = type("FakeOut", (_RecordingStream,), {})
    in_cls = type("FakeIn", (_RecordingStream,), {})
    monkeypatch.setattr(audio_io.sd, "OutputStream", out_cls)
    monkeypatch.setattr(audio_io.sd, "InputStream", in_cls)
    return out_cls, in_cls


DEV = DeviceInfo(0, "fake receiver", "Windows WASAPI", 2, 2, 44100.0)


def test_exclusive_output_is_polled_with_a_long_buffer(fake_streams):
    # Event-driven exclusive playback lost audio on a USB receiver without reporting it.
    out_cls, in_cls = fake_streams
    _, mode = audio_io._open_stream(out_cls, DEV, 48000, 2, None, True)
    assert mode == "exclusive"
    assert _RecordingStream.opened[-1] == {"latency": 0.2, "exclusive": True, "polling": True}
    # The recording side keeps the driver's own settings.
    _, mode = audio_io._open_stream(in_cls, DEV, 48000, 1, None, True)
    assert _RecordingStream.opened[-1] == {"latency": "high", "exclusive": True, "polling": False}


def test_refused_exclusive_mode_stops_the_run_instead_of_going_shared(fake_streams):
    out_cls, _ = fake_streams
    _RecordingStream.refuse_exclusive = True
    with pytest.raises(audio_io.ExclusiveModeError, match="nothing was played"):
        audio_io._open_stream(out_cls, DEV, 48000, 2, None, True)
    assert len(_RecordingStream.opened) == 1  # no second attempt in shared mode


def test_shared_mode_is_used_only_when_asked_for(fake_streams):
    out_cls, _ = fake_streams
    _, mode = audio_io._open_stream(out_cls, DEV, 48000, 2, None, False)
    assert mode == "shared"
    assert _RecordingStream.opened[-1] == {"latency": "high", "exclusive": False, "polling": False}
