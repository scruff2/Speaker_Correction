"""The correction viewer's list, and the labels corrections carry. No window is opened."""
import numpy as np

from speakercal.correct import Correction, design_correction, list_corrections
from speakercal.correction_view import entries, fmt_freq, same_correction

BAND = (200.0, 8000.0)


def response(peak_hz):
    f = np.linspace(0.0, 24000.0, 4097)
    return f, 10.0 ** (0.5 * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / peak_hz) / 0.3) ** 2))


def test_label_travels_with_the_correction(tmp_path):
    c = design_correction(*response(1000.0), BAND, max_boost_db=6.0, source="run.npz", label="Left")
    path = c.save(tmp_path)
    back = Correction.load(path)
    assert back.label == "Left" and back.title.startswith("Left  (")
    assert "limits +6 / -24 dB" in back.describe() and "run.npz" in back.describe()
    # A file saved before labels existed still loads, and is listed by its file name.
    old = design_correction(*response(2000.0), BAND)
    meta = old.arrays()
    np.savez_compressed(tmp_path / "correction_19990101_000000.npz", kind="correction",
                        corr_f=meta["corr_f"], corr_gain_db=meta["corr_gain_db"], corr_before_db=meta["corr_before_db"],
                        corr_meta=meta["corr_meta"].replace(', "label": ""', ""))
    loaded = Correction.load(tmp_path / "correction_19990101_000000.npz")
    assert loaded.label == "" and loaded.title == "correction_19990101_000000"
    # It has no stored prediction either: the figure shown is the old, rougher one, and is marked.
    assert not loaded.prediction_is_exact and "older file" in loaded.describe()
    assert back.prediction_is_exact and "older file" not in back.describe()
    # The label can be changed and written back without touching the curve.
    back.label = "Right"
    back.write(path)
    assert Correction.load(path).label == "Right"
    assert np.array_equal(Correction.load(path).gain_db, c.gain_db)
    assert [x.name for x in list_corrections(tmp_path)] == [path.stem, "correction_19990101_000000"]  # newest first


def test_list_shows_each_correction_once_and_ticks_the_ones_in_use(tmp_path):
    left = design_correction(*response(1000.0), BAND, label="Left")
    right = design_correction(*response(3000.0), BAND, label="Right")
    left.save(tmp_path)
    saved = list_corrections(tmp_path)
    in_hand = Correction.load(saved[0].path)  # the same curve as the saved file
    rows = entries(in_hand, right, saved)
    assert [r["correction"].label for r in rows] == ["Left", "Right"]
    assert rows[0]["role"] == "in hand" and rows[1]["role"] == "applied in this run"
    assert all(r["ticked"] for r in rows)
    # One correction that is both in hand and applied is listed once, with both roles.
    both = entries(in_hand, in_hand, saved)
    assert len(both) == 1 and both[0]["role"] == "in hand, applied in this run"
    # With nothing in hand, saved corrections are listed unticked.
    assert [r["ticked"] for r in entries(None, None, saved)] == [False]
    assert entries(None, None, []) == []
    assert same_correction(left, in_hand) and not same_correction(left, right) and not same_correction(left, None)


def test_frequency_readout_format():
    assert fmt_freq(400.0) == "400 Hz" and fmt_freq(1200.0) == "1.20 kHz"
