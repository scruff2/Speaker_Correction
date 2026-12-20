"""Correcting several songs at once: the file list, the plan, the pair offered first. No window is opened."""
import numpy as np
from scipy.io import wavfile

from speakercal.batch import (Job, correct_songs, describe_format, find_songs, output_path, pick_pair, plan,
                              song_info)
from speakercal.correct import design_correction

BAND = (200.0, 8000.0)


def response(peak_hz):
    f = np.linspace(0.0, 24000.0, 4097)
    return f, 10.0 ** (0.5 * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / peak_hz) / 0.3) ** 2))


def write_song(path, seconds=0.5, channels=2, seed=0):
    rng = np.random.default_rng(seed)
    shape = (int(44100 * seconds), channels) if channels > 1 else (int(44100 * seconds),)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, 44100, (np.clip(rng.normal(0.0, 0.1, size=shape), -1, 1) * 32767).astype(np.int16))
    return path


def test_find_songs_takes_files_folders_and_wildcards(tmp_path):
    a = write_song(tmp_path / "album" / "b song.wav")
    b = write_song(tmp_path / "album" / "a song.WAV")
    done = write_song(tmp_path / "album" / "a song (corrected, LRS+).wav")
    (tmp_path / "album" / "cover.jpg").write_bytes(b"x")
    write_song(tmp_path / "album" / "deeper" / "c song.wav")  # below the top level: not taken
    single = write_song(tmp_path / "single.wav")
    songs, left_out = find_songs([tmp_path / "album", single, single, str(tmp_path / "album" / "*")])
    assert songs == [b, a, single]  # a folder's songs by name, each song once, in the order given
    assert done in left_out and (tmp_path / "album" / "cover.jpg") in left_out
    assert find_songs([]) == ([], [])


def test_plan_marks_what_cannot_be_written_before_anything_is(tmp_path):
    out = tmp_path / "out"
    one = write_song(tmp_path / "a" / "song.wav")
    twin = write_song(tmp_path / "b" / "song.wav")
    mono = write_song(tmp_path / "a" / "mono.wav", channels=1)
    missing = tmp_path / "a" / "gone.wav"
    jobs = plan([one, twin, mono, missing], out, "corrected")
    assert [j.out.name for j in jobs] == ["song (corrected).wav", "song (corrected).wav", "mono (corrected).wav",
                                          "gone (corrected).wav"]
    assert jobs[0].problem == "" and not jobs[0].exists
    assert "same name as song.wav" in jobs[1].problem  # two folders, one name: the second would overwrite the first
    assert "mono" in jobs[2].problem and "stereo" in jobs[2].problem
    assert "not there" in jobs[3].problem
    # With no name ending and the song's own folder as the output, the copy would be the original.
    assert "replace the original" in plan([one], one.parent, "  ")[0].problem
    assert output_path(one, out, " x ").name == "song (x).wav" and output_path(one, out, "").name == "song.wav"
    # A copy that is already there is flagged, not refused.
    write_song(out / "song (corrected).wav")
    assert plan([one], out, "corrected")[0].exists and not plan([one], out, "corrected")[0].problem


def test_header_gives_length_and_format(tmp_path):
    info = song_info(write_song(tmp_path / "s.wav", seconds=2.0))
    assert info == {"seconds": 2.0, "sample_rate": 44100, "channels": 2, "bits": 16}
    assert describe_format(info) == "0:02, 44.1 kHz, 16 bit, stereo"
    assert describe_format({"seconds": 198.4, "sample_rate": 48000, "channels": 1, "bits": 24}) == "3:18, 48 kHz, 24 bit, mono"
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    assert song_info(tmp_path / "bad.wav") is None and describe_format(None) == ""


def test_songs_are_written_in_order_and_a_bad_one_does_not_stop_the_rest(tmp_path):
    left = design_correction(*response(1000.0), BAND, max_boost_db=6.0, label="Left")
    right = design_correction(*response(3000.0), BAND, max_boost_db=6.0, label="Right")
    good1, good2 = write_song(tmp_path / "one.wav", seed=1), write_song(tmp_path / "two.wav", seed=2)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    jobs = plan([good1, bad, good2], tmp_path / "out", "corrected, test")
    seen = []
    results = correct_songs(left, right, jobs, on_start=lambda k: seen.append(("start", k)),
                            on_result=lambda k, r: seen.append(("done", k, r["ok"])))
    assert [r["ok"] for r in results] == [True, False, True]
    assert seen == [("start", 0), ("done", 0, True), ("start", 1), ("done", 1, False), ("start", 2), ("done", 2, True)]
    assert results[0]["message"].startswith("trim ") and results[1]["message"]
    sr, data = wavfile.read(tmp_path / "out" / "one (corrected, test).wav")
    _, src = wavfile.read(good1)
    assert sr == 44100 and data.shape == src.shape and data.dtype == np.int16
    # Left and right went through different corrections: the change to each channel differs.
    dl = data[:, 0].astype(float) - src[:, 0]
    dr = data[:, 1].astype(float) - src[:, 1]
    assert np.std(dl) > 50 and np.std(dr) > 50 and abs(np.std(dl) / np.std(dr) - 1.0) > 0.02
    # The originals are untouched.
    assert np.array_equal(wavfile.read(good1)[1], src)


def test_a_stop_leaves_the_remaining_songs_unwritten(tmp_path):
    c = design_correction(*response(1000.0), BAND, max_boost_db=6.0)
    songs = [write_song(tmp_path / f"{k}.wav", seed=k) for k in range(3)]
    jobs = plan(songs, tmp_path / "out", "corrected")
    done = []
    results = correct_songs(c, c, jobs, on_result=lambda k, r: done.append(k), should_stop=lambda: len(done) >= 1)
    assert results[0]["ok"] and results[1] is None and results[2] is None
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["0 (corrected).wav"]
    # A job with a known problem is reported without touching the disk.
    res = correct_songs(c, c, [Job(songs[0], songs[0], problem="it would replace the original")])
    assert res[0] == {"ok": False, "message": "it would replace the original", "info": None}


def test_an_unreadable_file_gets_a_plain_message(tmp_path):
    c = design_correction(*response(1000.0), BAND, max_boost_db=6.0)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    res = correct_songs(c, c, plan([bad], tmp_path / "out", "corrected"))
    assert res[0]["ok"] is False and res[0]["message"] == "it is not a WAV file that can be read"


def test_the_window_setup_is_remembered(tmp_path):
    from speakercal.batch import load_settings, save_settings

    path = tmp_path / "settings.json"
    assert load_settings(path) == {} and load_settings(None) == {}
    setup = {"left": "correction_a.npz", "right": "correction_b.npz", "suffix": "corrected, LRS+", "out_dir": str(tmp_path)}
    save_settings(path, setup)
    assert load_settings(path) == setup
    path.write_text("{ not json", encoding="utf-8")
    assert load_settings(path) == {}  # a damaged file is ignored, not an error
    path.write_text("[1, 2]", encoding="utf-8")
    assert load_settings(path) == {}
    save_settings(tmp_path / "no such folder" / "s.json", setup)  # cannot be written: silently skipped
    save_settings(None, setup)


def test_the_pair_offered_first_is_the_newest_left_and_its_right():
    labels = ["Laptop speaker", "Left (Track 11)", "Right (sweep)", "Left (sweep)", "Right", "Left"]  # newest first
    saved = [design_correction(*response(900.0 + 200.0 * k), BAND, label=label) for k, label in enumerate(labels)]
    left, right = pick_pair(saved)
    assert left.label == "Left (Track 11)" and right.label == "Right (sweep)"  # no matching Right: the newest Right
    left, right = pick_pair(saved[2:])
    assert left.label == "Left (sweep)" and right.label == "Right (sweep)"  # the Right with the same label
    left, right = pick_pair([c for c in saved if c.label in ("Left", "Right")])
    assert (left.label, right.label) == ("Left", "Right")
    assert pick_pair([saved[0]]) == (None, None) and pick_pair([]) == (None, None)
