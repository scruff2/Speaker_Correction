"""Command line entry points.

    python -m speakercal.cli devices
    python -m speakercal.cli sync --sim --ppm 35
    python -m speakercal.cli sync --out realtek --in fifine
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .session import analyze, save_capture, schedule_params
from .signals import MarkerSpec, build_sync_schedule

CAPTURE_DIR = Path(__file__).resolve().parent.parent / "captures"


def cmd_devices(_args) -> int:
    from .audio_io import list_devices

    print(f"{'idx':>3}  {'in':>2} {'out':>3}  {'fs':>7}  name")
    for d in list_devices():
        print(f"{d.index:>3}  {d.max_in:>2} {d.max_out:>3}  {d.default_fs:>7.0f}  {d.name}")
    return 0


def _input_device(pattern: str):
    """The recording device. "auto": the measurement microphone if it is connected, else the fifine stand-in."""
    from .audio_io import find_device

    if pattern.lower() != "auto":
        return find_device(pattern, "input")
    for want in ("umik", "fifine"):
        try:
            return find_device(want, "input")
        except Exception:
            continue
    return find_device("umik", "input")  # neither is there: let the usual message say what is


def _add_calibration(args, in_name: str, info: dict) -> bool:
    """Put the microphone calibration this run is to use into its info. False if the choice cannot be met."""
    from .mic_cal import INFO_KEY, choose

    try:
        mic = choose(args.cal, in_name)
    except ValueError as err:
        print(f"Not run: {err}")
        return False
    if mic is not None:
        info[INFO_KEY] = mic.to_info()
        print(f"Microphone calibration: {mic.title}")
        from . import spl
        from .batch import load_settings

        scale = spl.for_device(in_name, mic.sens_db, not getattr(args, "shared", False),
                               load_settings(CAPTURE_DIR.parent / "correct_songs_settings.json"))
        if scale is not None:
            info[spl.INFO_KEY] = scale.to_info()
    elif "umik" in in_name.lower():
        print("Microphone calibration: none. This is the measurement microphone: its file is not being applied.")
    return True


CAL_HELP = ("microphone calibration: auto (a UMIK's 0-degree file from the Microphone folder, none for another "
            "microphone), none, 0, 90, or the path of a file")


def print_summary(summary: dict, info: dict) -> None:
    rows = [
        ("Sample rate, play / record", f"{summary['fs_play_hz']} / {summary['fs_rec_hz']} Hz"),
        ("Markers found", f"{summary['markers_found']} of {summary['markers_total']}"),
        ("Start offset", f"{summary['start_offset_ms']:.3f} ms"),
        ("Clock drift (record vs play)", f"{summary['drift_ppm']:+.2f} ppm"),
        ("Timing residual, rms / peak", f"{summary['resid_rms_us']:.2f} / {summary['resid_peak_us']:.2f} us"),
        ("Discontinuities", f"{summary['discontinuities']}  (threshold {summary['interval_threshold_us']:.0f} us)"
                            + ("  sizes " + ", ".join(f"{v:+.1f}" for v in summary.get("discontinuity_samples", [])) + " samples"
                               if summary["discontinuities"] else "")),
        ("Marker SNR, min / median", f"{summary['marker_snr_db_min']:.1f} / {summary['marker_snr_db_median']:.1f} dB"),
        ("Tone phase span, uncorrected", f"{summary['phase_span_before_deg']:.2f} deg"),
        ("Tone phase span, linear fit", f"{summary['phase_span_after_deg']:.2f} deg"),
        ("Tone phase span, piecewise", f"{summary['phase_span_after_piecewise_deg']:.2f} deg"),
        ("Recording peak / noise", f"{summary['rec_peak_dbfs']:.1f} / {summary['rec_noise_dbfs']:.1f} dBFS"),
        ("Clipped", "YES" if summary["clipped"] else "no"),
    ]
    if "integrity_ok" in summary:
        ok = summary["integrity_ok"]
        jm, jx, wob = summary["tone_jump_median_pct"], summary["tone_jump_max_pct"], summary["tone_wobble_max_pct"]
        short = jm != jm  # NaN: no tone segment was long enough
        rows += [
            ("Stream integrity", "not measurable" if ok is None else ("PASS" if ok else "FAIL: audio did not arrive intact")),
            ("Marker match, min / median", f"{summary['marker_match_min']:.3f} / {summary['marker_match_median']:.3f}"
                                           + ("" if summary["markers_staggered"] else "  (markers not staggered)")),
            ("Tone jumps, median / max", "tone segments too short" if short
                                         else f"{min(jm, 999.0):.1f} / {min(jx, 999.0):.1f} %"),
            ("Tone wobble, max (room)", "tone segments too short" if short
                                        else f"{min(wob, 999.0):.1f} %" + ("  something moved?" if wob > 10.0 else "")),
        ]
    for k in ("out_mode", "in_mode", "out_device", "in_device", "stream_flags", "truth"):
        if k in info:
            rows.append((k.replace("_", " "), str(info[k])))
    width = max(len(r[0]) for r in rows)
    for name, val in rows:
        print(f"  {name:<{width}}  {val}")


def cmd_sync(args) -> int:
    spec = MarkerSpec(level_dbfs=args.marker_level)
    params = schedule_params(args.fs, args.markers, args.interval, args.tone, args.tone_level, spec)
    sched = build_sync_schedule(
        fs=args.fs, n_markers=args.markers, interval=args.interval,
        tone_hz=args.tone, tone_level_dbfs=args.tone_level, marker_spec=spec,
    )

    if args.sim:
        from .sim import simulate_chain

        rec, truth = simulate_chain(
            sched.samples, args.fs, args.fs_rec or args.fs, ppm=args.ppm,
            dropout_at_s=args.dropout, noise_dbfs=args.noise,
        )
        fs_rec = args.fs_rec or args.fs
        info = {"source": "simulation", "truth": asdict(truth)}
    else:
        from .audio_io import ExclusiveModeError, SilentInputError, find_device, play_record

        out_dev = find_device(args.out, "output")
        in_dev = _input_device(getattr(args, "in"))
        fs_rec = args.fs_rec or int(in_dev.default_fs)
        print(f"Playing {sched.duration:.1f} s on '{out_dev.name}', recording '{in_dev.name}' ...")
        try:
            cap = play_record(out_dev, in_dev, sched.samples, args.fs, fs_rec,
                              out_channel=args.channel, prefer_exclusive=not args.shared)
        except (SilentInputError, ExclusiveModeError) as err:
            print(f"Aborted: {err}")
            return 2
        rec = cap.rec
        info = {
            "source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
            "out_mode": cap.out_mode, "in_mode": cap.in_mode,
            "out_latency_ms": cap.out_latency_s * 1e3, "in_latency_ms": cap.in_latency_s * 1e3,
            "stream_flags": cap.flags(), "events": cap.events,
        }

    report = analyze(sched, rec, fs_rec, info)
    summary = report.summary()
    print_summary(summary, info)
    path = save_capture(CAPTURE_DIR, params, np.asarray(rec), fs_rec, summary, info)
    print(f"Saved {path}")
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


def print_music_summary(s: dict, info: dict) -> None:
    rows = [
        ("Excerpt", f"{s['music_s']:.1f} s at {s['fs_play_hz']} Hz, recorded at {s['fs_rec_hz']} Hz"),
        ("Markers found", f"{s['markers_found']} of {s['markers_total']}"),
        ("Clock drift, from the music", f"{s['drift_ppm']:+.3f} ppm"),
        ("Breaks found in the music", f"{s['discontinuities']}"
            + (f"  sizes {s['step_samples']} samples at {s['step_times_s']} s, {s['masked_s']:.1f} s excluded"
               if s["discontinuities"] else "")),
        ("Slow timing wander, rms / peak", f"{s['wander_rms_us']:.2f} / {s['wander_peak_us']:.2f} us, "
                                           + ("followed and removed" if s["wander_tracked"] else "not followed")),
        ("Timing after correction, rms / peak", f"{s['song_track_rms_us']:.2f} / {s['song_track_peak_us']:.2f} us"),
        ("Power explained by linear model", f"{s['linear_power_pct']:.2f} %"),
        ("Residual (distortion + noise)", f"{s['residual_db']:.1f} dB relative to the recording"),
        ("Median coherence, 300 Hz to 6 kHz", f"{s['coherence_median_300_6k']:.4f}"),
        ("Level, played rms / recorded rms", f"{s['play_rms_dbfs']:.1f} / {s['rec_rms_dbfs']:.1f} dBFS"),
        ("Recording peak", f"{s['rec_peak_dbfs']:.1f} dBFS" + ("  CLIPPED" if s["clipped"] else "")),
    ]
    rows.append((f"Residual, long model ({s['long_model_s']:.2f} s)", f"{s['residual_long_db']:.1f} dB"))
    rows.append(("Late reverberation (standard minus long)", f"{s['late_reverberation_db']:.1f} dB"))
    sp = s.get("split")
    if sp:
        limit = "" if sp["repeatable_remainder_resolved"] else "below "
        rows += [
            ("Not repeatable (noise)", f"{sp['not_repeatable_db']:.1f} dB, {sp['share_not_repeatable_pct']:.0f} % of the residual"),
            ("Repeatable remainder", f"{limit}{sp['repeatable_remainder_db']:.1f} dB, "
                                     f"{sp['share_remainder_pct']:.0f} % of the residual"),
            ("Passes, delay between them", f"{sp['passes']}, {sp['pass_delay_us']} us"),
        ]
    else:
        rows.append(("Not repeatable (noise)", "needs --passes 2 or more"))
    cs = s.get("correction")
    if cs:
        rows += [
            ("Correction applied", f"{cs['name']}, level trim {cs['trim_db']:.1f} dB"),
            ("Flatness in band, before / after", f"{cs['flatness_before_db']:.1f} / {cs['flatness_after_db']:.1f} dB rms"),
        ]
    else:
        rows.append(("Flatness in band", f"{s['flatness_db']:.1f} dB rms (no correction applied)"))
    rows.append(("Microphone calibration", s.get("mic_calibration", "none")))
    for k in ("out_mode", "in_mode", "stream_flags", "file", "excerpt"):
        if k in info:
            rows.append((k.replace("_", " "), str(info[k])))
    width = max(len(r[0]) for r in rows)
    for name, val in rows:
        print(f"  {name:<{width}}  {val}")
    print("  Residual against model length:")
    for length, db in zip(s["sweep_model_s"], s["sweep_residual_db"]):
        print(f"    {length * 1e3:8.0f} ms  {db:7.1f} dB")


def cmd_music(args) -> int:
    from .music import analyze_passes, apply_correction, build_music_schedule, load_excerpt, save_music_capture

    passes = max(1, int(args.passes))
    music = load_excerpt(args.file, args.fs, args.start, args.dur, args.peak)
    corr, trim_db, original = None, 0.0, None
    if args.correction:
        from .correct import Correction

        corr = Correction.load(args.correction)
        original = music
        music, trim_db = apply_correction(music, args.fs, corr)
        print(f"Correction {corr.name} applied, level trim {trim_db:.1f} dB")
    sched = build_music_schedule(music, args.fs)
    info = {"file": args.file.name, "file_path": str(args.file.resolve()), "excerpt": f"{args.start:.1f} s to {args.start + len(music) / args.fs:.1f} s, "
                                               f"mono mix, peak {args.peak:.0f} dBFS"}
    if args.sim:
        from .sim import simulate_chain

        recs = [simulate_chain(sched.samples, args.fs, args.fs, ppm=args.ppm, seed=k, offset_s=0.137 + 0.011 * k)[0]
                for k in range(passes)]
        fs_rec = args.fs
        info["source"] = f"simulation, {args.ppm:+.1f} ppm"
    else:
        from .audio_io import ExclusiveModeError, SilentInputError, find_device, play_record

        out_dev = find_device(args.out, "output")
        in_dev = _input_device(getattr(args, "in"))
        fs_rec = int(in_dev.default_fs)
        caps = []
        for k in range(passes):
            print(f"Pass {k + 1} of {passes}: playing {sched.duration:.1f} s on '{out_dev.name}', "
                  f"recording '{in_dev.name}' ...")
            try:
                caps.append(play_record(out_dev, in_dev, sched.samples, args.fs, fs_rec,
                                        out_channel=args.channel, prefer_exclusive=not args.shared))
            except (SilentInputError, ExclusiveModeError) as err:
                print(f"Aborted: {err}")
                return 2
        cap = caps[0]
        recs = [c.rec for c in caps]
        info.update({"source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
                     "out_mode": cap.out_mode, "in_mode": cap.in_mode,
                     "stream_flags": {key: sum(c.flags()[key] for c in caps) for key in cap.flags()}})
        if not _add_calibration(args, in_dev.name, info):
            return 2

    info["passes"] = passes
    info["channel"] = ("Left", "Right")[args.channel] if args.channel in (0, 1) else f"Channel {args.channel}"
    info["correction"] = corr.name if corr else "none"
    report = analyze_passes(sched, recs, fs_rec, info, correction=corr, trim_db=trim_db, original=original)
    summary = report.summary()
    print_music_summary(summary, info)
    path = save_music_capture(CAPTURE_DIR, music, args.fs, recs, fs_rec, summary, info, corr, trim_db, original)
    print(f"Saved {path}")
    return 0


def cmd_correct(args) -> int:
    """Design a correction from a saved music or sweep capture and, optionally, write a corrected copy of a song."""
    from .average import average_captures
    from .correct import design_correction, export_corrected_wav
    from .mic_cal import mic_title
    from .music import load_music_capture
    from .dips import of_sweep
    from .sweep import load_sweep_capture
    from .target import Target

    band = (args.band[0], args.band[1])
    try:
        target = Target.from_file(args.curve, args.slope) if args.curve else Target(args.slope)
    except ValueError as err:
        print(err)
        return 2
    limits = dict(max_boost_db=args.max_boost, max_cut_db=args.max_cut, fraction=args.smooth, target=target)
    if len(args.capture) > 1:
        try:
            avg = average_captures(args.capture, band, print, label=args.label, leave_dips=not args.fill_dips, **limits)
        except ValueError as err:
            print(err)
            return 2
        corr = avg.correction
        print("\n  Unevenness, dB rms          as measured   corrected   by a correction not designed from it")
        for s in avg.spots:
            print(f"  {s.name:<26}  {s.before:11.1f}  {s.after:10.1f}  {s.fair:10.1f}")
        print(f"  {'Mean':<26}  {avg.before:11.1f}  {avg.after:10.1f}  {avg.fair:10.1f}\n")
        for w in avg.warnings():
            print(f"  Note: {w}")
    else:
        capture = args.capture[0]
        with np.load(capture, allow_pickle=False) as d:
            sweep = "sweep_spec" in d.files
        print(f"Analysing {capture.name} ...")
        rep = load_sweep_capture(capture, band=band) if sweep else load_music_capture(capture, band)
        corr = design_correction(rep.f, rep.h_room if sweep else rep.h, band, source=capture.name,
                                 label=args.label or rep.info.get("channel", ""), mic=mic_title(rep.info),
                                 dips=of_sweep(rep, band, args.smooth) if sweep and not args.fill_dips else None, **limits)
    path = corr.save(CAPTURE_DIR.parent / "corrections")
    inb = (corr.f >= band[0]) & (corr.f <= band[1])
    rows = [
        ("Band", f"{band[0]:.0f} to {band[1]:.0f} Hz, smoothing 1/{corr.fraction} octave"),
        ("Flatness before, rms", f"{corr.unevenness(corr.before_db):.1f} dB"),
        ("Flatness predicted, rms", f"{corr.unevenness(corr.predicted_db):.1f} dB"),
        ("Gain range in band", f"{np.min(corr.gain_db[inb]):+.1f} to {np.max(corr.gain_db[inb]):+.1f} dB "
                               f"(limits +{corr.max_boost_db:.0f} / -{corr.max_cut_db:.0f})"),
        ("Target", corr.target),
        ("Dips left alone", ", ".join(f"{d['hz']:.0f} Hz ({d['why']})" for d in corr.dips) or "none"),
        ("Saved correction", str(path)),
    ]
    if args.song:
        out = args.out or (CAPTURE_DIR.parent / "corrected" / f"{args.song.stem} (corrected).wav")
        if Path(out).resolve() == args.song.resolve():
            print("Refusing to overwrite the original song: choose another --out")
            return 2
        info = export_corrected_wav(corr, args.song, Path(out))
        rows += [
            ("Corrected song", info["path"]),
            ("Format", f"{info['seconds']:.1f} s, {info['channels']} channels, {info['sample_rate']} Hz, {info['bits']} bit"),
            ("Level trim", f"{info['trim_db']:.1f} dB (peak {info['peak_before_dbfs']:.1f} -> {info['peak_after_dbfs']:.1f} dBFS)"),
        ]
    width = max(len(r[0]) for r in rows)
    for name, val in rows:
        print(f"  {name:<{width}}  {val}")
    return 0


def cmd_sweep(args) -> int:
    """Play a logarithmic sine sweep, record it, and report the response and the harmonic distortion."""
    from .sweep import SweepSpec, analyze_sweep, build_sweep_schedule, save_sweep_capture

    try:
        spec = SweepSpec(dur=args.dur, level_dbfs=args.level, treble_relief_db=args.relief,
                         pilot_hz=args.pilot, pilot_dbfs=args.pilot_level, lead_in_s=args.lead_in)
    except ValueError as err:
        print(f"Not played: {err}")
        return 2
    sched = build_sweep_schedule(args.fs, spec)
    if args.sim:
        from .sim import simulate_chain

        rec, _ = simulate_chain(sched.samples, args.fs, args.fs, ppm=args.ppm, nonlinearity=0.3, noise_dbfs=-75.0)
        fs_rec = args.fs
        info = {"source": f"simulation, {args.ppm:+.1f} ppm, with distortion"}
    else:
        from .audio_io import ExclusiveModeError, SilentInputError, find_device, play_record

        out_dev = find_device(args.out, "output")
        in_dev = _input_device(getattr(args, "in"))
        fs_rec = int(in_dev.default_fs)
        print(f"Playing a {spec.dur:.0f} s sweep at {spec.level_dbfs:.0f} dBFS on '{out_dev.name}', "
              f"recording '{in_dev.name}' ...")
        try:
            cap = play_record(out_dev, in_dev, sched.samples, args.fs, fs_rec,
                              out_channel=args.channel, prefer_exclusive=not args.shared)
        except (SilentInputError, ExclusiveModeError) as err:
            print(f"Aborted: {err}")
            return 2
        rec = cap.rec
        info = {"source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
                "out_mode": cap.out_mode, "in_mode": cap.in_mode, "stream_flags": cap.flags(),
                "channel": ("Left", "Right")[args.channel] if args.channel in (0, 1) else f"Channel {args.channel}"}
        if not _add_calibration(args, in_dev.name, info):
            return 2
    # Saved before it is analysed, so a recording is never lost to a refused analysis.
    path = save_sweep_capture(CAPTURE_DIR, spec, args.fs, np.asarray(rec), fs_rec, {}, info)
    try:
        rep = analyze_sweep(sched, spec, rec, fs_rec, info, args.gate)
    except ValueError as err:
        print(f"Not analysed: {err}")
        print(f"The recording is kept in {path}")
        return 2
    s = rep.summary()

    def pc(db):
        return f"{db:.1f} dB ({100 * 10 ** (db / 20):.2f} %)"

    floor = float(rep.hd_noise_db[int(np.argmin(np.abs(rep.hd_f - 1000.0)))])
    rows = [
        ("Sweep", f"{s['sweep_hz'][0]:.0f} Hz to {s['sweep_hz'][1]:.0f} Hz in {s['sweep_s']:.0f} s, "
                  f"{s['level_dbfs']:.0f} dBFS, treble relief {s['treble_relief_db']:.0f} dB"),
        ("Markers found", f"{s['markers_found']} of {s['markers_total']}"),
        ("Clock drift", f"{s['drift_ppm']:+.2f} ppm"),
        ("Timing steps", rep.timing_text()[0]),
        *([("Timing pilot", f"{s['pilot_hz']:.0f} Hz, {s['pilot_snr_db']:.0f} dB over noise, rate {s['pilot_rate_ppm']:+.2f} ppm, "
                            f"scatter {s['pilot_scatter_us']:.2f} us")] if s["pilot_found"] else []),
        ("Explained by the linear response", f"{s['explained_pct']:.2f} %"),
        ("Direct sound over noise", f"{s['snr_db']:.1f} dB"),
        ("Recording peak", f"{s['rec_peak_dbfs']:.1f} dBFS" + ("  CLIPPED" if s["clipped"] else "")),
        ("Flatness in band, with room", f"{s['flatness_db']:.1f} dB rms ({s['band_hz'][0]:.0f} to {s['band_hz'][1]:.0f} Hz)"),
        ("Gate / speaker alone valid from", f"{s['gate_ms']:.1f} ms / {s['valid_from_hz']:.0f} Hz"),
        ("2nd harmonic at 1 kHz", pc(s["hd2_1k_db"])),
        ("3rd harmonic at 1 kHz", pc(s["hd3_1k_db"])),
        ("Total at 1 kHz", pc(s["thd_1k_db"])),
        ("Noise alone would read", pc(floor)),
        ("Microphone calibration", s["mic_calibration"]),
    ]
    for k in ("out_mode", "in_mode", "stream_flags"):
        if k in info:
            rows.append((k.replace("_", " "), str(info[k])))
    width = max(len(r[0]) for r in rows)
    for name, val in rows:
        print(f"  {name:<{width}}  {val}")
    print(f"Saved {path}")
    return 0


def cmd_distortion(args) -> int:
    """Measure a speaker's own distortion, fit the model that cancels it, and test the cancelling."""
    from .distortion import DistortionModel, TestSpec, hardware_player, run_distortion, save_recording, simulated_player

    side = ("Left", "Right")[args.channel] if args.channel in (0, 1) else f"Channel {args.channel}"
    try:
        spec = TestSpec(level_dbfs=args.level, dur=args.dur, lead_in_s=args.lead_in)
        model = DistortionModel.load(args.model) if args.model else None
    except (ValueError, OSError) as err:
        print(f"Not played: {err}")
        return 2
    if args.sim:
        play = simulated_player(args.fs, args.ppm, side)
    else:
        from .audio_io import find_device

        out_dev, in_dev = find_device(args.out, "output"), _input_device(getattr(args, "in"))
        extra = {}
        if not _add_calibration(args, in_dev.name, extra):
            return 2
        print(f"Playing on '{out_dev.name}', {side}, at {spec.level_dbfs:.0f} dBFS; recording '{in_dev.name}'.")
        play = hardware_player(out_dev, in_dev, args.fs, args.channel, not args.shared, extra)

    def keep(kind, rec, fs_rec, info):
        if not args.sim:
            print(f"Recording kept in {save_recording(CAPTURE_DIR, kind, spec, args.fs, rec, fs_rec, info)}")

    try:
        res = run_distortion(play, args.fs, spec, model, args.label or side, say=lambda t: print(t, flush=True), keep=keep)
    except ValueError as err:
        print(f"Stopped: {err}")
        return 2
    m = res.model
    print(f"\n  {'dB, relative to the tones played':46}{'plain':>8}{'corrected':>11}{'lower by':>10}")
    for r in res.rows():
        after = f"{r['after']:11.1f}{r['before'] - r['after']:10.1f}" if res.corrected else f"{'-':>11}{'-':>10}"
        print(f"  {r['what']:46}{r['before']:8.1f}{after}")
    print("  Noise alone would read, 2nd harmonic: " + ", ".join(
        f"{n:.0f}" for n in (_band_median(res.plain.f, res.plain.noise_db, lo, hi) for lo, hi in ((40, 60), (60, 100), (100, 200), (200, 500)))) + " dB")
    print(f"  Model: panel resonance {m.f0:.0f} Hz, q {m.q:.2f}; leaves {100 * m.probe_error:.0f} % of the sum and difference tones unexplained")
    if not m.trusted:
        print("No correction: the model does not explain what was heard. Either there is too little distortion to measure at this\n"
              "level, or it does not come from the panel's movement: the microphone or the receiver may be making it.")
        return 1
    if not args.model:
        if args.sim and not args.save:
            print("Simulation: the model is not saved")
        else:
            print(f"Saved {m.save(args.save or CAPTURE_DIR.parent / 'corrections')}")
    return 0


def _band_median(f, v, lo, hi) -> float:
    sel = (f >= lo) & (f < hi) & np.isfinite(v)
    return float(np.median(v[sel])) if np.any(sel) else float("nan")


def cmd_export(args) -> int:
    """Write corrected copies of stereo songs, each channel through the correction measured for its speaker."""
    from .batch import Job, correct_songs, find_songs, is_corrected_copy, plan
    from .correct import Correction

    left, right = Correction.load(args.left), Correction.load(args.right)
    models = None
    if args.distortion:
        from .distortion import DistortionModel

        models = [DistortionModel.load(p) for p in args.distortion]
        for side, m in zip(("Left", "Right"), models):
            print(f"  Distortion, {side.lower():5}  {m.label or 'no label'}: {Path(m.path).stem}, for a volume {args.volume:+.1f} dB from when it was measured")
    elif args.volume:
        print("--volume only means something together with --distortion")
        return 2
    songs, left_out = find_songs(args.song)
    for q in left_out:
        print(f"  {q.name}: skipped, " + ("it is already a corrected copy" if is_corrected_copy(q) else "it is not a WAV file"))
    if not songs:
        print("No WAV files found")
        return 2
    if args.out and len(songs) > 1:
        print("--out names one file, so it takes one song: use --out-dir for several")
        return 2
    out_dir = args.out_dir or (CAPTURE_DIR.parent / "corrected")
    jobs = plan(songs, out_dir, args.suffix)
    if args.out:
        same = Path(args.out).resolve() == songs[0].resolve()
        jobs = [Job(songs[0], Path(args.out), problem="it would replace the original" if same else jobs[0].problem)]
    print(f"  Left channel   {left.title}: {left.name}, from {left.source or 'unknown run'}")
    print(f"  Right channel  {right.title}: {right.name}, from {right.source or 'unknown run'}")

    def report(k, res):
        if not res["ok"]:
            print(f"  {jobs[k].song.name}: not written, {res['message']}")
            return
        info = res["info"]
        print(f"  {Path(info['path']).name}")
        print(f"      {info['seconds']:.0f} s, {info['channels']} channels, {info['sample_rate']} Hz, {info['bits']} bit; "
              f"trim {info['trim_db']:.1f} dB (peak {info['peak_before_dbfs']:.1f} -> {info['peak_after_dbfs']:.1f} dBFS)")
        for side, d in zip(("left", "right"), info["distortion"] or ()):
            print(f"      distortion, {side}: {100 * d['share']:.0f} % of the correction used; panel movement reaches "
                  f"{d['movement_db']:+.1f} dB of what was measured, and is beyond it {d['beyond_measured_pct']:.1f} % of the time")

    results = correct_songs(left, right, jobs, on_result=report, distortion=models, volume_db=args.volume)
    done = sum(1 for r in results if r and r["ok"])
    failed = len(results) - done
    print(f"{done} written to {Path(args.out).parent if args.out else out_dir}" + (f", {failed} not written" if failed else ""))
    return 0 if done and not failed else 2


def cmd_apo(args) -> int:
    """Write a left and a right correction as files for Equalizer APO, the system-wide equaliser."""
    from .apo import RATES, export_apo
    from .correct import Correction

    left, right = Correction.load(args.left), Correction.load(args.right)
    out_dir = args.out_dir or (CAPTURE_DIR.parent / "equalizer_apo")
    info = export_apo(left, right, out_dir, args.name, args.device or "", args.rates or RATES, args.preamp)
    rows = [
        ("Left speaker", f"{left.title}: {left.name}"),
        ("Right speaker", f"{right.title}: {right.name}"),
        ("Folder", str(info["folder"])),
        ("Exact filter at", ", ".join(f"{fs} Hz" for fs in info["rates"]) or "no rate: graphic equaliser only"),
        ("Headroom", f"{info['preamp_db']:.1f} dB"),
        ("Device line", info["device"] or "none: every device Equalizer APO is installed on"),
        ("Line for config.txt", info["include"]),
    ]
    width = max(len(r[0]) for r in rows)
    for name, val in rows:
        print(f"  {name:<{width}}  {val}")
    print("README.txt in that folder says how to put it to use.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="speakercal")
    sub = p.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("sweep", help="play a sine sweep; report the response, the speaker alone, and distortion")
    w.add_argument("--dur", type=float, default=8.0, help="length of the sweep, s")
    w.add_argument("--level", type=float, default=-30.0, help="sweep level, dBFS (cannot exceed -20)")
    w.add_argument("--relief", type=float, default=6.0, help="how much quieter the sweep is above 3 kHz, dB")
    w.add_argument("--gate", type=float, default=5.0, help="gate for the speaker-alone response, ms")
    w.add_argument("--pilot", type=float, default=12000.0,
                   help="timing pilot, Hz: a quiet steady tone played with the sweep, from which lost or repeated "
                        "samples are found and undone (0: none)")
    w.add_argument("--pilot-level", type=float, default=-40.0, help="pilot level, dBFS (cannot exceed -30)")
    w.add_argument("--lead-in", type=float, default=0.5,
                   help="seconds before the first marker (0.5; about 10 for a Bluetooth speaker, which needs time to wake and settle)")
    w.add_argument("--fs", type=int, default=48000, help="playback sample rate")
    w.add_argument("--out", default="realtek")
    w.add_argument("--in", default="auto", help="input device name fragment (default: the UMIK if connected, else the fifine)")
    w.add_argument("--cal", default="auto", help=CAL_HELP)
    w.add_argument("--channel", type=int, default=0)
    w.add_argument("--shared", action="store_true", help="go through the Windows mixer (shared mode) instead of exclusive mode")
    w.add_argument("--sim", action="store_true")
    w.add_argument("--ppm", type=float, default=100.0)
    w.set_defaults(func=cmd_sweep)

    a = sub.add_parser("apo", help="write a left and a right correction as files for Equalizer APO")
    a.add_argument("--left", type=Path, required=True, help="correction for the left speaker (.npz)")
    a.add_argument("--right", type=Path, required=True, help="correction for the right speaker (.npz)")
    a.add_argument("--name", default="speakercal", help="name of the folder and files (letters, digits, - and _ are kept)")
    a.add_argument("--device", help='words from the playback device name, e.g. "RR2160"; omit to apply to every device')
    a.add_argument("--rates", type=int, nargs="*", help="sample rates to write the exact filter for (default 44100 48000 88200 96000)")
    a.add_argument("--preamp", type=float, help="headroom in dB (default: the largest boost, rounded up to 0.5 dB)")
    a.add_argument("--out-dir", type=Path, help="where the folder goes (default: equalizer_apo\\)")
    a.set_defaults(func=cmd_apo)

    e = sub.add_parser("export", help="write a corrected stereo song, each channel through its own correction")
    e.add_argument("--song", nargs="+", required=True, help="stereo WAV files, folders of them, or wildcards")
    e.add_argument("--left", type=Path, required=True, help="correction for the left speaker (.npz)")
    e.add_argument("--right", type=Path, required=True, help="correction for the right speaker (.npz)")
    e.add_argument("--out", type=Path, help="exact file to write, for one song")
    e.add_argument("--out-dir", type=Path, help="folder to write to (default: corrected\\)")
    e.add_argument("--suffix", default="corrected", help="what goes in brackets after the song's name (default: corrected)")
    e.add_argument("--distortion", type=Path, nargs=2, metavar=("LEFT", "RIGHT"),
                   help="also take out each speaker's distortion, with these models (from the distortion command)")
    e.add_argument("--volume", type=float, default=0.0, metavar="DB",
                   help="with --distortion: how much higher (+) or lower (-) the volume control will be than in the measurement, dB")
    e.set_defaults(func=cmd_export)

    x = sub.add_parser("distortion", help="measure a speaker's own distortion and test cancelling it beforehand")
    x.add_argument("--level", type=float, default=-26.0, help="test level, dBFS (cannot exceed -20)")
    x.add_argument("--dur", type=float, default=10.0, help="sweep length, s")
    x.add_argument("--model", type=Path, help="test this saved model instead of fitting a new one, for example at another level")
    x.add_argument("--save", type=Path, help="folder for the model (default: corrections\\)")
    x.add_argument("--label", default="", help="what the model is for (default: Left or Right)")
    x.add_argument("--lead-in", type=float, default=0.5, help="seconds before the first marker")
    x.add_argument("--fs", type=int, default=48000, help="playback sample rate")
    x.add_argument("--out", default="realtek")
    x.add_argument("--in", default="auto", help="input device name fragment (default: the UMIK if connected, else the fifine)")
    x.add_argument("--cal", default="auto", help=CAL_HELP)
    x.add_argument("--channel", type=int, default=0, help="0: left speaker, 1: right")
    x.add_argument("--shared", action="store_true", help="go through the Windows mixer, and so through Equalizer APO if it is on")
    x.add_argument("--sim", action="store_true", help="a simulated panel that distorts; no sound")
    x.add_argument("--ppm", type=float, default=60.0)
    x.set_defaults(func=cmd_distortion)

    m = sub.add_parser("music", help="play a music excerpt, record it and compare with the original")
    m.add_argument("--file", type=Path, required=True, help="WAV file")
    m.add_argument("--start", type=float, default=30.0, help="excerpt start, s")
    m.add_argument("--dur", type=float, default=30.0, help="excerpt length, s")
    m.add_argument("--peak", type=float, default=-1.0, help="excerpt peak level, dBFS")
    m.add_argument("--passes", type=int, default=1,
                   help="play the excerpt this many times; 2 or more separate noise from the repeatable residual")
    m.add_argument("--correction", type=Path, help="play the excerpt through this saved correction")
    m.add_argument("--fs", type=int, default=48000, help="playback sample rate")
    m.add_argument("--out", default="realtek")
    m.add_argument("--in", default="auto", help="input device name fragment (default: the UMIK if connected, else the fifine)")
    m.add_argument("--cal", default="auto", help=CAL_HELP)
    m.add_argument("--channel", type=int, default=0)
    m.add_argument("--shared", action="store_true", help="go through the Windows mixer (shared mode) instead of exclusive mode")
    m.add_argument("--sim", action="store_true")
    m.add_argument("--ppm", type=float, default=35.0)
    m.set_defaults(func=cmd_music)

    c = sub.add_parser("correct", help="design a correction from a music or sweep capture; optionally write a corrected song")
    c.add_argument("--capture", type=Path, nargs="+", required=True,
                   help="music or sweep capture (.npz) to design from; or several sweeps of one speaker from different "
                        "microphone positions, to average")
    c.add_argument("--song", type=Path, help="WAV file to write a corrected copy of")
    c.add_argument("--out", type=Path, help="where to write it (default: corrected\\<name> (corrected).wav)")
    c.add_argument("--band", type=float, nargs=2, default=[200.0, 8000.0], metavar=("LO", "HI"),
                   help="band to correct, Hz")
    c.add_argument("--max-boost", type=float, default=12.0, help="largest boost, dB")
    c.add_argument("--max-cut", type=float, default=24.0, help="largest cut, dB")
    c.add_argument("--smooth", type=int, default=6, help="smoothing, 1/N octave")
    c.add_argument("--label", default="", help="what the correction is for, e.g. Left (default: the channel of the capture)")
    c.add_argument("--slope", type=float, default=0.0, help="target slope, dB per octave: 0 is flat, -1 falls 1 dB per octave")
    c.add_argument("--curve", type=Path, help="text file with the target's shape: a frequency and a level in dB per line")
    c.add_argument("--fill-dips", action="store_true",
                   help="boost every dip up to the limit, those that reflections make included (sweeps only)")
    c.set_defaults(func=cmd_correct)

    sub.add_parser("devices", help="list audio devices").set_defaults(func=cmd_devices)

    s = sub.add_parser("sync", help="run a synchronization test")
    s.add_argument("--sim", action="store_true", help="use the simulated chain instead of hardware")
    s.add_argument("--out", default="realtek", help="output device name fragment")
    s.add_argument("--in", default="auto", help="input device name fragment (default: the UMIK if connected, else the fifine)")
    s.add_argument("--channel", type=int, default=0, help="output channel to drive (0 = left)")
    s.add_argument("--shared", action="store_true", help="go through the Windows mixer (shared mode) instead of exclusive mode")
    s.add_argument("--fs", type=int, default=48000, help="playback sample rate")
    s.add_argument("--fs-rec", type=int, default=0, help="recording sample rate (default: device default)")
    s.add_argument("--markers", type=int, default=12)
    s.add_argument("--interval", type=float, default=1.0, help="seconds between markers")
    s.add_argument("--tone", type=float, default=997.0, help="test tone, Hz (997 does not repeat in step with audio buffers)")
    s.add_argument("--tone-level", type=float, default=-20.0, help="dBFS")
    s.add_argument("--marker-level", type=float, default=-12.0, help="dBFS")
    s.add_argument("--ppm", type=float, default=35.0, help="simulated drift")
    s.add_argument("--noise", type=float, default=-60.0, help="simulated noise, dBFS rms")
    s.add_argument("--dropout", type=float, default=None, help="simulate a dropout at this recording time, s")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_sync)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
