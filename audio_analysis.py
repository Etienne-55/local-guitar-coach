import librosa
import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def load_audio(path):
    y, sr = librosa.load(path, sr=22050, mono=True)
    return y, sr

def detect_pitches(y, sr):
    """Returns list of (time_sec, note_name, hz, confidence)"""
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=librosa.note_to_hz('E2'), fmax=librosa.note_to_hz('E6'), sr=sr
    )
    times = librosa.times_like(f0, sr=sr)
    notes = []
    for t, hz, voiced, conf in zip(times, f0, voiced_flag, voiced_prob):
        if voiced and hz is not None and not np.isnan(hz):
            midi = librosa.hz_to_midi(hz)
            note_name = NOTE_NAMES[int(round(midi)) % 12]
            notes.append({"time": round(float(t), 2), "note": note_name,
                          "hz": round(float(hz), 1), "confidence": round(float(conf), 2)})
    return notes

def detect_onsets(y, sr):
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units='time')
    return [round(float(t), 3) for t in onset_frames]

def check_scale(notes, notes_allowed):
    """Flags notes played outside the allowed scale."""
    allowed = set(n.upper() for n in notes_allowed)
    total = len(notes)
    errors = [n for n in notes if n["note"].upper() not in allowed]
    accuracy = round(100 * (total - len(errors)) / total, 1) if total else 0
    return {
        "total_notes_detected": total,
        "out_of_scale_count": len(errors),
        "scale_accuracy_pct": accuracy,
        "out_of_scale_events": errors[:15]  # cap so the prompt stays small
    }

def check_timing(onsets, tempo_bpm):
    """Compares onset times to the nearest expected beat grid."""
    if not onsets or tempo_bpm <= 0:
        return {"note": "no onsets or tempo provided, skipping timing check"}
    beat_interval = 60.0 / tempo_bpm
    deviations = []
    for t in onsets:
        nearest_beat = round(t / beat_interval) * beat_interval
        dev_ms = round((t - nearest_beat) * 1000, 1)
        deviations.append({"time": round(t, 2), "deviation_ms": dev_ms})
    abs_devs = [abs(d["deviation_ms"]) for d in deviations]
    return {
        "avg_deviation_ms": round(sum(abs_devs) / len(abs_devs), 1),
        "worst_events": sorted(deviations, key=lambda d: -abs(d["deviation_ms"]))[:10]
    }

def analyze(path, criteria):
    y, sr = load_audio(path)
    notes = detect_pitches(y, sr)
    onsets = detect_onsets(y, sr)
    scale_result = check_scale(notes, criteria.get("notes_allowed", []))
    timing_result = check_timing(onsets, criteria.get("tempo_bpm", 0))
    return {
        "scale_analysis": scale_result,
        "timing_analysis": timing_result,
        "duration_sec": round(len(y) / sr, 1)
    }
