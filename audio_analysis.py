"""Robust, dependency-light music analysis built on librosa.

The analyzer returns estimates and heuristic confidence labels, not probabilities.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SAMPLE_RATE = 22050
HOP_LENGTH = 512
KEY_HOP_LENGTH = 1024
ANALYSIS_LIMIT_SECONDS = 8 * 60
SEGMENT_SECONDS = 45.0
MAX_SEGMENTS = 6

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Key profiles are expressed relative to the tonic (scale degree 0).
KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=float)
KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=float)
TEMPERLEY_MAJOR = np.array([0.75, 0.06, 0.49, 0.08, 0.67, 0.46, 0.10, 0.72, 0.10, 0.37, 0.06, 0.40], dtype=float)
TEMPERLEY_MINOR = np.array([0.71, 0.08, 0.48, 0.62, 0.05, 0.46, 0.11, 0.75, 0.40, 0.07, 0.13, 0.33], dtype=float)

# Camelot notation: minor keys use A, major keys use B.
CAMELOT_MINOR = {"C": "2A", "C#": "9A", "D": "4A", "D#": "11A", "E": "6A", "F": "1A", "F#": "8A", "G": "3A", "G#": "10A", "A": "5A", "A#": "12A", "B": "7A"}
CAMELOT_MAJOR = {"C": "5B", "C#": "12B", "D": "7B", "D#": "2B", "E": "9B", "F": "4B", "F#": "11B", "G": "6B", "G#": "1B", "A": "8B", "A#": "3B", "B": "10B"}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    value = float(np.corrcoef(a, b)[0, 1])
    return value if np.isfinite(value) else 0.0


def _key_candidates(chroma_profile: np.ndarray) -> list[dict[str, Any]]:
    profile = np.asarray(chroma_profile, dtype=float)
    profile = profile - np.mean(profile)
    candidates: list[dict[str, Any]] = []
    for tonic, note in enumerate(NOTES):
        for mode, ks_profile, temperley_profile in (
            ("major", KRUMHANSL_MAJOR, TEMPERLEY_MAJOR),
            ("minor", KRUMHANSL_MINOR, TEMPERLEY_MINOR),
        ):
            shifted_ks = np.roll(ks_profile, tonic)
            shifted_temperley = np.roll(temperley_profile, tonic)
            ks_score = _corr(profile, shifted_ks)
            temperley_score = _corr(profile, shifted_temperley)
            # Two independent tonal templates reduce dependence on one profile.
            score = 0.60 * ks_score + 0.40 * temperley_score
            candidates.append({
                "note": note,
                "mode": mode,
                "score": score,
                "ks_score": ks_score,
                "temperley_score": temperley_score,
            })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def _extract_key_profile(harmonic: np.ndarray, sr: int, librosa: Any, np: Any) -> np.ndarray | None:
    if harmonic.size < int(sr * 8):
        return None
    try:
        tuning = librosa.estimate_tuning(y=harmonic, sr=sr, bins_per_octave=36)
        cqt = librosa.feature.chroma_cqt(
            y=harmonic, sr=sr, hop_length=KEY_HOP_LENGTH,
            bins_per_octave=36, n_octaves=7, tuning=tuning,
        )
        cens = librosa.feature.chroma_cens(
            y=harmonic, sr=sr, hop_length=KEY_HOP_LENGTH,
            bins_per_octave=36, n_octaves=7, tuning=tuning,
        )
        # Normalize each frame before combining the two complementary chroma views.
        cqt = cqt / np.maximum(np.sum(cqt, axis=0, keepdims=True), 1e-9)
        cens = cens / np.maximum(np.sum(cens, axis=0, keepdims=True), 1e-9)
        chroma = 0.65 * cqt + 0.35 * cens

        from scipy.ndimage import median_filter
        chroma = median_filter(chroma, size=(1, 5), mode="nearest")

        rms = librosa.feature.rms(y=harmonic, frame_length=2048, hop_length=KEY_HOP_LENGTH)[0]
        frame_count = min(chroma.shape[1], rms.size)
        chroma = chroma[:, :frame_count]
        rms = rms[:frame_count]
        if frame_count == 0 or float(np.max(rms)) < 1e-5:
            return None

        active = rms >= max(float(np.max(rms)) * 0.025, float(np.percentile(rms, 35)) * 0.20)
        if np.count_nonzero(active) < 20:
            active = rms > float(np.max(rms)) * 0.01
        if np.count_nonzero(active) < 10:
            return None

        weights = np.sqrt(np.maximum(rms[active], 1e-8))
        weights /= np.sum(weights)
        result = np.sum(chroma[:, active] * weights[np.newaxis, :], axis=1)
        if not np.all(np.isfinite(result)) or float(np.std(result)) < 1e-8:
            return None
        return result
    except Exception:
        return None


def _tempo_for_segment(percussive: np.ndarray, sr: int, librosa: Any, np: Any) -> tuple[float | None, float, float | None, float | None]:
    """Combine tempogram, dynamic beat tracking, beat intervals and PLP pulses."""
    onset = librosa.onset.onset_strength(
        y=percussive, sr=sr, hop_length=HOP_LENGTH, aggregate=np.mean,
    )
    if onset.size < int(8 * sr / HOP_LENGTH) or float(np.std(onset)) < 1e-5:
        return None, 0.0, None, None

    onset = librosa.util.normalize(onset.astype(np.float32), norm=np.inf)
    tempo_global = None
    tempo_tracker = None
    interval_tempo = None
    pulse_tempo = None
    regularity = None

    try:
        pulse = librosa.beat.plp(onset_envelope=onset.copy(), sr=sr, hop_length=HOP_LENGTH)
        peaks = np.flatnonzero(librosa.util.localmax(pulse))
        if peaks.size >= 5:
            pulse_intervals = np.diff(peaks).astype(float) * HOP_LENGTH / sr
            pulse_intervals = pulse_intervals[(pulse_intervals >= 0.25) & (pulse_intervals <= 1.6)]
            if pulse_intervals.size >= 4:
                pulse_tempo = 60.0 / float(np.median(pulse_intervals))
                if not (np.isfinite(pulse_tempo) and 40 <= pulse_tempo <= 240):
                    pulse_tempo = None
    except Exception:
        pass

    try:
        tempo_global = float(np.asarray(librosa.feature.tempo(
            onset_envelope=onset.copy(), sr=sr, hop_length=HOP_LENGTH,
            start_bpm=120.0, std_bpm=1.0, max_tempo=240.0, ac_size=8.0,
            aggregate=np.median,
        )).reshape(-1)[0])
        if not (np.isfinite(tempo_global) and 40 <= tempo_global <= 240):
            tempo_global = None
    except Exception:
        pass

    try:
        tempo_value, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset.copy(), sr=sr, hop_length=HOP_LENGTH,
            trim=False, start_bpm=120.0,
        )
        tempo_tracker = float(np.asarray(tempo_value).reshape(-1)[0])
        if not (np.isfinite(tempo_tracker) and 40 <= tempo_tracker <= 240):
            tempo_tracker = None
    except Exception:
        beat_frames = np.array([], dtype=int)

    if len(beat_frames) >= 5:
        intervals = np.diff(beat_frames).astype(float) * HOP_LENGTH / sr
        intervals = intervals[(intervals > 0.20) & (intervals < 2.0)]
        if intervals.size >= 4:
            interval_tempo = 60.0 / float(np.median(intervals))
            cv = float(np.std(intervals) / max(np.mean(intervals), 1e-9))
            regularity = max(0.0, min(1.0, 1.0 - cv))


    available = [v for v in (tempo_global, tempo_tracker, interval_tempo, pulse_tempo) if v is not None]
    if not available:
        return None, 0.0, regularity, tempo_global

    # Very fast tracks can be reported at half-time by autocorrelation/beat tracking.
    # When PLP clearly finds the matching >180 BPM grid, keep that grid and expose
    # the half-time interpretation separately in the UI.
    if (
        pulse_tempo is not None and tempo_global is not None
        and pulse_tempo >= 180 and tempo_global < 120
        and abs((pulse_tempo / 2.0) - tempo_global) / tempo_global <= 0.10
    ):
        # When both grids agree by exactly 2:1, prefer the conventional beat
        # grid as the primary DJ tempo and expose the faster pulse as an
        # alternative. This avoids reporting a 120 BPM track as ~240 BPM.
        estimate = tempo_global
    else:
        filtered = list(available)
        # PLP may count every offbeat as a beat on slower grooves. Do not let a
        # near-exact 2x subdivision replace the main tempo when it is below 180.
        if pulse_tempo is not None and tempo_global is not None:
            ratio = pulse_tempo / tempo_global
            if 1.85 <= ratio <= 2.15 and pulse_tempo <= 180:
                filtered = [v for v in filtered if v != pulse_tempo]
        estimate = float(np.median(filtered or available))

    # Refine the discrete tempogram lag with a parabolic peak interpolation.
    # This reduces the quantization error inherent in integer-frame tempo bins.
    try:
        frame_rate = sr / HOP_LENGTH
        expected_lag = frame_rate * 60.0 / estimate
        max_lag = min(int(frame_rate * 60.0 / 35.0) + 3, onset.size - 2)
        autocorrelation = librosa.autocorrelate(onset, max_size=max_lag)
        center = int(round(expected_lag))
        left = max(2, center - 2)
        right = min(len(autocorrelation) - 2, center + 2)
        if right >= left:
            peak = left + int(np.argmax(autocorrelation[left:right + 1]))
            a, b, c = autocorrelation[peak - 1:peak + 2]
            denominator = a - 2.0 * b + c
            offset = 0.5 * (a - c) / denominator if abs(denominator) > 1e-12 else 0.0
            refined_lag = peak + float(np.clip(offset, -0.5, 0.5))
            if refined_lag > 0:
                estimate = 60.0 * frame_rate / refined_lag
    except Exception:
        pass

    # Compare estimates after folding octave-equivalent beat grids together.
    folded = []
    for value in available:
        if estimate > 180 and value < 120 and abs(value * 2.0 - estimate) / estimate <= 0.10:
            value *= 2.0
        elif estimate < 85 and value > 120 and abs(value / 2.0 - estimate) / estimate <= 0.10:
            value /= 2.0
        folded.append(value)
    folded_values = np.asarray(folded, dtype=float)
    agreement = float(np.mean(np.abs(folded_values - estimate) / max(estimate, 1e-9) <= 0.06))
    if len(folded_values) == 1:
        agreement = 0.45
    return float(estimate), agreement, regularity, tempo_global


def _confidence_label(score: float) -> str:
    if score >= 0.78:
        return "high"
    if score >= 0.56:
        return "medium"
    return "low"


def analyze_waveform(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, Any]:
    """Estimate BPM and key from the whole supplied waveform (up to 8 min recommended)."""
    import librosa
    import numpy as np

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    if y.size < sr * 8:
        return {"bpm": None, "key": None, "bpm_confidence": "low", "key_confidence": "low"}

    duration = y.size / float(sr)
    analysis_duration = min(duration, ANALYSIS_LIMIT_SECONDS)
    y = y[: int(analysis_duration * sr)]

    segment_length = min(SEGMENT_SECONDS, analysis_duration)
    segment_count = min(
        MAX_SEGMENTS,
        max(1, int(np.ceil(max(0.0, analysis_duration - segment_length) / 35.0)) + 1),
    )
    max_start = max(0.0, analysis_duration - segment_length)
    starts = np.linspace(0.0, max_start, num=segment_count) if segment_count > 1 else np.array([0.0])

    bpm_estimates: list[float] = []
    beat_regularity: list[float] = []
    estimator_agreement: list[float] = []
    global_tempos: list[float] = []
    key_profiles: list[np.ndarray] = []
    segment_keys: list[tuple[str, str]] = []

    for start in starts:
        segment = y[int(start * sr): int(min(start + segment_length, analysis_duration) * sr)]
        if segment.size < sr * 12:
            continue
        segment = librosa.util.normalize(segment) if float(np.max(np.abs(segment))) > 1e-6 else segment
        if float(np.max(np.abs(segment))) < 1e-6:
            continue
        try:
            harmonic, percussive = librosa.effects.hpss(segment, margin=(8.0, 3.0))
        except Exception:
            harmonic, percussive = segment, segment

        tempo, agreement, regularity, tempo_global = _tempo_for_segment(percussive, sr, librosa, np)
        if tempo is not None:
            bpm_estimates.append(tempo)
            estimator_agreement.append(agreement)
        if regularity is not None:
            beat_regularity.append(regularity)
        if tempo_global is not None and np.isfinite(tempo_global):
            global_tempos.append(float(tempo_global))

        profile = _extract_key_profile(harmonic, sr, librosa, np)
        if profile is not None:
            key_profiles.append(profile)
            best_segment_key = _key_candidates(profile)[0]
            segment_keys.append((best_segment_key["note"], best_segment_key["mode"]))

    result: dict[str, Any] = {
        "bpm": None,
        "bpm_confidence": "low",
        "bpm_stability": "insufficient-data",
        "bpm_alternative": None,
        "key": None,
        "key_camelot": None,
        "key_confidence": "low",
        "key_alternative": None,
        "analysis_minutes": round(analysis_duration / 60.0, 1),
        "segments_analyzed": len(starts),
    }

    if bpm_estimates:
        values = np.asarray(bpm_estimates, dtype=float)
        bpm = float(np.median(values))
        mad = float(np.median(np.abs(values - bpm)))
        robust_spread = 1.4826 * mad / max(bpm, 1e-9)
        agreement = float(np.mean(np.abs(values - bpm) / max(bpm, 1e-9) <= 0.06))
        regularity_score = float(np.median(beat_regularity)) if beat_regularity else 0.50
        method_score = float(np.median(estimator_agreement)) if estimator_agreement else 0.45
        bpm_score = 0.50 * agreement + 0.30 * method_score + 0.20 * regularity_score
        if robust_spread > 0.12:
            bpm_score *= 0.80
        bpm_score = max(0.0, min(1.0, bpm_score))

        result["bpm"] = round(bpm, 1)
        result["bpm_confidence"] = _confidence_label(bpm_score)
        result["bpm_stability"] = "stable" if robust_spread <= 0.06 else ("slightly-variable" if robust_spread <= 0.12 else "variable")
        result["bpm_spread"] = round(robust_spread * 100, 1)

        # Half-time/double-time interpretations are inherently ambiguous in many genres.
        # Show a conventional alternative rather than silently pretending it is certain.
        if bpm < 85:
            result["bpm_alternative"] = {"value": round(bpm * 2, 1), "label": "double-time"}
        elif bpm > 180:
            result["bpm_alternative"] = {"value": round(bpm / 2, 1), "label": "half-time"}

    if key_profiles:
        aggregate_profile = np.mean(np.vstack(key_profiles), axis=0)
        candidates = _key_candidates(aggregate_profile)
        best, second = candidates[0], candidates[1]
        best_name = f'{best["note"]} {"major" if best["mode"] == "major" else "minor"}'
        camelot = (CAMELOT_MAJOR if best["mode"] == "major" else CAMELOT_MINOR)[best["note"]]
        consensus = sum(1 for note, mode in segment_keys if note == best["note"] and mode == best["mode"]) / max(1, len(segment_keys))
        margin = max(0.0, float(best["score"] - second["score"]))
        margin_score = min(1.0, margin / 0.10)
        key_score = max(0.0, min(1.0, 0.60 * consensus + 0.40 * margin_score))
        result["key"] = best_name
        result["key_camelot"] = camelot
        result["key_confidence"] = _confidence_label(key_score)
        second_name = f'{second["note"]} {"major" if second["mode"] == "major" else "minor"}'
        result["key_alternative"] = second_name if margin < 0.08 else None
        result["key_margin"] = round(margin, 3)
        result["key_consensus"] = round(consensus * 100)

    return result
