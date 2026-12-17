from dataclasses import dataclass, replace

import librosa
import numpy as np
import pretty_midi
from scipy.signal import find_peaks
from scipy.ndimage import maximum_filter1d


# ============================================================
# RAPPRESENTAZIONE E RICOSTRUZIONE TEMPORALE DELLE NOTE
# ============================================================

@dataclass
class PitchResult:
    times: np.ndarray
    fundamental_frequencies: np.ndarray
    midi_notes: np.ndarray

    def fill_short_gaps(self, max_gap_frames=2):
        midi_notes = self.midi_notes.copy()
        frequencies = self.fundamental_frequencies.copy()
        source = self.midi_notes

        for i in range(2, len(source) - 2):
            pitch = source[i - 1]
            if not np.isfinite(pitch) or source[i - 2] != pitch:
                continue
            if source[i] == pitch:
                continue

            for gap in range(1, max_gap_frames + 1):
                end = i + gap
                if end + 1 >= len(source):
                    break
                if source[end] == pitch and source[end + 1] == pitch:
                    midi_notes[i:end] = pitch
                    frequencies[i:end] = librosa.midi_to_hz(pitch)
                    break

        return replace(self, midi_notes=midi_notes, fundamental_frequencies=frequencies)

    def to_note_events(self, hop_duration, minimum_duration=0.0, audio_duration=None):

        note_events = []
        current_pitch = None
        note_start = None
        num_frames = len(self.midi_notes)

        # Un frame silenzioso finale chiude l'ultima nota.
        for i in range(num_frames + 1):
            if i < num_frames:
                frame_pitch = self.midi_notes[i]
                frame_time = self.times[i]
                if np.isfinite(frame_pitch) and 0 <= frame_pitch <= 127:
                    frame_pitch = int(frame_pitch)
                else:
                    frame_pitch = None
            else:
                if num_frames == 0:
                    break
                frame_pitch = None
                frame_time = self.times[-1] + hop_duration

            if audio_duration is not None:
                frame_time = min(frame_time, audio_duration)
            if frame_pitch == current_pitch:
                continue

            if current_pitch is not None:
                duration = frame_time - note_start
                if duration > 0 and duration >= minimum_duration:
                    note_events.append(pretty_midi.Note(
                        velocity=80, pitch=current_pitch, start=note_start, end=frame_time
                    ))

            current_pitch = frame_pitch
            note_start = frame_time

        return note_events

    def to_note_events_with_onsets(self, onset_times, hop_duration, audio_duration,
                                   minimum_duration=0.064, lookahead=0.3,
                                   attack_skip=0.096):
        candidates = self.to_note_events(hop_duration, minimum_duration, audio_duration)
        note_events = []
        onset_times = np.unique(onset_times)

        for i, onset in enumerate(onset_times):
            if not 0 <= onset < audio_duration:
                continue
            next_onset = onset_times[i + 1] if i + 1 < len(onset_times) else audio_duration
            search_end = min(onset + lookahead, next_onset, audio_duration)
            search_start = onset + attack_skip
            if search_start >= search_end:
                search_start = onset

            def overlap(note):
                return max(0, min(note.end, search_end) - max(note.start, search_start))

            candidate = max(candidates, key=overlap, default=None)
            if candidate is None or overlap(candidate) <= 0:
                continue
            note_end = min(candidate.end, next_onset, audio_duration)
            if note_end - onset < minimum_duration:
                continue
            note_events.append(pretty_midi.Note(
                velocity=candidate.velocity, pitch=candidate.pitch,
                start=float(onset), end=float(note_end)
            ))

        return note_events


@dataclass
class PolyphonicPitchResult:
    times: np.ndarray
    active_notes: np.ndarray

    def to_note_events(self, hop_duration, minimum_duration=0.0, audio_duration=None,
                       onset_times=None, max_gap_frames=0, onset_tolerance=0.05):
        notes = []
        if onset_times is not None:
            onset_times = np.asarray(onset_times)

        for midi_note in range(128):
            active = self.active_notes[:, midi_note]
            if not np.any(active):
                continue

            # Riutilizzo le tecniche temporali monofoniche per una sola altezza.
            pitch_result = PitchResult(
                times=self.times,
                fundamental_frequencies=np.where(active, librosa.midi_to_hz(midi_note), np.nan),
                midi_notes=np.where(active, float(midi_note), np.nan)
            )
            if max_gap_frames > 0:
                pitch_result = pitch_result.fill_short_gaps(max_gap_frames=max_gap_frames)
            pitch_notes = pitch_result.to_note_events(hop_duration, minimum_duration, audio_duration)

            if onset_times is not None:
                previous_end = 0.0
                for note in pitch_notes:
                    # Vincoli: niente sovrapposizione con la nota precedente della
                    # stessa altezza e niente durata inferiore alla durata minima.
                    candidates = onset_times[
                        (np.abs(onset_times - note.start) <= onset_tolerance) &
                        (onset_times >= previous_end) & (onset_times >= 0) &
                        (onset_times < note.end) &
                        (note.end - onset_times >= minimum_duration)
                    ]
                    if len(candidates) > 0:
                        best_index = np.argmin(np.abs(candidates - note.start))
                        note.start = float(candidates[best_index])
                    previous_end = note.end

            notes.extend(pitch_notes)

        return sorted(notes, key=lambda note: note.start)


class AudioElaborator:
    # ========================================================
    # 1. PREPROCESSING: STFT, RMS E ISTERESI
    # ========================================================

    def __init__(self, audio, sample_rate, n_fft=2048, hop_length=512,
                 window="hann", peak_threshold=0.05, silence_ratio=0.01,
                 silence_release_ratio=None, win_length=None):
        self.audio = np.asarray(audio)
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = window
        self.peak_threshold = peak_threshold
        self.silence_ratio = silence_ratio
        self.win_length = n_fft if win_length is None else win_length

        if self.audio.ndim != 1 or self.audio.size == 0:
            raise ValueError("Il segnale deve essere mono e non vuoto")
        if sample_rate <= 0 or n_fft < 2 or n_fft % 2 or hop_length <= 0:
            raise ValueError("Parametri STFT non validi: usare n_fft pari")
        if not 0 <= peak_threshold <= 1 or not 0 <= silence_ratio <= 1:
            raise ValueError("Le soglie devono essere comprese tra 0 e 1")

        self.stft = librosa.stft(self.audio, n_fft=n_fft, win_length=self.win_length,
                                hop_length=hop_length, window=window, center=True)
        self.magnitudes = np.abs(self.stft)
        self.num_frames = self.stft.shape[1]
        self.frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
        # center=True: i tempi si riferiscono al centro delle finestre.
        self.frame_times = np.arange(self.num_frames) * hop_length / sample_rate

        self.rms = librosa.feature.rms(y=self.audio, frame_length=self.win_length,
                                       hop_length=hop_length, center=True)[0]
        self.silence_threshold = np.max(self.rms) * silence_ratio
        self.silence_release_threshold = None
        if silence_release_ratio is None:
            self.active_frames = self.rms > self.silence_threshold
        else:
            self.silence_release_threshold = np.max(self.rms) * silence_release_ratio
            self.active_frames = self.detect_active_frames_hysteresis(
                activation_ratio=silence_ratio, release_ratio=silence_release_ratio)
        if len(self.active_frames) != self.num_frames:
            raise RuntimeError("Frame RMS e STFT non allineati")

    def detect_active_frames_hysteresis(self, activation_ratio=0.01, release_ratio=0.003):
        if not 0 <= release_ratio <= activation_ratio <= 1:
            raise ValueError("Soglie RMS non valide")
        maximum_rms = np.max(self.rms)
        activation_threshold = maximum_rms * activation_ratio
        release_threshold = maximum_rms * release_ratio
        active_frames = np.zeros(len(self.rms), dtype=bool)
        is_active = False
        for i, rms in enumerate(self.rms):
            if not is_active:
                if rms > activation_threshold:
                    is_active = True
            elif rms <= release_threshold:
                is_active = False
            active_frames[i] = is_active
        return active_frames

    # ========================================================
    # 2. PITCH DETECTION: EVOLUZIONE DEGLI ALGORITMI
    # ========================================================

    def _build_result(self, fundamental_frequencies):
        # Frequenza positiva -> numero MIDI arrotondato; NaN = nessuna nota.
        midi_notes = np.full(self.num_frames, np.nan)
        valid = np.isfinite(fundamental_frequencies) & (fundamental_frequencies > 0)
        midi_notes[valid] = np.round(librosa.hz_to_midi(fundamental_frequencies[valid]))
        return PitchResult(self.frame_times.copy(), fundamental_frequencies, midi_notes)

    def dominant_peak_note_recognize(self):
        fundamental_frequencies = np.full(self.num_frames, np.nan)
        for frame_index in np.flatnonzero(self.active_frames):
            spectrum = self.magnitudes[:, frame_index]
            frequency = self.frequencies[np.argmax(spectrum)]
            if frequency > 0:  # Escludo la componente continua.
                fundamental_frequencies[frame_index] = frequency
        return self._build_result(fundamental_frequencies)

    def median_frequency_note_recognize(self):
        fundamental_frequencies = np.full(self.num_frames, np.nan)
        for frame_index in np.flatnonzero(self.active_frames):
            spectrum = self.magnitudes[:, frame_index]
            peaks, _ = find_peaks(spectrum, height=np.max(spectrum) * self.peak_threshold)
            peak_frequencies = self.frequencies[peaks]
            if len(peak_frequencies) >= 2:
                frequency = np.median(np.diff(peak_frequencies))
            elif len(peak_frequencies) == 1:
                frequency = peak_frequencies[0]
            else:
                continue
            fundamental_frequencies[frame_index] = frequency
        return self._build_result(fundamental_frequencies)

    @staticmethod
    def _harmonic_candidates(minimum_midi, maximum_midi, num_harmonics, harmonic_decay):
        # Una riga per fondamentale candidata, una colonna per armonica.
        candidate_notes = np.arange(minimum_midi, maximum_midi + 1)
        candidate_frequencies = librosa.midi_to_hz(candidate_notes)
        harmonics = np.arange(1, num_harmonics + 1)
        harmonic_weights = 1.0 / (harmonics ** harmonic_decay)
        harmonic_frequencies = candidate_frequencies[:, None] * harmonics[None, :]
        return candidate_notes, candidate_frequencies, harmonic_frequencies, harmonic_weights

    def _harmonic_scores(self, spectrum, harmonic_frequencies, harmonic_weights):
        # Interpolazione lineare tra bin; le frequenze oltre Nyquist valgono zero.
        harmonic_magnitudes = np.interp(
            harmonic_frequencies.flatten(), self.frequencies, spectrum, left=0.0, right=0.0
        ).reshape(harmonic_frequencies.shape)
        return np.sum(harmonic_magnitudes * harmonic_weights, axis=1)

    def harmonic_summation_note_recognize(self, minimum_midi=40, maximum_midi=88,
                                         num_harmonics=3, harmonic_decay=1.0):
        fundamental_frequencies = np.full(self.num_frames, np.nan)
        midi_notes = np.full(self.num_frames, np.nan)
        candidate_notes, frequencies, harmonic_frequencies, weights = self._harmonic_candidates(
            minimum_midi, maximum_midi, num_harmonics, harmonic_decay)

        for frame_index in np.flatnonzero(self.active_frames):
            scores = self._harmonic_scores(self.magnitudes[:, frame_index],
                                            harmonic_frequencies, weights)
            best_index = np.argmax(scores)
            if scores[best_index] <= 0:
                continue
            fundamental_frequencies[frame_index] = frequencies[best_index]
            midi_notes[frame_index] = candidate_notes[best_index]

        return PitchResult(self.frame_times.copy(), fundamental_frequencies, midi_notes)

    def polyphonic_harmonic_summation(self, minimum_midi=40, maximum_midi=88,
                num_harmonics=5, harmonic_decay=0.25,maximum_polyphony=6, minimum_score_ratio=0.50):
        active_notes = np.zeros((self.num_frames, 128), dtype=bool)
        candidate_notes, frequencies, harmonic_frequencies, weights = self._harmonic_candidates(
            minimum_midi, maximum_midi, num_harmonics, harmonic_decay)
        bin_width = self.sample_rate / self.n_fft

        for frame_index in np.flatnonzero(self.active_frames):
            residual = self.magnitudes[:, frame_index].copy()
            first_score = None
            for _ in range(maximum_polyphony):
                scores = self._harmonic_scores(residual, harmonic_frequencies, weights)
                scores[active_notes[frame_index, candidate_notes]] = 0.0
                best_index = np.argmax(scores)
                best_score = scores[best_index]
                if best_score <= 0:
                    break
                if first_score is None:
                    first_score = best_score
                if best_score < first_score * minimum_score_ratio:
                    break

                best_note = candidate_notes[best_index]
                fundamental = frequencies[best_index]
                active_notes[frame_index, best_note] = True

                # Sopprimo il bin centrale e i due adiacenti per lato, per
                # ogni armonica della nota riconosciuta fino a Nyquist.
                maximum_harmonic = int(self.frequencies[-1] / fundamental)
                for h in range(1, maximum_harmonic + 1):
                    bin_index = int(round(fundamental * h / bin_width))
                    start = max(0, bin_index - 2)
                    end = min(len(residual), bin_index + 3)
                    residual[start:end] = 0.0

        return PolyphonicPitchResult(self.frame_times.copy(), active_notes)

    # ========================================================
    # 3. ONSET DETECTION: TECNICA TEMPORALE DI SUPPORTO
    # ========================================================

    def calculate_spectral_flux(self):
        differences = np.diff(self.magnitudes, axis=1)
        spectral_flux = np.sum(np.maximum(differences, 0), axis=0)
        spectral_flux = np.insert(spectral_flux, 0, 0)
        maximum = np.max(spectral_flux)
        if maximum > 0:
            spectral_flux /= maximum
        return spectral_flux

    def detect_onsets(self, prominence=0.1, minimum_distance=0.05):
        spectral_flux = self.calculate_spectral_flux()
        hop_duration = self.hop_length / self.sample_rate
        distance_frames = max(1, int(np.ceil(minimum_distance / hop_duration)))
        peaks, _ = find_peaks(spectral_flux, prominence=prominence, distance=distance_frames)
        return spectral_flux, self.frame_times[peaks]

    def detect_onsets_adaptive(self, relative_prominence=0.15, minimum_prominence=0.04,
                               local_window=0.5, minimum_distance=0.05):
        spectral_flux = self.calculate_spectral_flux()
        hop_duration = self.hop_length / self.sample_rate
        window_frames = max(1, int(round(local_window / hop_duration)))
        if window_frames % 2 == 0:
            window_frames += 1
        local_maximum = maximum_filter1d(spectral_flux, size=window_frames, mode="nearest")
        adaptive_prominence = np.maximum(minimum_prominence, relative_prominence * local_maximum)
        distance_frames = max(1, int(np.ceil(minimum_distance / hop_duration)))
        peaks, _ = find_peaks(spectral_flux, prominence=adaptive_prominence, distance=distance_frames)
        return spectral_flux, self.frame_times[peaks]
