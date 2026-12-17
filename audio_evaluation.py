# Valutazione del pitch, degli onset e degli eventi MIDI rispetto al riferimento.
# Le metriche note-based utilizzano mir_eval; quelle frame-based confrontano le altezze.

from dataclasses import dataclass

import numpy as np
import librosa
import mir_eval

METRIC_NAMES = {
    "note": "Note con offset",
    "note_without_offset": "Note senza offset",
    "frame": "Event Frame-based",
}


@dataclass
class AudioElaborationMethodStats:
    method_name: str
    predicted_notes: list
    precision: float
    recall: float
    f1 : float

class AudioEvaluator:

    def __init__(self, original_notes):

        self.original_notes = original_notes

        # Converto le note originali nel formato richiesto
        # dalla libreria mir_eval.
        self.ref_intervals, self.ref_pitches = \
            self._prepare_notes(original_notes)

    @staticmethod
    def _prepare_notes(notes):

        # Creo una matrice contenente onset e offset
        # di ciascuna nota musicale.
        intervals = np.array(
            [[note.start, note.end] for note in notes],
            dtype=float
        ).reshape(-1, 2)

        # Recupero i numeri MIDI delle note.
        midi_pitches = np.array(
            [note.pitch for note in notes],
            dtype=float
        )

        # Altezze espresse in Hz
        pitches = librosa.midi_to_hz(midi_pitches)

        return intervals, pitches

    def evaluate(self, predicted_notes, consider_offset=True, onset_tolerance=0.05):
        # Matching uno-a-uno: pitch 50 cent, onset 50 ms di default,
        # offset opzionale con tolleranza max(50 ms, 20% durata originale).
        # Preparo le note predette per la valutazione.
        est_intervals, est_pitches = \
            self._prepare_notes(predicted_notes)

        offset_ratio = 0.2 if consider_offset else None

        precision, recall, f1, _ = (mir_eval.transcription.precision_recall_f1_overlap
            (
                self.ref_intervals,
                self.ref_pitches,
                est_intervals,
                est_pitches,
                onset_tolerance=onset_tolerance,
                pitch_tolerance=50.0,
                offset_ratio=offset_ratio,
                offset_min_tolerance=0.05
            )
        )

        return AudioElaborationMethodStats(
            "",
            predicted_notes=predicted_notes,
            precision=precision,
            recall=recall,
            f1=f1
        )

    def match_notes(self, predicted_notes, consider_offset=True, onset_tolerance=0.05):
        # Coppie di indici (riferimento, predizione), con le tolleranze di evaluate.
        intervals, pitches = self._prepare_notes(predicted_notes)
        return mir_eval.transcription.match_notes(
            self.ref_intervals, self.ref_pitches, intervals, pitches,
            onset_tolerance=onset_tolerance, pitch_tolerance=50.0,
            offset_ratio=0.2 if consider_offset else None, offset_min_tolerance=0.05
        )

    def evaluate_all(self, notes, frame_times, duration):
        return {
            "note": self.evaluate(notes, consider_offset=True),
            "note_without_offset": self.evaluate(notes, consider_offset=False),
            "frame": self.evaluate_event_frames(notes, frame_times, duration),
        }

    def reference_frames(self, frame_times):

        # Creo una matrice X * Y, dove X= NumeroDiFrame Y = NumeroPossibiliNoteMidi
        reference = np.zeros(
            (len(frame_times), 128),
            dtype=bool
        )

        for note in self.original_notes:

            # Individuo i frame in cui la nota è attiva.
            active_frames = (
                (frame_times >= note.start) &
                (frame_times < note.end)
            )

            reference[active_frames, note.pitch] = True

        return reference

    def evaluate_frames(self, pitch_result, audio_duration):
        # Metrica storica monofonica: al massimo un successo per frame attivo.
        # Il recall conta i frame attivi, non tutte le note simultanee.
        # Escludo eventuali frame al di fuori della durata audio.
        valid_frames = pitch_result.times < audio_duration

        times = pitch_result.times[valid_frames]
        predicted = pitch_result.midi_notes[valid_frames]

        reference = self.reference_frames(times)

        # Frame in cui è realmente presente almeno una nota.
        ref_active = reference.any(axis=1)

        # Frame in cui ho riconosciuto una nota MIDI valida.
        est_active = (
                np.isfinite(predicted) &
                (predicted >= 0) &
                (predicted <= 127)
        )

        # Frame in cui entrambe le rappresentazioni
        # contengono almeno una nota.
        both_active = ref_active & est_active

        # Verifico la correttezza delle note predette.
        correct = np.zeros(len(times), dtype=bool)

        indices = np.flatnonzero(est_active)

        correct[indices] = reference[
            indices,
            predicted[indices].astype(int)
        ]

        tp = correct.sum()

        precision = tp / est_active.sum() if est_active.any() else 0
        recall = tp / ref_active.sum() if ref_active.any() else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        pitch_accuracy = (
            tp / both_active.sum()
            if both_active.any() else 0
        )

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pitch_accuracy": pitch_accuracy
        }


    def evaluate_onsets(
            self,
            predicted_onsets,
            tolerance=0.05):

        # Recupero gli istanti di inizio delle note originali.
        reference_onsets = np.array([
            note.start for note in self.original_notes
        ])

        # Considero una sola volta gli onset simultanei.
        reference_onsets = np.unique(reference_onsets)

        predicted_onsets = np.sort(predicted_onsets)

        f1, precision, recall = mir_eval.onset.f_measure(
            reference_onsets,
            predicted_onsets,
            window=tolerance
        )

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    def evaluate_event_frames(
            self,
            predicted_notes,
            frame_times,
            audio_duration):

        # Considero solamente i frame interni alla traccia.
        times = frame_times[
            (frame_times >= 0) &
            (frame_times < audio_duration)
            ]

        # Piano roll delle note originali.
        reference = self.reference_frames(times)

        # Piano roll delle note predette.
        estimated = np.zeros(
            (len(times), 128),
            dtype=bool
        )

        for note in predicted_notes:
            active_frames = (
                    (times >= note.start) &
                    (times < note.end)
            )

            estimated[active_frames, note.pitch] = True

        metrics = self.piano_roll_metrics(reference, estimated)

        return AudioElaborationMethodStats(
            method_name="",
            predicted_notes=predicted_notes,
            **metrics
        )

    @staticmethod
    def piano_roll_metrics(reference, estimated):
        # Precision, Recall e F1 sulle coppie (frame, altezza MIDI).
        tp = np.count_nonzero(reference & estimated)
        fp = np.count_nonzero(~reference & estimated)
        fn = np.count_nonzero(reference & ~estimated)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": precision, "recall": recall, "f1": f1}

    def evaluate_polyphonic_frames(self, pitch_result, audio_duration):
        # Valuta il piano roll prima della conversione MIDI, anche nei soli accordi.
        # polyphonic_f1 è None quando il riferimento non contiene note simultanee.
        valid = (pitch_result.times >= 0) & (pitch_result.times < audio_duration)
        reference = self.reference_frames(pitch_result.times[valid])
        estimated = pitch_result.active_notes[valid]
        metrics = self.piano_roll_metrics(reference, estimated)
        polyphonic = reference.sum(axis=1) > 1
        metrics["polyphonic_f1"] = (
            self.piano_roll_metrics(reference[polyphonic], estimated[polyphonic])["f1"]
            if polyphonic.any() else None
        )
        return metrics


def si_sdr(reference, estimated):
    # SI-SDR
    reference = np.asarray(reference, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)

    # Rimuovo la componente continua (media) di entrambi i segnali.
    reference = reference - reference.mean()
    estimated = estimated - estimated.mean()
    reference_energy = np.dot(reference, reference)
    if reference_energy == 0:
        raise ValueError("SI-SDR non definita per un riferimento silenzioso")

    alpha = np.dot(estimated, reference) / reference_energy
    target = alpha * reference
    residual = estimated - target
    target_energy = np.dot(target, target)
    residual_energy = np.dot(residual, residual)
    if target_energy == 0:
        return float("-inf")
    if residual_energy == 0:
        return float("inf")
    return float(10 * np.log10(target_energy / residual_energy))
