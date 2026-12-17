from pathlib import Path
import sys
import audio_plots as ap
import matplotlib.pyplot as plt
import pretty_midi
import librosa

from audio_collector import AudioCollector
from audio_elaboration import AudioElaborator
from audio_evaluation import AudioEvaluator, METRIC_NAMES, si_sdr
from basic_pitch_elaboration import BasicPitchElaborator
from audio_separation import separate_audio


def prepare_audio(audio, sample_rate):
    return AudioElaborator(
        audio, sample_rate, n_fft=2048, win_length=1024, hop_length=128,
        window="hann", peak_threshold=0.05, silence_ratio=0.01,
        silence_release_ratio=0.003
    )


def transcribe_guitar(elaborator, polyphonic=True):
    hop_duration = elaborator.hop_length / elaborator.sample_rate
    audio_duration = len(elaborator.audio) / elaborator.sample_rate
    max_gap_frames = int(round(0.064 / hop_duration))

    # 1. Pitch Detection.
    if polyphonic:
        pitch = elaborator.polyphonic_harmonic_summation(
            minimum_midi=40, maximum_midi=88, num_harmonics=5,
            harmonic_decay=0.25, maximum_polyphony=6, minimum_score_ratio=0.50
        )
    else:
        pitch = elaborator.harmonic_summation_note_recognize(
            minimum_midi=40, maximum_midi=88, num_harmonics=5, harmonic_decay=0.25
        )

    # 2. Onset Detection
    _, onset_times = elaborator.detect_onsets_adaptive(
        relative_prominence=0.15, minimum_prominence=0.12,
        local_window=0.25, minimum_distance=0.032
    )

    # 3. Gap Filling e conversione in eventi MIDI.
    if polyphonic:
        return pitch.to_note_events(
            hop_duration=hop_duration, audio_duration=audio_duration,
            minimum_duration=0.032, onset_times=onset_times,
            max_gap_frames=max_gap_frames, onset_tolerance=0.05
        )

    pitch = pitch.fill_short_gaps(max_gap_frames=max_gap_frames)
    return pitch.to_note_events_with_onsets(
        onset_times=onset_times, hop_duration=hop_duration,
        audio_duration=audio_duration, minimum_duration=0.032,
        lookahead=0.3, attack_skip=0.096
    )


# Dataset predefinito e sottocartelle, condivisi con il validatore.
DATASETS = {
    "development": "Datasets/babyslakh_16k",
    "validation": "Datasets/data/Slakh2100_redux/validation",
    "test": "Datasets/data/Slakh2100_redux/test",
}
OUTPUTS = Path(__file__).parent / "Outputs"


def transcribe_methods(collector, elaborator, include_mono=False, audio_path=None):

    methods = {"poly": True}
    if include_mono:
        methods["mono"] = False

    results = {}
    for name, polyphonic in methods.items():
        midi = pretty_midi.PrettyMIDI()
        guitar = pretty_midi.Instrument(program=24)
        guitar.notes = transcribe_guitar(elaborator, polyphonic)
        midi.instruments.append(guitar)
        results[name] = midi

    _, midi, _ = BasicPitchElaborator().transcribe(
        audio_path if audio_path is not None else collector.guitar_path
    )
    results["basic_pitch"] = midi
    return results


def main():
    # Argomenti semplici: python main.py 2 spectrogram rms
    args = sys.argv[1:]
    allowed = {*DATASETS, "spectrogram", "rms", "onsets", "mono", "original"}
    splits = [arg for arg in args if arg in DATASETS]
    indices = [arg for arg in args if arg.isdecimal()]
    if (any(arg not in allowed and not arg.isdecimal() for arg in args)
            or len(splits) > 1 or len(indices) > 1 or "--help" in args):
        print("Uso: python main.py [development|validation|test] [indice] [spectrogram] [rms] [onsets] [mono]")
        return

    split = splits[0] if splits else "validation"
    track_index = int(indices[0]) if indices else 0

    # 1. Caricamento dei riferimenti, utilizzati soltanto per la valutazione.
    collector = AudioCollector(DATASETS[split], track_index)
    original_guitar, original_sr = collector.collect_guitar()
    evaluator = AudioEvaluator(collector.collect_original_notes())
    mix_path = next((collector.track_path / name for name in ("mix.flac", "mix.wav")
                     if (collector.track_path / name).is_file()), None)
    if mix_path is None:
        raise FileNotFoundError(f"Mix assente in {collector.track_path}. \nEseguire hugging_face_tracks_collection.py")

    print(f"Traccia: {collector.track_path.name}/{collector.stem_k} | "
          f"Note originali: {len(evaluator.original_notes)}")

    # 2. Selezione della sorgente audio da trascrivere
    # #  Eventuale separazione e salvataggio di tutte le sorgenti.
    if "original" in args:
        audio_path = collector.guitar_path
        audio = original_guitar
        sample_rate = original_sr
        source = "original_input"
    else:
        stems = separate_audio(
            mix_path,
            OUTPUTS / "separated" / split / collector.track_path.name
        )

        audio_path = stems["guitar"]

        audio, sample_rate = librosa.load(
            audio_path, sr=16000, mono=True
        )

        source = "demucs"

    # Valutazione della separazione delle sorgenti.
    if source == "demucs":
        mix, _ = librosa.load(mix_path, sr=sample_rate, mono=True)

        lengths = [len(original_guitar), len(mix), len(audio)]

        if max(lengths) - min(lengths) > round(sample_rate * 0.008):
            raise ValueError("Durate audio incompatibili")

        n = min(lengths)

        si_sdr_mix = si_sdr(original_guitar[:n], mix[:n])
        si_sdr_demucs = si_sdr(original_guitar[:n], audio[:n])
        si_sdri = si_sdr_demucs - si_sdr_mix

        print("\n--- Source Separation Evaluation ---")
        print(f"SI-SDR Mix: {si_sdr_mix:.2f} dB")
        print(f"SI-SDR Demucs: {si_sdr_demucs:.2f} dB")
        print(f"SI-SDR Improvement: {si_sdri:+.2f} dB")


    duration = len(audio) / sample_rate
    elaborator = prepare_audio(audio, sample_rate)
    midis = transcribe_methods(collector, elaborator, include_mono="mono" in args,
                              audio_path=audio_path)
    OUTPUTS.mkdir(exist_ok=True)
    results, evaluations = {}, {}
    for method, midi in midis.items():
        midi.write(str(OUTPUTS / f"{collector.track_path.name}_{collector.stem_k}_{method}_{source}.mid"))
        notes = [note for instrument in midi.instruments for note in instrument.notes]
        results[method] = notes
        evaluations[method] = evaluator.evaluate_all(notes, elaborator.frame_times, duration)
        print(f"\n{method}: {len(notes)} note predette")
        for name, stats in evaluations[method].items():
            print(f"{METRIC_NAMES[name]}: P={stats.precision:.4f} R={stats.recall:.4f} F1={stats.f1:.4f}")

    # 4. Prima Grafici opzionali, poi i due grafici predefiniti.
    for arg in dict.fromkeys(args):
        if arg == "spectrogram":
            mix, mix_sr = librosa.load(mix_path, sr=16000, mono=True)
            ap.plot_spectrogram(prepare_audio(mix, mix_sr),prepare_audio(original_guitar, original_sr),elaborator)
        elif arg == "rms":
            ap.plot_rms(elaborator)
        elif arg == "onsets":
            flux, onsets = elaborator.detect_onsets_adaptive(.15, .12, .25, .032)
            ap.plot_spectral_flux(elaborator, flux, onsets, evaluator.original_notes)
    if source == "demucs":
        ap.plot_separation(si_sdr_mix, si_sdr_demucs)
    ap.plot_comparison(evaluator, results)
    ap.plot_metrics(evaluations)
    plt.show()


if __name__ == "__main__":
    main()
