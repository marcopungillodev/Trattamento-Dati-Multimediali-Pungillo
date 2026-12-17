import csv
import sys
from pathlib import Path
from statistics import mean

import librosa
import numpy as np

from audio_collector import AudioCollector
from audio_evaluation import AudioEvaluator, si_sdr
from main import DATASETS, OUTPUTS, prepare_audio, transcribe_methods


def validate_polyphony(elaborator, evaluator):
    duration = len(elaborator.audio) / elaborator.sample_rate
    rows = []
    for ratio in [.10, .20, .30, .40, .50, .60, .70, .80, .90]:
        pitch = elaborator.polyphonic_harmonic_summation(
            minimum_midi=40, maximum_midi=88, num_harmonics=5,
            harmonic_decay=.25, maximum_polyphony=6, minimum_score_ratio=ratio
        )
        rows.append({"score_ratio": ratio, **evaluator.evaluate_polyphonic_frames(pitch, duration)})
    return rows


def evaluate_transcription(collector, elaborator, evaluator, audio_path, source, times, duration):
    # Stessa griglia temporale e stesso MIDI di riferimento per entrambi i metodi.
    counts = evaluator.reference_frames(times).sum(axis=1)
    active = counts > 0
    rows = []
    for method, midi in transcribe_methods(collector, elaborator, audio_path=audio_path).items():
        notes = [note for instrument in midi.instruments for note in instrument.notes]
        metrics = evaluator.evaluate_all(notes, times, duration)
        rows.append({
            "source": source, "method": method, "predicted_notes": len(notes),
            **{f"{name}_{metric}": getattr(stats, metric)
               for name, stats in metrics.items()
               for metric in ("precision", "recall", "f1")},
            "original_notes": len(evaluator.original_notes),
            "max_polyphony": int(counts.max()) if len(counts) else 0,
            "polyphonic_fraction": float((counts > 1).sum() / active.sum()) if active.any() else 0.,
        })
    return rows


def evaluate_separation(collector, original, sr, split):
    from audio_separation import separate_audio

    mix_path = next((collector.track_path / name for name in ("mix.flac", "mix.wav")
                     if (collector.track_path / name).is_file()), None)
    if mix_path is None:
        raise FileNotFoundError(f"Mix assente in {collector.track_path}: esegui hugging_face_tracks_collection.py")

    stems = separate_audio(mix_path, OUTPUTS / "separated" / split / collector.track_path.name)
    guitar_path = stems["guitar"]
    guitar, _ = librosa.load(guitar_path, sr=sr, mono=True)
    mix, _ = librosa.load(mix_path, sr=sr, mono=True)

    # Accetto soltanto piccoli scarti di lunghezza dovuti al ricampionamento.
    # Nessuno spostamento temporale o riallineamento ottimizzato sul riferimento.
    lengths = [len(original), len(guitar), len(mix)]
    if max(lengths) - min(lengths) > round(sr * .008):
        raise ValueError(f"Durate audio incompatibili in {collector.track_path.name}: {lengths}")
    n = min(lengths)
    baseline = si_sdr(original[:n], mix[:n])
    separated = si_sdr(original[:n], guitar[:n])
    return guitar, guitar_path, {
        "si_sdr_mix_db": baseline,
        "si_sdr_demucs_db": separated,
        "si_sdri_db": separated - baseline,
    }


def save_csv(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, parameter_keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in parameter_keys)
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, group in groups.items():
        result = dict(zip(parameter_keys, key))
        result["tracks"] = len(group)
        for field in dict.fromkeys(k for row in group for k in row):
            if field in parameter_keys or field in ("track", "stem", "split", "track_index", "source"):
                continue
            values = [row[field] for row in group if isinstance(row.get(field), (int, float, np.number))]
            if values:
                result[field] = float(mean(float(v) for v in values))
                if field == "polyphonic_f1":
                    result["tracks_with_polyphony"] = len(values)
        summaries.append(result)
    return summaries


def main():
    args = sys.argv[1:]
    if len(args) > 1 or (args and args[0] not in ("evaluate", "polyphony", "test")):
        print("Utilizzo: python parameter_validator.py [polyphony | test]")
        return
    mode = args[0] if args else "evaluate"
    split = "test" if mode == "test" else "validation"
    dataset = Path(__file__).parent / DATASETS[split]
    total = len(list(dataset.rglob("metadata.yaml")))
    if not total:
        raise SystemExit(f"Nessuna traccia trovata in {dataset}")

    experiment = {"polyphony": "polyphony_v3", "test": "end_to_end"}.get(mode, "comparison_final")
    prefix = OUTPUTS / f"{split}_{experiment}"
    tracks_csv = prefix.with_name(prefix.name + "_tracks.csv")
    summary_csv = prefix.with_name(prefix.name + "_summary.csv")
    separation_csv = OUTPUTS / "test_separation_tracks.csv"
    separation_summary_csv = OUTPUTS / "test_separation_summary.csv"
    rows, separation_rows = [], []

    for index in range(total):
        collector = AudioCollector(dataset, index)
        original, sr = collector.collect_guitar()
        if sr != 16000:
            raise ValueError("Il collector deve restituire audio a 16000 Hz")
        evaluator = AudioEvaluator(collector.collect_original_notes())
        identity = {"track_index": index, "track": collector.track_path.name,
                    "stem": collector.stem_k, "split": split}
        print(f"[{index + 1}/{total}] {collector.track_path.name}/{collector.stem_k}", flush=True)
        elaborator = prepare_audio(original, sr)

        if mode == "polyphony":
            track_rows = validate_polyphony(elaborator, evaluator)
        else:
            duration = len(original) / sr
            times = elaborator.frame_times[elaborator.frame_times < duration]
            track_rows = evaluate_transcription(
                collector, elaborator, evaluator, collector.guitar_path, "original", times, duration
            )
            if mode == "test":
                del elaborator
                guitar, guitar_path, separation = evaluate_separation(collector, original, sr, split)
                elaborator = prepare_audio(guitar, sr)
                track_rows.extend(evaluate_transcription(
                    collector, elaborator, evaluator, guitar_path, "demucs", times, duration
                ))
                separation_rows.append({**identity, **separation})
                save_csv(separation_rows, separation_csv)
                print(f'  SI-SDR: {separation["si_sdr_demucs_db"]:.2f} dB | '
                      f'Miglioramento: {separation["si_sdri_db"]:.2f} dB', flush=True)
                del guitar

        rows.extend({**identity, **row} for row in track_rows)
        # Salvo i risultati parziali anche se la prossima traccia dovesse fallire.
        save_csv(rows, tracks_csv)
        del elaborator, original, evaluator, collector

    if mode == "polyphony":
        summary = aggregate(rows, ("score_ratio",))
        for row in summary:
            if "polyphonic_f1" in row:
                row["balanced_f1"] = (row["f1"] + row["polyphonic_f1"]) / 2
        summary.sort(key=lambda r: r.get("balanced_f1", r["f1"]), reverse=True)
        print("\nSoglia | Frame F1 | Polyphonic F1 | Balanced F1")
        for row in summary:
            print(f'{row["score_ratio"]:.2f} | {row["f1"]:.4f} | '
                  f'{row.get("polyphonic_f1", float("nan")):.4f} | '
                  f'{row.get("balanced_f1", float("nan")):.4f}')
    else:
        summary = aggregate(rows, ("source", "method"))
        print("\nSorgente | Metodo | Note F1 con offset | Note F1 senza offset | Event Frame F1")
        for row in summary:
            print(f'{row["source"]} | {row["method"]} | {row["note_f1"]:.4f} | '
                  f'{row["note_without_offset_f1"]:.4f} | {row["frame_f1"]:.4f}')

    save_csv(summary, summary_csv)
    print(f"\nCSV: {tracks_csv} e {summary_csv}")
    if separation_rows:
        separation_summary = aggregate(separation_rows, ())
        save_csv(separation_summary, separation_summary_csv)
        result = separation_summary[0]
        print(f'\nSI-SDR media mix: {result["si_sdr_mix_db"]:.2f} dB | '
              f'Demucs: {result["si_sdr_demucs_db"]:.2f} dB | '
              f'SI-SDRi: {result["si_sdri_db"]:.2f} dB')
        print(f"CSV: {separation_csv} e {separation_summary_csv}")


if __name__ == "__main__":
    main()
