from pathlib import Path

import librosa
import pretty_midi
import yaml


class AudioCollector:
    def __init__(self, data_path, track_index=0):
        dataset_path = Path(__file__).parent / Path(data_path)
        tracks = sorted(path.parent for path in dataset_path.rglob("metadata.yaml"))
        if not tracks:
            raise ValueError(f"Nessun brano in {dataset_path}")
        if not 0 <= track_index < len(tracks):
            raise IndexError("Indice della traccia non valido")

        self.track_path = tracks[track_index]
        self.mix_path = self.track_path / "mix.wav"

        if not self.mix_path.exists():
            self.mix_path = self.track_path / "mix.flac"

        with (self.track_path / "metadata.yaml").open(encoding="utf-8") as file:
            self.metadata = yaml.safe_load(file)
        self.stem_k = self.guitar_path = self.midi_path = None

    def collect_guitar(self):

        # Cerco uno stem Guitar con audio e MIDI effettivamente disponibili.
        for stem_key, stem in self.metadata["stems"].items():

            if stem["inst_class"] != "Guitar":
                continue

            for extension in (".wav", ".flac"):

                guitar_path = self.track_path / "stems" / f"{stem_key}{extension}"
                midi_path = self.track_path / "MIDI" / f"{stem_key}.mid"

                if guitar_path.is_file() and midi_path.is_file():
                    self.stem_k = stem_key
                    self.guitar_path = guitar_path
                    self.midi_path = midi_path

                    # Ricampiono a 16 kHz e converto in mono.
                    return librosa.load(
                        self.guitar_path,
                        sr=16000,
                        mono=True
                    )

        raise ValueError(f"Nessuna chitarra trovata in {self.track_path}")

    def collect_original_notes(self):
        if self.midi_path is None:
            raise RuntimeError("Eseguire prima collect_guitar()")
        midi = pretty_midi.PrettyMIDI(str(self.midi_path))
        notes = [note for instrument in midi.instruments for note in instrument.notes]
        return sorted(notes, key=lambda note: (note.start, note.pitch))
