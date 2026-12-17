# Ho usato l'AI per vedere il modo in cui usare huggingface_hub
# così da ottenere le track per la validazione e il test.

from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path
from random import Random
import csv
import yaml

REPO = "J1mmymm/MIMuT_Data_v2"
PREFIX = "data/Slakh2100_redux"
DESTINATION = Path(__file__).parent / "Datasets"
NUM_TRACKS = {"validation": 30, "test": 20}
SEED = 99


def download(filename, revision, local=True):
    return hf_hub_download(
        repo_id=REPO, repo_type="dataset", filename=filename,
        revision=revision, local_dir=DESTINATION if local else None
    )


def select_tracks(split, count, files, revision):
    # Escludo le tracce già presenti in BabySlakh.
    development_tracks = {
        path.parent.name
        for path in (DESTINATION / "babyslakh_16k").rglob("metadata.yaml")
    }
    metadata_files = sorted(
        file for file in files
        if file.startswith(f"{PREFIX}/{split}/")
        and file.endswith("/metadata.yaml")
        and Path(file).parent.name not in development_tracks
    )
    Random(SEED).shuffle(metadata_files)
    selected = []

    for metadata_file in metadata_files:
        # Scarico inizialmente soltanto i metadata nella cache di Hugging Face.
        with open(download(metadata_file, revision, local=False), encoding="utf-8") as file:
            metadata = yaml.safe_load(file)
        guitars = [key for key, stem in metadata["stems"].items()
                   if stem["inst_class"] == "Guitar" and stem.get("audio_rendered", False)]
        # Accetto solamente tracce con una chitarra.
        if len(guitars) != 1:
            continue
        stem = guitars[0]
        track_path = metadata_file.rsplit("/", 1)[0]
        if not all(f"{track_path}/{name}" in files for name in
                   (f"stems/{stem}.flac", f"MIDI/{stem}.mid", "mix.flac")):
            continue
        selected.append({
            "track": Path(track_path).name, "stem": stem,
            "instrument": metadata["stems"][stem]["midi_program_name"],
            "split": split, "revision": revision, "seed": SEED
        })
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"{split}: trovate solo {len(selected)} tracce idonee su {count}")
    return selected


def main():
    api = HfApi()
    selections = {}
    revisions = set()
    # Mantengo le selezioni già utilizzate negli esperimenti.
    for split in NUM_TRACKS:
        manifest = DESTINATION / PREFIX / split / "selection.csv"
        if manifest.exists():
            with manifest.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            if not rows or any(row["split"] != split for row in rows):
                raise ValueError(f"Selezione non valida: {manifest}")
            selections[split] = rows
            revisions.update(row["revision"] for row in rows)
        elif any(manifest.parent.glob("Track*/metadata.yaml")):
            raise ValueError(f"Manca {manifest}: recuperalo per non cambiare le tracce già selezionate.")
    if len(revisions) > 1:
        raise ValueError("Le selezioni esistenti usano revisioni diverse del repository.")
    revision = next(iter(revisions)) if revisions else api.dataset_info(REPO).sha

    # Creo solo le selezioni mancanti, usando la stessa revisione del dataset.
    if len(selections) < len(NUM_TRACKS):
        files = set(api.list_repo_files(repo_id=REPO, repo_type="dataset", revision=revision))
        for split, count in NUM_TRACKS.items():
            if split in selections:
                continue
            selected = select_tracks(split, count, files, revision)
            manifest = DESTINATION / PREFIX / split / "selection.csv"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=selected[0].keys())
                writer.writeheader()
                writer.writerows(selected)
            selections[split] = selected

    # Scarico il mix e i riferimenti Guitar di tutte le tracce selezionate.
    for split, selected in selections.items():
        print(f"\n{split}: {len(selected)} tracce")
        for i, row in enumerate(selected, 1):
            track, stem = row["track"], row["stem"]
            print(f"[{i}/{len(selected)}] {track}", flush=True)
            track_path = f"{PREFIX}/{split}/{track}"
            for name in ("mix.flac", f"stems/{stem}.flac", f"MIDI/{stem}.mid", "metadata.yaml"):
                download(f"{track_path}/{name}", revision)
    print("\nDownload completato.")


if __name__ == "__main__":
    main()
