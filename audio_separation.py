from pathlib import Path
import soundfile as sf


def separate_audio(mix_path, output_dir):
    import torch
    from demucs_infer.api import Separator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    separator = Separator(model="htdemucs_6s", device=device, shifts=0, progress=True)

    # Separazione del mix nelle sei sorgenti.
    _, stems = separator.separate_audio_file(str(mix_path))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Conversione Demucs -> Soundfile, da (canali, campioni) a (campioni, canali)
    for name, source in stems.items():
        path = output_dir / f"{name}.wav"
        sf.write(path, source.detach().cpu().numpy().T,
                 separator.samplerate, subtype="FLOAT")
        paths[name] = path

    return paths
