from pathlib import Path

import librosa
import numpy as np
from scipy.signal import correlate, correlation_lags

from audio_collector import AudioCollector
from audio_evaluation import si_sdr

collector = AudioCollector(
    "Datasets/data/Slakh2100_redux/validation", 0
)

original, sr = collector.collect_guitar()

output_dir = (
    Path("Outputs/separated/validation")
    / collector.track_path.name
)

print("Traccia:", collector.track_path.name)
print("Stem originale:", collector.guitar_path)

# Verifica dell'invarianza rispetto all'ampiezza.
print("SI-SDR con copia scalata:", si_sdr(original, original * 0.5))

# Confronto tutte le sorgenti con la chitarra originale.
paths = [collector.mix_path, *sorted(output_dir.glob("*.wav"))]

for path in paths:
    audio, _ = librosa.load(path, sr=sr, mono=True)

    n = min(len(original), len(audio))
    ref = original[:n]
    estimated = audio[:n]

    score = si_sdr(ref, estimated)

    # Cerco eventuali disallineamenti temporali entro 100 ms.
    correlation = correlate(estimated, ref, method="fft")
    lags = correlation_lags(len(estimated), len(ref))

    valid = np.abs(lags) <= sr * 0.1
    lag = lags[valid][np.argmax(np.abs(correlation[valid]))]

    print(
        f"{path.name:15} | "
        f"SI-SDR: {score:8.2f} dB | "
        f"Ritardo stimato: {lag / sr * 1000:7.2f} ms"
    )

guitar, _ = librosa.load(
    output_dir / "guitar.wav", sr=sr, mono=True
)

other, _ = librosa.load(
    output_dir / "other.wav", sr=sr, mono=True
)

n = min(len(original), len(guitar), len(other))

combined = guitar[:n] + other[:n]

print("SI-SDR Guitar + Other:", si_sdr(original[:n], combined))