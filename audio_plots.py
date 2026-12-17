import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
from audio_evaluation import METRIC_NAMES

METHOD_NAMES = {
    "poly": "Iterative Harmonic Summation",
    "mono": "Harmonic Summation monofonica",
    "basic_pitch": "Basic Pitch",
}


def plot_comparison(evaluator, results, time_limits=None):
    fig, axes = plt.subplots(len(results), 1, figsize=(13, 3 * len(results)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    original = evaluator.original_notes
    for ax, (method, notes) in zip(axes[:, 0], results.items()):
        matches = evaluator.match_notes(notes)
        ref_ids = {ref for ref, _ in matches}
        pred_ids = {pred for _, pred in matches}
        groups = [
            (original, "#b0b0b0", "Riferimento MIDI", 5),
            ([n for i, n in enumerate(original) if i not in ref_ids], "#e69f00", "Mancanti (FN)", 5),
            ([n for i, n in enumerate(notes) if i in pred_ids], "#198754", "Corrette (TP)", 2),
            ([n for i, n in enumerate(notes) if i not in pred_ids], "#d62728", "Errate (FP)", 2),
        ]
        for events, color, label, width in groups:
            ax.hlines([n.pitch for n in events], [n.start for n in events],
                      [n.end for n in events], color=color, label=label, linewidth=width)
        ax.set(title=METHOD_NAMES[method], ylabel="Nota MIDI")
        ax.legend(loc="upper right", ncol=2)
        ax.grid(alpha=.25)
    axes[-1, 0].set_xlabel("Tempo (s)")
    if time_limits is not None:
        axes[-1, 0].set_xlim(*time_limits)
    fig.suptitle("Piano roll — matching di pitch, onset e offset")
    return fig


def plot_metrics(evaluations):
    fig, axes = plt.subplots(len(METRIC_NAMES), len(evaluations),
                             figsize=(5 * len(evaluations), 8), sharey=True,
                             squeeze=False, layout="constrained")
    for row, (metric, label) in enumerate(METRIC_NAMES.items()):
        for col, (method, metrics) in enumerate(evaluations.items()):
            ax = axes[row, col]
            stats = metrics[metric]
            bars = ax.bar(["Precision", "Recall", "F1"],
                          [stats.precision, stats.recall, stats.f1],
                          color=["green", "blue", "red"])
            ax.bar_label(bars, fmt="%.3f")
            ax.set(ylim=(0, 1.10), yticks=[0, .25, .50, .75, 1])
            if row == 0:
                ax.set_title(METHOD_NAMES[method])
            if col == 0:
                ax.set_ylabel(label)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.3)
    fig.suptitle("Confronto delle metriche di trascrizione")
    return fig


def plot_rms(audio, time_limits=None):
    fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
    ax.plot(audio.frame_times, audio.rms, label="RMS")
    ax.axhline(audio.silence_threshold, color="red", linestyle="--", label="Attivazione")
    if audio.silence_release_threshold is not None:
        ax.axhline(audio.silence_release_threshold, color="orange", linestyle="--", label="Rilascio")
    ax.set(title="RMS e soglie di silenzio", xlabel="Tempo (s)", ylabel="RMS")
    if time_limits is not None:
        ax.set_xlim(*time_limits)
    ax.legend()
    ax.grid(alpha=.3)
    return fig


def plot_spectrogram(mix, original, guitar, time_limits=None):
    fig, axes = plt.subplots(
        3, 1, figsize=(13, 10),
        sharex=True, sharey=True,
        layout="constrained"
    )

    signals = (mix, original, guitar)

    titles = (
        "Mix originale",
        "Chitarra originale",
        "Chitarra separata da Demucs"
    )

    reference = max(
        1e-10,
        *(float(np.max(audio.magnitudes)) for audio in signals)
    )

    for ax, audio, title in zip(axes, signals, titles):
        db = librosa.amplitude_to_db(
            audio.magnitudes,
            ref=reference,
            top_db=None
        )

        image = librosa.display.specshow(
            db,
            sr=audio.sample_rate,
            hop_length=audio.hop_length,
            n_fft=audio.n_fft,
            x_axis="time",
            y_axis="hz",
            ax=ax,
            vmin=-80,
            vmax=0
        )

        ax.set(
            title=title,
            ylabel="Frequenza (Hz)",
            xlabel=""
        )

    axes[-1].set_xlabel("Tempo (s)")

    if time_limits is not None:
        axes[-1].set_xlim(*time_limits)

    fig.colorbar(
        image, ax=axes,
        label="dB (rispetto al massimo comune)"
    )

    return fig


def plot_spectral_flux(audio, spectral_flux, onset_times, original_notes, time_limits=None):
    fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True, layout="constrained")
    axes[0].plot(audio.frame_times, spectral_flux, label="Spectral Flux")
    axes[0].vlines(onset_times, 0, 1, color="red", linestyle="--", label="Onset predetti")
    axes[0].set_ylabel("Flusso normalizzato")
    axes[0].legend()
    axes[1].vlines([n.start for n in original_notes], 1, 1.8, color="green")
    axes[1].vlines(onset_times, 0, .8, color="blue")
    axes[1].set(yticks=[.4, 1.4], yticklabels=["Predetti", "Originali"], xlabel="Tempo (s)")
    for ax in axes:
        ax.grid(axis="x", alpha=.3)
    if time_limits is not None:
        axes[-1].set_xlim(*time_limits)
    fig.suptitle("Onset Detection - Spectral Flux")
    return fig


def plot_separation(si_sdr_mix, si_sdr_demucs):
    improvement = si_sdr_demucs - si_sdr_mix

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")

    bars = ax.bar(
        ["Mix", "Demucs"],
        [si_sdr_mix, si_sdr_demucs],
        color=["blue", "orange"]
    )

    ax.bar_label(bars, fmt="%.2f dB", padding=3)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("SI-SDR (dB)")
    ax.set_title(f"Source Separation - SI-SDRi: {improvement:+.2f} dB")
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    return fig