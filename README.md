# 1. Ambiente e installazione

Ambiente Windows, Python 3.14.5, utilizzo venv. 

# Parte aiutata dall'AI
Basic Pitch 0.4.0, nell'ambiente Python 3.14 utilizzato, è stato installato senza la risoluzione automatica delle sue dipendenze, 
usando ONNX Runtime anziché TensorFlow. 
Per ricostruire tale ambiente:

Get-Content requirements.txt |
    Where-Object { $_ -notmatch '^basic[-_]pitch(==| @ )' } |
    Set-Content -Encoding ascii requirements_runtime.txt

python -m pip install -r requirements_runtime.txt

python -m pip install --no-deps basic-pitch==0.4.0


## 2. Dataset, documentazione studiata con l'AI

1. Per la validazione, scaricare [BabySlakh 16 kHz](https://zenodo.org/records/4603870) (`babyslakh_16k.tar.gz`) ed estrarre il contenuto in `Datasets/babyslakh_16k/`, 
    in modo che le cartelle `TrackXXXXX` siano al suo interno. 
    Per riprodurre gli esempi di sviluppo e mantenere il criterio di esclusione delle tracce già utilizzate.
2. Conservare i due file `selection.csv` della consegna nelle cartelle `Datasets/data/Slakh2100_redux/validation/` e `Datasets/data/Slakh2100_redux/test/`: contengono le tracce selezionate e la revisione del repository.
3. Avviare il download selettivo dei 30 brani di validation e dei 20 di test:
   python hugging_face_tracks_collection.py


Struttura attesa:

Progetto/
├── Datasets/
│   ├── babyslakh_16k/TrackXXXXX/... (se scaricata a mano)
│   └── data/Slakh2100_redux/
│       ├── validation/
│       │   ├── selection.csv
│       │   └── TrackXXXXX/{metadata.yaml,mix.flac,stems/,MIDI/}
│       └── test/
│           ├── selection.csv
│           └── TrackXXXXX/{metadata.yaml,mix.flac,stems/,MIDI/}

## 3. Esecuzione del programma

python main.py


Separa il mix della prima traccia di validation, salva le sei sorgenti WAV, 
trascrive la chitarra con Iterative Harmonic Summation e Basic Pitch e mostra piano roll e metriche. 
Gli argomenti sono combinabili:

| Argomento                           | Funzione                                              |
|-------------------------------------|-------------------------------------------------------|
| `development`, `validation`, `test` | Dataset (default: validation)                         |
| Intero da 0                         | Indice nell'elenco ordinato delle tracce (default: 0) |
| `original`                          | Trascrive lo stem Guitar originale, saltando Demucs   |
| `mono`                              | Aggiunge Harmonic Summation monofonica                |
| `spectrogram`                       | Mostra il confronto degli spettrogrammi               |
| `rms`                               | Mostra RMS e soglie di silenzio                       |
| `onsets`                            | Mostra Spectral Flux e onset                          |

La traccia selezionata deve contenere uno stem Guitar e il suo MIDI di riferimento.

### Esempi

python main.py development original mono     # riproduce l'esempio di sviluppo BabySlakh Track00001/S00; 
python main.py validation 0 original         # mostra il caso favorevole della traccia 0 senza separazione;
python main.py validation 0 spectrogram      # mostra lo spettrogramma per la traccia 0
python main.py test 0 original               # esegue il sistema completo sulla traccia 0. 

## 4. Riproduzione della validation
python parameter_validator.py polyphony   | Grid Search di 9 soglie sul validation set |
python parameter_validator.py             | Confronto dei due trascrittori sugli stem originali di validation |
python parameter_validator.py test        | Confronto originale/Demucs sul test e calcolo SI-SDR/SI-SDRi |

Gli iperparametri finali sono fissati nel codice; non ho impostato tutto per far in modo che la Grid Search
li modifichi automaticamente perchè volevo rendere indipendente la validation. 
Il validatore valuta tutte le tracce presenti nello split selezionato.

## 5. Output

Outputs/separated/<split>/<TrackXXXXX>/: 
   sei sorgenti WAV generate da Demucs.
Outputs/TrackXXXXX_SXX_<metodo>_<sorgente>.mid: 
   MIDI prodotti dal main; il suffisso distingue originale e Demucs.
Outputs/validation_polyphony_v3_XXX e Outputs/validation_comparison_final_XXX: 
   CSV di validazione.
Outputs/test_end_to_end_* e Outputs/test_separation_*: 
   CSV di test, con risultati per traccia (tracks) e medie (summary).
