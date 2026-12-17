from pathlib import Path
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict

# Qui ho usato l'AI per capire come usare BasicPitch con python 3.14 (modello inferenziale ONNX)
# in quanto non volevo passare a python 3.10 non essendo più supportato
# neanche lato security

class BasicPitchElaborator:
    def __init__(self):
        self.model_path = Path(ICASSP_2022_MODEL_PATH)
        if self.model_path.suffix.lower() != ".onnx":
            raise RuntimeError(f"Era atteso il modello ONNX, trovato {self.model_path}")

    def transcribe(self, audio_path):
        # Basic Pitch restituisce output numerici del modello, oggetto PrettyMIDI, eventi delle note.
        return predict(Path(audio_path), model_or_model_path=self.model_path)
