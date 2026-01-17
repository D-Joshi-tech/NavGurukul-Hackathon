import whisper
import numpy as np
import soundfile as sf
import tempfile

model = whisper.load_model("base")

def speech_to_text(audio_np: np.ndarray, sample_rate: int = 16000) -> str:
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, audio_np, sample_rate)
            result = model.transcribe(tmp.name)
            return result.get("text", "")
    except Exception as e:
        return f"[STT Error]: {e}"
