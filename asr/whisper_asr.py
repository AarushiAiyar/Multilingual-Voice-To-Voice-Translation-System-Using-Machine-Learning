from typing import Optional, Tuple
from faster_whisper import WhisperModel

class WhisperASR:
    def __init__(self, model_name: str, device: str, compute_type: str, beam_size: int, vad_filter: bool, language: Optional[str] = None):
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.language = language

    def transcribe(self, audio_path: str) -> Tuple[str, Optional[str]]:
        segments, info = self.model.transcribe(
            audio_path,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            language=self.language
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        lang = getattr(info, "language", None)
        return text, lang