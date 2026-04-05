from pathlib import Path
from melo.api import TTS

class MeloTTS:
    def __init__(self, language: str):
        self.language = language
        self.tts = TTS(language=language, device="cpu")

        speakers = self.tts.hps.data.spk2id
        self.speaker_id = list(speakers.values())[0]

    def synthesize_to_file(self, text: str, output_path: Path) -> None:
        if not text.strip():
            return

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self.tts.tts_to_file(
            text=text,
            speaker_id=self.speaker_id,
            output_path=str(output_path)
        )