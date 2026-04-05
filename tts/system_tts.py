from pathlib import Path
from typing import Optional
import time
import pyttsx3
import soundfile as sf

class SystemTTS:
    def __init__(self, rate: int = 175, voice_hint: Optional[str] = None):
        self.rate = rate
        self.voice_hint = voice_hint

    def _build_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)

        if self.voice_hint:
            hint = self.voice_hint.lower()
            for voice in engine.getProperty("voices"):
                name = (getattr(voice, "name", "") or "").lower()
                voice_id = (getattr(voice, "id", "") or "").lower()
                langs = str(getattr(voice, "languages", "") or "").lower()
                if hint in name or hint in voice_id or hint in langs:
                    engine.setProperty("voice", voice.id)
                    break

        return engine

    def speak(self, text: str) -> None:
        if not text.strip():
            return

        engine = self._build_engine()
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def synthesize_to_file(self, text: str, output_path: Path) -> bool:
        if not text.strip():
            return False

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_aiff = output_path.with_suffix(".aiff")

        if temp_aiff.exists():
            temp_aiff.unlink()

        if output_path.exists():
            output_path.unlink()

        engine = self._build_engine()
        engine.save_to_file(text, str(temp_aiff))
        engine.runAndWait()

        last_size = -1
        stable_count = 0

        for _ in range(50):
            if temp_aiff.exists():
                size = temp_aiff.stat().st_size
                if size > 0 and size == last_size:
                    stable_count += 1
                else:
                    stable_count = 0
                last_size = size

                if stable_count >= 3:
                    try:
                        info = sf.info(str(temp_aiff))
                        if info.frames > 0:
                            break
                    except Exception:
                        pass

            time.sleep(0.1)
        else:
            return False

        try:
            data, sample_rate = sf.read(str(temp_aiff), dtype="float32")
        except Exception:
            return False

        if data is None or len(data) == 0:
            return False

        sf.write(str(output_path), data, sample_rate, format="WAV")

        return output_path.exists() and output_path.stat().st_size > 0