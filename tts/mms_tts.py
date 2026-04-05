from pathlib import Path
from typing import Dict, Tuple

import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

class MMSTTS:
    MODEL_MAP = {
        "arb_Arab": "facebook/mms-tts-ara",
        "deu_Latn": "facebook/mms-tts-deu",
        "por_Latn": "facebook/mms-tts-por"
    }

    def __init__(self):
        self.device = "cpu"
        self._cache: Dict[str, Tuple[AutoTokenizer, VitsModel]] = {}

    def supports(self, target_lang: str) -> bool:
        return target_lang in self.MODEL_MAP

    def _get_model(self, target_lang: str) -> Tuple[AutoTokenizer, VitsModel]:
        if target_lang not in self.MODEL_MAP:
            raise ValueError(f"MMS TTS does not support target_lang={target_lang}")

        if target_lang not in self._cache:
            model_id = self.MODEL_MAP[target_lang]
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = VitsModel.from_pretrained(model_id).to(self.device)
            self._cache[target_lang] = (tokenizer, model)

        return self._cache[target_lang]

    def synthesize_to_file(self, text: str, output_path: Path, target_lang: str) -> bool:
        if not text.strip():
            return False

        tokenizer, model = self._get_model(target_lang)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        inputs = tokenizer(text=text, return_tensors="pt")

        with torch.no_grad():
            output = model(**inputs).waveform

        audio = output.cpu().numpy().squeeze()

        if audio.size == 0:
            return False

        sf.write(str(output_path), audio, model.config.sampling_rate, format="WAV")
        return output_path.exists() and output_path.stat().st_size > 1000