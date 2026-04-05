from pathlib import Path

import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

class IndicParlerTTS:
    MODEL_NAME = "ai4bharat/indic-parler-tts"

    DEFAULT_DESCRIPTIONS = {
        "asm_Beng": "An Indian female speaker speaks clearly in Assamese at a moderate pace.",
        "ben_Beng": "An Indian female speaker speaks clearly in Bengali at a moderate pace.",
        "brx_Deva": "An Indian female speaker speaks clearly in Bodo at a moderate pace.",
        "doi_Deva": "An Indian female speaker speaks clearly in Dogri at a moderate pace.",
        "guj_Gujr": "An Indian female speaker speaks clearly in Gujarati at a moderate pace.",
        "hin_Deva": "An Indian female speaker speaks clearly in Hindi at a moderate pace.",
        "kan_Knda": "An Indian female speaker speaks clearly in Kannada at a moderate pace.",
        "gom_Deva": "An Indian female speaker speaks clearly in Konkani at a moderate pace.",
        "mai_Deva": "An Indian female speaker speaks clearly in Maithili at a moderate pace.",
        "mal_Mlym": "An Indian female speaker speaks clearly in Malayalam at a moderate pace.",
        "mni_Beng": "An Indian female speaker speaks clearly in Manipuri at a moderate pace.",
        "mar_Deva": "An Indian female speaker speaks clearly in Marathi at a moderate pace.",
        "npi_Deva": "An Indian female speaker speaks clearly in Nepali at a moderate pace.",
        "ory_Orya": "An Indian female speaker speaks clearly in Odia at a moderate pace.",
        "sat_Olck": "An Indian female speaker speaks clearly in Santali at a moderate pace.",
        "san_Deva": "An Indian female speaker speaks clearly in Sanskrit at a moderate pace.",
        "snd_Arab": "An Indian female speaker speaks clearly in Sindhi at a moderate pace.",
        "tam_Taml": "An Indian female speaker speaks clearly in Tamil at a moderate pace.",
        "tel_Telu": "An Indian female speaker speaks clearly in Telugu at a moderate pace.",
        "urd_Arab": "An Indian female speaker speaks clearly in Urdu at a moderate pace."
    }

    def __init__(self):
        self.device = "cpu"
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(self.MODEL_NAME).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.description_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)

    def synthesize_to_file(self, text: str, output_path: Path, target_lang: str) -> None:
        if not text.strip():
            return

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        description = self.DEFAULT_DESCRIPTIONS.get(
            target_lang,
            "An Indian female speaker speaks clearly and naturally at a moderate pace."
        )

        input_ids = self.description_tokenizer(description, return_tensors="pt").input_ids.to(self.device)
        prompt_input_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            generation = self.model.generate(
                input_ids=input_ids,
                prompt_input_ids=prompt_input_ids
            )

        audio_arr = generation.cpu().numpy().squeeze()
        sf.write(str(output_path), audio_arr, self.model.config.sampling_rate)