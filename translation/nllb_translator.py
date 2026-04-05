from typing import Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class NLLBTranslator:
    WHISPER_TO_NLLB = {
        "en": "eng_Latn",
        "hi": "hin_Deva",
        "ta": "tam_Taml",
        "te": "tel_Telu",
        "ml": "mal_Mlym",
        "kn": "kan_Knda",
        "bn": "ben_Beng",
        "mr": "mar_Deva",
        "gu": "guj_Gujr",
        "pa": "pan_Guru",
        "ur": "urd_Arab",
        "fr": "fra_Latn",
        "de": "deu_Latn",
        "es": "spa_Latn",
        "it": "ita_Latn",
        "pt": "por_Latn",
        "ru": "rus_Cyrl",
        "ar": "arb_Arab",
        "ja": "jpn_Jpan",
        "ko": "kor_Hang",
        "zh": "zho_Hans"
    }

    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def whisper_lang_to_nllb(self, whisper_lang: Optional[str]) -> str:
        if whisper_lang is None:
            return "eng_Latn"
        return self.WHISPER_TO_NLLB.get(whisper_lang, "eng_Latn")

    def translate(self, text: str, source_lang: Optional[str], target_lang: str) -> str:
        if not text.strip():
            return ""

        src_lang = self.whisper_lang_to_nllb(source_lang)
        self.tokenizer.src_lang = src_lang
        encoded = self.tokenizer(text, return_tensors="pt")
        target_id = self.tokenizer.convert_tokens_to_ids(target_lang)

        generated = self.model.generate(
            **encoded,
            forced_bos_token_id=target_id,
            max_length=256
        )

        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()