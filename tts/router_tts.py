from pathlib import Path

from tts.indic_parler_tts import IndicParlerTTS
from tts.melotts_tts import MeloTTS
from tts.mms_tts import MMSTTS
from tts.system_tts import SystemTTS

class TTSRouter:
    INDIC_NLLB = {
        "asm_Beng",
        "ben_Beng",
        "brx_Deva",
        "doi_Deva",
        "guj_Gujr",
        "hin_Deva",
        "kan_Knda",
        "gom_Deva",
        "mai_Deva",
        "mal_Mlym",
        "mni_Beng",
        "mar_Deva",
        "npi_Deva",
        "ory_Orya",
        "sat_Olck",
        "san_Deva",
        "snd_Arab",
        "tam_Taml",
        "tel_Telu",
        "urd_Arab"
    }

    MELO_MAP = {
        "eng_Latn": "EN",
        "spa_Latn": "ES",
        "fra_Latn": "FR",
        "jpn_Jpan": "JP"
    }

    def __init__(self):
        self._indic_tts = None
        self._melo_tts = {}
        self._mms_tts = MMSTTS()
        self._system_tts = SystemTTS()

    def synthesize_to_file(self, text: str, output_path: Path, target_lang: str) -> None:
        if not text.strip():
            return

        if target_lang in self.INDIC_NLLB:
            if self._indic_tts is None:
                self._indic_tts = IndicParlerTTS()
            self._indic_tts.synthesize_to_file(text, output_path, target_lang)
            return

        if target_lang in self.MELO_MAP:
            melo_lang = self.MELO_MAP[target_lang]
            if melo_lang not in self._melo_tts:
                self._melo_tts[melo_lang] = MeloTTS(language=melo_lang)
            self._melo_tts[melo_lang].synthesize_to_file(text, output_path)
            return

        if self._mms_tts.supports(target_lang):
            saved = self._mms_tts.synthesize_to_file(text, output_path, target_lang)
            if saved:
                return

        saved = self._system_tts.synthesize_to_file(text, output_path)

        if not saved:
            self._system_tts.speak(text)