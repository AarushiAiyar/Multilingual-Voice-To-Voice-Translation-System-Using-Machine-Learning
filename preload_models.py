from pathlib import Path
from config import AppConfig
from asr.whisper_asr import WhisperASR
from translation.nllb_translator import NLLBTranslator
from tts.indic_parler_tts import IndicParlerTTS
from tts.melotts_tts import MeloTTS
from tts.mms_tts import MMSTTS
import nltk

MELO_LANGS = {
    "eng_Latn": ("EN", "Hello, this is a warmup test."),
    "spa_Latn": ("ES", "Hola, esta es una prueba."),
    "fra_Latn": ("FR", "Bonjour, ceci est un test."),
    "jpn_Jpan": ("JP", "これはテストです。"),
}

MMS_LANGS = {
    "arb_Arab": "facebook/mms-tts-ara",
    "deu_Latn": "facebook/mms-tts-deu",
    "kor_Hang": "facebook/mms-tts-kor",
    "pol_Latn": "facebook/mms-tts-pol",
    "por_Latn": "facebook/mms-tts-por",
    "ukr_Cyrl": "facebook/mms-tts-ukr",
    "vie_Latn": "facebook/mms-tts-vie"
}

INDIC_LANGS = {
    "asm_Beng": "এটি একটি পরীক্ষা।",
    "ben_Beng": "এটি একটি পরীক্ষা।",
    "brx_Deva": "यह एक परीक्षण है।",
    "doi_Deva": "यह इक जाच ऐ।",
    "guj_Gujr": "આ એક પરીક્ષણ છે.",
    "hin_Deva": "यह एक परीक्षण है।",
    "kan_Knda": "ಇದು ಒಂದು ಪರೀಕ್ಷೆ.",
    "gom_Deva": "ही एक चाचणी आसा.",
    "mai_Deva": "ई एक परीक्षण अछि।",
    "mal_Mlym": "ഇത് ഒരു പരീക്ഷണമാണ്.",
    "mni_Beng": "এসি অমা পৰীক্ষা অমনি.",
    "mar_Deva": "ही एक चाचणी आहे.",
    "npi_Deva": "यो एउटा परीक्षण हो।",
    "ory_Orya": "ଏହା ଏକ ପରୀକ୍ଷା।",
    "sat_Olck": "ᱱᱚᱣᱟ ᱢᱤᱫ ᱯᱚᱨᱤᱠᱷᱟ ᱠᱟᱱᱟ।",
    "san_Deva": "एषः एकः परीक्षणः अस्ति।",
    "snd_Arab": "هي هڪ ٽيسٽ آهي.",
    "tam_Taml": "இது ஒரு சோதனை.",
    "tel_Telu": "ఇది ఒక పరీక్ష.",
    "urd_Arab": "یہ ایک تجربہ ہے۔"
}

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def warmup_whisper(cfg: AppConfig):
    print("Loading Whisper...")
    asr = WhisperASR(
        model_name=cfg.whisper.model_name,
        device=cfg.whisper.device,
        compute_type=cfg.whisper.compute_type,
        beam_size=cfg.whisper.beam_size,
        vad_filter=cfg.whisper.vad_filter,
        language=cfg.whisper.language
    )
    print("Whisper loaded.")
    return asr

def warmup_nllb(cfg: AppConfig):
    print("Loading NLLB translator...")
    translator = NLLBTranslator(cfg.translation.model_name)
    print("NLLB loaded.")
    return translator

def warmup_indic_parler(output_dir: Path):
    print("Loading Indic Parler TTS...")
    tts = IndicParlerTTS()
    print("Indic Parler loaded.")

    for lang, text in INDIC_LANGS.items():
        out = output_dir / f"indic_{lang}.wav"
        print(f"Warming Indic Parler for {lang}...")
        tts.synthesize_to_file(text, out, lang)
        print(f"Saved {out}")

def warmup_melo(output_dir: Path):
    for nllb_lang, (melo_lang, text) in MELO_LANGS.items():
        print(f"Loading MeloTTS for {melo_lang} ({nllb_lang})...")
        tts = MeloTTS(language=melo_lang)
        out = output_dir / f"melo_{nllb_lang}.wav"
        tts.synthesize_to_file(text, out)
        print(f"Saved {out}")

def warmup_translation_pairs(translator: NLLBTranslator):
    print("Running a few translation warmups...")
    tests = [
        ("Hello", "en", "fra_Latn"),
        ("Hello", "en", "spa_Latn"),
        ("Hello", "en", "hin_Deva"),
        ("नमस्ते", "hi", "eng_Latn"),
        ("Bonjour", "fr", "eng_Latn")
    ]

    for text, source_lang, target_lang in tests:
        result = translator.translate(
            text=text,
            source_lang=source_lang,
            target_lang=target_lang
        )
        print(f"{source_lang} -> {target_lang}: {result}")

def warmup_nltk():
    print("Downloading NLTK resources...")
    nltk.download("averaged_perceptron_tagger_eng")
    nltk.download("punkt")
    print("NLTK resources ready.")

def warmup_mms(output_dir: Path, results: dict):
    tts = MMSTTS()

    for nllb_lang, text in MMS_LANGS.items():
        try:
            print(f"Loading MMS TTS for {nllb_lang}...")
            out = output_dir / f"mms_{nllb_lang}.wav"
            ok = tts.synthesize_to_file(text, out, nllb_lang)
            if ok:
                print(f"Saved {out}")
                results["success"].append(f"MMS:{nllb_lang}")
            else:
                print(f"MMS TTS failed for {nllb_lang}")
                results["failed"].append(f"MMS:{nllb_lang} -> no output")
        except Exception as e:
            print(f"Failed MMS TTS for {nllb_lang}: {e}")
            results["failed"].append(f"MMS:{nllb_lang} -> {e}")

    print("\nMMS Summary:")
    print("Success:", results["success"])
    print("Failed:", results["failed"])

def main():
    cfg = AppConfig()
    output_dir = Path("recordings/warmup")
    ensure_dir(output_dir)

    results = {
        "success": [],
        "failed": []
    }

    warmup_whisper(cfg)
    translator = warmup_nllb(cfg)
    warmup_translation_pairs(translator)
    warmup_indic_parler(output_dir)
    warmup_mms(output_dir, results)
    warmup_nltk()
    warmup_melo(output_dir)

    print("\nAll supported models warmed up successfully.")

if __name__ == "__main__":
    main()