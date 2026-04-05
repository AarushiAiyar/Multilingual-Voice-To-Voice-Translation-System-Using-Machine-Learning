import time
from pathlib import Path

import streamlit as st

from config import AppConfig
from pipeline.controller import VoicePipeline
from utils.files import save_wav

LANGUAGE_OPTIONS = {
    "Assamese": "asm_Beng",
    "Bengali": "ben_Beng",
    "Bodo": "brx_Deva",
    "Dogri": "doi_Deva",
    "Gujarati": "guj_Gujr",
    "Hindi": "hin_Deva",
    "Kannada": "kan_Knda",
    "Konkani": "gom_Deva",
    "Maithili": "mai_Deva",
    "Malayalam": "mal_Mlym",
    "Manipuri": "mni_Beng",
    "Marathi": "mar_Deva",
    "Nepali": "npi_Deva",
    "Odia": "ory_Orya",
    "Santali": "sat_Olck",
    "Sanskrit": "san_Deva",
    "Sindhi": "snd_Arab",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
    "Urdu": "urd_Arab",
    "English": "eng_Latn",
    "Spanish": "spa_Latn",
    "French": "fra_Latn",
    "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang",
    "Arabic": "arb_Arab",
    "Bulgarian": "bul_Cyrl",
    "Catalan": "cat_Latn",
    "Croatian": "hrv_Latn",
    "Czech": "ces_Latn",
    "Danish": "dan_Latn",
    "Dutch": "nld_Latn",
    "Finnish": "fin_Latn",
    "German": "deu_Latn",
    "Greek": "ell_Grek",
    "Hebrew": "heb_Hebr",
    "Hungarian": "hun_Latn",
    "Indonesian": "ind_Latn",
    "Italian": "ita_Latn",
    "Malay": "zsm_Latn",
    "Norwegian": "nob_Latn",
    "Persian": "pes_Arab",
    "Polish": "pol_Latn",
    "Portuguese": "por_Latn",
    "Romanian": "ron_Latn",
    "Russian": "rus_Cyrl",
    "Serbian": "srp_Cyrl",
    "Slovak": "slk_Latn",
    "Slovenian": "slv_Latn",
    "Swahili": "swh_Latn",
    "Swedish": "swe_Latn",
    "Thai": "tha_Thai",
    "Turkish": "tur_Latn",
    "Ukrainian": "ukr_Cyrl",
    "Vietnamese": "vie_Latn",
}

st.set_page_config(page_title="Speech Translator", layout="centered")
st.title("Multilingual Speech Translator")

selected_label = st.selectbox(
    "Select Target Language",
    list(LANGUAGE_OPTIONS.keys()),
    index=list(LANGUAGE_OPTIONS.keys()).index("English")
)

target_lang = LANGUAGE_OPTIONS[selected_label]

if "pipeline" not in st.session_state:
    config = AppConfig()
    st.session_state.pipeline = VoicePipeline(config)

pipeline = st.session_state.pipeline
pipeline.config.translation.target_lang = target_lang

if st.button("Record & Translate"):
    with st.spinner("Listening and processing..."):
        audio = pipeline.recorder.record_until_silence()

        input_path = pipeline.config.paths.input_wav
        save_wav(input_path, audio, pipeline.config.audio.sample_rate)

        source_text, source_lang = pipeline.asr.transcribe(str(input_path))

        translated_text = pipeline.translator.translate(
            text=source_text,
            source_lang=source_lang,
            target_lang=target_lang
        )

        unique_name = f"output_{int(time.time() * 1000)}.wav"
        output_path = Path("recordings") / unique_name

        pipeline.tts.synthesize_to_file(
            translated_text,
            output_path,
            target_lang
        )

        st.session_state.source_text = source_text
        st.session_state.translated_text = translated_text
        st.session_state.source_lang = source_lang or "unknown"
        if output_path.exists():
            st.session_state.output_path = str(output_path)
        else:
            st.session_state.output_path = None

if "source_text" in st.session_state:
    st.subheader("Transcript")
    st.write(st.session_state.source_text)

    st.subheader("Detected Language")
    st.write(st.session_state.source_lang)

    st.subheader("Translation")
    st.write(st.session_state.translated_text)

    output_path = st.session_state.get("output_path")

    if output_path:
        with open(output_path, "rb") as f:
            audio_bytes = f.read()
        st.audio(audio_bytes, format="audio/wav")
    else:
        st.info("No audio file was generated for this run.")