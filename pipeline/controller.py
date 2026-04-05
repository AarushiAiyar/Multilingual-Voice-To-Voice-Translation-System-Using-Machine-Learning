from config import AppConfig
from audio.silence import SilenceDetector
from audio.capture import AudioRecorder
from asr.whisper_asr import WhisperASR
from translation.nllb_translator import NLLBTranslator
from tts.router_tts import TTSRouter
from utils.files import save_wav, play_wav

class VoicePipeline:
    def __init__(self, config: AppConfig):
        self.config = config

        detector = SilenceDetector(
            threshold=config.audio.silence_rms,
            silence_sec=config.audio.silence_sec,
            block_ms=config.audio.block_ms
        )

        self.recorder = AudioRecorder(
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
            block_ms=config.audio.block_ms,
            max_sec=config.audio.max_sec,
            detector=detector
        )

        self.asr = WhisperASR(
            model_name=config.whisper.model_name,
            device=config.whisper.device,
            compute_type=config.whisper.compute_type,
            beam_size=config.whisper.beam_size,
            vad_filter=config.whisper.vad_filter,
            language=config.whisper.language
        )

        self.translator = NLLBTranslator(config.translation.model_name)
        self.tts = TTSRouter()

    def run_once(self) -> None:
        print("Listening...")
        audio = self.recorder.record_until_silence()

        min_samples = int(0.25 * self.config.audio.sample_rate)
        if audio.size < min_samples:
            print("Heard almost nothing. Try again.\n")
            return

        save_wav(self.config.paths.input_wav, audio, self.config.audio.sample_rate)
        print("Saved input audio to {}".format(self.config.paths.input_wav))

        source_text, source_lang = self.asr.transcribe(str(self.config.paths.input_wav))
        print("Detected language: {}".format(source_lang or "unknown"))
        print("Transcript: {}".format(source_text))

        translated_text = self.translator.translate(
            text=source_text,
            source_lang=source_lang,
            target_lang=self.config.translation.target_lang
        )
        print("Translated: {}\n".format(translated_text))

        self.tts.synthesize_to_file(
            translated_text,
            self.config.paths.output_wav,
            self.config.translation.target_lang
        )

        print("Saved synthesized audio to {}".format(self.config.paths.output_wav))
        play_wav(self.config.paths.output_wav)