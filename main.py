from config import AppConfig
from pipeline.controller import VoicePipeline


def main():
    print("STARTING PROGRAM", flush=True)

    config = AppConfig()

    target = input("Enter target NLLB language code (default eng_Latn): ").strip()
    if target:
        config.translation.target_lang = target

    source_lang = input("Optional Whisper source language code (e.g. en, ko, hi) or press Enter to auto-detect: ").strip()
    if source_lang:
        config.whisper.language = source_lang

    pipeline = VoicePipeline(config)

    print("\nPress Enter to start. Ctrl+C to quit.\n")
    while True:
        input()
        pipeline.run_once()


if __name__ == "__main__":
    main()