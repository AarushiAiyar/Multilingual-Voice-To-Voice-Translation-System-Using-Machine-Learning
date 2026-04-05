from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    block_ms: int = 30
    silence_sec: float = 1.1
    silence_rms: float = 0.010
    max_sec: int = 20

@dataclass
class WhisperConfig:
    model_name: str = "medium"
    device: str = "auto"
    compute_type: str = "int8"
    beam_size: int = 5
    vad_filter: bool = True
    language: Optional[str] = None

@dataclass
class TranslationConfig:
    model_name: str = "facebook/nllb-200-distilled-600M"
    target_lang: str = "eng_Latn"

@dataclass
class PathConfig:
    base_dir: Path = Path("recordings")
    input_wav: Path = field(default_factory=lambda: Path("recordings/input.wav"))
    output_wav: Path = field(default_factory=lambda: Path("recordings/output.wav"))

@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    paths: PathConfig = field(default_factory=PathConfig)