from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    ensure_dir(path.parent)
    sf.write(str(path), audio, sample_rate)

def play_wav(path: Path) -> None:
    data, sample_rate = sf.read(str(path), dtype="float32")
    sd.play(data, sample_rate)
    sd.wait()