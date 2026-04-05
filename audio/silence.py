import numpy as np

class SilenceDetector:
    def __init__(self, threshold: float, silence_sec: float, block_ms: int):
        self.threshold = threshold
        self.silence_sec = silence_sec
        self.block_ms = block_ms
        self.silent_for = 0.0

    def rms(self, chunk: np.ndarray) -> float:
        if chunk.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(chunk ** 2)))

    def update(self, chunk: np.ndarray) -> bool:
        value = self.rms(chunk)
        if value < self.threshold:
            self.silent_for += self.block_ms / 1000
        else:
            self.silent_for = 0.0
        return self.silent_for >= self.silence_sec

    def reset(self) -> None:
        self.silent_for = 0.0