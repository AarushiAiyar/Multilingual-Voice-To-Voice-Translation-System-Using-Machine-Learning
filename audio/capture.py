import queue
import time
import numpy as np
import sounddevice as sd
from audio.silence import SilenceDetector

class AudioRecorder:
    def __init__(self, sample_rate: int, channels: int, block_ms: int, max_sec: int, detector: SilenceDetector):
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_ms = block_ms
        self.max_sec = max_sec
        self.detector = detector

    def record_until_silence(self) -> np.ndarray:
        q = queue.Queue()
        block = int(self.sample_rate * (self.block_ms / 1000))

        def callback(indata, frames, time_info, status):
            q.put(indata.copy())

        audio = []
        start = time.time()
        self.detector.reset()

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=block,
            dtype="float32",
            callback=callback
        ):
            while True:
                if time.time() - start > self.max_sec:
                    break
                chunk = q.get()
                audio.append(chunk)
                should_stop = self.detector.update(chunk)
                if should_stop and (time.time() - start) > 0.6:
                    break

        if not audio:
            return np.zeros((0,), dtype=np.float32)

        x = np.concatenate(audio, axis=0)
        return x.squeeze()