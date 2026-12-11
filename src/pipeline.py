"""ASR pipeline built ON a pretrained voice model (faster-whisper / Whisper).

This module does inference + measurement only. No model is trained or
fine-tuned here; the weights are the published pretrained checkpoint.
"""
import subprocess
import time

import numpy as np


def decode_audio_16k(path):
    """Decode any audio file to 16 kHz mono float32 samples via ffmpeg.

    Whisper expects 16 kHz mono; doing the resample explicitly keeps the
    audio-preparation step visible and avoids decoder-library quirks.
    """
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1",
         "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


class ASRPipeline:
    def __init__(self, model_size="small", device="cpu", compute_type="int8", model=None):
        # `model` is injectable so tests can smoke-test without downloading weights.
        if model is None:
            from faster_whisper import WhisperModel
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.model = model
        self.model_size = model_size

    def transcribe(self, audio_path, language="en", beam_size=5):
        samples = decode_audio_16k(audio_path) if isinstance(audio_path, (str, bytes)) else audio_path
        start = time.perf_counter()
        segments, info = self.model.transcribe(samples, language=language, beam_size=beam_size)
        segments = list(segments)
        elapsed = time.perf_counter() - start
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        return {
            "text": " ".join(s.text.strip() for s in segments).strip(),
            "segments": [
                {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                for s in segments
            ],
            "audio_seconds": round(duration, 3),
            "inference_seconds": round(elapsed, 3),
            # Real-time factor: <1 means faster than real time.
            "rtf": round(elapsed / duration, 4) if duration else None,
            "language": getattr(info, "language", language),
        }
