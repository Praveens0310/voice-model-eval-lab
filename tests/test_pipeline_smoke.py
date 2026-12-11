import os, sys, unittest
from types import SimpleNamespace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pipeline import ASRPipeline

class FakeModel:
    def transcribe(self, path, language="en", beam_size=5):
        seg = SimpleNamespace(start=0.0, end=2.0, text=" hello world ")
        return iter([seg]), SimpleNamespace(duration=2.0, language="en")

class TestPipelineSmoke(unittest.TestCase):
    def test_transcribe_shape_and_rtf(self):
        import numpy as np
        out = ASRPipeline(model=FakeModel()).transcribe(np.zeros(32000, dtype=np.float32))
        self.assertEqual(out["text"], "hello world")
        self.assertEqual(out["audio_seconds"], 2.0)
        self.assertIsNotNone(out["rtf"])
        self.assertEqual(out["segments"][0]["text"], "hello world")

if __name__ == "__main__":
    unittest.main()
