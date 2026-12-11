# Voice Model Eval Lab

An ASR evaluation pipeline **built on a pretrained voice model** (OpenAI Whisper
`small`, run via [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
int8 on CPU). It transcribes a small labelled speech set and measures quality
and latency properly: corpus WER/CER with substitution/deletion/insertion
counts, per-utterance real-time factor (RTF), and an error analysis.

## Honest scope

- **Pretrained model only — no training and no fine-tuning.** The weights are
  the published Whisper checkpoint; this repo is pipeline + evaluation work
  built on top of it.
- **Small sample:** 10 utterances, ~58 seconds, one speaker. The numbers below
  describe this sample, not a benchmark claim.
- No TTS, no duplex/streaming, no production deployment.

## Data

10 utterances from **LibriSpeech `test-clean`** (speaker 260, chapter 123286),
downloaded from OpenSLR (https://www.openslr.org/12). LibriSpeech is derived
from LibriVox public-domain audiobooks and is distributed under CC BY 4.0;
the sample FLACs and reference transcripts are included in `data/` with that
attribution. Audio is decoded/resampled to 16 kHz mono float32 with ffmpeg
(`src/pipeline.py: decode_audio_16k`) before inference.

## Results (this sample, 11 Dec 2026)

Model: faster-whisper `small`, int8, CPU, beam size 5, language forced `en`.
Full per-utterance output in [`results/results.json`](results/results.json).

| Metric | Value |
|---|---|
| Utterances | 10 (57.94 s of audio, 150 reference words) |
| Corpus WER | **2.00%** (3 word errors / 150) |
| Corpus CER | **1.31%** |
| Mean RTF | **0.59** (34.4 s inference for 57.9 s audio, CPU int8) |
| Perfect utterances | 8 / 10 |

### Error analysis

Only 3 word errors, in 2 utterances:

1. `fifteenth -> 15th` — a formatting/normalisation difference, not an acoustic
   error; a number-normalisation step in scoring would remove it.
2. "He called this sea **a pond**" -> "He called this sea **upon**" — one
   substitution (`pond -> upon`) plus one deletion (the article `a`): the one
   genuinely acoustic error in the set, on a short unstressed phrase.

Takeaway: on clean read speech the pretrained small model is already strong;
the remaining work that matters is normalisation-aware scoring and testing on
harder conditions (noise, accents, spontaneous speech) before drawing any
conclusion — none of which a 10-utterance sample can support.

## Run it

```bash
pip install -r requirements.txt   # faster-whisper; also needs ffmpeg on PATH
python evaluate.py --model small  # downloads the checkpoint on first run
python -m unittest discover -s tests
```

- `src/metrics.py` — WER/CER via Levenshtein alignment (S/D/I counts + error pairs)
- `src/pipeline.py` — ffmpeg 16 kHz decode + faster-whisper inference + RTF timing
- `evaluate.py` — manifest-driven evaluation, writes `results/results.json`
- `tests/` — 7 unit tests (metrics + pipeline smoke test with a fake model)

## What I would do next

Evaluate `tiny` vs `small` vs `medium` on a larger, multi-speaker slice;
add number/punctuation normalisation to the scorer; measure WER under added
noise; then try fine-tuning on a small domain set and re-measure with this
same harness to see what actually got better.
