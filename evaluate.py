#!/usr/bin/env python3
"""Evaluate a pretrained Whisper checkpoint on a small labelled speech set.

Usage: python evaluate.py [--model small] [--manifest data/manifest.jsonl]
Writes results/results.json with per-utterance WER/CER/RTF and error analysis.
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from metrics import cer, wer  # noqa: E402
from pipeline import ASRPipeline  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "data", "manifest.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "results.json"))
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.manifest) if line.strip()]
    pipe = ASRPipeline(model_size=args.model)
    per_utt, sub_counter = [], Counter()
    tot = {"w_err": 0, "w_ref": 0, "c_err": 0, "c_ref": 0, "audio": 0.0, "infer": 0.0}
    for row in rows:
        out = pipe.transcribe(os.path.join(ROOT, row["audio"]))
        w, c = wer(row["reference"], out["text"]), cer(row["reference"], out["text"])
        for ref_word, hyp_word in w.pop("error_pairs"):
            if ref_word and hyp_word:
                sub_counter[f"{ref_word} -> {hyp_word}"] += 1
        per_utt.append({"id": row["id"], "reference": row["reference"],
                        "hypothesis": out["text"], "wer": round(w["wer"], 4),
                        "cer": round(c["cer"], 4), "rtf": out["rtf"],
                        "audio_seconds": out["audio_seconds"],
                        "inference_seconds": out["inference_seconds"],
                        "substitutions": w["substitutions"],
                        "deletions": w["deletions"], "insertions": w["insertions"]})
        tot["w_err"] += w["errors"]; tot["w_ref"] += w["ref_words"]
        tot["c_err"] += c["errors"]; tot["c_ref"] += c["ref_chars"]
        tot["audio"] += out["audio_seconds"]; tot["infer"] += out["inference_seconds"]
        print(f"{row['id']}  WER={w['wer']:.3f} CER={c['cer']:.3f} RTF={out['rtf']}  {out['text']}")

    summary = {
        "model": f"faster-whisper {args.model} (pretrained, int8, CPU, beam=5)",
        "utterances": len(rows),
        "corpus_wer": round(tot["w_err"] / tot["w_ref"], 4),
        "corpus_cer": round(tot["c_err"] / tot["c_ref"], 4),
        "ref_words": tot["w_ref"], "word_errors": tot["w_err"],
        "audio_seconds": round(tot["audio"], 2),
        "inference_seconds": round(tot["infer"], 2),
        "mean_rtf": round(tot["infer"] / tot["audio"], 4) if tot["audio"] else None,
        "top_substitutions": sub_counter.most_common(10),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "per_utterance": per_utt}, open(args.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
