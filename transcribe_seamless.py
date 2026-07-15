"""Transcribe a WAV file with Meta SeamlessM4T v2 (HuggingFace transformers).

Outputs:
  - <out_dir>/transcript.txt
  - <out_dir>/subtitles.srt   (timestamps from chunk boundaries)

Usage:
    python transcribe_seamless.py <wav_path> [--out-dir outputs/seamless]

SeamlessM4T v2 supports Bengali ASR. We chunk the audio into ~30s windows
(its native max length) and emit one SRT segment per chunk.
"""
import argparse
import os
import time

import torch
import soundfile as sf
import numpy as np


SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS


def fmt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def load_model():
    from transformers import (
        SeamlessM4Tv2ForSpeechToText,
        SeamlessM4TProcessor,
    )
    processor = SeamlessM4TProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained("facebook/seamless-m4t-v2-large")
    model.to("cuda").eval()
    return processor, model


def transcribe(wav_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    print("Loading SeamlessM4T v2 large...")
    processor, model = load_model()

    wav, sr = sf.read(wav_path)
    if sr != SAMPLE_RATE:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    # mono (soundfile already returns mono for mono files)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = torch.from_numpy(wav).float()

    total = wav.shape[0]
    duration = total / SAMPLE_RATE
    print(f"Transcribing: {wav_path} ({duration:.1f}s)")

    segments = []
    t0 = time.time()

    with torch.no_grad():
        for start_sample in range(0, total, CHUNK_SAMPLES):
            end_sample = min(start_sample + CHUNK_SAMPLES, total)
            chunk = wav[start_sample:end_sample]
            start_sec = start_sample / SAMPLE_RATE
            end_sec = end_sample / SAMPLE_RATE

            inputs = processor(audios=chunk.numpy(), sampling_rate=SAMPLE_RATE, return_tensors="pt")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            # tgt_lang=ben for Bengali
            out = model.generate(**inputs, tgt_lang="ben", num_beams=5)
            text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
            if text:
                segments.append((start_sec, end_sec, text))

    elapsed = time.time() - t0

    txt_path = os.path.join(out_dir, "transcript.txt")
    srt_path = os.path.join(out_dir, "subtitles.srt")

    with open(txt_path, "w", encoding="utf-8") as f:
        for _, _, text in segments:
            f.write(text + "\n")

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, (start, end, text) in enumerate(segments, start=1):
            f.write(f"{i}\n{fmt_timestamp(start)} --> {fmt_timestamp(end)}\n{text}\n\n")

    print(f"Done in {elapsed:.1f}s")
    print(f"Text:  {txt_path}")
    print(f"SRT:   {srt_path}")
    return elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="Path to 16kHz mono WAV.")
    ap.add_argument("--out-dir", default="outputs/seamless")
    args = ap.parse_args()
    transcribe(args.wav, args.out_dir)


if __name__ == "__main__":
    main()
