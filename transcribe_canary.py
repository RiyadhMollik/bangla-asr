"""Transcribe a WAV file with NVIDIA Canary-1B via NeMo.

Outputs:
  - <out_dir>/transcript.txt
  - <out_dir>/subtitles.srt   (timestamps from chunk offsets)

Usage:
    python transcribe_canary.py <wav_path> [--out-dir outputs/canary]

Canary-1B supports Bengali (bn) and is optimized for NVIDIA GPUs.
Timestamps are derived from chunk boundaries since Canary emits text per chunk.
"""
import argparse
import os
import time

import torch
import soundfile as sf


def fmt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def load_model():
    # NeMo ASR import (heavy, do it lazily)
    from nemo.collections.asr.models import EncDecMultiTaskModel
    model = EncDecMultiTaskModel.from_pretrained("nvidia/canary-1b")
    model.to("cuda").eval()
    return model


def transcribe(wav_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    print("Loading Canary-1B...")
    model = load_model()

    # Canary expects 16 kHz mono; our extract_audio.py already produces that.
    audio, sr = sf.read(wav_path)
    if sr != 16000:
        raise ValueError(f"Expected 16kHz WAV, got {sr}Hz. Run extract_audio.py first.")
    duration = len(audio) / sr

    print(f"Transcribing: {wav_path} ({duration:.1f}s)")
    t0 = time.time()

    # Canary uses a task token: "asr" for speech-to-text in source language.
    # source_lang / target_lang = bn for Bengali transcription.
    with torch.no_grad():
        hyps = model.transcribe(
            audio=[wav_path],
            task="asr",
            source_lang="bn",
            target_lang="bn",
            batch_size=1,
            return_hypotheses=True,
        )

    elapsed = time.time() - t0

    # Each hypothesis has .text and (when available) .start / .end timestamps.
    # Canary does not always emit per-token timestamps; we fall back to a
    # single segment spanning the whole audio if offsets are missing.
    segments = []
    for h in hyps:
        text = getattr(h, "text", str(h)).strip()
        start = getattr(h, "start", 0.0) or 0.0
        end = getattr(h, "end", duration) or duration
        if text:
            segments.append((start, end, text))

    # If we only got one big segment, split it into ~10s chunks for readability.
    if len(segments) <= 1 and segments:
        full_text = segments[0][2]
        # Naive split on Bangla danda / period; timestamps approximate.
        import re
        parts = [p.strip() for p in re.split(r"[।.!?]+", full_text) if p.strip()]
        n = len(parts) or 1
        seg_dur = duration / n
        segments = [(i * seg_dur, (i + 1) * seg_dur, parts[i]) for i in range(n)]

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
    ap.add_argument("--out-dir", default="outputs/canary")
    args = ap.parse_args()
    transcribe(args.wav, args.out_dir)


if __name__ == "__main__":
    main()
