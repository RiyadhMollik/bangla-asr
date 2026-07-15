"""Transcribe a WAV file with faster-whisper (Whisper Large-v3, GPU).

Outputs:
  - <out_dir>/transcript.txt   (plain Bangla text)
  - <out_dir>/subtitles.srt    (timestamps)

Usage:
    python transcribe_whisper.py <wav_path> [--out-dir outputs/whisper]

Decoding settings tuned for accuracy on low-resource Bangla:
  beam_size=10, best_of=10, temperature=0, language forced to "bn".
"""
import argparse
import os
import time

from faster_whisper import WhisperModel


def fmt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(f"{fmt_timestamp(seg.start)} --> {fmt_timestamp(seg.end)}\n")
            f.write(f"{seg.text.strip()}\n\n")


def write_txt(segments, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg.text.strip() + "\n")


def transcribe(wav_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    print("Loading Whisper large-v3 on GPU (float16)...")
    model = WhisperModel(
        "large-v3",
        device="cuda",
        compute_type="float16",
    )

    print(f"Transcribing: {wav_path}")
    t0 = time.time()
    segments, info = model.transcribe(
        wav_path,
        language="bn",
        beam_size=10,
        best_of=10,
        temperature=0,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        # Anti-repetition settings
        condition_on_previous_text=False,
        compression_ratio_threshold=2.4,
        no_speech_threshold=0.6,
        repetition_penalty=1.1,
    )
    segments = list(segments)  # consume generator
    elapsed = time.time() - t0

    txt_path = os.path.join(out_dir, "transcript.txt")
    srt_path = os.path.join(out_dir, "subtitles.srt")
    write_txt(segments, txt_path)
    write_srt(segments, srt_path)

    print(f"Done in {elapsed:.1f}s")
    print(f"Detected language: {info.language} (p={info.language_probability:.2f})")
    print(f"Text:  {txt_path}")
    print(f"SRT:   {srt_path}")
    return elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="Path to 16kHz mono WAV.")
    ap.add_argument("--out-dir", default="outputs/whisper")
    args = ap.parse_args()
    transcribe(args.wav, args.out_dir)


if __name__ == "__main__":
    main()
