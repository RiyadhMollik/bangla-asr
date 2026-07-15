"""Extract audio from a video file and convert to 16 kHz mono WAV.

Usage:
    python extract_audio.py <video_path> [--out audio/output.wav]

All three ASR models (Whisper, Canary-1B, SeamlessM4T v2) expect 16 kHz mono
WAV, so this normalizes the input once.
"""
import argparse
import os
import subprocess
import sys


def extract_audio(video_path: str, out_path: str) -> str:
    if not os.path.isfile(video_path):
        sys.exit(f"Video not found: {video_path}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",            # overwrite
        "-i", video_path,
        "-vn",           # no video
        "-ac", "1",      # mono
        "-ar", "16000",  # 16 kHz
        "-c:a", "pcm_s16le",
        out_path,
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"Wrote: {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Extract 16kHz mono WAV from video.")
    ap.add_argument("video", help="Path to input video file.")
    ap.add_argument(
        "--out",
        default=None,
        help="Output WAV path (default: audio/<video_name>.wav).",
    )
    args = ap.parse_args()

    if args.out:
        out = args.out
    else:
        base = os.path.splitext(os.path.basename(args.video))[0]
        out = os.path.join("audio", f"{base}.wav")

    extract_audio(args.video, out)


if __name__ == "__main__":
    main()
