"""Benchmark runner: extract audio from a video, run all 3 ASR models,
write a comparison.md summary.

Usage:
    python run_all.py <video_path> [--skip-canary] [--skip-seamless]

Outputs:
    outputs/<model>/{transcript.txt, subtitles.srt}
    outputs/comparison.md
"""
import argparse
import os
import time
import traceback


def run_model(name: str, fn, wav: str, out_dir: str):
    print(f"\n{'='*60}\nRunning {name}\n{'='*60}")
    try:
        elapsed = fn(wav, out_dir)
        return {"model": name, "status": "ok", "time_s": round(elapsed, 1), "error": ""}
    except Exception as e:
        tb = traceback.format_exc()
        print(f"{name} FAILED:\n{tb}")
        return {"model": name, "status": "failed", "time_s": 0.0, "error": str(e)[:200]}


def write_comparison(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ASR Model Comparison\n\n")
        f.write("| Model | Status | Time (s) | Error |\n")
        f.write("|-------|--------|----------|-------|\n")
        for r in rows:
            f.write(f"| {r['model']} | {r['status']} | {r['time_s']} | {r['error']} |\n")
        f.write("\nReview `outputs/<model>/transcript.txt` to compare Bangla quality.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="Path to input video.")
    ap.add_argument("--skip-canary", action="store_true")
    ap.add_argument("--skip-seamless", action="store_true")
    ap.add_argument("--skip-whisper", action="store_true")
    args = ap.parse_args()

    # 1. Extract audio
    from extract_audio import extract_audio
    base = os.path.splitext(os.path.basename(args.video))[0]
    wav = os.path.join("audio", f"{base}.wav")
    extract_audio(args.video, wav)

    rows = []

    if not args.skip_whisper:
        from transcribe_whisper import transcribe as w
        rows.append(run_model("whisper-large-v3", w, wav, "outputs/whisper"))

    if not args.skip_canary:
        from transcribe_canary import transcribe as c
        rows.append(run_model("canary-1b", c, wav, "outputs/canary"))

    if not args.skip_seamless:
        from transcribe_seamless import transcribe as s
        rows.append(run_model("seamless-m4t-v2", s, wav, "outputs/seamless"))

    write_comparison(rows, "outputs/comparison.md")
    print("\nComparison written to outputs/comparison.md")


if __name__ == "__main__":
    main()
