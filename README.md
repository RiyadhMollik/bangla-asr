# Bangla ASR (Whisper / Canary-1B / SeamlessM4T v2)

Transcribe Bangla video → text + SRT timestamps on an NVIDIA GPU.

## Requirements

- NVIDIA GPU with Docker support (NVIDIA Container Toolkit)
- Tested on RTX 5090 (Blackwell sm_120) with PyTorch 2.11+cu128

## Setup

1. Put your video file(s) in `./videos/` on the host:
```bash
mkdir -p videos
cp /path/to/your/video.mp4 videos/
```

2. Build and start the container:
```bash
docker compose up -d --build
```

> **Note:** If `docker compose` fails with CDI mount errors, use this instead:
> ```bash
> docker run -d --name bangla-asr --runtime=nvidia \
>   -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DISABLE_REQUIRE=true \
>   -e HF_HOME=/workspace/.hf_cache \
>   -v $(pwd)/outputs:/workspace/outputs \
>   -v $(pwd)/audio:/workspace/audio \
>   -v $(pwd)/.hf_cache:/workspace/.hf_cache \
>   -v $(pwd)/videos:/workspace/videos \
>   -v $(pwd):/workspace \
>   bangla-asr:latest tail -f /dev/null
> ```

3. Enter the container:
```bash
docker exec -it bangla-asr bash
```

4. Verify GPU:
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Usage

### Run all 3 models and compare

```bash
python run_all.py videos/myvideo.mp4
```

Outputs:
- `outputs/whisper/{transcript.txt, subtitles.srt}`
- `outputs/canary/{transcript.txt, subtitles.srt}`
- `outputs/seamless/{transcript.txt, subtitles.srt}`
- `outputs/comparison.md` (timing + status table)

### Run a single model

```bash
# Extract audio first
python extract_audio.py videos/myvideo.mp4

# Then one of:
python transcribe_whisper.py audio/myvideo.wav
python transcribe_canary.py   audio/myvideo.wav
python transcribe_seamless.py audio/myvideo.wav
```

## Model Details

- **Whisper Large-v3** (faster-whisper / CTranslate2): `beam_size=10`, `best_of=10`, `temperature=0`, `language="bn"`, VAD filter
- **NVIDIA Canary-1B** (NeMo): `task="asr"`, `source_lang="bn"`, `target_lang="bn"`
- **Meta SeamlessM4T v2** (HuggingFace): 30s chunks, `tgt_lang="ben"`, `num_beams=5`

All models expect 16 kHz mono WAV; `extract_audio.py` handles this via ffmpeg.

## Notes

- First run downloads model weights (~1-3GB each) into `.hf_cache` / NeMo cache.
- Pick the model with the best Bangla output, then optimize chunk/batch settings.
- PyTorch is installed from the cu128 index for Blackwell (sm_120) GPU support.
