FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps: ffmpeg for audio extraction, build tools for some pip packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        python3.11 \
        python3.11-venv \
        python3.11-dev \
        python3-pip \
        build-essential \
        git \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default python and upgrade pip
RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
    python -m pip install --upgrade pip setuptools wheel

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt

# Install PyTorch with CUDA 12.8 for Blackwell (sm_120 / RTX 5090) support
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install Cython + numpy first, then youtokentome with --no-build-isolation
# (youtokentome's setup.py imports Cython but doesn't declare it as a build dep)
RUN pip install --no-cache-dir cython==3.0.11 numpy==1.26.4 && \
    pip install --no-cache-dir --no-build-isolation youtokentome==1.0.6

RUN pip install --no-cache-dir -r requirements.txt

# Pre-create output dirs
RUN mkdir -p /workspace/outputs /workspace/audio

COPY . /workspace

# Default entrypoint kept simple; run scripts explicitly via docker run
CMD ["bash"]
