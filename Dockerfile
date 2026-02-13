FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg git wget libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Clone JoyVASA
RUN git clone https://github.com/jdh-algo/JoyVASA.git /app/joyvasa
WORKDIR /app/joyvasa

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir runpod onnxruntime-gpu

# Download LivePortrait + JoyVASA model weights
# JoyVASA uses huggingface_hub for model downloads
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('jdh-algo/JoyVASA', local_dir='/app/joyvasa/pretrained_models/joyvasa')" || true
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('KwaiVGI/LivePortrait', local_dir='/app/joyvasa/pretrained_models/liveportrait')" || true

# Copy RunPod handler
COPY handler.py /app/handler.py

# Set working directory
WORKDIR /app

CMD ["python", "-u", "/app/handler.py"]
