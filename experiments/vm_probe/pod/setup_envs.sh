#!/bin/bash
set -e
export PATH=/root/.local/bin:$PATH
uv venv -q --python 3.11 /root/venv-fp
VIRTUAL_ENV=/root/venv-fp uv pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=/root/venv-fp uv pip install -q diffusers==0.35.1 transformers==4.47.1 accelerate==1.2.1 sentencepiece safetensors einops opencv-python-headless imageio imageio-ffmpeg pandas "numpy<2" protobuf pillow
echo FP_ENV_OK
uv venv -q --python 3.10 /root/venv-km
VIRTUAL_ENV=/root/venv-km uv pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=/root/venv-km uv pip install -q -e /root/hitch/repos/KineMask/diffusers
VIRTUAL_ENV=/root/venv-km uv pip install -q transformers==4.47.1 accelerate==1.2.1 sentencepiece safetensors einops decord opencv-python-headless imageio imageio-ffmpeg "numpy<2" protobuf
echo KM_ENV_OK
