#!/bin/bash
set -e
export PATH=/root/.local/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
C=/root/hitch/repos/phyco/checkpoints
/root/venv-dl/bin/python - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
C="$C"
print(hf_hub_download("nnsriram97/phyco","phyco.pt",local_dir=f"{C}/phyco"),flush=True)
print(snapshot_download("google-t5/t5-11b",local_dir=f"{C}/google-t5/t5-11b",revision="90f37703b3334dfe9d2b009bfcbfbf1ac9d28ea3",ignore_patterns=["tf_model.h5"]),flush=True)
PY
echo PHYCO_DL_OK
cd /root/hitch/repos/phyco
uv venv -q --python 3.10 --allow-existing .venv
source .venv/bin/activate
uv sync --extra cu126 --active --inexact
.venv/bin/python -m ensurepip --upgrade >/dev/null
.venv/bin/python -m pip install -q --upgrade pip setuptools wheel
.venv/bin/python -m pip uninstall -y -q opencv-python opencv-contrib-python opencv-python-headless || true
.venv/bin/python -m pip install -q --no-cache-dir opencv-python-headless==4.11.0.86
.venv/bin/python -c "import torch, transformer_engine, flash_attn; print(\"PHYCO_ENV_OK torch\", torch.__version__, \"cuda\", torch.cuda.is_available())"
