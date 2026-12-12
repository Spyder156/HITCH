"""Force Prompting runner (#1 candidate). Runs in the `hitch-video` env, one process for many jobs.

Usage: python fp_runner.py jobs.json
jobs.json: {"out_dir": str, "steps": int, "jobs": [
    {"name": str, "image": png path (720x480 RGB), "poke_uv": [u, v] (pixels, TOP-LEFT origin),
     "angle_deg": image-plane angle (0 = right, 90 = up), "force": float in [0, 1], "prompt": str,
     "seed": int, "controlnet_weight": float (1 = use force signal, 0 = ignore it)}]}
Writes <out_dir>/<name>.mp4, <name>.npy ((49, 480, 720, 3) uint8), <name>_control.mp4.
Uses the authors' own control-signal function and model code from the cloned repo (unchanged).
"""

from __future__ import annotations

import json
import os
import sys
import time
import types

# Paths: local defaults; override on the pod with env vars.
FP_SRC = os.environ.get("FP_SRC", "/media/raghav/HardDrive1/HITCH/repos/force-prompting/src/force-prompting")
BASE = os.environ.get("FP_BASE", "/media/raghav/HardDrive1/HITCH/models/CogVideoX-5b-I2V")
CKPT = os.environ.get("FP_CKPT", "/media/raghav/HardDrive1/HITCH/models/force-prompting/"
                      "step-5000-checkpoint-point-force.pt")
# FP_OFFLOAD=0 (48 GB GPU): whole transformer on GPU. Default 1 (16 GB GPU): stream blocks from CPU.
OFFLOAD = os.environ.get("FP_OFFLOAD", "1") == "1"
sys.path.insert(0, FP_SRC)
# decord (video reader) and controlnet_aux (Canny/HED) are only used for TRAINING data in their
# dataset module; stub them so the module imports. Nothing in the inference path touches them.
for _name, _attrs in {"decord": ("VideoReader", "cpu", "gpu", "bridge"),
                      "controlnet_aux": ("CannyDetector", "HEDdetector")}.items():
    _m = types.ModuleType(_name)
    for _a in _attrs:
        setattr(_m, _a, None)
    sys.modules.setdefault(_name, _m)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer, T5EncoderModel  # noqa: E402

from data.controlnet_datasets import ForcePromptingDataset_PointForce as FPDS  # noqa: E402
from models.cogvideo_controlnet import CogVideoXControlnet  # noqa: E402
from models.cogvideo_transformer import CustomCogVideoXTransformer3DModel  # noqa: E402
from pipelines.controlnet_img2vid_pipeline import CogVideoXImageToVideoControlnetPipeline  # noqa: E402
from utils.model_utils import compute_prompt_embeddings  # noqa: E402

H, W, NF = 480, 720, 49
DT = torch.bfloat16


def control_signal(u: float, v: float, angle_deg: float, force: float) -> torch.Tensor:
    """Authors' load_controlnet_signal, called unchanged. Their inputs: x_pos = coordx/W and
    y_pos = coordy/H with coordy measured from the BOTTOM; they convert back with (1 - y_pos)*H.
    Our (u, v) are top-left pixels, so coordy = H - v.  returns (49, 3, 480, 720) float32."""
    fake = types.SimpleNamespace(min_force=0.0, max_force=1.0,  # = train.py val override
                                 get_gaussian_blob=lambda **kw: FPDS.get_gaussian_blob(None, **kw))
    return FPDS.load_controlnet_signal(fake, force, angle_deg, u / W, (H - v) / H)


def load_image(path: str) -> torch.Tensor:
    # same as BaseClass.load_pixel_values_image: LANCZOS resize to 720x480, then [-1, 1]
    img = Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS)
    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous().unsqueeze(0)
    return t / 127.5 - 1


def main(job_path: str):
    cfg = json.load(open(job_path))
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda")

    # 1) text embeddings (T5-XXL on GPU alone), then free it
    t0 = time.time()
    prompts = sorted({j["prompt"] for j in cfg["jobs"]} | {""})
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    te = T5EncoderModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=DT).to(dev)
    emb = {p: compute_prompt_embeddings(tok, te, p, 226, dev, DT).cpu() for p in prompts}
    del te
    torch.cuda.empty_cache()
    print(f"[fp] text embeddings for {len(prompts)} prompts in {time.time() - t0:.0f}s", flush=True)

    # 2) video model, built exactly like utils.model_utils.load_models + train.py (inference path)
    t0 = time.time()
    transformer = CustomCogVideoXTransformer3DModel.from_pretrained(BASE, subfolder="transformer",
                                                                    torch_dtype=DT)
    transformer.low_memory_mode = False
    vae = AutoencoderKLCogVideoX.from_pretrained(BASE, subfolder="vae", torch_dtype=DT)
    vae.enable_slicing()
    vae.enable_tiling()
    controlnet = CogVideoXControlnet(num_layers=6, downscale_coef=8, in_channels=3,
                                     num_attention_heads=48)
    sd = {k: v for k, v in transformer.state_dict().items() if "patch_embed.proj.weight" not in k}
    controlnet.load_state_dict(sd, strict=False)  # --init_from_transformer
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    missing, unexpected = controlnet.load_state_dict(ck["state_dict"], strict=False)
    print(f"[fp] controlnet ckpt: missing {len(missing)} unexpected {len(unexpected)}", flush=True)
    sched = CogVideoXDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
    pipe = CogVideoXImageToVideoControlnetPipeline.from_pretrained(
        BASE, transformer=transformer, text_encoder=None, vae=vae,
        controlnet=controlnet.to(dtype=DT), scheduler=sched, torch_dtype=DT)
    # 16 GB card: the 5B transformer (~11 GB bf16) does not fit next to activations. Stream its
    # blocks from CPU RAM (same weights, same math, only placement changes). ControlNet + VAE on GPU.
    vae.to(dev)
    controlnet.to(dev)
    if OFFLOAD:
        transformer.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"),
                                         offload_type="block_level", num_blocks_per_group=1,
                                         use_stream=True)
    else:
        transformer.to(dev)
    print(f"[fp] models on GPU in {time.time() - t0:.0f}s, "
          f"alloc {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    for j in cfg["jobs"]:
        t0 = time.time()
        ctrl = control_signal(j["poke_uv"][0], j["poke_uv"][1], j["angle_deg"], j["force"])
        gen = torch.Generator(device=dev).manual_seed(j.get("seed", cfg.get("seed", 42)))
        frames = pipe(
            image=load_image(j["image"]).to(dev),
            controlnet_frames=ctrl.unsqueeze(0).to(dev),
            prompt_embeds=emb[j["prompt"]].to(dev), negative_prompt_embeds=emb[""].to(dev),
            guidance_scale=6.0, use_dynamic_cfg=False, height=H, width=W, num_frames=NF,
            num_inference_steps=cfg["steps"], controlnet_weights=j.get("controlnet_weight", 1.0), generator=gen,
            output_type="np").frames[0]                      # (49, 480, 720, 3) float in [0, 1]
        vid = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        np.save(os.path.join(out, f"{j['name']}.npy"), vid)
        export_to_video(list(frames), os.path.join(out, f"{j['name']}.mp4"), fps=8)
        export_to_video(list(np.clip(frames + ctrl.permute(0, 2, 3, 1).numpy(), 0, 1)),
                        os.path.join(out, f"{j['name']}_control.mp4"), fps=8)
        print(f"[fp] {j['name']}: {time.time() - t0:.0f}s, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
