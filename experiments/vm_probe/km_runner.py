"""KineMask runner (#1 candidate). Runs on the pod in its own venv (authors' modified diffusers fork).

Usage: python km_runner.py km_jobs.json
km_jobs.json: {"out_dir": str, "steps": int, "jobs": [{"name", "image" (720x480 png), "mask" (velocity
mask mp4; only frame 0 is used), "prompt", "seed", "controlnet_weight" (0.5 = authors' default,
0 = ignore the velocity mask)}]}
Model setup copied from finetrainers/examples/_legacy/training/cogvideox/
test_generations_detailed_descriptions_for_real.py (prepare_model, generate_video), unchanged.
Writes <out_dir>/<name>.npy ((49, 480, 720, 3) uint8) and <name>.mp4.
"""

from __future__ import annotations

import json
import os
import sys
import time

KM_DIR = os.environ.get("KM_DIR", "/root/hitch/repos/KineMask")
BASE = os.environ.get("KM_BASE", "/root/hitch/models/CogVideoX-5b-I2V")
CKPT = os.environ.get("KM_CKPT", "/root/hitch/models/KineMask/Second_Stage_Checkpoint/"
                      "controlnet-558.safetensors")
sys.path.insert(0, os.path.join(KM_DIR, "finetrainers/examples/_legacy/training/cogvideox"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from cogvideo_controlnet import CogVideoXControlnet  # noqa: E402
from diffusers import (CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline,  # noqa: E402
                       CogVideoXTransformer3DModel)
from diffusers.utils import export_to_video, load_image  # noqa: E402


def prepare_model(base_model_path: str, controlnet_model_path: str):
    # identical to the authors' prepare_model
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        base_model_path, subfolder="transformer", torch_dtype=torch.bfloat16)
    controlnet = CogVideoXControlnet(num_layers=8, downscale_coef=8, in_channels=3,
                                     num_attention_heads=48)
    ckpt = torch.load(controlnet_model_path, map_location="cpu", weights_only=False)
    m, u = controlnet.load_state_dict(dict(ckpt["state_dict"].items()), strict=False)
    print(f"[km] controlnet ckpt: missing {len(m)} unexpected {len(u)}", flush=True)
    scheduler = CogVideoXDPMScheduler.from_pretrained(base_model_path, subfolder="scheduler")
    transformer.requires_grad_(False)
    controlnet.requires_grad_(False)
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        pretrained_model_name_or_path=base_model_path,
        transformer=transformer.to(dtype=torch.bfloat16),
        controlnet=controlnet.to(dtype=torch.bfloat16),
        scheduler=scheduler, torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


def main(job_path: str):
    cfg = json.load(open(job_path))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    t0 = time.time()
    pipe = prepare_model(BASE, CKPT)
    print(f"[km] model ready in {time.time() - t0:.0f}s", flush=True)
    for j in cfg["jobs"]:
        t0 = time.time()
        frames = pipe(  # same arguments as the authors' generate_video
            image=load_image(image=j["image"]), prompt=j["prompt"], mask=j["mask"],
            first_mask_only=True, guidance_scale=7.0, height=480, width=720,
            max_sequence_length=226, use_dynamic_cfg=False,
            controlnet_weights=j["controlnet_weight"], num_inference_steps=cfg["steps"],
            generator=torch.Generator(device="cuda").manual_seed(j["seed"]),
            output_type="np").frames[0]
        vid = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        np.save(os.path.join(cfg["out_dir"], f"{j['name']}.npy"), vid)
        export_to_video(list(frames), os.path.join(cfg["out_dir"], f"{j['name']}.mp4"), fps=8)
        print(f"[km] {j['name']}: {time.time() - t0:.0f}s, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
