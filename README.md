# HITCH

A robot-free bridge between a **physics model** and a **robot**.

```
 #1 Physics model            #3 HITCH (loop)                #2 Robot calibration
 "how objects respond"  <->  goal -> pick -> act -> check  <->  "what my body can do"
 never sees the robot         never sees joints               never sees the goal
```

They talk only in **touches**: where an object is touched, which way, and how far. The physics side can be any model that answers "if this touch happens, how does the object move?". The long-term goal is a video world model trained on internet video. Each robot only needs its own calibration. See [SPEC.md](SPEC.md).

## What's here

| Path | What |
|---|---|
| `hitch/` | v0 of the bridge: touch language (`ir.py`), interfaces, the loop, a MuJoCo physics stand-in, a single-motor robot |
| `tests/` | known-answer tests for frames, signs and units (`python -m pytest -q`) |
| `scripts/run_demo.py` | v0 loop demo: push a box to a goal |
| `experiments/vm_probe/` | can public poke-conditioned video models predict pushes? (Force Prompting, KineMask, PhyCo) — [RESULTS](experiments/vm_probe/RESULTS.md) |
| `experiments/touch_model/` | fine-tuning a video model on HITCH touches, with simulated data and evaluation — [RESULTS](experiments/touch_model/RESULTS.md) |
| `runs/` | small result files (metrics JSON, plots) |

## Findings so far
- **Public video models are not physics engines yet.** They get the push direction roughly right, but not the distance or turning, and they're unstable across seeds.
- **Training on the touch format helps.** On held-out simulated pushes, our fine-tuned model always responds to the touch. Direction error drops from 38° to 16°, and the turn direction is right in 15/22 cases instead of 4/22. It still overshoots distance.

## Setup
- `hitch` (Python 3.11): `pip install mujoco numpy pytest matplotlib imageio imageio-ffmpeg`
- Video models: see the pod scripts in `experiments/*/pod/` (torch 2.7 + CUDA 12.8, diffusers 0.35; PhyCo uses its own `uv sync`).
