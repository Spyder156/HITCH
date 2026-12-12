# Video-model probe, 2026-12-11

**Question.** Can a public, poke-conditioned video model act as HITCH's physics plugin (#1)?
Test case: a box on a table gets poked. Does the model predict where the box ends up?

## Setup
- **Scene:** a 0.1 m, 0.5 kg box on a table, μ = 0.4. MuJoCo gives the exact ground truth.
- **Camera:** one fixed camera; the start image is rendered at each model's native size.
- **Pokes:** 10 total (`probe.py: POKES`). Three strengths, ±x and ±y directions, three off-center pokes (these must turn the box ±31.5°), and one diagonal.
- **Conditions:** seed 42 for every poke; seed 7 on 2 pokes (on all 10 for PhyCo); one control with the signal off.
- **Prompt:** neutral, the same for every model. It never states a direction (the authors' own prompts do).
- **Hardware:** RunPod L40S. The ledger is `/media/raghav/HardDrive1/HITCH/runpod_ledger.md`.
- **Data:** all videos are under `/media/raghav/HardDrive1/HITCH/runs/vm_probe_20261211/`. Metrics are in `runs/vm_probe_20261211/metrics_*.json`.

## Plumbing checks (known answers)
- **Camera projection:** rendered markers land within 0.26 px of the prediction.
- **Tracker** (yellow top plate → table plane): ≤ 1.6 mm and ≤ 0.1° on rendered truth video, at 720×480 and at 768×432.
- **Force Prompting:**
  - My runner moves the authors' own toy van left, as asked.
  - Their force-blob function is called unchanged; blob start pixel and direction were checked.
- **KineMask:**
  - Its velocity-color code was measured on 30 of its training videos. Green = left/right image velocity (R² 0.83). Blue = toward/away from the camera (weak fit, R² 0.19, an ASSUMPTION).
  - The mask colors survive mp4 compression within 2 levels.
- **PhyCo:**
  - Angle convention read from its code: `atan2(dv, du)`, v pointing down.
  - Its own force drawings point the intended way.
  - The mask run-length encoding round-trips exactly.

## Results (seed 42, 10 pokes, signal on)

| | Force Prompting | KineMask | PhyCo |
|---|---|---|---|
| Box moves (> 5 mm) | 4/10 | 10/10 | 10/10 |
| Direction error, median (max) | 4.8° (9.9°) | 8.8° (27.8°) | 15.6° (44.6°) |
| Distance vs truth | 0.63–0.84× when it moves | 2–4× too far | ~constant 23 cm, 1–5× too far |
| Distance rank corr. with truth | 0.43 | 0.18 | 0.10 |
| Off-center pokes: turns the right way | 1/3 (tiny) | 1/3 | 1/3 (±3°, noise) |
| Same input, seed 7 | P02: 4.9 cm → 0 cm | distance stable, turn 0° → 28° | 23 → 37–40 cm |
| Control without the signal | box flies off screen | tracking lost | moves 23 cm right anyway |

## Reading
- **No public model is usable as a physics plugin for a sliding box.**
  - Direction is roughly right when the model moves the box at all.
  - Magnitude is not respected.
  - Rotation from an off-center poke is never right.
  - Results swing a lot between seeds.
- **Force Prompting** is the most precise but usually doesn't move the box. It only moves it for pushes with a rightward part.
- **KineMask and PhyCo** always move the box, but ignore push strength. PhyCo's motion looks a lot like its no-signal control, which suggests the text/base prior dominates over the force signal.
- **Neither KineMask nor PhyCo can be told where the poke lands** (one uniform signal per object). That makes off-center pokes inexpressible, and rotation is exactly the physics HITCH needs.

## Caveats (not checked)
- K = 1 seed for most pokes (2 seeds on 2 pokes for Force Prompting and KineMask). The statistics are thin.
- **Synthetic, plain-looking scene:** it may be out of distribution for models trained on real video.
- **The force/velocity-to-physics scale is unknown for every model.** Only direction, ranking, and distance after fitting one scale are meaningful.
- **KineMask's blue-channel convention** is an assumption (weak fit), but its ±y results (4–11° off) support it.
- No variant that puts the direction in the prompt was run (it would leak the answer).
