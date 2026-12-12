# Touch-trained video model v1, 2026-12-12

**Question.** If a video model is trained on HITCH touches (contact point + direction + push distance), does it predict box pushes better than the public model?

Demo page with the videos: https://claude.ai/artifact/HkCUZrZzaLuutkHU7S4MEZ (private).

## Setup
- **Data:** `gen_pokes.py`. 2,000 MuJoCo clips: a box pushed by an invisible finger (a kinematic sphere).
  - Random: box size and color, 5 table textures, camera jitter, touch point, direction (±30°), push 0–20 cm. 5% of clips have no push.
  - Timing copies Force Prompting's data: 24 fps, finger reaches the box at video frame 22, training clip = frames 10–58.
- **Touch encoding:** Force Prompting's own control signal, unchanged.
  - Dot start = top-face pixel above the contact point. Angle = image direction.
  - force = push distance / 0.20 m.
- **Model:** Force Prompting's point-force ControlNet on CogVideoX-5B-I2V, initialized from the authors' step-5000 weights.
  - The authors' training script with their arguments, except: 1 GPU, no DeepSpeed, 1,500 steps, warmup 100.
  - Their weights were copied as `step-1-checkpoint.pt`, so the optimizer and learning-rate schedule start fresh.
  - One A100, 8.5 h.
- **Test sets:**
  - 30 held-out clips (seed 99, training look).
  - 15 never-seen clips (marble table, blue boxes).
  - 30 new-shape clips (bars, slabs): generated, not evaluated yet.
- **Evaluation:** `eval_touch.py` + `compare.py`. Track the yellow top plate in each generated video and compare with MuJoCo poses (frames 10 → 58).
- **Known-answer checks:**
  - Tracker ≤ 1.7 mm / 0.6° on truth clips with jittered cameras and on the new shapes.
  - The evaluation scores the true videos perfectly: direction 0.1°, ratio 1.00, rank 1.00, turn sign 22/22.

## Results (one seed per clip)

| | Original | step 500 | final 1500 | Original | step 500 | final 1500 |
|---|---|---|---|---|---|---|
| | held-out 30 | | | never-seen 15 | | |
| moves when pushed | 14/29 | 29/29 | 29/29 | 8/14 | 14/14 | 14/14 |
| direction error | 37.6° | 22.8° | **16.3°** | 24.0° | 17.3° | **7.3°** |
| end-position error | 6.8 cm | **4.3** | 4.6 | **3.5** | 4.1 | 4.8 |
| distance vs truth | 0.01× | 1.39× | 1.48× | 0.64× | 2.11× | 1.78× |
| distance rank corr. | 0.32 | **0.81** | 0.57 | 0.47 | 0.68 | **0.89** |
| turn sign right | 4/22 | 10/22 | **15/22** | 1/9 | 5/9 | 5/9 |
| turn error | 12.4° | 11.2° | **10.1°** | 11.1° | **4.8°** | 5.4° |
| no-push stays still | 1/1 | 0/1 | 0/1 | 1/1 | 0/1 | 1/1 |

Learning curve (same 20 held-out clips), direction error: 34.8° (original) → 10.9° (500) → 32.9° (1000) → 16.8° (1500). Not monotonic.

## Reading
- **Clear gains:** the model now always responds to the touch, direction errors are much smaller, and the turn sign is right far more often.
- **Distance is not learned:** it overshoots small pushes (~1.5×). Its end-position error is no better than step 500, and on the never-seen look it's worse than the original, which often just doesn't move the box.
- **Home-field caveat:** the model trained on this kind of data. The format ablation (touch at the box center) is the test that shows whether the touch point itself matters.

## Not checked / caveats
- One seed per clip. Small sets: 30 + 15 clips, 1 no-push clip per set.
- The new-shape test set exists but wasn't run.
- No checkpoint selection on a separate validation set.

## Next (needs go, ~$29)
- Format ablation: training list `pokes_all_center.csv` is ready.
- New-shapes evaluation: jobs ready.
- Training ideas to fix distance and turning: weight the training loss on the box, a sharper touch encoding, more small and off-center pushes, reward fine-tuning.
