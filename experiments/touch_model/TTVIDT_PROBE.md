# TT-VidT motion-token probe, 2026-12-13

**Question.** Do TT-VidT's per-frame motion embeddings carry how far an object moved and how much it turned? If they do, they're a good space for Dreamer to predict in.

**Setup**
- **Encoder:** `KBlueLeaf/TTVidT`, frozen.
- **Input:** 8 frames at 6 fps (video frames 20→48), centre 480×480 crop, resized to 256.
- **Readout:** a linear (ridge) fit on the 2,000 training clips, scored on held-out sets.
- **Answers:** box displacement in the camera's ground axes, distance, and turn, all from MuJoCo.
- **Script:** `probe_ttvidt.py`.
- **Env:** `hitch-ttvidt`. It needs transformers 5.10–5.20: version 5.27 renamed `rope_embeddings`, and 4.57 has no `model.layer`.

**Results (R² on held-out clips)**

| | held-out (100) | never-seen look (50) | new shapes (30) |
|---|---|---|---|
| displacement, right / away | 0.99 / 0.99 | 0.96 / 0.95 | 0.97 / 0.97 |
| distance from the two parts (error) | 0.97 (0.64 cm) | 0.93 (0.90 cm) | 0.93 (0.85 cm) |
| direction error (median) | 3.0° | 9.2° | 5.4° |
| turn | 0.64 (sign right 93%) | fails (−2.8, sign 58%) | 0.30 (sign 94%) |
| controls: shuffled labels / first frame only | ≈ 0 | ≈ 0 | ≈ 0 |

Distance spread across clips is 4–5 cm.

**Reading**
- **"How far" and "which way" are linearly present** in TT-VidT's motion space and survive a new table look and new shapes. That's exactly what Dreamer v1, which works in pixel space, failed to produce.
- **Turning is weaker,** and the turn readout breaks on the never-seen look.
- **A direct linear distance readout breaks on the new look,** because distance isn't linear in the features. Computing it from the two predicted parts works.

**Caveats**
- This tests what the representation encodes, not whether anything can predict it.
- Simulated pushes only. Real video is next.
