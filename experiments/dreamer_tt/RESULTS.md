# Dreamer-TT, 2026-12-13

**Model**
- **Encoder:** TT-VidT, frozen.
- **Predictor:** a small transformer (4 layers, d = 384). Input: first-frame features (16 tokens) + frame-1 motion token + the Touch (touch point, direction, push length).
- **Two routes:**
  - **direct:** predicts box displacement and turn (needs labels).
  - **latent:** predicts the later motion tokens, then reads them out (label-free targets).
- **Ablation:** the same model with the touch point moved to the box centre.
- **Data:** simulated pushes, 2,000 or 10,000 training clips. Test sets: held-out 100, never-seen look 50, new shapes 30.
- **Seeds:** 3 at 10k, 2 at 2k. Script: `dreamer_tt.py`.

**Results at 10k clips (mean ± std over 3 seeds)**

| | held-out | never-seen look | new shapes |
|---|---|---|---|
| direct: direction error | 3.0° ± 0.4 | 16.4° ± 1.8 | 3.4° ± 0.3 |
| direct: end-position error | 0.72 ± 0.09 cm | 2.50 ± 0.35 cm | 0.81 ± 0.19 cm |
| direct: turn sign right | 0.91 ± 0.02 | 0.74 ± 0.03 | 0.83 ± 0.03 |
| no touch point: end error / turn sign | 1.94 cm / 0.53 | 2.65 cm / 0.48 | 2.03 cm / 0.54 |
| latent route: end error | 8.8 cm | diverges | 9.2 cm |
| ceiling (readout of TRUE TT-VidT motion): end error / turn sign | 0.53 cm / 0.96 | 2.38 cm / 0.77 | 0.90 cm / 1.00 |

**Comparison.** Dreamer v1 (fine-tuned 5B video model) on the same held-out set: 4.6 cm end error, turn sign 0.68, ~5 min per prediction. Dreamer-TT predicts in milliseconds.

**Reading**
- **Where you touch matters, clearly:** without it, turn sign falls to chance on every set and end error is 2.5–2.7× larger on held-out pushes and new shapes.
- **Scaling data 5× helps a lot:** held-out end error 2.10 → 0.72 cm, turn sign 0.66 → 0.91.
- **The direct route is near the ceiling of what TT-VidT's features carry.** On the never-seen look it's limited by the features themselves: the ceiling there is 2.4 cm.
- **The label-free latent route fails, and that's the open problem for learning from unlabeled internet video.** The motion signal is a small fraction of TT-VidT's token variance, so plain error-matching on the tokens loses it.

**Caveats:** simulated pushes only; the direct route uses simulator labels.
