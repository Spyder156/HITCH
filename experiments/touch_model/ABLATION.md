# Touch-point ablation, 2026-12-13

**Question.** Does Dreamer use *where* you touch? Same data and training (1,500 steps from Force Prompting's weights). The only difference: the touch dot starts at the box centre instead of the touch point. One seed per push.

| | held-out (30) | | never-seen look (15) | | new shapes (30) | |
|---|---|---|---|---|---|---|
| | touch point | centre | touch point | centre | touch point | centre |
| direction error | 16.3° | 14.6° | 7.3° | 12.4° | 22.5° | 31.1° |
| end-position error (cm) | 4.6 | 4.4 | 4.8 | 5.3 | 5.0 | 5.7 |
| turn sign right | 15/22 | 16/22 | 5/9 | 6/9 | 9/16 | 5/16 |
| turn error | 10.1° | 14.6° | 5.4° | 7.6° | 7.9° | 10.6° |

**Reading**
- **The pixel-space video model (Dreamer v1) barely uses the touch point on familiar scenes:** a tie on held-out.
- **It helps on unfamiliar looks and new shapes,** and it lowers turn error everywhere.
- **The same ablation with Dreamer-TT** (TT-VidT features + small predictor, 2 seeds) shows a clear effect. Without the touch point, turn sign drops to chance (0.48 vs 0.65), and end error goes from 2.1 cm to 3.4 cm.
- **Likely cause for the weak effect:** the touch encoding (a 37 px shift of a soft 20 px dot) is too weak for the big video model.
