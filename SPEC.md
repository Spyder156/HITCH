# HITCH spec v0 (items 1–2: the language + what each side must answer)

Three parts. Each one only speaks the language below.

```
 #1 Physics model            #3 HITCH (loop)                #2 Robot calibration
 "how objects respond"  <->  goal -> pick -> act -> check  <->  "what my body can do"
 never sees the robot         never sees joints               never sees the goal
```

## 1. The language

All units SI: meters, seconds, Newtons, radians.

| Word | Meaning | Fields |
|---|---|---|
| **World frame W** | right-handed, z up, fixed to the table | - |
| **Object frame O** | origin at the object's center of mass, axes fixed to the object | - |
| **ObjectState** | where the object is and how it moves | `pos_W` (3), `quat_WO` (4, w x y z, rotates O→W), `linvel_W` (3, m/s, of the COM), `angvel_W` (3, rad/s) |
| **Touch** | one contact | `point_O` (3, m, on the object surface), `force_O` (3, N, force ON the object) |
| **Interaction** | what happens to the object | `touches` (1 or more, all at once), `duration_s` (how long the forces are held) |
| **Prediction** | what physics expects | `state` (ObjectState after the horizon), `pos_std_m`, `rot_std_rad` (how sure) |
| **Feedback** | what the robot actually felt | `touches_felt` (same format as Touch, averaged over the push) |

Touches are written in the **object frame at the start of the step**, so the
same Interaction means the same thing to both sides, wherever the object is.
ASSUMPTION (v0): during a step, a touch moves with the object (sticking
contact). This is fine for short steps (≤ 0.2 s).

## 2. What each side must answer

**#1 Physics model** (`hitch/interfaces.py: PhysicsModel`)
- `predict(state, interaction, horizon_s) -> Prediction`
  "If this happens to the object, where is it after `horizon_s`?" (Forces act
  for `duration_s`, then the object coasts until `horizon_s`.)
- `update(state_before, interaction, feedback, state_after)`
  "Here is what really happened." The v0 physics model ignores it (correction is item 12).

**#2 Robot calibration** (`hitch/interfaces.py: RobotCalibration`)
- `menu(state) -> [Interaction]`: everything this body can do to the object right now.
- `reach(interaction, state) -> bool`: get into contact without moving the object.
- `apply(interaction, state) -> Feedback`: push for `duration_s`, then let go.

**Observer** (camera stand-in, `hitch/interfaces.py: Observer`)
- `observe() -> ObjectState`, `wait(seconds)`.

**#3 HITCH loop** (`hitch/loop.py`)
1. Observe the object; stop if at the goal.
2. Ask the robot for its menu. If it is empty, stop ("can't touch it").
3. Ask physics to predict every option; pick the one that ends closest to the goal.
   If none gets closer, stop ("no option makes progress").
4. Robot reaches the contact, then the object is observed again and physics re-predicts from that state.
5. Robot applies the push, the loop waits for the object to settle, then observes it.
6. Log predicted vs actual (the residual) and requested vs felt force, and send it to `physics.update`.

Decision taken while Raghav slept, ASSUMPTION: physics only answers forward
("if X, then what?"). HITCH does the inverse ("what gets me to the goal?") by
searching the robot's menu. So #1 can be any simulator or world model that
answers forward questions.
