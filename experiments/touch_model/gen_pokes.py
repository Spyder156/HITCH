"""Training/test data for our touch-conditioned video model (fine-tune of Force Prompting's ControlNet).

A clip = a box on a table, touched by an INVISIBLE finger (kinematic sphere) that moves a contact point
on the box by a set distance. This is the HITCH touch: u = (contact point c, direction n, push distance D).
Mass does not matter for a position-controlled push, so the touch is fully visible-in-video information.

Timing matches the authors' Blender data: render 60 frames at 24 fps, the finger reaches the box at
frame 22; their loader trains on frames 10..58, so the push starts ~12 frames into each 49-frame clip.

Model input (Force Prompting's own format, their signal code unchanged):
  coordx, coordy: pixel of the top-face point 1.5 cm inside the touched edge, above the contact point
                  (BOTTOM-LEFT origin, as their CSVs), width/height = 720/480
  angle:          image direction of the push, degrees, 0 = right, 90 = up
  force:          push distance D / D_MAX in [0, 1]  (their blob travels 90 + 270 * force px)
Units: meters, seconds, radians (degrees only in the CSV). World frame W: z up, table at z = 0.

Usage: python gen_pokes.py <out_dir> <n_clips> <seed> [--ood] [--shapes]
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from experiments.vm_probe.scene import CameraSpec  # noqa: E402

FPS, N_FRAMES, CONTACT_FRAME = 24, 60, 22
D_MAX = 0.20                  # m, push distance that maps to force = 1
MU = 0.4                      # ASSUMPTION v1: friction fixed (it cannot be seen in an image)
TIP_R = 0.006                 # m, invisible finger radius
APPROACH = 0.01               # m, finger starts this far outside the box face
PROMPT = ("A small box with a yellow top sits on a table. The box is pushed and slides "
          "across the tabletop, then comes to rest. The camera is static and looks down "
          "at the table from above at an angle. Soft indoor lighting, realistic, high detail.")
TEX_DIR = pathlib.Path(__file__).with_name("textures")


def make_textures():
    """Procedural table textures: 5 for training, 1 held out ('ood_marble')."""
    TEX_DIR.mkdir(exist_ok=True)
    H = W = 1024
    y, x = np.mgrid[0:H, 0:W] / H
    specs = {  # name: (seed, base rgb, dark rgb, ring freq, warp, style)
        "wood_a": (0, (0.62, 0.45, 0.30), (0.42, 0.28, 0.17), 18, 0.35, "rings"),
        "wood_b": (1, (0.75, 0.60, 0.42), (0.55, 0.40, 0.25), 25, 0.25, "rings"),
        "wood_c": (2, (0.45, 0.30, 0.20), (0.28, 0.18, 0.11), 12, 0.45, "rings"),
        "gray_lino": (3, (0.70, 0.70, 0.68), (0.55, 0.55, 0.53), 0, 0.0, "noise"),
        "green_mat": (4, (0.25, 0.45, 0.30), (0.18, 0.33, 0.22), 0, 0.0, "noise"),
        "ood_marble": (5, (0.88, 0.88, 0.90), (0.55, 0.55, 0.60), 6, 1.5, "rings"),
    }
    for name, (seed, base, dark, freq, warp, style) in specs.items():
        rng = np.random.default_rng(seed)
        n = np.zeros((H, W))
        for k in range(12):
            fx, fy = rng.uniform(0.5, 6, 2)
            n += np.sin(2 * np.pi * (fx * x + fy * y) + rng.uniform(0, 2 * np.pi)) / (k + 1)
        fine = np.convolve(rng.normal(0, 1, H * W), np.ones(9) / 9, mode="same").reshape(H, W)
        if style == "rings":
            t = 0.5 + 0.25 * np.sin(2 * np.pi * (freq * y + warp * n)) + 0.08 * fine
        else:
            t = 0.5 + 0.15 * n / 2 + 0.2 * fine
        img = np.array(dark) + (np.array(base) - np.array(dark)) * np.clip(t, 0, 1)[..., None]
        imageio.imwrite(TEX_DIR / f"{name}.png", (np.clip(img, 0, 1) * 255).astype(np.uint8))


TRAIN_TEX = ["wood_a", "wood_b", "wood_c", "gray_lino", "green_mat"]
OOD_TEX = ["ood_marble"]


def scene_xml(half, side_rgba, tex, cam: CameraSpec, box_xy, box_yaw, tip_start) -> str:
    hx, hy, hz = half
    q = (np.cos(box_yaw / 2), 0, 0, np.sin(box_yaw / 2))
    plate = (hx - 0.008, hy - 0.008, 0.0015)  # yellow top plate (tracking marker), inset 8 mm
    mass = 500.0 * 8 * hx * hy * hz            # 500 kg/m^3; irrelevant for a position-controlled push
    return f"""
<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <visual><global offwidth="{cam.width}" offheight="{cam.height}"/>
    <quality shadowsize="4096"/><headlight ambient="0.4 0.4 0.4" diffuse="0.35 0.35 0.35"
    specular="0.05 0.05 0.05"/></visual>
  <asset><texture name="tex" type="2d" file="{TEX_DIR / (tex + '.png')}"/>
    <material name="table" texture="tex" texrepeat="1 1" reflectance="0"/></asset>
  <worldbody>
    <light pos="0.3 -0.4 1.5" dir="-0.2 0.3 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <geom name="floor" type="plane" size="1 1 0.1" material="table"/>
    {cam.mjcf()}
    <body name="object" pos="{box_xy[0]} {box_xy[1]} {hz}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">
      <freejoint/>
      <geom name="object_geom" type="box" size="{hx} {hy} {hz}" mass="{mass}"
            friction="{MU} 0.005 0.0001" priority="1" rgba="{' '.join(map(str, side_rgba))} 1"/>
      <geom name="top_plate" type="box" size="{plate[0]} {plate[1]} {plate[2]}"
            pos="0 0 {hz + plate[2]}" mass="0" contype="0" conaffinity="0" rgba="0.95 0.8 0.1 1"/>
    </body>
    <body name="finger" mocap="true" pos="{tip_start[0]} {tip_start[1]} {tip_start[2]}">
      <geom name="tip" type="sphere" size="{TIP_R}" rgba="0 0 0 0"/>
    </body>
  </worldbody>
</mujoco>"""


def hsv_to_rgb(h, s, v):
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, qv, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (qv, v, p), (p, v, t), (p, qv, v), (t, p, v), (v, p, qv)][i]


def sample_params(rng, ood: bool, shapes: bool = False):
    half = (rng.uniform(0.035, 0.065), rng.uniform(0.035, 0.065), rng.uniform(0.03, 0.055))
    if shapes:  # held-out shapes, never in training: long bars and flat slabs
        half = ((rng.uniform(0.08, 0.10), rng.uniform(0.02, 0.03), rng.uniform(0.03, 0.04))
                if rng.uniform() < 0.5 else
                (rng.uniform(0.06, 0.075), rng.uniform(0.06, 0.075), rng.uniform(0.015, 0.02)))
    # side colors avoid yellow/orange (hue 0.04-0.25): the tracker follows the YELLOW top plate
    hue = rng.uniform(0.55, 0.7) if ood else float(rng.choice([rng.uniform(0.94, 1.0), rng.uniform(0.0, 0.03),
                                                               rng.uniform(0.3, 0.5), rng.uniform(0.75, 0.92)]))
    side = hsv_to_rgb(hue, rng.uniform(0.5, 0.9), rng.uniform(0.35, 0.8))
    cam = CameraSpec(elevation_deg=rng.uniform(48, 62), azimuth_deg=-90 + rng.uniform(-15, 15),
                     distance=rng.uniform(0.58, 0.72))
    face = int(rng.integers(4))                      # 0:-x 1:+x 2:-y 3:+y face of the box (object frame)
    off = rng.uniform(-0.75, 0.75)                   # contact offset along the face, fraction of half-width
    delta = np.deg2rad(rng.uniform(-30, 30))         # push direction vs inward face normal
    D = 0.0 if rng.uniform() < 0.05 else rng.uniform(0.01, D_MAX)  # 5% "no push" clips
    speed = rng.uniform(max(0.05, D / 1.2), 0.3)     # push finishes within 1.2 s
    return dict(half=half, side_rgba=side, tex=str(rng.choice(OOD_TEX if ood else TRAIN_TEX)),
                cam=cam, box_xy=(rng.uniform(-0.08, 0.12), rng.uniform(-0.06, 0.06)),
                box_yaw=rng.uniform(-np.pi / 4, np.pi / 4), face=face, off=off, delta=delta,
                D=D, speed=speed)


def contact_in_object(p):
    """returns: contact point c_O (on the face, at COM height) and inward push direction n_O."""
    hx, hy, _ = p["half"]
    nrm, pt = {0: ((1, 0), (-hx, p["off"] * hy)), 1: ((-1, 0), (hx, p["off"] * hy)),
               2: ((0, 1), (p["off"] * hx, -hy)), 3: ((0, -1), (p["off"] * hx, hy))}[p["face"]]
    c, s = np.cos(p["delta"]), np.sin(p["delta"])
    n = np.array([c * nrm[0] - s * nrm[1], s * nrm[0] + c * nrm[1], 0.0])
    return np.array([pt[0], pt[1], 0.0]), n


def render_clip(p, out_mp4):
    cam = p["cam"]
    R0 = np.array([[np.cos(p["box_yaw"]), -np.sin(p["box_yaw"]), 0],
                   [np.sin(p["box_yaw"]), np.cos(p["box_yaw"]), 0], [0, 0, 1]])  # R_WO at start
    hz = p["half"][2]
    box0 = np.array([p["box_xy"][0], p["box_xy"][1], hz])
    c_O, n_O = contact_in_object(p)
    c_W, n_W = box0 + R0 @ c_O, R0 @ n_O
    # finger path (world): starts APPROACH + TIP_R outside the face, moves along n_W
    start = c_W - (APPROACH + TIP_R) * n_W
    m = mujoco.MjModel.from_xml_string(scene_xml(p["half"], p["side_rgba"], p["tex"], cam,
                                                 p["box_xy"], p["box_yaw"], start))
    d = mujoco.MjData(m)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    rend = mujoco.Renderer(m, cam.height, cam.width)
    mujoco.mj_forward(m, d)
    dt, steps_per_frame = m.opt.timestep, int(round(1 / (FPS * m.opt.timestep)))
    t_contact = CONTACT_FRAME / FPS
    t_start = t_contact - APPROACH / p["speed"]        # finger starts moving so it touches at frame 22
    travel = APPROACH + p["D"]
    frames, poses = [], []
    for k in range(N_FRAMES):
        rend.update_scene(d, camera="probe_cam")
        frames.append(rend.render().copy())
        R = d.xmat[bid].reshape(3, 3)
        poses.append([*d.xpos[bid][:2], float(np.arctan2(R[1, 0], R[0, 0]))])
        for _ in range(steps_per_frame):
            t = d.time
            s = 0.0 if p["D"] == 0 else float(np.clip((t - t_start) * p["speed"], 0.0, travel))
            d.mocap_pos[0] = start + s * n_W
            mujoco.mj_step(m, d)
    imageio.mimsave(out_mp4, frames, fps=FPS, quality=9, macro_block_size=1)
    poses = np.array(poses)
    poses[:, 2] = np.unwrap(poses[:, 2])
    # image-space touch (same rule as the probe: top-face point 1.5 cm inside the touched edge)
    plate_z = 2 * hz + 0.003
    p_top = np.array([c_W[0], c_W[1], plate_z]) + 0.015 * n_W
    uv0, uv1 = cam.project(p_top), cam.project(p_top + 0.03 * n_W)
    angle = float(np.degrees(np.arctan2(-(uv1[1] - uv0[1]), uv1[0] - uv0[0])) % 360.0)
    corners = np.array([[sx * p["half"][0], sy * p["half"][1], 0] for sx in (-1, 1) for sy in (-1, 1)])
    Rf = np.array([[np.cos(poses[-1, 2]), -np.sin(poses[-1, 2]), 0],
                   [np.sin(poses[-1, 2]), np.cos(poses[-1, 2]), 0], [0, 0, 1]])
    uv_end = cam.project(np.array([poses[-1, 0], poses[-1, 1], 0]) + corners @ Rf.T)
    in_view = bool((uv_end[:, 0] > 20).all() and (uv_end[:, 0] < cam.width - 20).all()
                   and (uv_end[:, 1] > 20).all() and (uv_end[:, 1] < cam.height - 20).all())
    return dict(uv=uv0.tolist(), angle_deg=angle, force=p["D"] / D_MAX, poses=poses.tolist(),
                contact_W=c_W.tolist(), dir_W=n_W.tolist(), in_view=in_view, plate_z=plate_z)


def main(out_dir, n, seed, ood=False, shapes=False):
    out = pathlib.Path(out_dir)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    if not (TEX_DIR / "ood_marble.png").exists():
        make_textures()
    rng = np.random.default_rng(int(seed))
    rows, k, tries = [], 0, 0
    while k < int(n):
        tries += 1
        p = sample_params(rng, ood, shapes)
        name = f"clip_{seed}_{k:05d}"
        info = render_clip(p, out / "videos" / f"{name}.mp4")
        if not info["in_view"]:
            os.remove(out / "videos" / f"{name}.mp4")  # box would leave the frame: resample
            continue
        meta = {**info, "half": p["half"], "tex": p["tex"], "face": p["face"], "off": p["off"],
                "delta_deg": float(np.degrees(p["delta"])), "D": p["D"], "speed": p["speed"],
                "cam": dict(elevation_deg=p["cam"].elevation_deg,
                            azimuth_deg=p["cam"].azimuth_deg, distance=p["cam"].distance)}
        (out / "videos" / f"{name}.json").write_text(json.dumps(meta))
        # CSV in the authors' format: coordy from the BOTTOM
        rows.append({"video": f"{name}.mp4", "caption": PROMPT, "force": f"{info['force']:.4f}",
                     "angle": f"{info['angle_deg']:.4f}", "coordx": int(round(info["uv"][0])),
                     "coordy": int(round(480 - info["uv"][1])), "width": 720, "height": 480})
        k += 1
    with open(out / f"pokes_{seed}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{k} clips ({tries} tried) -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], ood="--ood" in sys.argv, shapes="--shapes" in sys.argv)
