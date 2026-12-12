"""Do TT-VidT motion tokens carry HOW FAR and HOW MUCH an object moved? (candidate Dreamer latent)

Unit test on simulated pushes (exact answers). Encoder frozen; a linear (ridge) readout is fit on
the 2,000 training clips and scored on held-out clips (test, never-seen look, new shapes).
This measures whether the representation ENCODES motion, not whether anything predicts it.

Input to TT-VidT (as its README): 8 frames, 256x256, RGB scaled to [-1, 1]. Our clips are 24 fps,
so frames 20, 24, ..., 48 = 6 fps (its pretraining rate), covering the touch (frame 22) to rest.
Crop: centre 480x480 of the 720x480 frame, then resize to 256 (no aspect distortion).
Targets (per clip, frame 20 -> 48): box displacement in the camera's ground axes
(right, away from camera) in cm, its length, and the yaw change in degrees.
Usage: python probe_ttvidt.py <data_dir> <out_dir>
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import cv2  # noqa: E402
import imageio.v3 as iio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments.vm_probe.scene import CameraSpec  # noqa: E402

FRAMES = list(range(20, 49, 4))  # 8 frames, 6 fps
SPLITS = ("train", "test", "test_ood", "test_shapes")


def clip_input(mp4: pathlib.Path) -> np.ndarray:
    v = iio.imread(mp4)
    out = []
    for k in FRAMES:
        f = v[k][:, 120:600]  # centre 480x480
        out.append(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA))
    x = np.stack(out).astype(np.float32) / 127.5 - 1.0  # [T, H, W, 3] in [-1, 1]
    return x.transpose(0, 3, 1, 2)  # [T, 3, 256, 256]


def targets(meta: dict) -> np.ndarray:
    cam = CameraSpec(**meta["cam"])
    _, R = cam.pose()
    right = R[:, 0]
    away = -R[:, 2].copy()
    away[2] = 0.0
    away /= np.linalg.norm(away)  # camera's forward direction on the table
    P = np.array(meta["poses"])
    d = np.array([P[48, 0] - P[20, 0], P[48, 1] - P[20, 1], 0.0])
    dr, da = float(d @ right), float(d @ away)
    return np.array([100 * dr, 100 * da, 100 * np.hypot(dr, da), np.degrees(P[48, 2] - P[20, 2])])


def extract(data_dir: pathlib.Path, out: pathlib.Path):
    from ttvidt.hub import load_model
    model = load_model("KBlueLeaf/TTVidT", device="cuda", with_decoder=False)
    model.eval()
    for split in SPLITS:
        f = out / f"feat_{split}.npz"
        if f.exists():
            continue
        metas = sorted((data_dir / split / "videos").glob("*.json"))
        feats, ys, names = [], [], []
        batch, bnames = [], []
        for i, mj in enumerate(metas):
            batch.append(clip_input(mj.with_suffix(".mp4")))
            bnames.append(mj.stem)
            ys.append(targets(json.loads(mj.read_text())))
            if len(batch) == 16 or i == len(metas) - 1:
                x = torch.from_numpy(np.stack(batch)).cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    mo = model.encoder(x).motion_output  # [B, T, K, D]
                feats.append(mo.float().cpu().numpy().reshape(mo.shape[0], mo.shape[1], -1))
                names += bnames
                batch, bnames = [], []
        np.savez(f, X=np.concatenate(feats), Y=np.stack(ys), names=np.array(names))
        print(f"{split}: {len(names)} clips, features {np.concatenate(feats).shape}", flush=True)


def probe(out: pathlib.Path):
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    D = {s: np.load(out / f"feat_{s}.npz") for s in SPLITS}
    tnames = ["dx_right_cm", "dx_away_cm", "dist_cm", "yaw_deg"]
    variants = {
        "motion tokens, all 8 frames": lambda X: X.reshape(len(X), -1),
        "control: frame-1 token only (before contact)": lambda X: X[:, 0],
    }
    rng = np.random.default_rng(0)
    res = {}
    for vname, fx in variants.items():
        for shuffle in (False, True) if vname.startswith("motion") else (False,):
            Xtr, Ytr = fx(D["train"]["X"]), D["train"]["Y"].copy()
            if shuffle:
                Ytr = Ytr[rng.permutation(len(Ytr))]
            sc = StandardScaler().fit(Xtr)
            m = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(sc.transform(Xtr), Ytr)
            key = vname + (" [shuffled labels]" if shuffle else "")
            res[key] = {}
            for s in ("test", "test_ood", "test_shapes"):
                Yp = m.predict(sc.transform(fx(D[s]["X"])))
                Y = D[s]["Y"]
                r2 = {t: float(r2_score(Y[:, i], Yp[:, i])) for i, t in enumerate(tnames)}
                turn = np.abs(Y[:, 3]) > 5
                r2["yaw_sign_acc"] = float((np.sign(Yp[turn, 3]) == np.sign(Y[turn, 3])).mean())
                r2["dist_mae_cm"] = float(np.abs(Yp[:, 2] - Y[:, 2]).mean())
                r2["dist_std_cm"] = float(Y[:, 2].std())
                res[key][s] = r2
    (out / "probe_results.json").write_text(json.dumps(res, indent=1))
    for key, per in res.items():
        print(f"== {key}")
        for s, r in per.items():
            print(f"   {s:12s} R2: right {r['dx_right_cm']:+.2f} away {r['dx_away_cm']:+.2f} "
                  f"dist {r['dist_cm']:+.2f} yaw {r['yaw_deg']:+.2f} | turn sign {r['yaw_sign_acc']:.2f} "
                  f"| dist MAE {r['dist_mae_cm']:.1f} cm (spread {r['dist_std_cm']:.1f})")


if __name__ == "__main__":
    data, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    extract(data, out)
    probe(out)
