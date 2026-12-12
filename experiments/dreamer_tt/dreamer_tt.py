"""Dreamer-TT: a Touch-conditioned dynamics predictor in TT-VidT's motion space.

  extract <data_dir> <feat_dir>   TT-VidT (frozen) features per clip:
        motion (8, 768)  pooled motion embedding per frame (frames 20..48 at 6 fps)
        app    (16, 768) first-frame spatial tokens, 16x16 grid average-pooled to 4x4
        touch  (6,)      [u, v, cos a, sin a, push, has_push]   (touch point in the 480x480 crop, 0..1)
        touchc (6,)      same with (u, v) = box top-face centre   (no-touch-point ablation)
        y      (4,)      truth: right, away (cm, camera ground axes), distance (cm), yaw (deg)
  train <feat_dir> <out_dir>      trains and evaluates
        dreamer_tt   : app + frame-1 motion + Touch -> motion of frames 2..8 (MSE in standardized
                       TT-VidT space); answers read out by a ridge fit on TRUE motion (train split)
        direct       : same network, predicts (right, away, yaw) directly (needs labels; the latent
                       route only needs unlabeled video for its targets)
        dreamer_tt_c : dreamer_tt with the Touch at the box centre (does WHERE you touch matter?)

Frame-1 motion is a legal input: TT-VidT's temporal attention is block-causal, so frame 1's token
depends only on frame 1 (before the touch at video frame 22).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

SPLITS = ("train", "test", "test_ood", "test_shapes")


def touch_vec(m, centre: bool):
    from experiments.vm_probe.scene import CameraSpec
    if centre:
        cam = CameraSpec(**m["cam"])
        P0 = m["poses"][20]
        u, v = cam.project(np.array([P0[0], P0[1], m["plate_z"]]))
    else:
        u, v = m["uv"]
    a = np.radians(m["angle_deg"])
    return np.array([(u - 120) / 480, v / 480, np.cos(a), np.sin(a), m["force"], float(m["force"] > 0)],
                    np.float32)


def extract(data_dir, feat_dir):
    import torch
    from experiments.touch_model.probe_ttvidt import clip_input, targets
    from ttvidt.hub import load_model
    data, out = pathlib.Path(data_dir), pathlib.Path(feat_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model("KBlueLeaf/TTVidT", device="cuda", with_decoder=False).eval()
    for split in SPLITS:
        f = out / f"{split}.npz"
        metas = sorted((data / split / "videos").glob("*.json"))
        if f.exists() or not metas:
            continue
        M, A, TCH, TCC, Y, N = [], [], [], [], [], []
        for i in range(0, len(metas), 16):
            chunk = metas[i:i + 16]
            x = torch.from_numpy(np.stack([clip_input(j.with_suffix(".mp4")) for j in chunk])).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = model.encoder(x)
            M.append(o.motion_output.float()[:, :, 0].cpu().numpy())                     # (B, 8, 768)
            sp = o.frames_output[:, 0].float().reshape(-1, 16, 16, 768)                 # first frame grid
            A.append(sp.reshape(-1, 4, 4, 4, 4, 768).mean((2, 4)).reshape(-1, 16, 768).cpu().numpy())
            for j in chunk:
                mj = json.loads(j.read_text())
                TCH.append(touch_vec(mj, False)); TCC.append(touch_vec(mj, True))
                Y.append(targets(mj)); N.append(j.stem)
        np.savez(f, motion=np.concatenate(M).astype(np.float16), app=np.concatenate(A).astype(np.float16),
                 touch=np.stack(TCH), touchc=np.stack(TCC), y=np.stack(Y).astype(np.float32), names=np.array(N))
        print(f"{split}: {len(N)} clips", flush=True)


def build_net(out_dim, d=384, layers=4):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.app = nn.Linear(768, d)
            self.m1 = nn.Linear(768, d)
            self.touch = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
            self.q = nn.Parameter(torch.randn(7, d) * 0.02)
            self.pos = nn.Parameter(torch.randn(16 + 2 + 7, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, out_dim)

        def forward(self, app, m1, touch):
            B = app.shape[0]
            tok = torch.cat([self.app(app), self.m1(m1)[:, None], self.touch(touch)[:, None],
                             self.q[None].expand(B, -1, -1)], 1) + self.pos[None]
            return self.head(self.tf(tok)[:, -7:])                                        # (B, 7, out)
    return Net()


def train(feat_dir, out_dir, epochs=300, seed=0, k_pca=32):
    import torch
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    feat, out = pathlib.Path(feat_dir), pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D = {s: dict(np.load(feat / f"{s}.npz")) for s in SPLITS if (feat / f"{s}.npz").exists()}
    for s in D:
        for k in ("motion", "app"):
            D[s][k] = D[s][k].astype(np.float32)
    tr = D["train"]
    mu_m, sd_m = tr["motion"].mean(0), tr["motion"].std(0) + 1e-4            # (8, 768)
    mu_a, sd_a = tr["app"].mean(0), tr["app"].std(0) + 1e-4
    # readout: TRUE motion (8 frames, standardized) -> right, away, yaw
    zs = lambda M: ((M - mu_m) / sd_m).reshape(len(M), -1)                 # noqa: E731
    # Latent target = CHANGE from frame 1 (removes the per-clip constant part of the embedding),
    # whitened PCA of that change (all components weigh equally in the loss). Label-free.
    zf = lambda M: ((M - mu_m) / sd_m)                                       # noqa: E731
    Dz = (zf(tr["motion"])[:, 1:] - zf(tr["motion"])[:, :1]).reshape(-1, 768)
    z_mu = Dz.mean(0)
    _, Sv, Vt = np.linalg.svd(Dz - z_mu, full_matrices=False)
    Vk = Vt[: int(k_pca)]
    c_sd = (Sv[: int(k_pca)] / np.sqrt(len(Dz) - 1)).astype(np.float32)
    to_c = lambda M: ((zf(M)[:, 1:] - zf(M)[:, :1]) - z_mu) @ Vk.T / c_sd    # noqa: E731  (N, 7, k)
    def from_c(C, M1):                                                        # (N, 7, k) + frame-1 motion -> (N, 7, 768)
        z1 = ((M1 - mu_m[0]) / sd_m[0])[:, None]
        return ((C * c_sd) @ Vk + z_mu + z1) * sd_m[1:] + mu_m[1:]
    print(f"change-PCA k={k_pca}: explains {float((Sv[:int(k_pca)]**2).sum()/(Sv**2).sum()):.3f} of frame-change variance", flush=True)
    # readout: TRUE motion (8 frames, standardized) -> right, away, yaw (fit on the train split only)
    sc = StandardScaler().fit(zs(tr["motion"]))
    ro = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(sc.transform(zs(tr["motion"])), tr["y"][:, [0, 1, 3]])
    readout = lambda M: ro.predict(sc.transform(zs(M)))                    # noqa: E731
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tr["y"]))
    va_idx, tr_idx = perm[: len(perm) // 10], perm[len(perm) // 10:]
    dev = "cuda"
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)        # noqa: E731
    y_mu, y_sd = tr["y"][:, [0, 1, 3]].mean(0), tr["y"][:, [0, 1, 3]].std(0)

    def tensors(d, touch_key):
        app = T((d["app"] - mu_a) / sd_a)
        mz = T((d["motion"] - mu_m) / sd_m)
        return app, mz[:, 0], T(d[touch_key]), T(to_c(d["motion"]).astype(np.float32)), T((d["y"][:, [0, 1, 3]] - y_mu) / y_sd)

    results = {}
    for name, touch_key, mode in [("direct", "touch", "direct"), ("direct_c", "touchc", "direct"),
                                  ("latent", "touch", "latent")]:
        net = build_net(int(k_pca) if mode == "latent" else 3).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        app, m1, tch, mfut, yz = tensors(tr, touch_key)

        def loss_on(idx):
            pred = net(app[idx], m1[idx], tch[idx])
            if mode == "latent":
                return ((pred - mfut[idx]) ** 2).mean()
            return ((pred[:, -1] - yz[idx]) ** 2).mean()
        best, best_state = 1e9, None
        for ep in range(epochs):
            net.train()
            for b in np.array_split(rng.permutation(tr_idx), max(1, len(tr_idx) // 64)):
                opt.zero_grad()
                loss_on(T(b).long()).backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_on(T(va_idx).long()))
            if v < best:
                best, best_state = v, {k: x.detach().clone() for k, x in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        results[name] = {"val_loss": best}
        for s in D:
            if s == "train":
                continue
            a2, m12, t2, _, _ = tensors(D[s], touch_key)
            with torch.no_grad():
                p = net(a2, m12, t2).cpu().numpy()
            if mode == "latent":
                Mp = np.concatenate([D[s]["motion"][:, :1], from_c(p, D[s]["motion"][:, 0])], 1)
                pr = readout(Mp)
            else:
                pr = p[:, -1] * y_sd + y_mu
            results[name][s] = score(pr, D[s]["y"])
            np.save(out / f"pred_{name}_{s}.npy", pr)
    # ceiling: the readout applied to TRUE motion (what a perfect predictor would score)
    results["ceiling_true_motion"] = {s: score(readout(D[s]["motion"]), D[s]["y"]) for s in D if s != "train"}
    results["ceiling_true_motion_pca"] = {s: score(readout(np.concatenate([D[s]["motion"][:, :1], from_c(to_c(D[s]["motion"]), D[s]["motion"][:, 0])], 1)), D[s]["y"]) for s in D if s != "train"}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    for name, r in results.items():
        print(f"== {name}")
        for s, v in r.items():
            if isinstance(v, dict):
                print(f"   {s:12s} dir err {v['dir_err_med']:5.1f} deg | dist MAE {v['dist_mae']:.2f} cm "
                      f"(R2 {v['dist_r2']:+.2f}, ratio {v['dist_ratio_med']:.2f}) | turn sign {v['turn_sign']:.2f} "
                      f"| turn err {v['yaw_err_med']:.1f} deg | end err {v['end_err_med']:.2f} cm")


def score(pr, y):
    from sklearn.metrics import r2_score
    dp, dt = np.hypot(pr[:, 0], pr[:, 1]), y[:, 2]
    mv = dt > 0.5
    ang = np.degrees(np.abs((np.arctan2(pr[:, 1], pr[:, 0]) - np.arctan2(y[:, 1], y[:, 0]) + np.pi) % (2 * np.pi) - np.pi))
    turn = np.abs(y[:, 3]) > 5
    return {"dir_err_med": float(np.median(ang[mv])), "dist_mae": float(np.abs(dp - dt).mean()),
            "dist_r2": float(r2_score(dt, dp)), "dist_ratio_med": float(np.median(dp[mv] / dt[mv])),
            "turn_sign": float((np.sign(pr[turn, 2]) == np.sign(y[turn, 3])).mean()),
            "yaw_err_med": float(np.median(np.abs(pr[:, 2] - y[:, 3]))),
            "end_err_med": float(np.median(np.hypot(pr[:, 0] - y[:, 0], pr[:, 1] - y[:, 1]))), "n": int(len(y))}


if __name__ == "__main__":
    {"extract": extract, "train": train}[sys.argv[1]](*sys.argv[2:4], *[int(a) for a in sys.argv[4:]])
