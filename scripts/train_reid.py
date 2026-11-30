"""
Train the player re-identification embedding (src/tracking/reid.py) on SoccerNet-Tracking crops.

    python scripts/build_reid_dataset.py --split train --out data/cache/reid/train.npz
    python scripts/build_reid_dataset.py --split val   --out data/cache/reid/val.npz
    python scripts/train_reid.py --steps 4000

Batches hold P people × K crops from ONE clip, so the hardest negatives are teammates in the same kit.
Validation (game 4) is within-clip retrieval: for every crop, rank the other crops of the same clip.
  mAP / rank-1 : standard re-ID retrieval scores
  mate_auc     : how often a same-person pair is closer than a same-kit different-person pair
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tracking.reid import build_from_detector, default_device, embed_crops, to_tensor  # noqa: E402


def augment(x: torch.Tensor) -> torch.Tensor:
    """x: (B, 3, H, W) in 0..1, on device."""
    B, _, H, W = x.shape
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], torch.flip(x, dims=[3]), x)
    # scale / shift jitter (box noise of a detector)
    s = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.2
    tx = (torch.rand(B, device=x.device) - 0.5) * 0.12
    ty = (torch.rand(B, device=x.device) - 0.5) * 0.12
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = s; theta[:, 1, 1] = s; theta[:, 0, 2] = tx; theta[:, 1, 2] = ty
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border",
                      align_corners=False)
    # light brightness / contrast jitter (same kit looks different across the pitch)
    b = 1 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.3
    c = 1 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.3
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c + m) * b
    # random erasing (occlusion by another player)
    for i in torch.nonzero(torch.rand(B) < 0.5).flatten().tolist():
        eh, ew = int(H * np.random.uniform(0.15, 0.4)), int(W * np.random.uniform(0.2, 0.5))
        y0, x0 = np.random.randint(0, H - eh), np.random.randint(0, W - ew)
        x[i, :, y0:y0 + eh, x0:x0 + ew] = torch.rand(3, 1, 1, device=x.device)
    return x.clamp(0, 1)


def batch_hard_triplet(f: torch.Tensor, y: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    f = F.normalize(f, dim=1)
    d = torch.cdist(f, f)
    same = y[:, None] == y[None]
    pos = (d * same).max(1).values
    neg = (d + same * 1e3).min(1).values
    return F.relu(pos - neg + margin).mean()


def sampler(pid, clip, P, K, rng):
    by_clip = {}
    for i, (p, c) in enumerate(zip(pid, clip)):
        by_clip.setdefault(c, {}).setdefault(p, []).append(i)
    clips = [c for c, d in by_clip.items() if sum(len(v) >= 2 for v in d.values()) >= 4]
    while True:
        c = clips[rng.integers(len(clips))]
        people = [p for p, v in by_clip[c].items() if len(v) >= 2]
        sel = rng.choice(people, size=min(P, len(people)), replace=False)
        idx = []
        for p in sel:
            v = by_clip[c][p]
            idx += list(rng.choice(v, size=K, replace=len(v) < K))
        yield np.array(idx)


def evaluate(model, val, every_clip=True):
    model.eval()
    emb = embed_crops(model, val["crops"])
    model.train()
    aps, r1, aucs = [], [], []
    for c in np.unique(val["clip"]):
        m = val["clip"] == c
        e, p, k = emb[m], val["pid"][m], val["key"][m]
        d = 1 - e @ e.T
        np.fill_diagonal(d, np.inf)
        for i in range(len(e)):
            pos = (p == p[i]); pos[i] = False
            if not pos.any():
                continue
            order = np.argsort(d[i])[:-1]
            hits = pos[order]
            r1.append(hits[0])
            ranks = np.flatnonzero(hits) + 1
            aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
            mate = (k == k[i]) & (p != p[i])
            if mate.any():
                dp, dn = d[i][pos], d[i][mate]
                aucs.append((dp[:, None] < dn[None]).mean())
    return {"mAP": float(np.mean(aps)), "rank1": float(np.mean(r1)), "mate_auc": float(np.mean(aucs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/cache/reid/train.npz")
    ap.add_argument("--val", default="data/cache/reid/val.npz")
    ap.add_argument("--det", default="models/detection/fv_yolo26s_1280.pt")
    ap.add_argument("--out", default="models/tracking/reid_yolo26s.pt")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=500)
    a = ap.parse_args()

    dev = default_device()
    tr = dict(np.load(a.train))
    va = dict(np.load(a.val))
    n_ids = int(tr["pid"].max()) + 1
    print(f"train: {len(tr['pid'])} crops, {n_ids} people; val: {len(va['pid'])} crops", flush=True)
    model = build_from_detector(a.det, n_ids).to(dev)
    base = evaluate(model, va)
    print(f"step 0 (detector features, untrained head): {base}", flush=True)

    back = list(model.layers.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("layers.")]
    opt = torch.optim.AdamW([{"params": back, "lr": a.lr / 3}, {"params": head, "lr": a.lr}], weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr / 3, a.lr], total_steps=a.steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    gen = sampler(tr["pid"], tr["clip"], a.P, a.K, rng)
    best, t0 = -1, time.time()
    model.train()
    for step in range(1, a.steps + 1):
        idx = next(gen)
        x = augment(to_tensor(tr["crops"][idx]).to(dev))
        y = torch.from_numpy(tr["pid"][idx]).long().to(dev)
        f, logits, _ = model(x)
        loss = F.cross_entropy(logits, y, label_smoothing=0.1) + batch_hard_triplet(f, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(model, va)
            print(f"step {step} val {r}", flush=True)
            if r["mAP"] > best:
                best = r["mAP"]
                os.makedirs(os.path.dirname(a.out), exist_ok=True)
                torch.save(model, a.out)
    print(f"best val mAP {best:.3f} → {a.out}")


if __name__ == "__main__":
    main()
