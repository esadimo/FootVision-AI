"""
src.tracking.reid — appearance embeddings that tell individual players apart (re-identification).

Kit colour separates the two teams but not teammates.  This model is trained on SoccerNet-Tracking
ground truth with negatives drawn from the *same clip* (so mostly teammates in the same kit), which
pushes it to use hair, skin, boots, build and shirt numbers.

Backbone: the first 11 layers of the fine-tuned YOLO detector (already adapted to broadcast football),
GeM-pooled at stride 16 and 32, projected to a 256-d L2-normalised embedding.

    model = load_reid("models/tracking/reid_yolo26s.pt")
    emb = embed_boxes(model, frame_bgr, boxes_xyxy)        # (N, 256)
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP_H, CROP_W = 192, 96
DIM = 256
_DEFAULT_WEIGHTS = "models/tracking/reid_yolo26s.pt"


def crop_people(img: np.ndarray, boxes: np.ndarray, pad: float = 0.05) -> np.ndarray:
    """BGR frame + (N, 4) xyxy boxes → (N, CROP_H, CROP_W, 3) uint8 RGB crops with a little context."""
    H, W = img.shape[:2]
    out = np.zeros((len(boxes), CROP_H, CROP_W, 3), np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, float)):
        w, h = x2 - x1, y2 - y1
        a, b = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h))
        c, d = int(min(W, x2 + pad * w)), int(min(H, y2 + pad * h))
        if c - a < 2 or d - b < 2:
            continue
        out[i] = cv2.resize(img[b:d, a:c], (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    return out


class GeM(nn.Module):
    def __init__(self, p: float = 3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return x.clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1.0 / self.p)


class ReIDNet(nn.Module):
    def __init__(self, backbone_layers: nn.ModuleList, n_ids: int = 0, mid_ch: int = 256, top_ch: int = 512):
        super().__init__()
        self.layers = backbone_layers          # detector layers 0..10 (a plain sequential stack)
        self.pool_mid, self.pool_top = GeM(), GeM()
        self.proj = nn.Linear(mid_ch + top_ch, DIM, bias=False)
        self.bn = nn.BatchNorm1d(DIM)
        self.bn.bias.requires_grad_(False)     # BNNeck
        self.cls = nn.Linear(DIM, n_ids, bias=False) if n_ids else None

    def features(self, x):
        mid = None
        for i, l in enumerate(self.layers):
            x = l(x)
            if i == 6:
                mid = x
        f = torch.cat([self.pool_mid(mid), self.pool_top(x)], 1)
        return self.proj(f)

    def forward(self, x):
        f = self.features(x)
        b = self.bn(f)
        return f, (self.cls(b) if self.cls is not None else None), F.normalize(b, dim=1)


def build_from_detector(det_weights: str, n_ids: int = 0) -> ReIDNet:
    from ultralytics import YOLO
    m = YOLO(det_weights).model
    layers = nn.ModuleList([m.model[i] for i in range(11)])
    for p in layers.parameters():
        p.requires_grad_(True)
    return ReIDNet(layers, n_ids)


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    """uint8 RGB (N, H, W, 3) → float (N, 3, H, W) in 0..1 (the detector's own input range)."""
    return torch.from_numpy(crops).permute(0, 3, 1, 2).float().div_(255.0)


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def load_reid(path: str = _DEFAULT_WEIGHTS, device: Optional[str] = None) -> Optional[ReIDNet]:
    if not os.path.exists(path):
        return None
    device = device or default_device()
    model = torch.load(path, map_location="cpu", weights_only=False)
    model.cls = None
    return model.to(device).eval()


@torch.no_grad()
def embed_crops(model: ReIDNet, crops: np.ndarray, batch: int = 256, flip: bool = True) -> np.ndarray:
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(crops), batch):
        x = to_tensor(crops[i:i + batch]).to(dev)
        e = model(x)[2]
        if flip:
            e = F.normalize(e + model(torch.flip(x, dims=[3]))[2], dim=1)
        out.append(e.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)


def embed_boxes(model: ReIDNet, img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    return embed_crops(model, crop_people(img, boxes))


def track_embeddings(model: ReIDNet, read, tracks: pd.DataFrame, every: int = 3, min_h: float = 25,
                     max_overlap: float = 0.3) -> pd.DataFrame:
    """
    Embed a sample of every track's boxes (every `every`-th frame, skipping tiny or heavily occluded boxes).
    Returns frame, track_id, emb (np.ndarray) rows.
    """
    t = tracks[["frame", "track_id", "x1", "y1", "x2", "y2"]]
    rows = []
    for f, g in t.groupby("frame"):
        if (int(f) - 1) % every:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        ok = ((b[:, 3] - b[:, 1]) >= min_h) & (_max_iou(b) <= max_overlap)
        if not ok.any():
            continue
        e = embed_boxes(model, read(int(f)), b[ok])
        for tid, v in zip(g.track_id.to_numpy()[ok], e):
            rows.append((int(f), int(tid), v))
    return pd.DataFrame(rows, columns=["frame", "track_id", "emb"])


def mean_embeddings(emb: pd.DataFrame) -> Dict[int, np.ndarray]:
    out = {}
    for tid, s in emb.groupby("track_id").emb:
        v = np.mean(np.stack(s.values), 0)
        out[int(tid)] = v / (np.linalg.norm(v) + 1e-9)
    return out


def _max_iou(b: np.ndarray) -> np.ndarray:
    if len(b) < 2:
        return np.zeros(len(b))
    x1, y1, x2, y2 = b.T
    ix = np.clip(np.minimum(x2[:, None], x2) - np.maximum(x1[:, None], x1), 0, None)
    iy = np.clip(np.minimum(y2[:, None], y2) - np.maximum(y1[:, None], y1), 0, None)
    inter = ix * iy
    area = (x2 - x1) * (y2 - y1)
    iou = inter / (area[:, None] + area - inter + 1e-9)
    np.fill_diagonal(iou, 0)
    return iou.max(1)


# ── identity-swap splitting ───────────────────────────────────────────────────

from dataclasses import dataclass  # noqa: E402


@dataclass
class ReidSplitParams:
    min_side: int = 10          # samples on each side of a cut (~1.2 s at every=3)
    min_dist: float = 0.35      # cosine distance between the two sides' mean embeddings
    max_depth: int = 4          # at most 2^depth - 1 cuts per track


def _best_cut(E: np.ndarray, min_side: int):
    """Index k maximising the cosine distance between mean(E[:k]) and mean(E[k:])."""
    n = len(E)
    if n < 2 * min_side:
        return None, 0.0
    cs = np.cumsum(E, 0)
    tot = cs[-1]
    ks = np.arange(min_side, n - min_side + 1)
    left = cs[ks - 1]
    right = tot - left
    left = left / np.linalg.norm(left, axis=1, keepdims=True)
    right = right / np.linalg.norm(right, axis=1, keepdims=True)
    d = 1 - (left * right).sum(1)
    i = int(np.argmax(d))
    return int(ks[i]), float(d[i])


def split_appearance_switches(tracks: pd.DataFrame, emb: pd.DataFrame, p: ReidSplitParams = ReidSplitParams()):
    """
    Cut tracks where the person's appearance changes (identity swap, e.g. two teammates crossing).
    tracks: frame, track_id, ...;  emb: frame, track_id, emb (from track_embeddings).
    Returns (tracks, emb) with new track ids for the pieces; stitching can re-join wrong cuts.
    """
    t, e = tracks.copy(), emb.copy()
    next_id = int(max(t.track_id.max(), e.track_id.max() if len(e) else 0)) + 1
    n_cuts = 0
    for tid, g in emb.sort_values("frame").groupby("track_id"):
        frames = g.frame.to_numpy()
        E = np.stack(g.emb.values)
        cuts = []

        def rec(a, b, depth):
            if depth >= p.max_depth:
                return
            k, d = _best_cut(E[a:b], p.min_side)
            if k is None or d < p.min_dist:
                return
            cuts.append(a + k)
            rec(a, a + k, depth + 1)
            rec(a + k, b, depth + 1)

        rec(0, len(E), 0)
        cur = tid
        for k in sorted(cuts):
            c = int((frames[k - 1] + frames[k]) // 2 + 1)
            t.loc[(t.track_id == cur) & (t.frame >= c), "track_id"] = next_id
            e.loc[(e.track_id == cur) & (e.frame >= c), "track_id"] = next_id
            cur = next_id; next_id += 1; n_cuts += 1
    return t, e, n_cuts
