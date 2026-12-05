"""Group hand-card crops from recorded matches into 8 clusters (the deck) for labelling.

Writes calib/card_clusters.png (one row per cluster, 8 examples each) and
calib/card_clusters.npz (cluster centres of the grey-normalised 20x16 crops).
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # run from tools/: make crbot importable
import glob

import cv2
import numpy as np


def feat(crop_chw: np.ndarray) -> np.ndarray:
    """Grey, contrast-normalised 20x16 thumbnail: matches both coloured and greyed-out cards."""
    g = cv2.cvtColor(crop_chw.transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (16, 20), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (g - g.mean()) / (g.std() + 1e-6)


def main():
    crops = []
    for f in sorted(glob.glob("data/matches/*.npz")):
        cards = np.load(f)["cards"]
        crops.append(cards[::6].reshape(-1, *cards.shape[2:]))           # every 6th tick, all 4 slots
    crops = np.concatenate(crops)
    sat = np.array([(c.astype(np.float32).max(0) - c.astype(np.float32).min(0)).mean() for c in crops])
    crops = crops[sat > 45]                                               # coloured (affordable) only
    X = np.stack([feat(c) for c in crops]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    _, labels, centres = cv2.kmeans(X, 8, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    rows = []
    for k in range(8):
        idx = np.flatnonzero(labels == k)[:8]
        tiles = [cv2.resize(crops[i].transpose(1, 2, 0), (64, 80), interpolation=cv2.INTER_NEAREST) for i in idx]
        tiles += [np.zeros((80, 64, 3), np.uint8)] * (8 - len(tiles))
        row = np.concatenate(tiles, 1)
        cv2.putText(row, str(k), (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        rows.append(row)
        print(k, "count", int((labels == k).sum()))
    cv2.imwrite("calib/card_clusters.png", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    np.savez("calib/card_clusters.npz", centres=centres)


if __name__ == "__main__":
    main()
