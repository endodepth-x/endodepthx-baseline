"""Official EndoDepth-X splits and the baseline's internal hold-outs.

Participants may use the *train* and *val* items for anything; the *test* items are forbidden
for training and model selection (see ``splits/FORBIDDEN.md``). The challenge's pre-evaluation
leaderboard uses the *val* frames corrupted with the published degradations. The baseline
itself trains on the official *train* split only.
"""
from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path

SPLITS_DIR = Path(__file__).resolve().parent.parent / "splits"

AFSFM_COMMIT = "53d01a41a8452bc0281cca5fcdee1aba1dc4cad3"
AFSFM_SPLIT_URL = ("https://raw.githubusercontent.com/ShuweiShao/AF-SfMLearner/"
                   f"{AFSFM_COMMIT}/splits/endovis/{{}}_files.txt")

# SCARED: splits are whole keyframes, not only the frames listed in the val/test files.
SCARED_VAL_KEYFRAMES = tuple(f"dataset{d}/keyframe3" for d in range(2, 8))
SCARED_TEST_KEYFRAMES = ("dataset1/keyframe3",) + tuple(f"dataset{d}/keyframe4" for d in range(2, 8))

HAMLYN_TRAIN = tuple(f"rectified{n:02d}" for n in
                     (1, 4, 5, 6, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22))
HAMLYN_VAL = ("rectified23", "rectified25", "rectified26", "rectified27")
HAMLYN_TEST = ("rectified24",)

C3VD_VAL = ("cecum_t4_a", "sigmoid_t3_a", "trans_t4_a")
C3VD_TEST = ("cecum_t4_b", "desc_t4_a", "sigmoid_t3_b", "trans_t4_b")

# Internal validation hold-outs, taken from the train split (splits/internal_val.md).
HOLDOUT = {
    "scared": "dataset1/keyframe1",
    "hamlyn": "rectified05",
    "c3vd": "trans_t2_b",
}


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = [line for line in f if line.strip() and not line.startswith("#")]
    return list(csv.DictReader(rows))


def scared_split_lines(split: str = "train") -> list[tuple[str, int]]:
    """(keyframe folder, frame index) pairs of an AF-SfMLearner endovis split file."""
    path = SPLITS_DIR / "scared" / f"{split}_files.txt"
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts:
                out.append((parts[0], int(parts[1])))
    return out


def scared_train_frames() -> "OrderedDict[str, list[int]]":
    """Train frame indices grouped by keyframe folder, in file order of first appearance."""
    groups: OrderedDict[str, list[int]] = OrderedDict()
    for folder, idx in scared_split_lines("train"):
        groups.setdefault(folder, []).append(idx)
    other = set(SCARED_VAL_KEYFRAMES) | set(SCARED_TEST_KEYFRAMES)
    overlap = other & set(groups)
    if overlap:  # guard against a corrupted split file
        raise RuntimeError(f"train split contains val/test keyframes: {sorted(overlap)}")
    return groups


def scared_train_keyframes() -> list[str]:
    return sorted(scared_train_frames())


def hamlyn_train_sequences() -> list[str]:
    rows = _read_csv(SPLITS_DIR / "hamlyn_split.csv")
    train = sorted(r["sequence"] for r in rows if r["split"] == "train")
    val = sorted(r["sequence"] for r in rows if r["split"] == "val")
    if tuple(train) != HAMLYN_TRAIN or tuple(val) != HAMLYN_VAL:
        raise RuntimeError("splits/hamlyn_split.csv disagrees with the official Hamlyn train list")
    return train


def c3vd_train_sequences() -> list[str]:
    rows = _read_csv(SPLITS_DIR / "c3vd_split.csv")
    train = sorted(r["sequence"] for r in rows if r["split"] == "train")
    bad = set(train) & (set(C3VD_VAL) | set(C3VD_TEST))
    if bad or len(train) != 15:
        raise RuntimeError("splits/c3vd_split.csv disagrees with the official C3VD train list")
    return train


def train_sequences(collection: str) -> list[str]:
    return {"scared": scared_train_keyframes, "hamlyn": hamlyn_train_sequences,
            "c3vd": c3vd_train_sequences}[collection]()


def is_train(collection: str, sequence: str) -> bool:
    return sequence in set(train_sequences(collection))
