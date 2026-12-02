"""Lay out the training data the way EndoDAC's own dataset classes expect it.

    python -m edx.prepare --raw data/raw --out data/prepared

Output (``--out``, used as EndoDAC's ``--data_path``)::

    scared/train/datasetN/keyframeM/data/left/frame_dataXXXXXX.png   datasets/scared_dataset.py (SCAREDRAWDataset)
    scared/test/dataset{8,9}/...                                     (EndoDAC's folder name for dataset8-9)
    hamlyn/rectifiedNN/{image01,image02,depth01,depth02}/            datasets/hamlyn_dataset.py
    hamlyn/rectifiedNN/intrinsics.txt
    c3vd/<sequence>/<i>_color.png, <i>_depth.tiff, pose.txt         datasets/c3vd_dataset.py
    splits/endovis/{train,val,test}_files.txt, gt_depths.npz         split lists read by EndoDAC's Trainer

The official val split (allowed data; the pre-evaluation leaderboard uses these frames with the
published degradations) is extracted to ``scared/val/datasetN/keyframe3/data/left/``,
``hamlyn/val/rectifiedNN/`` and ``c3vd/val/<sequence>/``, same layouts but RGB only: depth ground
truth is written for train sequences only, never for val or test. The baseline does not train on
val: its train list is the official train split minus the internal hold-outs.

Depth ground truth: EndoDAC is self-supervised and never reads it for training; it is kept for
teams that want supervised training (Hamlyn ``depth01/depth02``, C3VD ``<i>_depth.tiff``, train
sequences only). The SCARED mirror has no depth (official EndoVis 2019 release needed).

SCARED: the mirror zips hold whole datasets; the test keyframes (dataset1/keyframe3,
dataset2-7/keyframe4) are never written. Mirror frame ``<i>.jpg`` is split index ``i`` and is
written as ``frame_data{i-1:06d}.png``, the name SCAREDRAWDataset builds for index ``i``.
Hamlyn and C3VD: only the train and val sequences are extracted, never the test ones.
Raw archives under ``--raw`` are deleted afterwards (they contain test data) unless
``--keep_raw``. Archives given with ``--scared_src/--hamlyn_src/--c3vd_src`` are never deleted.
Re-running is safe: sequences already prepared (``.done``) are skipped, also when their archives
are gone; unfinished downloads (``*.part``) are reported and ignored.
"""
from __future__ import annotations

import argparse
import io
import re
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import splits


def _find(src: Path, pattern: str) -> list[Path]:
    if src.is_file():
        return [src] if re.fullmatch(pattern, src.name) else []
    return sorted(p for p in src.rglob("*") if p.is_file() and re.fullmatch(pattern, p.name))


def _delete(files, raw: Path | None):
    for f in files:
        if raw is not None and raw.resolve() in f.resolve().parents:
            print(f"  delete raw archive {f}")
            f.unlink(missing_ok=True)


# --------------------------------------------------------------------------- SCARED

def prepare_scared(src: Path, out: Path, workers: int) -> list[Path]:
    zips = _find(src, r"dataset[1-9]\.zip")
    if not zips:
        if (out / ".done").exists() or (out / "train").is_dir():
            print(f"  no datasetN.zip under {src}; already prepared in {out}, skipped")
        else:
            print(f"  WARNING: no datasetN.zip under {src}; SCARED skipped")
        return []
    pat = re.compile(r"(dataset(\d))/(keyframe\d)/data/(\d+)\.jpg$")
    test, val = set(splits.SCARED_TEST_KEYFRAMES), set(splits.SCARED_VAL_KEYFRAMES)
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            jobs = []
            for name in z.namelist():
                m = pat.match(name)
                kf = m and f"{m.group(1)}/{m.group(3)}"
                if not m or kf in test:
                    continue
                if kf in val:
                    part = "val"
                else:
                    part = "train" if int(m.group(2)) < 8 else "test"  # EndoDAC's folder convention
                d = out / part / m.group(1) / m.group(3) / "data" / "left"
                jobs.append((name, d / f"frame_data{int(m.group(4)) - 1:06d}.png"))

            def work(job):
                name, dst = job
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(".tmp")
                    Image.open(io.BytesIO(z.read(name))).convert("RGB").save(tmp, "PNG", compress_level=1)
                    tmp.replace(dst)

            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(work, jobs))
        print(f"  {zp.name}: {len(jobs)} frames", flush=True)
    # Test keyframes are never written; remove any left by an older version of this script.
    for kf in splits.SCARED_TEST_KEYFRAMES:
        d = out / "train" / kf
        if d.exists():
            shutil.rmtree(d)
            print(f"  deleted test keyframe {kf}")
    # Every train split entry of the extracted keyframes, and its two neighbours, must exist.
    absent = set()
    for folder, idx in splits.scared_split_lines("train"):
        d = out / ("train" if int(folder[7]) < 8 else "test") / folder / "data" / "left"
        if not d.is_dir():
            absent.add(folder)
            continue
        for i in (idx - 1, idx, idx + 1):
            if not (d / f"frame_data{i - 1:06d}.png").exists():
                raise RuntimeError(f"missing SCARED frame {folder} {i}")
    if absent:
        print(f"  WARNING: train keyframes not found: {sorted(absent)}")
    else:
        (out / ".done").write_text("ok")
    return zips


# --------------------------------------------------------------------------- Hamlyn

def _extract_hamlyn_zip(z: zipfile.ZipFile, seq: str, out: Path, depth: bool = True) -> None:
    pat = re.compile(r"(?:.*/)?" + seq + r"/((?:image0[12]|depth0[12])/[^/]+\.(?:jpg|png))$")
    for name in z.namelist():
        m = pat.match(name)
        if m and (depth or not m.group(1).startswith("depth")):
            dst = out / seq / m.group(1)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as f, open(dst, "wb") as g:
                shutil.copyfileobj(f, g)


def prepare_hamlyn(src: Path, out: Path) -> list[Path]:
    """Accepts loose rectifiedNN.zip + calibration/NN/intrinsics.txt, or the whole-folder zip.
    Train sequences go to ``out``, val sequences to ``out/val``."""
    archives = []
    todo = [(seq, out) for seq in splits.hamlyn_train_sequences()] + [(seq, out / "val") for seq in splits.HAMLYN_VAL]
    for seq, base in todo:
        num, done = seq[-2:], base / seq / ".done"
        tag = " (val)" if base != out else ""
        loose = _find(src, f"{seq}.zip")
        calib = [p for p in _find(src, "intrinsics.txt") if p.parent.name == num]
        outer = [p for p in _find(src, r".*\.zip") if not re.fullmatch(r"rectified\d\d\.zip", p.name)]
        archives += loose + outer
        if done.exists():
            continue
        if (base / seq).exists():
            shutil.rmtree(base / seq)
        intr = calib[0].read_text() if calib else None
        if loose:
            with zipfile.ZipFile(loose[0]) as z:
                _extract_hamlyn_zip(z, seq, base, depth=base == out)
        else:
            found = False
            for p in outer:
                with zipfile.ZipFile(p) as z:
                    names = z.namelist()
                    member = next((n for n in names if n.endswith(f"{seq}.zip")), None)
                    if intr is None:
                        c = next((n for n in names if n.endswith(f"calibration/{num}/intrinsics.txt")), None)
                        intr = z.read(c).decode() if c else None
                    if member:
                        with zipfile.ZipFile(z.open(member)) as inner:
                            _extract_hamlyn_zip(inner, seq, base, depth=base == out)
                        found = True
                        break
            if not found:
                print(f"  {seq}{tag}: NOT FOUND under {src}")
                continue
        if intr is None:
            raise FileNotFoundError(f"calibration/{num}/intrinsics.txt not found under {src}")
        (base / seq / "intrinsics.txt").write_text(intr)
        n = len(list((base / seq / "image01").glob("*.jpg")))
        done.write_text(str(n))
        print(f"  {seq}{tag}: {n} frames", flush=True)
    for seq in splits.HAMLYN_TEST:  # never extracted
        archives += _find(src, f"{seq}.zip")
    return archives


# --------------------------------------------------------------------------- C3VD

def prepare_c3vd(src: Path, out: Path) -> list[Path]:
    """Extract colour, depth (renamed <i>_depth.tiff as c3vd_dataset.py expects) and pose.
    Train sequences go to ``out``, val sequences to ``out/val`` without depth."""
    zips = {p.stem: p for p in _find(src, r"[a-z]+_t\d_[a-z]\.zip")}
    todo = [(seq, out) for seq in splits.c3vd_train_sequences()] + [(seq, out / "val") for seq in splits.C3VD_VAL]
    for seq, base in todo:
        done, tag = base / seq / ".done", " (val)" if base != out else ""
        if done.exists():
            continue
        if seq not in zips:
            print(f"  {seq}{tag}: NOT FOUND under {src}")
            continue
        (base / seq).mkdir(parents=True, exist_ok=True)
        n = 0
        with zipfile.ZipFile(zips[seq]) as z:
            for name in z.namelist():
                m = re.search(r"(?:^|/)(\d+)_(color\.png|depth\.tiff)$", name)
                if m:
                    if m.group(2) == "depth.tiff" and base != out:  # no val depth
                        continue
                    dst = base / seq / f"{int(m.group(1))}_{m.group(2)}"
                    n += m.group(2) == "color.png"
                elif name.endswith("pose.txt"):
                    dst = base / seq / "pose.txt"
                else:
                    continue
                with z.open(name) as f, open(dst, "wb") as g:
                    shutil.copyfileobj(f, g)
        done.write_text(str(n))
        print(f"  {seq}{tag}: {n} frames", flush=True)
    used = set(splits.c3vd_train_sequences()) | set(splits.C3VD_VAL) | set(splits.C3VD_TEST)  # test: never extracted
    return [p for s, p in zips.items() if s in used]


# --------------------------------------------------------------------------- split lists

def _frames(seq_dir: Path, pattern: str) -> list[int]:
    return sorted(int(m.group(1)) for p in seq_dir.iterdir() if (m := re.fullmatch(pattern, p.name)))


def _interior(idx: list[int]) -> list[int]:
    """Frames whose previous and next frames exist (EndoDAC loads frames 0, -1, +1)."""
    s = set(idx)
    return [i for i in idx if i - 1 in s and i + 1 in s]


def _cap(idx: list[int], cap: int) -> list[int]:
    if cap <= 0 or len(idx) <= cap:
        return idx
    return [idx[int(round(k))] for k in np.linspace(0, len(idx) - 1, cap)]


def write_splits(out: Path, cap: int, test_stride: int) -> dict:
    """train/val/test lists for EndoDAC's Trainer. val/test are the internal hold-outs taken from
    the train split (splits/internal_val.md), never official val or test data."""
    train, val, test, counts = [], [], [], {}
    ho = splits.HOLDOUT
    for folder, idx in splits.scared_split_lines("train"):
        if (out / "scared" / ("train" if int(folder[7]) < 8 else "test") / folder).is_dir():
            (val if folder == ho["scared"] else train).append(f"{folder} {idx} l")
    counts["scared"] = len(train)
    seqs = {"hamlyn": (r"(\d+)\.jpg", "image01"), "c3vd": (r"(\d+)_color\.png", "")}
    gts = []
    for coll, (pattern, sub) in seqs.items():
        n = 0
        for seq in splits.train_sequences(coll):
            d = out / coll / seq
            if not (d / ".done").exists():
                continue
            idx = _interior(_frames(d / sub if sub else d, pattern))
            if seq == ho[coll]:
                val += [f"{coll}/{seq} {i} l" for i in idx[::10]]
                if coll == "c3vd" and not test:  # no Hamlyn hold-out: select on C3VD instead
                    for i in idx[::test_stride]:
                        test.append(f"{coll}/{seq} {i} l")
                        gt = cv2.imread(str(d / f"{i}_depth.tiff"), cv2.IMREAD_UNCHANGED)
                        gts.append(gt[180:900, 200:1150].astype(np.float32) * (100.0 / 65535.0))
                if coll == "hamlyn":
                    for i in idx[::test_stride]:
                        test.append(f"{coll}/{seq} {i} l")
                        gt = np.array(Image.open(d / "depth01" / f"{i:010d}.png")).astype(np.float32)
                        if int(seq[-2:]) > 13:  # same crop as EndoDAC's HamlynDataset
                            gt = gt[:, 180:590]
                        gts.append(gt)
            else:
                lines = [f"{coll}/{seq} {i} l" for i in _cap(idx, cap)]
                train += lines
                n += len(lines)
        counts[coll] = n
    sd = out / "splits" / "endovis"
    sd.mkdir(parents=True, exist_ok=True)
    for name, lines in (("train", train), ("val", val), ("test", test)):
        (sd / f"{name}_files.txt").write_text("\n".join(lines) + "\n")
    if gts:
        np.savez_compressed(sd / "gt_depths.npz", data=np.stack(gts))
    else:
        print("WARNING: no Hamlyn or C3VD hold-out prepared; EndoDAC's per-epoch evaluation needs one")
    counts.update(train_total=len(train), val=len(val), test=len(test))
    return counts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--collections", nargs="+", default=["scared", "hamlyn", "c3vd"])
    p.add_argument("--scared_src", type=Path)
    p.add_argument("--hamlyn_src", type=Path)
    p.add_argument("--c3vd_src", type=Path)
    p.add_argument("--keep_raw", action="store_true", help="do not delete raw archives under --raw")
    p.add_argument("--max_frames_per_sequence", type=int, default=2000,
                   help="evenly subsample long Hamlyn/C3VD sequences in the train list (0 = all); "
                        "keeps Hamlyn rectified08 (14k frames) from dominating")
    p.add_argument("--test_stride", type=int, default=5, help="stride over the Hamlyn hold-out (the C3VD hold-out when Hamlyn is not "
                        "prepared) for test_files.txt and gt_depths.npz")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)

    for c in a.collections:
        src = getattr(a, f"{c}_src") or a.raw / c
        if not src.exists():
            print(f"{c}: {src} not found, skipped")
            continue
        print(f"{c}: {src} -> {a.out / c}")
        parts = sorted(src.rglob("*.part")) if src.is_dir() else []
        if parts:
            print(f"  ignoring {len(parts)} unfinished download(s) (re-run edx.download to resume): "
                  + ", ".join(q.name for q in parts))
        if c == "scared":
            used = prepare_scared(src, a.out / c, a.workers)
        elif c == "hamlyn":
            used = prepare_hamlyn(src, a.out / c)
        else:
            used = prepare_c3vd(src, a.out / c)
        if not a.keep_raw and not getattr(a, f"{c}_src"):
            _delete(used, a.raw)
    counts = write_splits(a.out, a.max_frames_per_sequence, a.test_stride)
    print("split lists:", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
