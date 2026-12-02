"""prepare -> dataset items -> one EndoDAC training step, on a tiny synthetic fixture (CPU)."""
import io
import zipfile

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from edx import prepare, splits
from edx.endodac import endodac_root

needs_endodac = pytest.mark.skipif(not (endodac_root() / "trainer_end_to_end.py").exists(),
                                   reason="EndoDAC not cloned (run scripts/setup_env.sh)")
RNG = np.random.default_rng(0)


def _jpg(w, h):
    b = io.BytesIO()
    Image.fromarray(RNG.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(b, "JPEG")
    return b.getvalue()


def _png(arr):
    return cv2.imencode(".png", arr)[1].tobytes()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("edx")
    raw = root / "raw"
    # SCARED: dataset2 with a train, a val and a test keyframe.
    (raw / "scared").mkdir(parents=True)
    with zipfile.ZipFile(raw / "scared" / "dataset2.zip", "w") as z:
        for kf, n in (("keyframe1", 88), ("keyframe3", 4), ("keyframe4", 4)):
            for i in range(1, n + 1):
                z.writestr(f"dataset2/{kf}/data/{i}.jpg", _jpg(64, 52))
    # Hamlyn: two train sequences (rectified05 is the hold-out), a val one and a test one.
    (raw / "hamlyn").mkdir()
    for seq, (w, h) in (("rectified01", (64, 48)), ("rectified05", (72, 58)), ("rectified23", (64, 48)),
                        ("rectified24", (64, 48))):
        with zipfile.ZipFile(raw / "hamlyn" / f"{seq}.zip", "w") as z:
            for i in range(6):
                for cam in ("01", "02"):
                    z.writestr(f"{seq}/image{cam}/{i:010d}.jpg", _jpg(w, h))
                    z.writestr(f"{seq}/depth{cam}/{i:010d}.png",
                               _png(RNG.integers(20, 120, (h, w)).astype(np.uint16)))
        c = raw / "hamlyn" / "calibration" / seq[-2:]
        c.mkdir(parents=True)
        (c / "intrinsics.txt").write_text(f"40 0 {w / 2} 0\n0 40 {h / 2} 0\n0 0 1 0\n")
    # C3VD: one train sequence (unpadded colour names, padded depth names), a val and a test one.
    (raw / "c3vd").mkdir()
    for seq in ("cecum_t1_a", "cecum_t4_a", "trans_t4_b"):
        with zipfile.ZipFile(raw / "c3vd" / f"{seq}.zip", "w") as z:
            for i in range(5):
                z.writestr(f"{seq}/{i}_color.png", _png(RNG.integers(0, 255, (1080, 1350, 3), dtype=np.uint8)))
                z.writestr(f"{seq}/{i:04d}_depth.tiff",
                           cv2.imencode(".tiff", RNG.integers(1, 65535, (1080, 1350)).astype(np.uint16))[1].tobytes())
            z.writestr(f"{seq}/pose.txt", "1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1\n")
    out = root / "prepared"
    assert prepare.main(["--raw", str(raw), "--out", str(out), "--workers", "2"]) == 0
    return raw, out


def test_prepare_layout(data):
    raw, out = data
    left = out / "scared" / "train" / "dataset2" / "keyframe1" / "data" / "left"
    assert sorted(p.name for p in left.iterdir())[:2] == ["frame_data000000.png", "frame_data000001.png"]
    assert len(list(left.iterdir())) == 88
    assert not (out / "scared" / "train" / "dataset2" / "keyframe3").exists()
    assert not (out / "scared" / "train" / "dataset2" / "keyframe4").exists()  # test never written
    assert len(list((out / "scared" / "val" / "dataset2" / "keyframe3" / "data" / "left").iterdir())) == 4
    assert not list(out.rglob("keyframe4"))
    assert {p.name for p in (out / "hamlyn").iterdir()} == {"rectified01", "rectified05", "val"}
    assert {p.name for p in (out / "hamlyn" / "val").iterdir()} == {"rectified23"}
    # val sequences are RGB only: no depth ground truth outside the train split
    assert len(list((out / "hamlyn" / "val" / "rectified23" / "image01").iterdir())) == 6
    assert not list((out / "hamlyn" / "val").rglob("depth0*"))
    assert list((out / "c3vd" / "val" / "cecum_t4_a").glob("*_color.png"))
    assert not list((out / "c3vd" / "val").rglob("*_depth.tiff"))
    for sub in ("image01", "image02", "depth01", "depth02"):
        assert len(list((out / "hamlyn" / "rectified01" / sub).iterdir())) == 6
    assert (out / "hamlyn" / "rectified01" / "intrinsics.txt").exists()
    assert {p.name for p in (out / "c3vd").iterdir()} == {"cecum_t1_a", "val"}
    assert {p.name for p in (out / "c3vd" / "val").iterdir()} == {"cecum_t4_a"}
    assert not list(out.rglob("rectified24")) and not list(out.rglob("trans_t4_b"))
    assert (out / "c3vd" / "cecum_t1_a" / "3_depth.tiff").exists()
    assert (out / "c3vd" / "cecum_t1_a" / "3_color.png").exists()
    # raw archives (which contain test data) are deleted
    assert not list(raw.rglob("*.zip"))


def test_split_lists(data):
    _, out = data
    sd = out / "splits" / "endovis"
    train = (sd / "train_files.txt").read_text().split("\n")
    assert "dataset2/keyframe1 2 l" in train
    assert "hamlyn/rectified01 1 l" in train and "hamlyn/rectified01 0 l" not in train
    assert not any(s in line for line in train
                   for s in ("rectified05", "rectified23", "rectified24", "keyframe3", "keyframe4",
                             "cecum_t4_a", "trans_t4_b"))
    assert "c3vd/cecum_t1_a 3 l" in train
    test = (sd / "test_files.txt").read_text().split()
    assert test[0] == "hamlyn/rectified05"
    gt = np.load(sd / "gt_depths.npz")["data"]
    assert gt.shape[1:] == (58, 72)


def test_prepare_rerun(data):
    """Re-running after the raw zips were consumed skips prepared collections; .part files are ignored."""
    raw, out = data
    (raw / "scared" / "dataset3.zip.part").write_bytes(b"partial")
    (raw / "c3vd" / "cecum_t1_b.zip.part").write_bytes(b"partial")
    before = (out / "splits" / "endovis" / "train_files.txt").read_text()
    assert prepare.main(["--raw", str(raw), "--out", str(out), "--workers", "2"]) == 0
    assert (out / "splits" / "endovis" / "train_files.txt").read_text() == before
    assert (raw / "scared" / "dataset3.zip.part").exists()  # left for the downloader to resume


def test_scared_split_mapping():
    lines = splits.scared_split_lines("train") + splits.scared_split_lines("val") + splits.scared_split_lines("test")
    assert len(lines) == 17607
    assert len(splits.scared_split_lines("train")) == 15351
    kfs = {f for f, _ in splits.scared_split_lines("train")}
    assert not kfs & set(splits.SCARED_VAL_KEYFRAMES + splits.SCARED_TEST_KEYFRAMES)
    assert {f for f, _ in splits.scared_split_lines("val")} == set(splits.SCARED_VAL_KEYFRAMES)


def _dataset(out, lines, h=64, w=80):
    from edx.datasets import EDXDataset
    return EDXDataset(str(out), lines, h, w, [0, -1, 1], 4, is_train=True, img_ext=".png")


@needs_endodac
def test_dataset_items(data):
    _, out = data
    lines = ["dataset2/keyframe1 2 l", "hamlyn/rectified01 1 l", "c3vd/cecum_t1_a 3 l"]
    ds = _dataset(out, lines)
    for i in range(3):
        item = ds[i]
        assert item[("color", 0, 0)].shape == (3, 64, 80)
        assert item[("color_aug", -1, 3)].shape == (3, 8, 10)
        assert item[("K", 0)].shape == (4, 4)
    k_c3vd = ds[2][("K", 0)]
    assert abs(float(k_c3vd[0, 0]) - 769.2436 / 950 * 80) < 1e-3
    k_ham = ds[1][("K", 0)]
    assert abs(float(k_ham[0, 0]) - 40 / 64 * 80) < 1e-3


@needs_endodac
def test_one_training_step(data, monkeypatch):
    """Builds EndoDAC's own Trainer (random weights) and runs one optimisation step on a batch
    mixing the three collections, exactly as Trainer.run_epoch does."""
    _, out = data
    from edx import train

    opts = train.parse_options(["--data_path", str(out), "--log_dir", str(out.parent / "logs"),
                                "--batch_size", "3",  # EndoDAC outputs 256x320 disparity: keep default size
                                "--num_workers", "0", "--no_cuda", "--weights_init", "scratch"])
    opts.pretrained_path = None  # no Depth Anything download in unit tests
    Trainer = train.patch_endodac(str(out))
    trainer = Trainer(opts)
    trainer.step = 0
    ds = _dataset(out, ["dataset2/keyframe1 2 l", "hamlyn/rectified01 1 l", "c3vd/cecum_t1_a 3 l"], 256, 320)
    batch = torch.utils.data.default_collate([ds[i] for i in range(3)])

    trainer.set_train_0()
    _, losses_0 = trainer.process_batch_0(batch)
    trainer.model_optimizer_0.zero_grad()
    losses_0["loss"].backward()
    trainer.model_optimizer_0.step()

    trainer.set_train()
    before = [p.detach().clone() for p in trainer.parameters_to_train[:5]]
    _, losses = trainer.process_batch(batch)
    trainer.model_optimizer.zero_grad()
    losses["loss"].backward()
    trainer.model_optimizer.step()
    assert torch.isfinite(losses["loss"]) and torch.isfinite(losses_0["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.parameters_to_train[:5]))
