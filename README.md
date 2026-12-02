# EndoDepth-X baseline

Baseline for the [EndoDepth-X](https://www.synapse.org/Synapse:syn78754691) challenge (ISBI 2027):
[EndoDAC](https://github.com/BeileiCui/EndoDAC). The reference entry uses the **official EndoDAC
weights released by its authors** (trained on SCARED), run in the challenge submission format.
The repository also downloads SCARED, Hamlyn and C3VD, keeps only the allowed splits and trains
EndoDAC on them, so you can start from a working pipeline.

## Do not use the test split

| Collection | Test split (no training, no model selection) |
|---|---|
| SCARED | `dataset1/keyframe3`, `dataset2..7/keyframe4` (whole keyframes) |
| Hamlyn | `rectified24` |
| C3VD | `cecum_t4_b`, `desc_t4_a`, `sigmoid_t3_b`, `trans_t4_b` |

SCARED-C, Hamlyn-C and C3VD-C corrupt these test splits, so they are out too. Train and val
can be used freely. The scripts never keep test data on disk. Details in
[`splits/FORBIDDEN.md`](splits/FORBIDDEN.md).

## Splits

| Collection | Train | Val | Test |
|---|---|---|---|
| SCARED | `splits/scared/train_files.txt` (15,351 frames) | `dataset2..7/keyframe3` | `dataset1/keyframe3`, `dataset2..7/keyframe4` |
| Hamlyn | `rectified01, 04, 05, 06, 08, 09, 11, 12, 14-22` | `rectified23, 25, 26, 27` | `rectified24` |
| C3VD | 15 sequences, see `splits/c3vd_split.csv` | `cecum_t4_a`, `sigmoid_t3_a`, `trans_t4_a` | `cecum_t4_b`, `desc_t4_a`, `sigmoid_t3_b`, `trans_t4_b` |

SCARED lists come from AF-SfMLearner (`splits/endovis`, MIT). The C3VD partition is the one used
by MonoLoT and PRISM. The pre-evaluation leaderboard uses the val frames corrupted with the 16
published degradations.

## Quick start: official EndoDAC weights

EndoDAC has no licence, so its weights are not redistributed here. Download the full model from
the link in the [EndoDAC README](https://github.com/BeileiCui/EndoDAC) (`EndoDAC_fullmodel.zip`,
"EndoDAC (Ours)" row) and unzip it into `weights/endodac_official/` (the folder must contain
`depth_model.pth`). Then write a submission for each collection and pack it:

```bash
bash scripts/setup_env.sh && source .venv/bin/activate
for c in scared hamlyn c3vd; do
  python -m edx.predict --load_weights_folder weights/endodac_official --collection $c \
      --manifest <release>/manifest_$c.csv --input <images folder of $c> \
      --output submission --metadata --ai_tools "<your declaration>"
done
tar -czf EndoDepthX_<TeamName>.tar.gz -C submission metadata.json predictions
```

`metadata.json` and `predictions/` must sit at the top of the archive (do not tar the
`submission/` folder itself). `--input` is the folder the manifest's `image_file` paths are
relative to (default: the manifest's folder). The challenge validator,
`tools/validate_submission.py`, is released with the pre-evaluation frames on 5 January 2027.

## Training

Linux with an NVIDIA GPU (CUDA 12), `git` and `python3-venv`. Tested on RunPod (RTX 4090,
Ubuntu 22.04, Python 3.11).

```bash
git clone https://github.com/endodepth-x/endodepthx-baseline && cd endodepthx-baseline
bash scripts/run_all.sh        # setup, download, prepare, train, evaluate
```

Step by step:

```bash
bash scripts/setup_env.sh && source .venv/bin/activate
python -m edx.download all --root data/raw
python -m edx.prepare --raw data/raw --out data/prepared
python -m edx.train --data_path data/prepared --log_dir logs --model_name endodac_edx
python -m edx.evaluate --data_path data/prepared --load_weights_folder logs/endodac_edx/models/weights_<best>
```

Then run `edx.predict` on your weights as in the quick start. Any EndoDAC option can be passed
to `edx.train`. `--collections scared c3vd` trains on a subset.

**Known issue: training on Hamlyn hurts Hamlyn.** Most Hamlyn train sequences have an almost
static camera with moving tissue and instruments, which breaks the self-supervised photometric
loss (EndoDAC's trainer has no automasking). Our run on all three collections reached Hamlyn
hold-out AbsRel 0.59, against 0.085 for the official SCARED-trained weights. EndoDAC's authors
train on SCARED only and use Hamlyn for evaluation. Training on SCARED (and C3VD) and keeping
Hamlyn for evaluation is the safer start; filtering static Hamlyn clips or adding automasking is
open for participants.

### Supervised training (depth ground truth)

The baseline is self-supervised: EndoDAC never reads depth during training. For teams that want
supervised (or semi-supervised) training, `edx.prepare` also writes the depth ground truth of
the **train** and **val** sequences (val goes to `<collection>/val/`, same layout):

| Collection | Depth ground truth in `data/prepared/` |
|---|---|
| Hamlyn | `hamlyn/rectifiedNN/depth01/`, `depth02/` (16-bit PNG, mm) |
| C3VD | `c3vd/<sequence>/<i>_depth.tiff` (16-bit TIFF, 0-65535 = 0-100 mm) |
| SCARED | not included: the Drive mirror has RGB only. Request the official EndoVis 2019 release for SCARED depth. |

Test sequences are never downloaded. The pre-evaluation leaderboard scores degraded versions of
the val frames, not the clean frames.

### C3VD and Google Drive quota

The C3VD files are on Google Drive and often return "Quota exceeded". Re-running the download
later works (finished files are skipped), and so does a browser signed in to Google
(put the zips in `data/raw/c3vd/`). On a headless machine, use a read-only rclone remote:

```bash
rclone authorize "drive" --drive-scope drive.readonly          # on a machine with a browser
rclone config create gdrive drive scope drive.readonly token '<token JSON>'   # on the GPU machine
python -m edx.download c3vd --root data/raw --rclone-remote gdrive
rclone config delete gdrive                                     # when done
```

If the Hamlyn SharePoint download fails, put the `rectifiedNN.zip` files and
`calibration/NN/intrinsics.txt` (or the whole `hamlyn_data.zip`) in `data/raw/hamlyn/`.

## Results

Internal hold-outs from the train split ([`splits/internal_val.md`](splits/internal_val.md)),
clean frames, per-image median scaling, every 10th frame. AbsRel / δ<1.25:

| Model | Hamlyn `rectified05` | Hamlyn `rectified04` | Hamlyn `rectified17` | C3VD `trans_t2_b` |
|---|---|---|---|---|
| Official EndoDAC weights (SCARED) | 0.085 / 0.994 | 0.114 / 0.930 | 0.223 / 0.638 | 0.246 / 0.524 |
| Our run, SCARED + Hamlyn + C3VD, 20 epochs | 0.592 / 0.294 | 0.725 / 0.314 | 0.605 / 0.460 | 0.282 / 0.505 |
| Constant depth (reference) | 0.062 / 0.994 | 0.058 / 0.990 | 0.147 / 0.746 | 0.420 / 0.339 |

A constant depth scores well on Hamlyn because the depth range within a frame is narrow, so
Hamlyn AbsRel with median scaling says little on its own. These are clean-frame checks, not the
challenge metric, which is computed on corrupted frames.

## Notes

- EndoDAC has no licence. It is cloned at commit `22ec911` during setup and not modified or
  redistributed here. `edx/train.py` runs its `Trainer` with three small hooks: the data loader
  for Hamlyn and C3VD, split lists read from the prepared data, and checkpoint selection on a
  held-out train sequence instead of the SCARED test keyframes.
- Data layout, camera intrinsics and internal validation: [`docs/DETAILS.md`](docs/DETAILS.md).
- Code in this repository is MIT. Each dataset keeps its own licence and terms of use.

## Contact

Website: [endodepthx.org](https://endodepthx.org). Questions: **challenge@endodepthx.org**
(or endodepthx@gmail.com), the Discussion tab of the
[Synapse project](https://www.synapse.org/Synapse:syn78754691), or a GitHub issue for problems
with this code.

## Citation

If you use this baseline, please cite:

- B. Cui et al., EndoDAC: Efficient Adapting Foundation Model for Self-Supervised Depth Estimation from Any Endoscopic Camera, MICCAI 2024.
- S. Shao et al., Self-Supervised Monocular Depth and Ego-Motion Estimation in Endoscopy: Appearance Flow to the Rescue, Medical Image Analysis 2022.
- M. Allan et al., Stereo Correspondence and Reconstruction of Endoscopic Data Challenge, arXiv:2101.01133, 2021.
- D. Recasens et al., Endo-Depth-and-Motion: Reconstruction and Tracking in Endoscopic Videos Using Depth Networks and Photometric Constraints, IEEE RA-L 2021.
- T. L. Bobrow et al., Colonoscopy 3D Video Dataset with Paired Depth from 2D-3D Registration, Medical Image Analysis 2023.
