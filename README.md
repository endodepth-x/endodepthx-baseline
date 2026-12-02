# EndoDepth-X baseline

Baseline for the [EndoDepth-X](https://www.synapse.org/Synapse:syn78754691) challenge (ISBI 2027):
[EndoDAC](https://github.com/BeileiCui/EndoDAC) with its default settings, trained on the train
splits of SCARED, Hamlyn and C3VD.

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

## Usage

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
python -m edx.predict --load_weights_folder <weights> --collection scared --manifest <manifest_scared.csv> \
    --output submission --metadata --ai_tools "<your declaration>"
```

Any EndoDAC option can be passed to `edx.train`. `--collections scared hamlyn` trains on a subset.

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

Numbers will be added after the reference run (EndoDAC defaults: 20 epochs, batch 8, lr 1e-4).

## Notes

- EndoDAC has no licence. It is cloned at commit `22ec911` during setup and not modified or
  redistributed here. `edx/train.py` runs its `Trainer` with three small hooks: the data loader
  for Hamlyn and C3VD, split lists read from the prepared data, and checkpoint selection on a
  held-out train sequence instead of the SCARED test keyframes.
- Data layout, camera intrinsics and internal validation: [`docs/DETAILS.md`](docs/DETAILS.md).
- Code in this repository is MIT. Each dataset keeps its own licence and terms of use.

## Citation

If you use this baseline, please cite:

- B. Cui et al., EndoDAC: Efficient Adapting Foundation Model for Self-Supervised Depth Estimation from Any Endoscopic Camera, MICCAI 2024.
- S. Shao et al., Self-Supervised Monocular Depth and Ego-Motion Estimation in Endoscopy: Appearance Flow to the Rescue, Medical Image Analysis 2022.
- M. Allan et al., Stereo Correspondence and Reconstruction of Endoscopic Data Challenge, arXiv:2101.01133, 2021.
- D. Recasens et al., Endo-Depth-and-Motion: Reconstruction and Tracking in Endoscopic Videos Using Depth Networks and Photometric Constraints, IEEE RA-L 2021.
- T. L. Bobrow et al., Colonoscopy 3D Video Dataset with Paired Depth from 2D-3D Registration, Medical Image Analysis 2023.
