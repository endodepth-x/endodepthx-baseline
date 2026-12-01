# Internal validation of the baseline

The baseline needs a validation signal to check that training works and to pick a checkpoint.
It is taken **from the train split only**: one train sequence per collection is held out from
training (`python -m edx.train` excludes them unless `--use_holdout_for_training` is given).
No pre-evaluation or test data is used.

| Collection | Hold-out | Frames | Why | Metric |
|---|---|---|---|---|
| SCARED | `dataset1/keyframe1` | 197 (191 listed in `train_files.txt`) | small train keyframe | photometric loss only: the SCARED train frames of the public mirror have no depth ground truth |
| Hamlyn | `rectified05` | 899 | small train sequence with depth (360x288) | AbsRel, SqRel, RMSE, RMSElog, a1-a3 with per-image median scaling |
| C3VD | `trans_t2_b` | 103 | small train sequence with depth | same as Hamlyn |

These hold-outs are an engineering check, not the challenge metric. The challenge ranks on the
corrupted pre-evaluation and test frames, which are never available to this repository.
