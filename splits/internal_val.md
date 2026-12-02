# Internal validation of the baseline

The baseline needs a validation signal to check that training works and to pick a checkpoint.
It is taken **from the train split only**: one train sequence per collection is held out from
training (`python -m edx.prepare` writes them to the val/test lists, not to the train list).
The baseline uses neither the official val split nor the test split for this; participants may
use the val split (`splits/FORBIDDEN.md`), the test split is forbidden.

| Collection | Hold-out | Frames | Why | Metric |
|---|---|---|---|---|
| SCARED | `dataset1/keyframe1` | 197 (191 listed in `train_files.txt`) | small train keyframe | photometric loss only: the SCARED train frames of the public mirror have no depth ground truth |
| Hamlyn | `rectified05` | 899 | small train sequence with depth (360x288) | AbsRel, SqRel, RMSE, RMSElog, a1-a3 with per-image median scaling |
| C3VD | `trans_t2_b` | 103 | small train sequence with depth | same as Hamlyn |

These hold-outs are an engineering check, not the challenge metric. The challenge ranks on the
val frames (pre-evaluation leaderboard) and the test frames, both corrupted with the published
degradations.
