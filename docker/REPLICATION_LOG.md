---
venue: IROS
year: 2019
repo: aashi7__NearCollision
url: https://github.com/aashi7/NearCollision
commit: 011ac10
paper: "Forecasting Time-to-Collision from Monocular Video: Feasibility, Dataset, and Challenges"
languages: Python (Jupyter notebooks), MATLAB
ros: ROS 1 (optional live node, not tested)
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/fetch_data.sh, docker/evaluate.py, docker/run_notebooks.py, docker/compare_test_sets.py, docker/criterion.txt
base_image: python:3.10.18-slim-bookworm
gpu_required: optional
data: downloaded authors' weights and preprocessed test sets from their public Google Drive, 2.2 GB
demo: Inference with the released 6-frame and 1-frame VGG-16 networks on the authors' complete test sets; compares with Tables II, III and IV
run_command: docker/fetch_data.sh <data> && docker build -t osrr/aashi7__nearcollision:demo . && docker run --rm --init --gpus all --network none -v <data>:/data:ro osrr/aashi7__nearcollision:demo
result: success
result_detail: "6 frames 0.7530 +/- 0.6873 s (paper 0.753 +/- 0.687, n=1038); 1 frame 0.8791 +/- 0.7626 s (0.879 +/- 0.762, n=949); Table IV: all six counts equal, errors within 0.0001 s; authors' notebooks give the same numbers"
fixes: "6-image notebook builds a 3-frame network, checkpoint has 6 (16*7*7*3 -> 16*7*7*6); absolute paths replaced; unused TensorFlow logger import removed; ImageNet download avoided; PyTorch 0.4 -> 2.0.1; all at run time, no tracked file changed"
image_size: 4.94 GB
build_minutes: 19
work_minutes: 36
date: "2026-12-28"
---

## Summary

The released weights reproduce the paper's results for the method on the authors' test files. The multi-stream VGG with
6 frames gives **0.7530 +/- 0.6873 s** (paper 0.753 +/- 0.687) and the single-frame network
**0.8791 +/- 0.7626 s** (0.879 +/- 0.762). Table IV is reproduced in every row. Inference only: nothing was
trained. The metric script is independent of the authors' code, and their notebooks give the same numbers.

## Repository

Two test notebooks, two training scripts, preprocessing scripts (Faster R-CNN boxes, LIDAR projection) and a
ROS 1 node. No Docker files; the README names Python 3.6 and PyTorch 0.4.0. Weights and `.h5` test sets are in
public Google Drive folders and still download without an account.

## Steps

1. Wrote `docker/criterion.txt` before opening the test files and before any run: 0.02 s on means and standard
   deviations, 3 samples and 0.05 s per row of Table IV, intervals (i-1, i] as in the paper's class definition.
2. Downloaded the five files (98, 571, 537, 938 and 143 MB). My first attempt was cut by my own time limit and
   was resumed; this is not a defect of the repository.
3. Built an image with PyTorch 2.0.1 cu118. The two evaluated checkpoints load with `weights_only=True` and `strict=True`.
4. Number of frames: the first fully connected layer of `6Image6s_027` has 4704 = 16\*7\*7\*6 inputs. The
   published 6-image notebook has `16*7*7*3` and cannot load this checkpoint; the training script and the ROS node have 6.
5. Ran `docker/evaluate.py` on all samples (68 s and 11 s on a Quadro P3000, load about 3).
6. Ran the authors' notebook cells with `docker/run_notebooks.py`, which prints each text substitution: the frame
   count, paths, the plot magic, the unused `logger` import and `pretrained=True` -> `False`. The last one changes
   nothing: the strict load of `vgg_on_voc800`, and then of the final checkpoint, replaces all the weights.

## Result

```
Multi-stream VGG, 6 frames         n= 1038  0.7530 +/- 0.6873  paper 0.753 +/- 0.687  OK
Multi-stream VGG, 1 frame          n=  949  0.8791 +/- 0.7626  paper 0.879 +/- 0.762  OK
Table IV, intervals (i-1, i]:
  0-1 s  n= 348 (paper 348)  MAE 0.6028 (paper 0.6027)  OK
  1-2 s  n= 211 (paper 211)  MAE 0.6447 (paper 0.6446)  OK
  2-3 s  n= 188 (paper 188)  MAE 0.7548 (paper 0.7547)  OK
  3-4 s  n= 147 (paper 147)  MAE 0.7189 (paper 0.7189)  OK
  4-5 s  n=  86 (paper  86)  MAE 0.9503 (paper 0.9502)  OK
  5-6 s  n=  58 (paper  58)  MAE 1.8369 (paper 1.8369)  OK
Constant 2.23 s, 6-image labels    n= 1038  1.3720 +/- 0.8423  paper 1.382 +/- 0.839  OK
Constant 2.300 s (file), six       n= 1038  1.3826 +/- 0.8399  paper 1.382 +/- 0.839  OK
[demo] criteria: C0=ok C1=ok C2=ok C3=ok C4=ok
[demo] RESULT: PASS

[notebook] 6ImageVideo.ipynb: n=1038 mean=0.7530 std=0.6873
[notebook] SingleImageVideo.ipynb: n=134 mean=1.8487 std=0.8437
```

The single-image notebook skips labels below 4.0 s, so it does not print the paper's 0.879. Its result here is equal
to the output saved in the published notebook (134 samples, 1.8487451, 0.843701). The comment "0.3022" in the
same notebook was not reproduced and is not explained.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/aashi7__NearCollision.git
cd aashi7__NearCollision
docker/fetch_data.sh <data>
docker build -t osrr/aashi7__nearcollision:demo .
docker run --rm --init --gpus all --network none -v <data>:/data:ro osrr/aashi7__nearcollision:demo
docker run --rm --init --gpus all --network none -v <data>:/data:ro osrr/aashi7__nearcollision:demo python docker/run_notebooks.py
```

`<data>` must be an absolute path. Without a GPU, add `python docker/evaluate.py --device cpu`. This was tested only
on the first 24 samples of each set (58 s and 10 s with 2 cores), so the 6-frame set would take about 45 minutes.

## Limitations / notes

- The 1-frame and 6-frame results come from different test files (949 and 1038 samples, different label means), so
  their difference in the paper, 0.126 s, is not measured on identical samples.
- Constant baseline: the paper's text gives 2.23 s as the constant, but the Mean stored in the 6-image file (2.300 s)
  comes closer to the published 1.382 +/- 0.839 s. Both are within the tolerance.
- The visible training code loads a training and a test file, no validation file. How epochs 27 and 47 were chosen is not documented.
- The labels and the split are the authors' preprocessed files. They were not rebuilt from the raw recordings, and
  overlap between training and test recordings was not checked.
- Not tested: training, the ROS node, Faster R-CNN, the preprocessing, the other frame counts of Table II, I3D and the other baselines
  (I found no released weights for them among the files used).
- The repository has no licence. The image contains the authors' notebooks, so it is not published; build it from the Dockerfile.

## Reviewer note (2026-12-28)

The errors were computed again from the saved predictions with separate code, and the labels were read again from the original test files. Means, standard deviations and all six rows of Table IV agree. The predictions correlate with the labels at 0.78 (6 frames) and 0.68 (1 frame). In the single-frame test file 15 of the 949 images are exact copies of another one; in the 6-frame file all 1038 samples are different.

## Test of this branch

Repeated on 2026-12-28 on a second computer (RTX 3090, 2 CPU cores), from a fresh clone of this branch and with new downloads.

- `docker/evaluate.py`: PASS. 6 frames 0.7530 +/- 0.6873 s, 1 frame 0.8791 +/- 0.7626 s. Table IV: the same counts, errors within
  0.0004 s of the paper (0.6029, 0.6447, 0.7545, 0.7185, 0.9504, 1.8370). 18 s and 3 s for the two sets.
- `docker/run_notebooks.py`: 0.7530 +/- 0.6873 (n=1038); 1.8484 +/- 0.8436 (n=134) with the published filter `gt < 4.0`. New: a third
  run without this filter gives 0.8791 +/- 0.7625 (n=949), the value of the paper.
- As published, the 6-image notebook stops with a size mismatch (4704 against 2352), as in issue #1 of the repository, where the author
  confirms that `16*7*7*6` is right. With this line changed it runs.
- CPU: only the first 24 samples of each set (29 s and 6 s), no comparison with the paper.
- Constant baseline: the paper seems to cut the digits, not round them (0.7626 is printed as 0.762). In this way, constants from about 2.296 to 2.302 s
  give the printed 1.382 and 0.839 on the 6-image labels. The Mean in the file (2.2998 s) is one of them, 2.23 s is not (1.372 +/- 0.842).
- New script `docker/compare_test_sets.py`: about 900 images are in both test files. In most cases the label of a 6-frame window is the label that
  the single-image file gives to the **third** frame (840 of 914), and it is 0.3 s larger than the one of the last frame (761 of 901). Which of
  the two files has the intended reference frame was not found out, and the effect on the errors was not measured (it would need training).
- The same script runs the single-image network on the 1038 windows: 0.8740 +/- 0.7265 s on the third frame and 0.9475 +/- 0.7827 s on the last one.
  So on identical windows the 6-frame network (0.7530) is better in both cases.
- The 15 copies in the single-image file are in five groups of four consecutive images. Their labels are not equal, they decrease as in the
  neighbouring images (for example 3.5, 3.4, 3.3, 3.1 s). No sample was left out for this reason.
