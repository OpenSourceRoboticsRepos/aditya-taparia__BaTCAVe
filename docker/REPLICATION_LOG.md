---
venue: IROS
year: 2025
repo: aditya-taparia__BaTCAVe
url: https://github.com/aditya-taparia/BaTCAVe
commit: 95a3b00
paper: "BaTCAVe: Trustworthy Explanations for Robot Behaviors"
languages: Python, Jupyter
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/run_demo.sh, docker/run_exp1.sh, docker/run_exp2.sh, docker/exp2_lift.py, docker/nb_patch.py, docker/summarize_exp1.py, docker/mujoco_py_shim.py
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: "yes"
data: bundled (Exp 1 images, Exp 2 roll-out jsonl) + downloaded robomimic lift/ph low_dim_v141.hdf5 (22 MB) and ImageNet AlexNet weights (233 MB, baked into image)
demo: "Exp 2: train robomimic BC on Lift (500x100 steps), robosuite rollout, BaTCAVe of 4 state concepts for 7 actions; Exp 1: fine-tune AlexNet (full / last layer, 100 epochs) and BaTCAVe of colour/distance concepts"
run_command: docker build -t osrr/aditya-taparia__batcave:demo . && docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v $PWD/results:/results osrr/aditya-taparia__batcave:demo bash docker/run_demo.sh
result: partial
result_detail: "Exp 2 Lift: BC rollout success 1.0, BaTCAVe table matches paper Table I in 22/27 cells within 0.1 (eef_pos 1.00 for dY/dZ, object 1.00 / eef_pos 0.00 for gripper), eef_pos differs for dX/dPitch/dYaw; Exp 1: AlexNet 100% test acc but colour findings not reproduced (orange 0.65 > dark 0.56 with FFT, LFT does not raise orange), distance trend 0.60/0.57/0.53 reproduced; Exp 3/4 not runnable (model code, checkpoints, roll-outs missing)"
fixes: build-essential+cmake for egl_probe/evdev; mujoco_py shim for robomimic 0.3.0 with robosuite 1.4.1; Exp 2 task can->lift to match bundled Lift jsonl (obs 14->10, actor input 23->19); jsonl column name; concepts/inputs moved to GPU; pandas .iloc; notebooks run via nbconvert with patched copies (only last checkpoint saved, last-layer variant)
image_size: 8.9 GB
build_minutes: 6
work_minutes: 75
date: "2026-12-19"
---

## Summary

BaTCAVe replaces the linear CAV classifier of TCAV with a variational Bayesian logistic
regression and computes TCAV scores for CAVs sampled from the posterior, giving concept
importance with uncertainty for robot policies. The repository has four experiments; two
could be run end to end on this machine with training (Exp 1: AlexNet fine-tuning on JetBot
images; Exp 2: robomimic BC policy on Lift Cube). Exp 2 reproduces the paper's Table I for
Lift closely (the main pattern of which state concepts drive which action), Exp 1 runs but its
qualitative colour findings do not reproduce, and Exp 3 and Exp 4 cannot be run because their
model code, checkpoints and roll-outs are not in the repository. Result: partial.

## Repository

- `utils/tcav.py`, `utils/__init__.py`: patched captum 0.7.0 files (adds `train_bcav` and
  `BTCAV`); the README says to copy them over the installed captum (done in the Docker image).
- `Exp 1/`: three notebooks (generate colour concepts, fine-tune AlexNet, BaTCAVe) with
  bundled datasets (`orange` and `general blocked unblocked`, 175/75 images per class) and
  distance concepts (100 images each).
- `Exp 2/train_explain.py`: robomimic BC training (500 epochs x 100 steps), robosuite rollout,
  BaTCAVe on the decoder layer for concepts object/eef_pos/eef_quat/gripper;
  `observations.jsonl` and `actions.jsonl` are 100 Lift roll-outs.
- `Exp 3/`: imports `control_utils`, `recorder`, `collect_data_lift_panda`,
  `models.film_model_dense_waypoints` and loads `40000.pth`; none are in the repository.
- `Exp 4/`: imports `model.py` (`PolicyModel`) and loads a PPO Donkey car policy and roll-out
  `.npy` files that are not in the repository (paths are `/Users/...` placeholders).
- No Dockerfile, no tests. `requirements.txt` is unpinned (captum, robomimic, robosuite,
  mujoco, mujoco-py, ...).

## Steps

1. Read the README, notebooks and scripts; fetched the paper (arXiv 2409.10733v2) for the
   reference numbers (Table I) and qualitative findings. Diffed `utils/tcav.py` against
   captum 0.7.0: the patch only adds code, so captum 0.7.0 is the base.
2. Dockerfile on the local `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (torch 2.5.1,
   Python 3.11) with numpy 1.26.4, captum 0.7.0, robomimic 0.3.0 (its `low_dim_v141.hdf5`
   names match the script), robosuite 1.4.1, mujoco 2.3.7, EGL. First build failed:
   `Failed to build egl_probe evdev` (no gcc/cmake) -> added build-essential, cmake.
3. Exp 2 smoke test (5 epochs): training ran, then
   `ModuleNotFoundError: No module named 'mujoco_py'` in robomimic's robosuite wrapper, which
   imports it only for an exception name -> small `mujoco_py` shim module installed in the image.
4. `size mismatch for mlp.mlp.0.weight ... [1024, 19] ... [1024, 23]`: the script downloads
   the "can" dataset but the bundled jsonl are Lift roll-outs (object vector of 10 values) and
   the column is `Observations at Step 2`, not `Observation 2`. The driver
   (`docker/exp2_lift.py`) patches a copy of `train_explain.py`: task lift, random padding
   14 -> 10, actor `encoder_output_dim=19`, column name (the script's own comment says to
   change 14 to 10 for lift).
5. `Expected all tensors to be on the same device`: the explained model is moved to CUDA but
   concept data and inputs stay on CPU -> patched to create them on the device. Newer pandas
   needed `.iloc` for positional access. The driver runs the patched script with `runpy` up to
   the single-action BaTCAVe call, then computes all 7 actions x 50 steps x 4 concepts
   (500 posterior CAV samples each, as in the script) and aggregates over steps.
6. Exp 1: `docker/run_exp1.sh` executes the three upstream notebooks with
   `jupyter nbconvert --execute` on patched copies (`docker/nb_patch.py`): only the final
   checkpoint is saved (the notebook saves 21 x 228 MB files), and a second copy uncomments
   `set_parameter_requires_grad(model, True)` for last-layer fine-tuning (LFT). Speed test:
   one BaTCAVe concept pair with 1000 samples takes 27 s on CPU (the notebook forces CPU).
7. Full run (detached container, both experiments): 21.6 min total on the RTX 3080 Laptop.

## Result

Exp 2 (Lift Cube), BC loss 0.0174 after 500 epochs, rollout
`{'Return': 1.0, 'Horizon': 46, 'Success_Rate': 1.0}`. BaTCAVe, mean of per-step means
+- mean of per-step std over 50 steps (restricting to the top 75 % of each action gives the
same numbers within 0.01), next to the paper's Table I (Lift Cube):

| Action | object (ours / paper) | eef_pos | eef_quat | gripper |
|---|---|---|---|---|
| dX | 0.92+-0.27 / 0.84+-0.31 | 0.83+-0.37 / 0.42+-0.40 | 0.47+-0.50 / 0.42+-0.49 | 0.43+-0.50 / 0.42+-0.49 |
| dY | 0.85+-0.36 / 0.85+-0.32 | 1.00+-0.05 / 0.99+-0.07 | 0.54+-0.50 / 0.56+-0.49 | 0.52+-0.50 / 0.49+-0.40 |
| dZ | 0.92+-0.28 / 0.98+-0.10 | 1.00+-0.00 / 0.99+-0.04 | 0.44+-0.50 / 0.42+-0.49 | 0.26+-0.44 / 0.39+-0.48 |
| dRoll | 0.48+-0.50 / 0.46+-0.49 | 0.42+-0.49 / 0.41+-0.49 | 0.48+-0.50 / 0.48+-0.48 | 0.50+-0.50 / 0.51+-0.49 |
| dPitch | 0.53+-0.50 / 0.54+-0.49 | 0.78+-0.41 / 0.28+-0.73 | 0.47+-0.50 / 0.43+-0.47 | 0.49+-0.50 / 0.48+-0.49 |
| dYaw | 0.60+-0.49 / 0.73+-0.39 | 0.80+-0.40 / 0.28+-0.45 | 0.52+-0.50 / 0.47+-0.49 | 0.51+-0.50 / 0.48+-0.49 |
| Gripper | 1.00+-0.00 / 0.95+-0.18 | 0.00+-0.04 / 0.004+-0.06 | 0.27+-0.45 / 0.31+-0.39 | 0.46+-0.50 / N/A |

22 of the 27 comparable cells are within 0.1 of the paper. The paper's findings for Lift
reproduce: eef_pos dominates dY and dZ (1.00 vs 0.99), object is high for the translation and
gripper actions with low uncertainty, the gripper action is driven by object (1.00) and not by
eef_pos (0.00), and the rotation actions sit near 0.5 with std ~0.5 (no concept). The
differences are eef_pos for dX, dPitch and dYaw (0.8 here vs 0.28-0.42 in the paper).

Exp 1 (JetBot "avoid obstacle", target blocked, layer `classifier.4`, 1000 CAV samples).
Both fine-tunings reach 100 % test accuracy (paper: 100 %). Mean BaTCAVe (std ~0.25-0.30 for
all), CAV classifier accuracy in brackets:

| concept pair | full fine-tuning (FFT) | last-layer fine-tuning (LFT) |
|---|---|---|
| dark vs random | 0.557 (0.50) | 0.519 (1.00) |
| light vs random | 0.532 (0.94) | 0.526 (0.82) |
| orange vs random | 0.647 (1.00) | 0.544 (1.00) |
| dark vs light | 0.530 / 0.472 (0.51) | 0.500 / 0.000 (0.50) |
| dark vs orange | 0.411 / 0.537 (0.50) | 0.496 / 0.000 (0.98) |
| light vs orange | 0.370 / 0.464 (1.00) | 0.491 / 0.000 (0.50) |
| distance 30 / 45 / 60 vs random | 0.601 / 0.566 / 0.534 | 0.549 / 0.539 / 0.499 |

Paper findings (Fig. 4 has no numbers in the text, so only the qualitative claims are compared):
- "The model learned dark vs light rather than orange": **not reproduced**. With FFT orange
  scores highest (0.647 vs dark 0.557, light 0.532), and dark vs light is 0.53 / 0.47 with a
  CAV accuracy of 0.51, so the two concepts were not separated at this layer.
- "With LFT orange becomes more prominent than darkness": **not reproduced**. Orange drops
  from 0.647 (FFT) to 0.544 (LFT), close to dark 0.519 and light 0.526.
- "The score tracks distance": **reproduced as a trend**. The scores fall from distance 30
  to 60 in both modes (0.60 -> 0.53 FFT, 0.55 -> 0.50 LFT), but the differences are small
  next to std ~0.28.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/aditya-taparia__BaTCAVe.git
cd aditya-taparia__BaTCAVe
docker build -t osrr/aditya-taparia__batcave:demo .
# Exp 2 then Exp 1 (about 22 min on an RTX 3080 Laptop); outputs in ./results
mkdir -p results
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/results:/results" \
    osrr/aditya-taparia__batcave:demo bash docker/run_demo.sh
# Exp 2 only (default CMD) or Exp 1 only:
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all osrr/aditya-taparia__batcave:demo
docker run --rm --gpus all osrr/aditya-taparia__batcave:demo bash docker/run_exp1.sh
# smoke test (about 5 min)
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e BATCAVE_QUICK=1 \
    osrr/aditya-taparia__batcave:demo bash docker/run_demo.sh
```

Each experiment ends with `[exp1] RESULT: PASS` / `[exp2] RESULT: PASS`, and the combined
demo with `[demo] RESULT: PASS`.

## Limitations / notes

- Exp 3 (vision-language BC, Lift) and Exp 4 (Donkey car PPO) cannot be run: their model
  definitions, trained checkpoints and roll-outs are not in the repository, and Exp 4 would
  also need the Donkey simulator and a 100k-step PPO training.
- Exp 2 as released cannot run as is: it trains on "can" but explains with the bundled Lift
  observations, which have a different input size. I trained on Lift, the task whose data is
  bundled; Table I for Pick & Place and Nut Assembly was not reproduced (that would need
  roll-out observations for those tasks, which are not provided). The script's explanation
  pairs inputs from 50 different episodes at step 2 with the actions of episode 0 (kept as written).
- Exp 2 scores are for a single input duplicated, so each posterior sample gives 0 or 1 and the
  per-step std is close to 0.5 whenever the mean is not near 0 or 1, as in the paper.
- Exp 1: the colour concept images are random and unseeded (upstream notebook), so scores vary
  between runs. Several CAV classifiers have accuracy ~0.50 (concepts not separable at
  `classifier.4`). With the patched BTCAV the second concept of a pair often gets a score of
  exactly 0.000 (e.g. most "random" and the LFT second concepts), so only the first concept of
  each pair is informative. The printed CAV accuracy is the one stored by the classifier after
  the last fit. The BaTCAVe notebook forces CPU for the model, but `CustomClassifier.weights()`
  moves to `'cuda'`, so a GPU is still required.
- robomimic 0.3.0 expects `mujoco_py`; a shim module provides the one exception name it uses
  (robosuite 1.4.1 runs on the official mujoco bindings). Rendering uses EGL.
- Trained on the RTX 3080 Laptop (16 GB). GPU memory and RAM use were small (about 0.5 GB GPU and 1-1.5 GB RAM in the checks made during the runs).
  Training schedules are the paper's (500x100 BC steps; 100 AlexNet epochs).
