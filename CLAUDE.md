# CLAUDE.md

## What this is

Code for "BaTCAVe: Trustworthy Explanations for Robot Behaviors" (IROS 2025). BaTCAVe is a
Bayesian version of TCAV (Testing with Concept Activation Vectors): the linear CAV classifier
is replaced by a variational Bayesian logistic regression (`batcave/BayesianLogistic.py`,
`VBLogisticRegression`), and the TCAV score is computed for many CAVs sampled from its
posterior, giving a concept-importance score with uncertainty (mean, std, IQR).

## Layout

- `utils/tcav.py`, `utils/__init__.py`: patched copies of captum 0.7.0's
  `captum/concept/_core/tcav.py` and `captum/concept/__init__.py`. They add `train_bcav` and
  the `BTCAV` interpreter (`n_samples` posterior CAV samples; `interpret()` returns one
  score dict per sample). They must overwrite the installed captum files (done in the Dockerfile).
  `CustomClassifier.weights()` in the experiments moves tensors to `'cuda'`: a GPU is required.
- `Exp 1/`: JetBot obstacle avoidance. `dataset/{orange,general} blocked unblocked/{train,test}`
  (175/75 images per class), `concepts/distance {30,45,60}` (100 images each).
  `generate color concepts.ipynb` makes light/dark/orange/random concept images,
  `finetuning.ipynb` fine-tunes ImageNet AlexNet (2 outputs, SGD 1e-3, 100 epochs),
  `batcave.ipynb` computes BaTCAVe at layer `classifier.4` for target "blocked" (class 0)
  over 9 concept pairs, writes `results/full finetuned.json`.
- `Exp 2/train_explain.py`: robomimic BC (MLP 1024x1024) on robomimic low_dim data, a
  robosuite rollout, then BaTCAVe on the `decoder` layer of a re-implemented actor for 4
  state concepts (object, eef_pos, eef_quat, gripper; other dims padded with random values).
  `observations.jsonl`/`actions.jsonl` are 100 Lift roll-outs (object vector of 10 values),
  although the script downloads the "can" dataset; see the Docker section.
- `Exp 3/`: vision-language BC policy on Lift; imports modules (`control_utils`, `recorder`,
  `collect_data_lift_panda`, `models.film_model_dense_waypoints`) and a checkpoint
  (`40000.pth`) that are not in the repository. Not runnable.
- `Exp 4/`: Donkey car PPO policy; `model.py` (`PolicyModel`), the trained policy
  (`ppo_donkeycar_115000_steps/policy.pth`) and roll-out `.npy` files are not in the
  repository, paths are placeholders (`/Users/...`). Not runnable.

## Docker (replication)

- `Dockerfile`: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` + captum 0.7.0 (patched with
  `utils/`), robomimic 0.3.0, robosuite 1.4.1, mujoco 2.3.7 (EGL rendering), numpy 1.26.
  ImageNet AlexNet weights are cached in the image.
- `docker/run_exp2.sh` -> `docker/exp2_lift.py` (default CMD): copies `Exp 2` to
  `$BATCAVE_OUT/exp2`, patches `train_explain.py` (task can->lift, obs dims 14->10, jsonl
  column name, optional epochs/samples), runs it with runpy up to the single-action call,
  then computes per-step BaTCAVe for all 7 actions (50 steps x 4 concepts) and prints a
  table comparable to the paper's Table I (Lift Cube).
- `docker/run_exp1.sh`: copies `Exp 1` to `$BATCAVE_OUT/exp1`, runs the three notebooks with
  `jupyter nbconvert --execute` (patched copies made by `docker/nb_patch.py`) for full and
  last-layer fine-tuning, and prints the scores with `docker/summarize_exp1.py`.
- `docker/run_demo.sh`: both; `BATCAVE_QUICK=1` gives a ~5 min smoke test.

```bash
docker build -t osrr/aditya-taparia__batcave:demo .
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/results:/results" \
    osrr/aditya-taparia__batcave:demo                       # Exp 2 (Lift), ~15-20 min
docker run --rm --gpus all -v "$PWD/results:/results" \
    osrr/aditya-taparia__batcave:demo bash docker/run_exp1.sh  # Exp 1
```
