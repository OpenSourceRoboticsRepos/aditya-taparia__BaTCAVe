"""Experiment 2 (Lift Cube) driver around the repository's "Exp 2/train_explain.py".

The upstream script is copied to a work directory with a few literal fixes and run
with runpy up to the point where it computes BaTCAVe for a single action (the rest
only plots). Fixes:
  * task "can" -> "lift": the bundled observations.jsonl/actions.jsonl are Lift
    roll-outs (object vector of 10 values), so the policy must be trained on Lift
    (the script's own comment: "change 14 to 10 if task is lift");
  * actor input size 23 -> 19 (10 + 3 + 4 + 2) for the re-implemented ActorNetwork;
  * concept tensors and inputs moved to the GPU, where the model is;
  * column "Observation 2" -> "Observations at Step 2" (the name in the jsonl file).
The driver then computes the per-step BaTCAVe scores for all 7 action dimensions
and aggregates them over the action-concept steps.
Env: BATCAVE_OUT, BATCAVE_QUICK=1 (5 epochs, 50 CAV samples, 2 actions, 5 steps).
"""
import json
import os
import runpy
import shutil
import sys
import tempfile

import numpy as np

QUICK = os.environ.get("BATCAVE_QUICK", "0") == "1"
EPOCHS = int(os.environ.get("BATCAVE_EPOCHS", 5 if QUICK else 500))
NSAMP = int(os.environ.get("BATCAVE_NSAMPLES", 50 if QUICK else 500))
NSTEPS = 5 if QUICK else 50
ACTIONS = ["dX", "dY", "dZ", "dRoll", "dPitch", "dYaw", "Gripper"]
TARGETS = [0, 1] if QUICK else list(range(7))
CONCEPTS = ["object", "eef_pos", "eef_quat", "gripper"]


def patched_source(src):
    text = open(src, encoding="utf-8").read()
    reps = [
        ('task = "can"', 'task = "lift"'),
        ("num_epochs=500", f"num_epochs={EPOCHS}"),
        ("obs_input_dims=[14, 3, 4, 2], action_dim=7", "obs_input_dims=[10, 3, 4, 2], action_dim=7, encoder_output_dim=19"),
        ("np.random.rand(n_episode, 14)", "np.random.rand(n_episode, 10)"),
        ("df2[f'Observation {index}']", "df2['Observations at Step 2']"),
        ("n_samples=500", f"n_samples={NSAMP}"),
        ("for k in range(50):", f"for k in range({NSTEPS}):"),
        # the explained model is moved to the GPU: put concepts and inputs there too
        ("return torch.tensor(x, dtype=torch.float32)",
         "return torch.tensor(x, dtype=torch.float32, device=device)"),
        ("torch.from_numpy(concatenated_data)", "torch.from_numpy(concatenated_data).to(device)"),
    ]
    for old, new in reps:
        if old not in text:
            raise SystemExit(f"[exp2] pattern not found: {old}")
        text = text.replace(old, new)
    # stop before the single-action call and the plotting code
    return text[: text.index("\nindx = 1\n")]


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(os.environ.get("BATCAVE_OUT") or tempfile.mkdtemp(), "exp2")
    os.makedirs(out, exist_ok=True)
    src = os.path.join(repo, "Exp 2")
    for name in ("actions.jsonl", "observations.jsonl"):
        shutil.copy(os.path.join(src, name), out)
    shutil.copytree(os.path.join(src, "batcave"), os.path.join(out, "batcave"), dirs_exist_ok=True)
    script = os.path.join(out, "train_explain_lift.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(patched_source(os.path.join(src, "train_explain.py")))
    os.chdir(out)
    sys.path.insert(0, out)
    print(f"[exp2] training BC on lift/ph low_dim for {EPOCHS} epochs x 100 steps, "
          f"then rollout and BaTCAVe ({NSAMP} CAV samples)", flush=True)
    g = runpy.run_path(script, run_name="train_explain_lift")
    rollout = g["rollout_log"]
    print(f"[exp2] rollout: {rollout}", flush=True)

    df = g["df"]
    results = {"rollout": {k: str(v) for k, v in rollout.items()}, "actions": {}}
    for t in TARGETS:
        res = g["get_score_t"](g["df2"], t)  # NSTEPS x 4 concepts x (mean, std, lb, ub)
        arr = np.array(res, dtype=float)
        act = np.array([df.iloc[0].iloc[i][t] for i in range(NSTEPS)])
        results["actions"][ACTIONS[t]] = {"scores": arr.tolist(), "action": act.tolist()}
        print(f"[exp2] action {ACTIONS[t]} done", flush=True)
    with open(os.path.join(out, "batcave_lift.json"), "w") as f:
        json.dump(results, f)
    summarize(results)


def summarize(results):
    print("[exp2] BaTCAVe (mean of per-step means +- mean of per-step stds)")
    print("[exp2]   columns: " + ", ".join(CONCEPTS))
    for mode in ("all steps", "top 75% of action"):
        print(f"[exp2]   -- {mode}")
        for name, d in results["actions"].items():
            arr, act = np.array(d["scores"]), np.array(d["action"])
            mask = np.ones(len(act), bool) if mode == "all steps" else act >= np.percentile(act, 25)
            cells = [f"{arr[mask, c, 0].mean():.2f}+-{arr[mask, c, 1].mean():.2f}" for c in range(4)]
            print(f"[exp2]   {name:8s} " + "  ".join(cells))
    ok = all(np.isfinite(np.array(d["scores"])).all() for d in results["actions"].values())
    print(f"[exp2] RESULT: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
