#!/usr/bin/env bash
# Experiment 1 (JetBot "avoid obstacle"): run the repository's three notebooks in a
# writable copy of "Exp 1": generate colour concepts, fine-tune AlexNet on the
# "orange blocked unblocked" images (100 epochs, full fine-tuning = FFT and last-layer
# fine-tuning = LFT), then compute BaTCAVe scores for 9 concept pairs.
# Env: BATCAVE_OUT (output dir), BATCAVE_QUICK=1 (2 epochs, 50 CAV samples, 3 pairs).
set -euo pipefail
D="$(dirname "$(readlink -f "$0")")"
SRC="$D/../Exp 1"
OUT="${BATCAVE_OUT:-$(mktemp -d)}/exp1"
mkdir -p "$OUT"
cp -r "$SRC/." "$OUT/"
cd "$OUT"
P="python $D/nb_patch.py"
EPOCHS=100; NSAMP=1000
if [ "${BATCAVE_QUICK:-0}" = "1" ]; then EPOCHS=2; NSAMP=50; fi
RUN="jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace"

echo "[exp1] generating colour concepts"
cp "generate color concepts.ipynb" gen.ipynb
$RUN gen.ipynb

for mode in full last; do
  if [ "$mode" = full ]; then FREEZE="# set_parameter_requires_grad(model, True)"; else FREEZE="set_parameter_requires_grad(model, True)"; fi
  echo "[exp1] fine-tuning AlexNet ($mode layer(s)), $EPOCHS epochs"
  # Only the final checkpoint is saved (the notebook saves 21 x 228 MB files).
  $P finetuning.ipynb "ft_$mode.ipynb" \
     "# set_parameter_requires_grad(model, True)" "$FREEZE" \
     "models/full finetuned models" "models/$mode finetuned models" \
     "num_epochs=100" "num_epochs=$EPOCHS" \
     "save_epochs=[2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]" "save_epochs=[$EPOCHS]"
  $RUN "ft_$mode.ipynb"
  python - "ft_$mode.ipynb" <<'PY'
import json, sys
nb = json.load(open(sys.argv[1]))
for c in nb["cells"]:
    for o in c.get("outputs", []):
        t = "".join(o.get("text", ""))
        for line in t.splitlines():
            if line.startswith(("Best", "Epoch 1/", "Test Loss")) or "Trainable" in line:
                print("[exp1]  ", line)
PY
  echo "[exp1] BaTCAVe for the $mode-fine-tuned model ($NSAMP CAV samples)"
  EXTRA=()
  if [ "${BATCAVE_QUICK:-0}" = "1" ]; then
    EXTRA=("for i, exp_set in enumerate(experimental_set_rand):" "for i, exp_set in enumerate(experimental_set_rand[:3]):")
  fi
  $P batcave.ipynb "bt_$mode.ipynb" \
     "models/full finetuned models/alexnet_finetuned_100_epochs.pth" "models/$mode finetuned models/alexnet_finetuned_${EPOCHS}_epochs.pth" \
     "results/full finetuned.json" "results/$mode finetuned.json" \
     "n_samples=1000" "n_samples=$NSAMP" "${EXTRA[@]}"
  $RUN "bt_$mode.ipynb"
done
python "$D/summarize_exp1.py" "$OUT/results"
