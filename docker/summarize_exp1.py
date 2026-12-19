"""Print the BaTCAVe scores written by Exp 1's batcave notebook (results/*.json)."""
import glob
import json
import os
import sys


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not files:
        raise SystemExit("[exp1] RESULT: FAIL (no results json)")
    for fn in files:
        data = json.load(open(fn))
        print(f"[exp1] {os.path.basename(fn)}  (target = blocked, layer classifier.4)")
        print(f"[exp1]   {'concept pair':28s} {'concept':12s} mean   std    IQR          CAV acc")
        for v in data.values():
            pair = " vs ".join(v["concepts"])
            for c, m, s, lo, hi in zip(v["concepts"], v["tcav_avg"], v["tcav_std"],
                                       v["tcav_lower_bound"], v["tcav_upper_bound"]):
                print(f"[exp1]   {pair:28s} {c:12s} {m:.3f}  {s:.3f}  [{lo:.2f},{hi:.2f}]  "
                      f"{v['tcav_classifier_accuracy']:.2f}")
    print("[exp1] RESULT: PASS")


if __name__ == "__main__":
    main(sys.argv[1])
