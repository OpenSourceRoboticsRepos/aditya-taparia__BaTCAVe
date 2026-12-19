"""Copy a Jupyter notebook, applying literal text replacements to its code cells.

Usage: python nb_patch.py SRC.ipynb DST.ipynb OLD1 NEW1 [OLD2 NEW2 ...]
Every OLD string must be found at least once, otherwise the script fails.
"""
import json
import sys


def main(argv):
    src, dst, pairs = argv[1], argv[2], argv[3:]
    if len(pairs) % 2:
        raise SystemExit("replacements must come in OLD NEW pairs")
    with open(src, encoding="utf-8") as f:
        nb = json.load(f)
    for old, new in zip(pairs[::2], pairs[1::2]):
        hits = 0
        for cell in nb["cells"]:
            text = "".join(cell["source"])
            if old in text:
                hits += 1
                cell["source"] = text.replace(old, new)
        if not hits:
            raise SystemExit(f"pattern not found in {src}: {old!r}")
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)


if __name__ == "__main__":
    main(sys.argv)
