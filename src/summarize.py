"""Mean ± std over seeds for every group of runs named <group>_s<seed>.

  python -m src.summarize v2          # all groups whose name starts with "v2"
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
groups = defaultdict(list)
for f in sorted(Path("runs").glob(f"{prefix}*_s*/result.json")):
    groups[re.sub(r"_s\d+$", "", f.parent.name)].append(json.loads(f.read_text())["best"])

for metric in ["auc", "gauc", "logloss"]:
    print(f"\ntest {metric} (mean ± std over seeds)")
    for name, runs in groups.items():
        cells = [f"{t}: {np.mean(v):.4f} ± {np.std(v):.4f}"
                 for t in runs[0]["test"] for v in [[r["test"][t][metric] for r in runs]]]
        epochs = ",".join(str(r["epoch"]) for r in runs)
        print(f"  {name:<14} n={len(runs)} best_epoch={epochs:<6} " + "  ".join(cells))
