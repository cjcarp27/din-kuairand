"""Score trained runs on the random-exposure test set (split "random").

  python -m src.eval_random reg_drop50_din_s0 reg_drop50_none_s0 ...

In the standard feed every video was chosen for the user by Kuaishou's recommender. These
videos were inserted at random, so whether one suits the user is not decided in advance.
The result is added to the run's result.json under best["random"].
"""
import json
import sys
from pathlib import Path

from .train import load_run, score

for name in sys.argv[1:]:
    model, data, task_names, tasks = load_run(name, data="1kr")   # 1k plus the random-exposure rows
    res = score(model, data, "random", task_names, tasks)
    f = Path("runs") / name / "result.json"
    out = json.loads(f.read_text())
    out["best"]["random"] = res
    f.write_text(json.dumps(out, indent=2))
    print(f"{name:<22}" + "  ".join(f"{t}: auc {m['auc']:.4f} gauc {m['gauc']:.4f}" for t, m in res.items()),
          flush=True)
    del model, data
