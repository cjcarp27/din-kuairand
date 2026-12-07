"""Gradient-boosted trees (LightGBM) as a non-deep baseline: one model per task.

  python -m src.baseline                  # "flat": the inputs of the no-history network
  python -m src.baseline --features hist  # + hand-made summaries of the user's past

Same time split, tasks and metrics as src.train. Results go to runs/lgbm_<features>_s<seed>/,
so `python -m src.summarize lgbm` prints them next to the networks.

Features
  flat  candidate fields, tab, hour, user id, user profile. Video, author and music IDs
        have far too many values to split on, so each is replaced by how often it occurs
        in the training window (0 = "unknown", i.e. fewer than MIN_COUNT times).
  hist  flat, plus what a tree cannot work out from a raw sequence:
        - the user's rate of each task over all their earlier impressions
        - the share of their last 50 history items with the candidate's author / category
          (a fixed, hand-written version of what DIN's attention is meant to learn)
        Like the networks' history, these only use rows with a strictly earlier time.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from .data import Impressions
from .data import past_rates as data_past_rates
from .metrics import evaluate

COUNTED = ["video", "author", "music"]                    # replaced by their train frequency
NUMERIC = ["dur", "age"]                                  # ordered buckets
MATCHED = ["author", "cat1", "cat2", "cat3"]              # history items equal to the candidate on this field


def past_rates(d, tasks):
    """(n, tasks + 1): each user's positive rate per task over strictly earlier rows (NaN when
    there are none), and the log of how many such rows there are. Random-exposure rows are not counted."""
    return data_past_rates(d.key, d.user, d.labels[:, tasks], d.split != 3).cpu().numpy()


@torch.no_grad()
def history_match(d, fields, chunk=200_000):
    """(n, fields + 1): share of the history items that equal the candidate on each field
    (unknown values never match), and the history length."""
    cols = [d.meta["item_fields"].index(f) for f in fields]
    out = []
    for rows in torch.arange(len(d.key), device=d.device).split(chunk):
        b = d.batch(rows, [0])
        t, h, m = b["target"][:, cols], b["hist"][:, :, cols], b["mask"]
        n = m.sum(1, keepdim=True)
        same = ((h == t[:, None]) & (t[:, None] > 0) & m[:, :, None]).sum(1)
        out.append(torch.cat([same / n.clamp(min=1), n], dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def build_features(d, tasks, task_names, features):
    """-> X (n, F) float32, column names, names of the categorical columns."""
    meta = d.meta
    item, train = d.item.cpu().numpy(), (d.split == 0).cpu().numpy()
    cols, names, cat = [], [], []
    for i, f in enumerate(meta["item_fields"]):
        x = item[:, i]
        if f in COUNTED:
            count = np.bincount(x[train], minlength=meta["item_cards"][i])
            count[0] = 0
            x, f = np.log1p(count[x]), f + "_train_count"
        elif f not in NUMERIC:
            cat.append(f)
        cols.append(x), names.append(f)
    ctx = d.ctx.cpu().numpy()
    cols += [ctx[:, 0], ctx[:, 1]]
    names += ["tab", "hour"]
    user = d.user.cpu().numpy()
    cols.append(user), names.append("user_id")
    profile = d.user_feats.cpu().numpy()[user]
    cols += list(profile.T)
    names += meta["user_fields"]
    cat += ["tab", "user_id"] + meta["user_fields"]
    if features == "hist":
        cols += list(past_rates(d, tasks).T)
        names += [f"past_rate_{t}" for t in task_names] + ["log_past_impressions"]
        cols += list(history_match(d, MATCHED).T)
        names += [f"hist_same_{f}" for f in MATCHED] + ["hist_len"]
    return np.column_stack(cols).astype(np.float32), names, cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="1k")
    ap.add_argument("--features", default="flat", choices=["flat", "hist"])
    ap.add_argument("--tasks", default="quick_skip,complete,long_view,is_like")
    ap.add_argument("--history-label", default="long_view")
    ap.add_argument("--max-len", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=2000, help="upper limit; early stopping on validation")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--leaves", type=int, default=255)
    ap.add_argument("--min-leaf", type=int, default=200, help="minimum rows per leaf")
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. for a parameter search")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = Impressions(f"data/processed/{args.data}", history_label=args.history_label, max_len=args.max_len)
    task_names = args.tasks.split(",")
    tasks = [d.meta["labels"].index(t) for t in task_names]
    X, names, cat = build_features(d, tasks, task_names, args.features)
    y = d.labels[:, tasks].cpu().numpy()
    user = d.user.cpu().numpy()
    rows = {s: d.rows(s).cpu().numpy() for s in ("train", "val", "test", "random")}
    held_out = ["val", "test"] + (["random"] if len(rows["random"]) else [])
    del d
    torch.cuda.empty_cache()
    print(f"{args.features=} features={len(names)} train={len(rows['train']):,}", flush=True)

    params = {"objective": "binary", "learning_rate": args.lr, "num_leaves": args.leaves,
              "min_data_in_leaf": args.min_leaf, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "cat_smooth": 50, "max_bin": 255, "seed": args.seed, "verbose": -1}
    # All tasks share the binned feature matrix; only the label changes.
    train = lgb.Dataset(X[rows["train"]], feature_name=names, categorical_feature=cat, free_raw_data=False)
    val = lgb.Dataset(X[rows["val"]], reference=train, free_raw_data=False)
    pred = {s: np.zeros((len(rows[s]), len(tasks)), dtype=np.float32) for s in held_out}
    trees, gain = {}, {}
    for i, t in enumerate(task_names):
        t0 = time.time()
        train.set_label(y[rows["train"], i])
        val.set_label(y[rows["val"], i])
        model = lgb.train(params, train, args.rounds, valid_sets=[val], valid_names=["val"],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        for s in pred:
            pred[s][:, i] = model.predict(X[rows[s]], num_iteration=model.best_iteration)
        trees[t] = model.best_iteration
        g = model.feature_importance("gain")
        gain[t] = {names[j]: round(float(g[j] / g.sum()), 4) for j in np.argsort(-g)[:10]}
        print(f"{t}: {trees[t]} trees ({time.time() - t0:.0f}s)  top features by gain: "
              + ", ".join(f"{k} {v:.0%}" for k, v in list(gain[t].items())[:5]), flush=True)

    best = {s: evaluate(y[rows[s]], pred[s], user[rows[s]], task_names) for s in held_out}
    best |= {"epoch": 0, "val_mean_auc": float(np.mean([m["auc"] for m in best["val"].values()])),
             "trees": trees, "top_features": gain}
    for s in held_out:
        print(f"{s}: " + "  ".join(f"{t}: auc {m['auc']:.4f} gauc {m['gauc']:.4f} ll {m['logloss']:.4f}"
                                   for t, m in best[s].items()))
    out = Path("runs") / f"lgbm_{args.features}{args.tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"args": vars(args), "best": best}, indent=2))


if __name__ == "__main__":
    main()
