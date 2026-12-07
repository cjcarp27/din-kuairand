"""Train DIN (or an ablation) on KuaiRand-1K.

  python -m src.train                    # DIN
  python -m src.train --history sum      # BaseModel: sum-pooled history
  python -m src.train --history none     # no behaviour history
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Impressions
from .metrics import evaluate
from .model import DIN


@torch.no_grad()
def predict(model, data, rows, tasks, batch_size=16384):
    model.eval()
    probs = [torch.sigmoid(model(data.batch(r, tasks))) for r in rows.split(batch_size)]
    return torch.cat(probs).cpu().numpy()


def score(model, data, split, task_names, tasks):
    rows = data.rows(split)
    p = predict(model, data, rows, tasks)
    y = data.labels[rows][:, tasks].cpu().numpy()
    return evaluate(y, p, data.user[rows].cpu().numpy(), task_names)


def load_run(name, data=None):
    """Rebuild a trained run -> (model in eval mode, data, task names, task columns).
    `data` overrides the dataset folder (same vocabularies, e.g. one with extra rows)."""
    cfg = json.loads((Path("runs") / name / "result.json").read_text())["args"]
    d = Impressions(path=f"data/processed/{data or cfg['data']}", history_label=cfg["history_label"],
                    max_len=cfg["max_len"], device="cuda" if torch.cuda.is_available() else "cpu",
                    user_rates=cfg.get("user_rates", False), min_gap_s=cfg.get("min_gap_s", 0))
    task_names = cfg["tasks"].split(",")
    tasks = [d.meta["labels"].index(t) for t in task_names]
    fields = cfg["item_fields"].split(",") if cfg.get("item_fields") else None
    model = DIN(d.meta, len(tasks), history=cfg["history"], softmax=cfg["softmax"], use_user=not cfg["no_user"],
                item_fields=fields, rich_history=cfg.get("rich_history", False),
                user_rates=cfg.get("user_rates", False),
                task_attention=cfg.get("task_attention", False), emb_scale=cfg.get("emb_scale", 1.0),
                hidden=tuple(int(h) for h in cfg.get("hidden", "200,80").split(","))).to(d.device)
    model.load_state_dict(torch.load(Path("runs") / name / "model.pt", map_location=d.device))
    return model.eval(), d, task_names, tasks


def drop_ids(b, cols, p):
    """ID dropout: during training, turn each video/author/music ID into "unknown" with
    probability p (candidate and history alike). At test time most IDs are unknown anyway,
    so the model should not learn to depend on them."""
    for name in ("target", "hist"):
        x = b[name]
        x[..., cols] = x[..., cols].masked_fill(torch.rand(x[..., cols].shape, device=x.device) < p, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="1k", help="dataset under data/processed/")
    ap.add_argument("--history", default="din", choices=["din", "sum", "none"])
    ap.add_argument("--softmax", action="store_true", help="normalise attention weights")
    ap.add_argument("--no-user", action="store_true", help="drop user id and profile features")
    ap.add_argument("--item-fields", default=None, help="comma list, e.g. video,author,tag,dur (default: all)")
    ap.add_argument("--sparse", action="store_true", help="sparse embedding updates (SparseAdam)")
    ap.add_argument("--tasks", default="quick_skip,complete,long_view,is_like")
    ap.add_argument("--history-label", default="long_view",
                    help='which feedback makes a history item ("all" = every earlier impression)')
    ap.add_argument("--rich-history", action="store_true",
                    help="history items also carry the user's feedback and how long ago they were shown")
    ap.add_argument("--max-len", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--emb-scale", type=float, default=1.0, help="multiply every embedding width by this")
    ap.add_argument("--hidden", default="200,80", help="sizes of the fully connected layers")
    ap.add_argument("--task-attention", action="store_true",
                    help="one set of attention weights per task instead of one shared set")
    ap.add_argument("--user-rates", action="store_true",
                    help="dense input: the user's running rate of every label over earlier impressions")
    ap.add_argument("--min-gap-s", type=float, default=0,
                    help="hide history items shown less than this many seconds before the candidate")
    ap.add_argument("--id-dropout", type=float, default=0.0, help="chance of hiding each ID in training")
    ap.add_argument("--evals-per-epoch", type=int, default=1, help="validation checks per epoch")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Impressions(path=f"data/processed/{args.data}", device=device, history_label=args.history_label,
                       max_len=args.max_len, user_rates=args.user_rates, min_gap_s=args.min_gap_s)
    task_names = args.tasks.split(",")
    tasks = [data.meta["labels"].index(t) for t in task_names]

    model = DIN(data.meta, len(tasks), history=args.history, softmax=args.softmax,
                use_user=not args.no_user, sparse=args.sparse, rich_history=args.rich_history,
                user_rates=args.user_rates, task_attention=args.task_attention,
                emb_scale=args.emb_scale, hidden=tuple(int(h) for h in args.hidden.split(",")),
                item_fields=args.item_fields.split(",") if args.item_fields else None).to(device)
    if args.sparse:  # embedding tables get the sparse variant of Adam (only rows in the batch move)
        emb_params = [p for m in model.modules() if isinstance(m, torch.nn.Embedding) for p in m.parameters()]
        emb_ids = {id(p) for p in emb_params}
        opts = [torch.optim.SparseAdam(emb_params, lr=args.lr),
                torch.optim.Adam([p for p in model.parameters() if id(p) not in emb_ids], lr=args.lr)]
    else:
        opts = [torch.optim.Adam(model.parameters(), lr=args.lr)]
    train_rows = data.rows("train")
    print(f"{args.history=} params={sum(p.numel() for p in model.parameters()):,} "
          f"train={len(train_rows):,} device={device}")

    name = args.name or f"{args.history}{'_softmax' if args.softmax else ''}_s{args.seed}"
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    id_cols = [data.meta["item_fields"].index(f) for f in ("video", "author", "music")]
    steps = len(train_rows) // args.batch_size + 1
    eval_at = {round(steps * k / args.evals_per_epoch) for k in range(1, args.evals_per_epoch + 1)}
    best, log = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        perm = train_rows[torch.randperm(len(train_rows), device=device)]
        for step, rows in enumerate(perm.split(args.batch_size), 1):
            b = data.batch(rows, tasks)
            if args.id_dropout > 0:
                drop_ids(b, id_cols, args.id_dropout)
            # mean over examples, summed over tasks
            loss = F.binary_cross_entropy_with_logits(model(b), b["y"], reduction="none").mean(0).sum()
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            for opt in opts:
                opt.step()
            running += loss.item()
            if step % args.log_every == 0:
                print(f"  epoch {epoch} step {step}/{steps} "
                      f"loss {running / args.log_every:.4f} ({time.time() - t0:.0f}s)", flush=True)
                running = 0.0
            if step in eval_at:
                progress = round(epoch - 1 + step / steps, 2)   # epochs of training seen so far
                val = score(model, data, "val", task_names, tasks)
                model.train()
                mean_auc = sum(m["auc"] for m in val.values()) / len(val)
                print(f"epoch {progress} ({time.time() - t0:.0f}s) val mean AUC {mean_auc:.4f}  "
                      + "  ".join(f"{t}: auc {m['auc']:.4f} gauc {m['gauc']:.4f}" for t, m in val.items()),
                      flush=True)
                log.append({"epoch": progress, "val": val})
                if best is None or mean_auc > best["val_mean_auc"]:   # early stopping on validation
                    best = {"epoch": progress, "val_mean_auc": mean_auc, "val": val}
                    torch.save(model.state_dict(), out / "model.pt")

    model.load_state_dict(torch.load(out / "model.pt"))
    best["test"] = score(model, data, "test", task_names, tasks)
    print(f"best epoch {best['epoch']}  test: "
          + "  ".join(f"{t}: auc {m['auc']:.4f} gauc {m['gauc']:.4f} ll {m['logloss']:.4f}"
                      for t, m in best["test"].items()))
    if len(data.rows("random")):   # second test set: randomly exposed videos
        best["random"] = score(model, data, "random", task_names, tasks)
        print("random exposure: " + "  ".join(f"{t}: auc {m['auc']:.4f} gauc {m['gauc']:.4f}"
                                              for t, m in best["random"].items()))
    (out / "result.json").write_text(json.dumps({"args": vars(args), "best": best, "log": log}, indent=2))


if __name__ == "__main__":
    main()
