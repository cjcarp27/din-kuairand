"""Our versions of the figures in the DIN paper (Zhou et al., KDD 2018), from trained runs.

  python -m src.figures                 # all figures -> figures/*.png
  python -m src.figures fig4 fig6       # only some
  python -m src.figures --run reg_drop50_din_s0 --user 123   # another model / user
  python -m src.figures fig6 --fig6-tasks long_view,is_like  # two outcomes side by side
  python -m src.figures fig6actual                           # prediction next to what the user really did
  python -m src.figures fig6actual --user median             # ... for the user with the median agreement
  python -m src.figures fig6users                            # the same candidates scored for 10 users

  fig3  control function of PReLU and Dice
  fig4  train loss / validation loss / validation AUC under each regularisation setup
  fig5  attention weights over one user's history, for three different candidates
  fig6  t-SNE of video embeddings; shape = category, colour = predicted probability
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .train import load_run

OUT = Path("figures")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b8b8b8"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# Top-level category names (data/processed/1k/cat1_names.json holds the Chinese originals).
CAT1 = {1: "unknown", 2: "dance", 3: "music", 4: "games", 5: "beauty", 6: "fashion", 7: "celebrities",
        8: "sports", 9: "good looks", 10: "comedy", 11: "travel", 12: "daily life", 13: "food",
        14: "farming", 15: "education", 16: "art", 17: "health", 18: "pets", 19: "cars",
        20: "relationships", 21: "anime", 22: "culture", 23: "finance", 24: "politics", 25: "astrology",
        26: "parenting", 27: "photography", 28: "tech", 29: "local news", 30: "science & law",
        31: "fitness", 32: "short dramas", 33: "selfies", 34: "other", 35: "military", 36: "home",
        37: "oddities", 38: "books", 39: "film & TV"}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- fig 3
def fig3():
    s = np.linspace(-3, 3, 400)
    mean, std = 0.8, 1.0   # an example batch mean E[s] and standard deviation
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    axes[0].plot(s, (s > 0).astype(float), color=BLUE, lw=2)
    axes[0].set_title("PReLU: hard switch at 0")
    axes[1].plot(s, 1 / (1 + np.exp(-(s - mean) / std)), color=BLUE, lw=2)
    axes[1].axvline(mean, color=MUTED, lw=1, ls=":")
    axes[1].text(mean + 0.1, 0.05, "E[s]", color=MUTED)
    axes[1].set_title("Dice: smooth switch at E[s]")
    for ax in axes:
        ax.set_xlabel("input s")
    axes[0].set_ylabel("p(s)")
    save(fig, "fig3_dice.png")


# ---------------------------------------------------------------- fig 4
SETUPS = [("reg_base", "IDs, frequency filter only", BLUE),
          ("reg_drop50", "IDs + 50% ID dropout", ORANGE),
          ("reg_noid", "no video/music IDs", AQUA)]


def curves(group, model):
    """-> (train x, train loss), (val x, val loss, val mean AUC); each y is (seeds, points)."""
    train, loss, auc = [], [], []
    for d in sorted(Path("runs").glob(f"{group}_{model}_s*")):
        text = Path(f"runs/log_{d.name}.txt").read_text()
        pts = [(int(e) - 1 + int(s) / int(n), float(l))
               for e, s, n, l in re.findall(r"epoch (\d+) step (\d+)/(\d+) loss ([\d.]+)", text)]
        train.append(pts)
        log = json.loads((d / "result.json").read_text())["log"]
        x_val = [r["epoch"] for r in log]
        loss.append([sum(m["logloss"] for m in r["val"].values()) for r in log])
        auc.append([np.mean([m["auc"] for m in r["val"].values()]) for r in log])
    train = np.array(train)
    return (train[0, :, 0], train[:, :, 1]), (x_val, np.array(loss), np.array(auc))


def fig4(model):
    title = {"sum": "BaseModel (sum pooling)", "din": "DIN", "none": "no history"}[model]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for group, label, color in SETUPS:
        (xt, yt), (xv, loss, auc) = curves(group, model)
        for ax, x, y in zip(axes, [xt, xv, xv], [yt, loss, auc]):
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, lw=0)
            ax.plot(x, y.mean(0), color=color, lw=2, marker="o", ms=4, label=label)
    for ax, name in zip(axes, ["Train loss", "Validation loss", "Validation AUC (mean of 4 tasks)"]):
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.axvline(1, color=MUTED, lw=1, ls=":")
        ax.set_xlim(0, 2.05)
    axes[0].set_ylabel("log loss, summed over the 4 tasks")
    fig.suptitle(f"{title} on KuaiRand-1K: line = mean of 3 seeds, band = min to max",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.02))
    save(fig, f"fig4_regularisation_{model}.png")


# ---------------------------------------------------------------- shared by fig 5 and 6
class Scene:
    """One user at one moment (their first test impression), scored against any candidates."""

    def __init__(self, run, user, seed=0):
        self.model, self.data, self.task_names, self.tasks = load_run(run)
        d = self.data
        assert self.model.history == "din", "figures 5 and 6 need a DIN run"
        self.cat1 = d.meta["item_fields"].index("cat1")
        self.rng = np.random.default_rng(seed)

        test = d.rows("test")
        if user is None:   # a user with a long history: 75th percentile of long views in train
            long_view = (d.labels[:, d.meta["labels"].index("long_view")] == 1) & (d.split == 0)
            n = torch.bincount(d.user[long_view].long(), minlength=d.meta["n_users"])
            user = int(n.argsort()[int(0.75 * len(n))])
        self.set_user(user)

    def set_user(self, user):
        d = self.data
        test = d.rows("test")
        self.user = int(user)
        self.row = test[d.user[test] == self.user][:1]   # first test impression of that user
        assert len(self.row), f"user {user} has no test impressions"
        return self

    @torch.no_grad()
    def score(self, items):
        """items (C, F): candidate videos -> dict with
        p (C, tasks) probabilities, w (C, n) attention weights, emb (C, D) candidate embeddings,
        and for the n real history items: hist (n, F), fb (n, labels), gap_s (n,) seconds ago."""
        d = self.data
        b = d.batch(self.row.expand(len(items)), self.tasks)
        b["target"] = items.long()
        logits, w = self.model(b, return_weights=True)
        emb = self.model._embed(self.model.item_embs, b["target"][..., self.model.item_cols])
        m = b["mask"][0]
        hist_rows = d.beh_rows[(d.hist_end[self.row] + d._offsets).clamp(min=0)]
        out = {"p": torch.sigmoid(logits), "w": w[:, m], "emb": emb, "hist": b["hist"][0][m],
               "fb": b["hist_fb"][0][m], "gap_s": (d.time_ms[self.row] - d.time_ms[hist_rows])[m] / 1000}
        return {k: v.cpu().numpy() for k, v in out.items()}

    def sample_videos(self, cats, per_cat):
        """`per_cat` distinct videos with a learned ID embedding from each top-level category."""
        d = self.data
        item = d.item[d.split == 0].cpu().numpy()
        item = item[item[:, 0] > 0]
        _, first = np.unique(item[:, 0], return_index=True)   # one row per video
        item = item[first]
        picks = [self.rng.choice(np.flatnonzero(item[:, self.cat1] == c), per_cat, replace=False) for c in cats]
        return torch.from_numpy(item[np.concatenate(picks)]).to(d.device)


# ---------------------------------------------------------------- fig 5
def span(seconds):
    return f"{seconds / 60:.0f} minutes" if seconds < 7200 else f"{seconds / 3600:.0f} hours" \
        if seconds < 172800 else f"{seconds / 86400:.0f} days"


def fig5(scene, task="long_view"):
    t = scene.task_names.index(task)
    labels = scene.data.meta["labels"]
    hist_cats = scene.score(scene.data.item[scene.row])["hist"][:, scene.cat1]
    top = [int(c) for c in np.bincount(hist_cats).argsort()[::-1] if c > 1][:2]      # most seen
    absent = [c for c in (13, 4, 8, 3, 10) if c not in set(hist_cats.tolist())][:1]  # never seen
    cats = top + absent
    r = scene.score(scene.sample_videos(cats, 1))
    if r["w"].ndim == 3:   # per-task attention: show the weights of the plotted task
        r["w"] = r["w"][..., t]
    liked = r["fb"][:, labels.index("long_view")] == 1
    skipped = r["fb"][:, labels.index("quick_skip")] == 1
    groups = [(liked, BLUE, "long view"), (skipped, ORANGE, "quick skip (under 3 s)"),
              (~liked & ~skipped, GREY, "in between")]
    only_long_views = bool(liked.all())   # old-style history: every item is a long view

    n = len(hist_cats)
    x = np.arange(n)
    fig, axes = plt.subplots(len(cats), 1, figsize=(11, 1.9 * len(cats) + 0.8), sharex=True, sharey=True)
    for ax, c, wi, pi in zip(axes, cats, r["w"], r["p"]):
        same = hist_cats == c
        if only_long_views:
            ax.bar(x[~same], wi[~same], width=0.7, color=GREY, label="other category")
            ax.bar(x[same], wi[same], width=0.7, color=BLUE, label="same category as candidate")
        else:
            for m, color, label in groups:
                ax.bar(x[m], wi[m], width=0.7, color=color, label=f"user's response: {label}")
            ax.plot(x[same], np.maximum(wi[same], 0), ls="", marker="v", ms=5, color=INK,
                    label="same category as candidate", zorder=3, markeredgecolor="white")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"Candidate: a {CAT1[c]} video   (predicted {task.replace('_', ' ')} {pi[t]:.0%}, "
                     f"mean weight {wi.mean():.2f})", fontweight="normal")
        ax.set_ylabel("weight")
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(x, [CAT1[c] for c in hist_cats], rotation=60, ha="right", fontsize=8)
    what = "long-viewed videos" if only_long_views else "impressions"
    axes[-1].set_xlabel(f"user {scene.user}'s last {n} {what}, oldest ({span(r['gap_s'].max())} ago) to most "
                        f"recent ({span(r['gap_s'].min())} ago), labelled by top-level category")
    fig.suptitle("Attention weight on each history item, for three different candidates",
                 x=0.01, ha="left", fontweight="bold", y=0.98)
    axes[-1].set_xlim(-1, n)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=4, bbox_to_anchor=(0.99, 0.965),
               fontsize=9)
    save(fig, "fig5_attention.png")


# ---------------------------------------------------------------- fig 6
ORANGES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "oranges", ["#fde3d3", "#f9b28c", "#f47230", "#c4500f", "#7d3207"])
TASK_LABEL = {"long_view": "long view", "is_like": "like", "complete": "completion", "quick_skip": "quick skip"}


def fig6(scene, tasks=("long_view",), n_cats=9, per_cat=100, cmap="jet"):
    """One panel per task, all on the same t-SNE layout of the same videos."""
    from scipy.stats import spearmanr
    from sklearn.manifold import TSNE
    d = scene.data
    counts = torch.bincount(d.item[d.split == 0][:, scene.cat1].long()).cpu().numpy()
    counts[:2] = 0   # 0/1 = unknown category
    cats = [int(c) for c in counts.argsort()[::-1][:n_cats]]
    r = scene.score(scene.sample_videos(cats, per_cat))
    probs = [r["p"][:, scene.task_names.index(t)] for t in tasks]
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(r["emb"])

    fig, axes = plt.subplots(1, len(tasks), figsize=(1.5 + 7 * len(tasks), 6.5), squeeze=False)
    markers = ["o", "s", "^", "v", "D", "P", "X", "*", "<"]
    # cmap="jet": blue (low) to red (high), as in the paper's Fig. 6. cmap="single": one hue per panel.
    cmaps = [BLUES, ORANGES, BLUES, ORANGES] if cmap == "single" else [cmap] * len(tasks)
    for ax, task, p, cmap in zip(axes[0], tasks, probs, cmaps):
        norm = matplotlib.colors.Normalize(p.min(), p.max())
        for i, (c, m) in enumerate(zip(cats, markers)):
            sl = slice(i * per_cat, (i + 1) * per_cat)
            ax.scatter(xy[sl, 0], xy[sl, 1], c=p[sl], cmap=cmap, norm=norm, marker=m, s=70 if m == "*" else 34,
                       edgecolors="white", linewidths=0.4)
            ax.scatter([], [], marker=m, color=MUTED, s=34, label=CAT1[c])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), ax=ax, pad=0.02, fraction=0.04)
        cb.set_label(f"predicted {TASK_LABEL.get(task, task)} probability for user {scene.user}")
        cb.outline.set_visible(False)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"Predicted {TASK_LABEL.get(task, task)}" if len(tasks) > 1 else
                     f"t-SNE of video embeddings: {per_cat} videos from each of {n_cats} categories")
    axes[0, 0].legend(title="category (shape)", loc="center right", bbox_to_anchor=(0, 0.5), alignment="left")
    if len(tasks) > 1:
        fig.suptitle(f"The same {per_cat * n_cats} videos ({per_cat} from each of {n_cats} categories) in the same "
                     f"t-SNE layout of their embeddings", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        a, b = probs[0], probs[1]
        print(f"user {scene.user}: {tasks[0]} vs {tasks[1]} over {len(a)} videos: "
              f"Spearman {spearmanr(a, b)[0]:.2f}, Pearson {np.corrcoef(a, b)[0, 1]:.2f}")
        cat_of = np.repeat(cats, per_cat)
        for c in cats:
            print(f"  {CAT1[c]:<14}" + "  ".join(f"{t} {p[cat_of == c].mean():.3f}" for t, p in zip(tasks, probs)))
        print("  category means: Spearman "
              f"{spearmanr([a[cat_of == c].mean() for c in cats], [b[cat_of == c].mean() for c in cats])[0]:.2f}")
        top = len(a) // 10
        both = len(set(np.argsort(-a)[:top]) & set(np.argsort(-b)[:top]))
        print(f"  of the top {top} for {tasks[0]}, {both} are also in the top {top} for {tasks[1]}")
    save(fig, "fig6_embeddings.png" if len(tasks) == 1 else f"fig6_embeddings_{'_vs_'.join(tasks)}.png")


# ---------------------------------------------------------------- fig 6 with real engagement
def fig6_actual(scene, task="long_view", n_cats=9, per_cat=100, max_real=600, cmap="jet", name=""):
    """Left: the fig-6 candidates coloured by the prediction made at the start of the test week.
    Right: the videos the user was really shown during the test week (same categories), placed
    in the same t-SNE layout and coloured by what the user did."""
    from scipy.stats import spearmanr
    from sklearn.manifold import TSNE
    d = scene.data
    label = TASK_LABEL.get(task, task)
    cats = top_cats(scene, n_cats)
    cand = scene.sample_videos(cats, per_cat)
    # the user's real test-week impressions in these categories
    rows = d.rows("test")
    rows = rows[d.user[rows] == scene.user]
    rows = rows[torch.isin(d.item[rows][:, scene.cat1].long(), torch.tensor(cats, device=d.device))]
    y_all = d.labels[rows][:, d.meta["labels"].index(task)].cpu().numpy()
    cat_all = d.item[rows][:, scene.cat1].cpu().numpy()
    keep = np.sort(scene.rng.choice(len(rows), min(max_real, len(rows)), replace=False))
    real = d.item[rows[torch.from_numpy(keep).to(d.device)]]

    r = scene.score(torch.cat([cand, real.to(cand.dtype)]))
    n = len(cand)
    p = r["p"][:n, scene.task_names.index(task)]
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(r["emb"])
    cand_cat, real_cat, real_y = np.repeat(cats, per_cat), cat_all[keep], y_all[keep]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    markers = ["o", "s", "^", "v", "D", "P", "X", "*", "<"]
    cm = matplotlib.colormaps[cmap]
    norm = matplotlib.colors.Normalize(p.min(), p.max())
    for c, m in zip(cats, markers):
        size = 70 if m == "*" else 34
        a = cand_cat == c
        axes[0].scatter(xy[:n][a, 0], xy[:n][a, 1], c=p[a], cmap=cm, norm=norm, marker=m, s=size,
                        edgecolors="white", linewidths=0.4)
        axes[0].scatter([], [], marker=m, color=MUTED, s=34, label=CAT1[c])
        b = real_cat == c
        axes[1].scatter(xy[:n][a, 0], xy[:n][a, 1], marker=m, s=size * 0.5, color="#e4e4e4", linewidths=0)
        for val, color, z in ((0, cm(0.12), 2), (1, cm(0.88), 3)):
            k = b & (real_y == val)
            axes[1].scatter(xy[n:][k, 0], xy[n:][k, 1], marker=m, s=size, color=color, edgecolors="white",
                            linewidths=0.4, zorder=z)
        # label each cluster: predicted mean on the left, what really happened on the right
        cx, cy = np.median(xy[:n][a, 0]), np.percentile(xy[:n][a, 1], 97)
        seen = cat_all == c
        axes[0].annotate(f"{CAT1[c]}\npredicted {p[a].mean():.0%}", (cx, cy), xytext=(0, 6),
                         textcoords="offset points", ha="center", fontsize=8.5)
        axes[1].annotate(f"{CAT1[c]}\n{y_all[seen].mean():.0%} of {seen.sum()} shown" if seen.sum() else
                         f"{CAT1[c]}\nnone shown", (cx, cy), xytext=(0, 6), textcoords="offset points",
                         ha="center", fontsize=8.5)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cm), ax=axes[0], pad=0.02, fraction=0.04)
    cb.set_label(f"predicted {label} probability")
    cb.outline.set_visible(False)
    axes[1].scatter([], [], color=cm(0.88), s=40, label=f"shown and was a {label}")
    axes[1].scatter([], [], color=cm(0.12), s=40, label=f"shown, not a {label}")
    axes[1].scatter([], [], color="#e4e4e4", s=30, label="candidates from the left panel")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9)
    axes[0].legend(title="category (shape)", loc="center right", bbox_to_anchor=(0, 0.5), alignment="left")
    for ax, title in zip(axes, [f"Predicted: {per_cat} candidate videos per category, scored for user {scene.user}",
                                f"Actual: videos shown to user {scene.user} in the test week"
                                + (f" (random {len(keep)} of {len(rows)})" if len(keep) < len(rows) else "")]):
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[1].set_xlim(axes[0].get_xlim()), axes[1].set_ylim(axes[0].get_ylim())
    fig.tight_layout()
    pred = [p[cand_cat == c].mean() for c in cats]
    act = [y_all[cat_all == c].mean() if (cat_all == c).any() else np.nan for c in cats]
    ok = ~np.isnan(act)
    print(f"user {scene.user}, {task}: predicted category mean vs actual test-week rate "
          f"(Spearman {spearmanr(np.array(pred)[ok], np.array(act)[ok])[0]:.2f} over {ok.sum()} categories)")
    for c, a, b in zip(cats, pred, act):
        print(f"  {CAT1[c]:<14} predicted {a:.3f}   actual {b:.3f}   shown {(cat_all == c).sum()}")
    save(fig, f"fig6_embeddings_vs_actual_{task}{name}.png")


def top_cats(scene, n_cats):
    """The `n_cats` top-level categories with the most training impressions (unknown excluded)."""
    d = scene.data
    counts = torch.bincount(d.item[d.split == 0][:, scene.cat1].long()).cpu().numpy()
    counts[:2] = 0
    return [int(c) for c in counts.argsort()[::-1][:n_cats]]


def category_agreement(scene, task, cats, cand, per_cat, min_shown=20, min_cats=6):
    """For every user with at least `min_shown` test impressions in at least `min_cats` of `cats`:
    the mean prediction per category over the candidates `cand` (made at the user's first test
    impression) and the user's real test-week rate per category (NaN below `min_shown`), with
    their Spearman rank correlation. -> {user: (rho, predicted (C,), actual (C,), shown (C,))}
    Leaves the scene on the user it started with."""
    from scipy.stats import spearmanr
    d, start = scene.data, scene.user
    t, k = d.meta["labels"].index(task), scene.task_names.index(task)
    rows = d.rows("test")
    user, cat = d.user[rows].cpu().numpy(), d.item[rows][:, scene.cat1].cpu().numpy()
    y = d.labels[rows][:, t].cpu().numpy()
    n_users = d.meta["n_users"]
    shown = np.stack([np.bincount(user[cat == c], minlength=n_users) for c in cats], 1)
    pos = np.stack([np.bincount(user[(cat == c) & (y == 1)], minlength=n_users) for c in cats], 1)
    out = {}
    for u in np.flatnonzero((shown >= min_shown).sum(1) >= min_cats):
        ok = shown[u] >= min_shown
        act = np.where(ok, pos[u] / np.maximum(shown[u], 1), np.nan)
        pred = scene.set_user(u).score(cand)["p"][:, k].reshape(len(cats), per_cat).mean(1)
        rho = spearmanr(pred[ok], act[ok])[0]
        if not np.isnan(rho):
            out[int(u)] = (float(rho), pred, act, shown[u])
    scene.set_user(start)
    return out


def median_user(scene, task="long_view", n_cats=9, per_cat=100):
    """The user whose predicted-vs-actual category agreement is the median over all eligible users."""
    cats = top_cats(scene, n_cats)
    agree = category_agreement(scene, task, cats, scene.sample_videos(cats, per_cat), per_cat)
    scene.rng = np.random.default_rng(0)   # so the figure draws the same candidates
    users = sorted(agree, key=lambda u: agree[u][0])
    rho = np.array([agree[u][0] for u in users])
    print(f"{len(users)} users, {task}: predicted vs actual category rate, Spearman median {np.median(rho):.2f}, "
          f"quartiles {np.percentile(rho, 25):.2f} / {np.percentile(rho, 75):.2f}, positive for {(rho > 0).mean():.0%}")
    return users[len(users) // 2]


def fig6_users(scene, task="long_view", n_users=10, n_cats=9, per_cat=100, cmap="jet"):
    """The same candidates in the same t-SNE layout, scored for `n_users` different users.
    The layout cannot change (item embeddings do not depend on the user); the colours do.
    Users are evenly spaced along the ranking by predicted-vs-actual agreement (worst to best)."""
    from sklearn.manifold import TSNE
    label = TASK_LABEL.get(task, task)
    cats = top_cats(scene, n_cats)
    cand = scene.sample_videos(cats, per_cat)
    agree = category_agreement(scene, task, cats, cand, per_cat)
    ranked = sorted(agree, key=lambda u: agree[u][0])
    picks = [ranked[int(round(q * (len(ranked) - 1)))] for q in (np.arange(n_users) + 0.5) / n_users]
    k = scene.task_names.index(task)
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(scene.score(cand)["emb"])
    cand_cat = np.repeat(cats, per_cat)
    markers = ["o", "s", "^", "v", "D", "P", "X", "*", "<"]
    cm = matplotlib.colormaps[cmap]

    cols = (n_users + 1) // 2
    fig, axes = plt.subplots(2, cols, figsize=(4.3 * cols, 9.6))
    start = scene.user
    print(f"{len(ranked)} eligible users; {task}, predicted % / actual % per category")
    print("  user   rho  " + " ".join(f"{CAT1[c][:9]:>9}" for c in cats))
    for ax, u in zip(axes.flat, picks):
        rho, pred, act, shown = agree[u]
        p = scene.set_user(u).score(cand)["p"][:, k]
        norm = matplotlib.colors.Normalize(p.min(), p.max())
        for i, (c, m) in enumerate(zip(cats, markers)):
            a = cand_cat == c
            ax.scatter(xy[a, 0], xy[a, 1], c=p[a], cmap=cm, norm=norm, marker=m, s=34 if m == "*" else 15,
                       edgecolors="white", linewidths=0.25)
            real = "–" if np.isnan(act[i]) else f"{act[i]:.0%}"
            below = CAT1[c] == "selfies"   # its cluster is spread out; a label on top would hit its neighbour
            ax.annotate(f"{CAT1[c]}\n{pred[i]:.0%} / {real}",
                        (np.median(xy[a, 0]), np.percentile(xy[a, 1], 3 if below else 97)),
                        xytext=(0, -3 if below else 3), textcoords="offset points", ha="center",
                        va="top" if below else "bottom", fontsize=7, linespacing=0.95)
        ax.set_title(f"User {u}: agreement {rho:.2f}\ncolour scale {p.min():.0%} to {p.max():.0%}", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False), ax.margins(0.09)
        for sp in ax.spines.values():
            sp.set_visible(False)
        print(f"  {u:>4} {rho:5.2f}  " + " ".join(
            f"{pred[i] * 100:4.0f}/{'  –' if np.isnan(act[i]) else f'{act[i] * 100:3.0f}'} " for i in range(len(cats))))
    for ax in axes.flat[len(picks):]:
        ax.set_visible(False)
    scene.set_user(start)
    fig.suptitle(f"The same {len(cand)} candidate videos, scored for {len(picks)} users: predicted {label} probability\n"
                 f"Under each category: mean prediction / the user's real rate in the test week. "
                 f"Agreement = rank correlation between the two.", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    cax = fig.add_axes([0.36, 0.022, 0.28, 0.014])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 1), cm), cax=cax,
                      orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["lowest for this user", "highest for this user"])
    cb.outline.set_visible(False)
    save(fig, f"fig6_embeddings_{len(picks)}_users_{task}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", default=["fig3", "fig4", "fig5", "fig6"])
    ap.add_argument("--run", default="fb_all_din_s0", help="trained DIN run for fig5 and fig6")
    ap.add_argument("--user", default=None, help='user index, or "median": the user with the median '
                    "predicted-vs-actual category agreement (default: a user with a long history)")
    ap.add_argument("--fig6-tasks", default="long_view", help="comma list: one panel per task, same layout")
    ap.add_argument("--fig6-cmap", default="jet", help='colour scale: "jet" (as in the paper) or "single"')
    ap.add_argument("--fig4-model", default="sum", choices=["sum", "din", "none"])
    args = ap.parse_args()
    if "fig3" in args.figs:
        fig3()
    if "fig4" in args.figs:
        fig4(args.fig4_model)
    if {"fig5", "fig6", "fig6actual", "fig6users"} & set(args.figs):
        task = args.fig6_tasks.split(",")[0]
        scene = Scene(args.run, None if args.user in (None, "median") else int(args.user))
        if "fig6users" in args.figs:
            fig6_users(scene, task, cmap=args.fig6_cmap)
            scene.rng = np.random.default_rng(0)
        name = ""
        if args.user == "median":
            scene.set_user(median_user(scene, task))
            name = "_median_user"
        if "fig5" in args.figs:
            fig5(scene)
        if "fig6actual" in args.figs:
            fig6_actual(scene, task, cmap=args.fig6_cmap, name=name)
        if "fig6" in args.figs:
            fig6(scene, args.fig6_tasks.split(","), cmap=args.fig6_cmap)


if __name__ == "__main__":
    main()
