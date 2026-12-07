"""Figures that explain the method, one per part, plus the results chart.

  python -m src.method_figures            # all -> figures/method*.png, figures/results*.png
  python -m src.method_figures split model

  split     the data and the time-based split (real daily counts)
  example   how one training example is built: candidate + history, old and new
  model     the network, and what differs between DIN / sum pooling / no history
  metrics   what AUC measures, on the real test predictions, and calibration
  results   every model on 1K and 27K
  table     the main comparison as a typeset table (PNG and PDF), not part of the default set
  search    validation score against each searched setting (not part of the default set)
  search_table   the same as a typeset table (PNG and PDF)
  ladder    what each change to the history is worth (not part of the default set)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .figures import AQUA, BLUE, GREY, INK, MUTED, ORANGE, TASK_LABEL, save

PALE = "#f3f3f3"
TASKS = ["quick_skip", "complete", "long_view", "is_like"]


def box(ax, x, y, w, h, text, fc=PALE, ec=MUTED, color=INK, size=9, weight="normal", lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight)


def arrow(ax, a, b, color=MUTED, style="-|>", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim), ax.set_ylim(*ylim)
    ax.axis("off")


# ---------------------------------------------------------------- 1. data and split
def split():
    z = np.load("data/processed/1kr/impressions.npz")
    day = (z["time_ms"] // 1000 + 8 * 3600) // 86400 - 19090   # Beijing calendar day, 0 = 8 April 2022
    day = day.clip(0, 30)   # a few rows are logged minutes before/after the day of their `date` column
    sp = z["split"]
    names = ["train", "validation", "test"]
    spans = ["8 to 28 Apr", "29 Apr to 1 May", "2 to 8 May"]
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    bottom = np.zeros(31)
    for i, (name, color, span) in enumerate(zip(names, colors, spans)):
        n = np.bincount(day[sp == i], minlength=31) / 1e3
        ax.bar(np.arange(31), n, bottom=bottom, width=0.8, color=color,
               label=f"{name}: {(sp == i).sum() / 1e6:.1f}M impressions")
        bottom += n
        main = np.flatnonzero(n > 50)
        ax.text(main.mean(), 1.02, f"{name}\n{span}", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=9, color=INK)
    ticks = np.arange(0, day.max() + 1, 3)
    ax.set_xticks(ticks, [f"{8 + t} Apr" if t < 23 else f"{t - 22} May" for t in ticks])
    ax.set_ylabel("impressions per day (thousands)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.12))
    ax.set_title("KuaiRand-1K: 1,000 users, 11.7M impressions, split by time", pad=34)
    save(fig, "method1_split.png")


# ---------------------------------------------------------------- 2. one example
def example():
    # one user's recent impressions: L = long view, S = quick skip, M = in between
    seq = list("LSSMLSLLSMSL")
    color = {"L": BLUE, "S": ORANGE, "M": GREY}
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6))
    rows = [("Original history (as in the paper): only the videos the user watched for long",
             lambda r: r == "L", "each item = the video's 11 fields"),
            ("Feedback-aware history (ours): every earlier impression",
             lambda r: True, "each item = the video's 11 fields + what the user did + how long ago")]
    for ax, (title, keep, what) in zip(axes, rows):
        blank(ax, (-0.3, 18.2), (-1.5, 2.3))
        ax.set_title(title, fontsize=10.5)
        for i, r in enumerate(seq):
            used = keep(r)
            box(ax, i, 0, 0.8, 0.8, "", fc=color[r] if used else "white", ec=color[r], lw=1.5)
            if used:
                ax.plot([i + 0.4], [-0.25], marker="^", ms=5, color=INK)
        ax.text(len(seq) / 2 - 0.1, -0.95, f"history: the most recent 50 of the marked items   ({what})",
                ha="center", fontsize=9, color=INK)
        # two videos fetched in the same feed request as the candidate
        for j in (12.3, 13.3):
            box(ax, j, 0, 0.8, 0.8, "", fc="white", ec=GREY, lw=1.2)
            ax.plot([j + 0.15, j + 0.65], [0.15, 0.65], color=GREY, lw=1.2)
        ax.text(13.2, 1.05, "same feed request as the\ncandidate: never used", ha="center", va="bottom",
                fontsize=8.5, color=MUTED)
        box(ax, 15.6, -0.1, 1.0, 1.0, "?", fc="white", ec=INK, lw=2, size=14, weight="bold")
        ax.text(16.1, 1.05, "candidate video", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(16.1, -0.45, "predict: quick skip,\ncomplete, long view, like", ha="center", va="top", fontsize=8.5)
        arrow(ax, (-0.2, 1.55), (11.4, 1.55))
        ax.text(0, 1.7, "one user's earlier impressions, oldest first", fontsize=8.5, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=color[k], ec=color[k]) for k in "LSM"]
    fig.legend(handles, ["user's response: long view (18 s or more)", "quick skip (under 3 s)", "in between"],
               loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("How one example is built: the candidate, and the user's history strictly before it",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "method2_example.png")


# ---------------------------------------------------------------- 3. the network
def model():
    fig, ax = plt.subplots(figsize=(13.5, 7.6))
    blank(ax, (0, 27), (0, 15.2))
    soft_b, soft_o, soft_a = "#dbeafc", "#fde3d3", "#d5f3ec"

    # inputs (bottom row)
    ax.text(0.2, 0.25, "INPUTS", fontsize=8.5, color=MUTED)
    box(ax, 0.2, 0.8, 3.6, 1.5, "user\nID + 26 profile fields")
    box(ax, 4.6, 0.8, 9.2, 1.5, "", fc="white")
    ax.text(9.2, 2.05, "behaviour history: up to 50 earlier items", ha="center", va="center", fontsize=9)
    for k, lab in enumerate(["item 1", "item 2", "...", "item 50"]):
        box(ax, 4.9 + k * 2.2, 0.95, 2.0, 0.75, lab, fc=soft_b, ec=BLUE, size=8.5)
    box(ax, 19.7, 0.8, 3.8, 1.5, "candidate video\n11 fields", fc=soft_o, ec=ORANGE)
    box(ax, 24.0, 0.8, 2.8, 1.5, "context\nfeed tab, hour")

    # embeddings
    box(ax, 0.2, 3.4, 26.6, 0.9, "embedding layer: every ID or category becomes a learned vector "
        "(history items and the candidate share the same video tables)", fc="white", size=9)
    for x in (2.0, 9.2, 21.6, 25.4):
        arrow(ax, (x, 2.3), (x, 3.4))

    # attention branch
    box(ax, 5.4, 5.6, 7.6, 1.3, "activation unit (small network)\nscores each history item against the candidate",
        fc=soft_a, ec=AQUA, size=8.5)
    arrow(ax, (9.2, 4.3), (9.2, 5.6))
    arrow(ax, (21.6, 4.3), (13.0, 6.0), rad=0.12)
    box(ax, 5.4, 8.0, 7.6, 1.1, "weighted sum of the history items\n= the user's interest, for this candidate",
        fc=soft_b, ec=BLUE, size=8.5)
    arrow(ax, (9.2, 6.9), (9.2, 8.0))
    ax.text(9.0, 7.42, "one weight per item (no softmax)", fontsize=8, color=MUTED, va="center", ha="right")

    # concat, MLP, outputs
    box(ax, 0.2, 10.2, 26.6, 0.9, "concatenate: user, interest, interest x candidate, candidate, context",
        fc="white", size=9)
    arrow(ax, (2.0, 4.3), (2.0, 10.2))
    arrow(ax, (9.2, 9.1), (9.2, 10.2))
    arrow(ax, (21.6, 4.3), (21.6, 10.2))
    arrow(ax, (25.4, 4.3), (25.4, 10.2))
    box(ax, 7.5, 11.7, 12.0, 0.9, "fully connected layers: 200 units, then 80 units (Dice activation)", size=9)
    arrow(ax, (13.5, 11.1), (13.5, 11.7))
    for k, t in enumerate(TASKS):
        x = 7.0 + k * 3.4
        box(ax, x, 13.5, 2.9, 0.9, f"P({TASK_LABEL[t]})", fc=soft_o, ec=ORANGE, size=9, weight="bold")
        arrow(ax, (13.5, 12.6), (x + 1.45, 13.5))
    ax.text(20.9, 13.95, "four outputs, trained together\n(loss = sum of the four log losses)", fontsize=8.5,
            color=MUTED, va="center")

    # what differs between the models
    ax.text(13.8, 9.05, "THE THREE MODELS DIFFER ONLY HERE", fontsize=8.5, color=MUTED)
    ax.text(13.8, 8.5, "DIN: weights come from the activation unit", fontsize=9)
    ax.text(13.8, 7.95, "Sum pooling: every weight is 1", fontsize=9)
    ax.text(13.8, 7.4, "No history: this branch is removed", fontsize=9)
    ax.plot([5.1, 5.1, 13.3, 13.3, 5.1], [5.3, 9.4, 9.4, 5.3, 5.3], color=MUTED, lw=1, ls=":")
    ax.text(4.9, 0.35, "feedback-aware history: each item also carries the user's response and the time since it was shown",
            fontsize=8.5, color=MUTED)
    ax.set_title("The network: Deep Interest Network with four outputs")
    save(fig, "method3_model.png")


# ---------------------------------------------------------------- 4. metrics
def metrics(run="fb_all_din_s0"):
    from sklearn.metrics import roc_auc_score, roc_curve
    from .train import load_run, predict
    net, d, names, tasks = load_run(run)
    rows = d.rows("test")
    rows = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))[:500_000].to(rows.device)]
    p = predict(net, d, rows, tasks)
    y = d.labels[rows][:, tasks].cpu().numpy()
    colors = dict(zip(TASKS, [ORANGE, AQUA, BLUE, "#6a4ce2"]))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    i = names.index("long_view")
    bins = np.linspace(0, 1, 41)
    axes[0].hist(p[y[:, i] == 0, i], bins, color=GREY, alpha=0.8, density=True, label="was not a long view")
    axes[0].hist(p[y[:, i] == 1, i], bins, color=BLUE, alpha=0.7, density=True, label="was a long view")
    axes[0].set_xlabel("predicted long-view probability")
    axes[0].set_ylabel("density")
    axes[0].legend(loc="upper right")
    auc = roc_auc_score(y[:, i], p[:, i])
    axes[0].set_title(f"AUC = {auc:.2f}: a random long view scores\nabove a random non-long-view {auc:.0%} of the time")

    for t in TASKS:
        k = names.index(t)
        fpr, tpr, _ = roc_curve(y[:, k], p[:, k])
        axes[1].plot(fpr, tpr, color=colors[t], lw=2, label=f"{TASK_LABEL[t]} (AUC {roc_auc_score(y[:, k], p[:, k]):.2f})")
    axes[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    axes[1].text(0.62, 0.55, "chance (AUC 0.5)", color=MUTED, fontsize=8.5, rotation=38)
    axes[1].set_xlabel("share of negatives ranked above the cut")
    axes[1].set_ylabel("share of positives ranked above the cut")
    axes[1].legend(loc="lower right")
    axes[1].set_title("ROC curve per task\n(AUC is the area under it)")

    for t in TASKS:
        k = names.index(t)
        order = np.argsort(p[:, k])
        groups = np.array_split(order, 20)
        axes[2].plot([p[g, k].mean() for g in groups], [y[g, k].mean() for g in groups], color=colors[t], lw=2,
                     marker="o", ms=4, label=TASK_LABEL[t])
    axes[2].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    axes[2].set_xlabel("mean predicted probability (20 equal groups)")
    axes[2].set_ylabel("observed rate")
    axes[2].legend(loc="upper left")
    axes[2].set_title("Calibration: predictions match\nobserved rates (what log loss checks)")
    fig.suptitle(f"How the models are scored, shown on the best model's test predictions ({len(rows):,} sampled test impressions)",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    save(fig, "method4_metrics.png")


# ---------------------------------------------------------------- 5. results
#        label                                    1K runs            27K runs
MODELS = [("No history", "reg_drop50_none", "big2_none"),
          ("LightGBM (no history)", "lgbm_flat", None),
          ("LightGBM + history summaries", "lgbm_hist", None),
          ("Sum pooling, original history", "reg_drop50_sum", "big_sum"),
          ("DIN, original history", "reg_drop50_din", "big_din"),
          ("Sum pooling, feedback-aware history", "fb_all_sum", "big2_fb_sum"),
          ("DIN, feedback-aware history", "fb_all_din", "big2_fb_din"),
          ("  same, last 5 min of history hidden", "fbstrict_din", "big2_fbstrict_din")]


def group(name, metric):
    """-> (tasks,) mean over seeds and (tasks,) min/max, or None if there are no such runs."""
    runs = [json.loads(f.read_text())["best"]["test"] for f in sorted(Path("runs").glob(f"{name}_s*/result.json"))]
    if not runs:
        return None
    v = np.array([[r[t][metric] for t in TASKS] for r in runs])
    return v.mean(0), v.min(0), v.max(0)


def results(metric="auc"):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    ypos = np.arange(len(MODELS))[::-1]
    for col, (dataset, color, marker, dy) in enumerate([("KuaiRand-1K", BLUE, "o", 0.13), ("KuaiRand-27K", ORANGE, "s", -0.13)]):
        for y, (_, *names) in zip(ypos, MODELS):
            g = names[col] and group(names[col], metric)
            if not g:
                continue
            mean, lo, hi = g
            for ax, m, a, b in zip(axes, mean, lo, hi):
                ax.plot([a, b], [y + dy, y + dy], color=color, lw=2.5, alpha=0.4, solid_capstyle="round")
                ax.plot([m], [y + dy], marker=marker, ms=6.5, color=color, ls="", markeredgecolor="white",
                        label=dataset if y == ypos[0] else None)
    for ax, t in zip(axes, TASKS):
        ax.set_title(TASK_LABEL[t].capitalize())
        ax.set_xlabel(f"test {metric.upper()}")
        ax.grid(axis="y", visible=False)
        for y in ypos:
            ax.axhline(y, color="#f0f0f0", lw=8, zorder=0)
    axes[0].set_yticks(ypos, [m[0] for m in MODELS], ha="left")
    axes[0].tick_params(axis="y", pad=205, length=0)
    axes[0].set_ylim(-0.6, len(MODELS) - 0.4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Test {metric.upper()} of every model (1K: mean of 3 seeds, bar = min to max; 27K and LightGBM: one run)",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.text(0.01, -0.03, "All networks use 50% ID dropout, except the two original-history runs on 27K (trained earlier, without it).",
             color=MUTED, fontsize=9)
    save(fig, f"results_{metric}.png")


# ---------------------------------------------------------------- parameter search
def val_scores(name):
    """-> validation (mean AUC, mean GAUC over the four tasks) of one run's best checkpoint."""
    b = json.loads((Path("runs") / name / "result.json").read_text())["best"]["val"]
    return np.mean([b[t]["auc"] for t in TASKS]), np.mean([b[t]["gauc"] for t in TASKS])


def search(metric="gauc"):
    k = ("auc", "gauc").index(metric)
    panels = [("Learning rate", ["0.0003", "0.001", "0.003", "0.006", "0.01"],
               ["hp_lr3e-4", "hp_base", "hp_lr3e-3", "hp_lr6e-3", "hp_lr1e-2"], 1),
              ("History length (items)", ["20", "50", "100", "200"], ["hp_len20", "hp_base", "hp_len100", "hp_len200"], 1),
              ("ID dropout", ["0", "25%", "50%", "75%"], ["hp_drop0", "hp_drop25", "hp_base", "hp_drop75"], 2),
              ("Network size", ["embeddings\nx 0.5", "default", "embeddings\nx 2", "layers\n512, 256, 128"],
               ["hp_emb05", "hp_base", "hp_emb2", "hp_wide"], 1)]
    base = val_scores("hp_base_s0")[k]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (title, labels, runs, default) in zip(axes, panels):
        y = [val_scores(r + "_s0")[k] for r in runs]
        x = np.arange(len(y))
        ax.axhline(base, color=MUTED, lw=1, ls=":")
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6)
        ax.plot([default], [y[default]], marker="o", ms=11, mfc="none", mec=INK, mew=1.5, ls="")
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.4, len(y) - 0.6)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"validation {metric.upper()}, mean of 4 tasks")
    axes[1].plot([], [], marker="o", ms=11, mfc="none", mec=INK, mew=1.5, ls="", label="default setting")
    axes[1].legend(loc="lower right")
    fig.suptitle("Parameter search on KuaiRand-1K: DIN with feedback-aware history, one setting changed at a time "
                 "(one epoch, one seed)", x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    save(fig, f"results_search_{metric}.png")


# ---------------------------------------------------------------- ablation ladder
def ladder(task="long_view"):
    steps = [("Sum pooling over the last 50 long views\n(the paper's BaseModel)", "reg_drop50_sum"),
             ("+ each item carries the user's response\nand how long ago it was shown", "fb_lv_sum"),
             ("+ history is every earlier impression,\nskips included", "fb_all_sum"),
             ("+ attention on the candidate (DIN)", "fb_all_din")]
    t = TASKS.index(task)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4), sharey=True)
    ypos = np.arange(len(steps))[::-1]
    for ax, metric in zip(axes, ("auc", "gauc")):
        ref = group("reg_drop50_none", metric)[0][t]
        d = [group(run, metric)[0][t] - ref for _, run in steps]
        ax.barh(ypos, d, height=0.55, color=[BLUE if v > 0 else GREY for v in d])
        ax.axvline(0, color=INK, lw=1)
        for y, v in zip(ypos, d):
            ax.text(v + (0.0006 if v >= 0 else -0.0006), y, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right",
                    fontsize=9)
        ax.set_xlim(min(d) - 0.3 * max(d), max(d) * 1.2)
        ax.set_xlabel(f"change in test {metric.upper()} vs. no history ({ref:.3f})")
        ax.set_title(f"{TASK_LABEL[task].capitalize()}: {metric.upper()}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [s[0] for s in steps])
    axes[0].tick_params(axis="y", length=0)
    fig.suptitle("What each change to the history is worth (KuaiRand-1K; mean of 3 seeds, second row one seed)",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    save(fig, f"results_ladder_{task}.png")


# ---------------------------------------------------------------- results table (for the paper)
def table():
    """The main comparison as a typeset table: AUC and GAUC per task, best value per column in bold."""
    blocks = [("KuaiRand-1K  (networks: mean of 3 seeds; LightGBM: single run)", 1, MODELS[:7]),
              ("KuaiRand-1K, learning rate tuned to 0.003  (mean of 3 seeds)", 1,
               [("No history", "tuned_none"), ("Sum pooling, feedback-aware history", "tuned_sum"),
                ("DIN, feedback-aware history", "tuned_din")]),
              ("KuaiRand-27K  (single run)", 2, [MODELS[0]] + MODELS[3:7])]
    row_h, x_model, x0, dx = 0.34, 0.0, 4.55, 0.92
    n_rows = 2 + sum(1 + len(b[2]) for b in blocks)
    width, height = x0 + 8 * dx + 0.1, n_rows * row_h + 0.75
    fig, ax = plt.subplots(figsize=(width, height))
    blank(ax, (0, width), (0, height))
    serif = {"family": "serif", "fontsize": 10, "color": "black"}
    rule = lambda y, lw: ax.plot([0, width], [y, y], color="black", lw=lw, solid_capstyle="butt")
    y = height - 0.12
    rule(y, 1.2)
    y -= row_h * 0.62
    ax.text(x_model + 0.05, y - row_h / 2, "Model", va="center", **serif)
    for k, t in enumerate(TASKS):
        xc = x0 + (2 * k + 1) * dx
        ax.text(xc, y, TASK_LABEL[t].capitalize(), ha="center", va="center", **serif)
        ax.plot([xc - dx + 0.12, xc + dx - 0.12], [y - row_h * 0.5] * 2, color="black", lw=0.5)
        for j, m in enumerate(("AUC", "GAUC")):
            ax.text(x0 + (2 * k + j + 0.5) * dx, y - row_h, m, ha="center", va="center", **serif)
    y -= row_h * 1.55
    for title, col, models in blocks:
        rule(y, 0.7)
        y -= row_h * 0.62
        ax.text(x_model + 0.05, y, title, va="center", fontstyle="italic", **serif)
        vals = [np.concatenate([[group(m[col], "auc")[0][k], group(m[col], "gauc")[0][k]] for k in range(4)])
                for m in models]
        best = np.round(np.array(vals), 4).max(0)
        for m, v in zip(models, vals):
            y -= row_h
            ax.text(x_model + 0.25, y, m[0], va="center", **serif)
            for c, x in enumerate(v):
                ax.text(x0 + (c + 0.5) * dx, y, f"{x:.4f}", ha="center", va="center",
                        fontweight="bold" if round(x, 4) == best[c] else "normal", **serif)
        y -= row_h * 0.62
    rule(y, 1.2)
    ax.set_ylim(y - 0.12, height)
    fig.set_size_inches(width, height - y + 0.12)
    OUT = Path("figures")
    fig.savefig(OUT / "table_results.png", dpi=300, facecolor="white")
    fig.savefig(OUT / "table_results.pdf", facecolor="white")
    plt.close(fig)
    print("wrote figures/table_results.png and .pdf")


def search_table():
    """The parameter search as a typeset table: validation AUC / GAUC (mean of 4 tasks) per setting."""
    net = "DIN, feedback-aware history  (one epoch, one seed)"
    groups = [(net, "Learning rate", [("0.0003", "hp_lr3e-4"), ("0.001 (default)", "hp_base"), ("0.003", "hp_lr3e-3"),
                                      ("0.006", "hp_lr6e-3"), ("0.01", "hp_lr1e-2")]),
              (None, "History length", [("20", "hp_len20"), ("50 (default)", "hp_base"), ("100", "hp_len100"),
                                        ("200", "hp_len200")]),
              (None, "ID dropout", [("0", "hp_drop0"), ("25%", "hp_drop25"), ("50% (default)", "hp_base"),
                                    ("75%", "hp_drop75")]),
              (None, "Embedding width", [("x 0.5", "hp_emb05"), ("x 1 (default)", "hp_base"), ("x 2", "hp_emb2")]),
              (None, "Hidden layers", [("200, 80 (default)", "hp_base"), ("512, 256, 128", "hp_wide")]),
              ("LightGBM + history summaries  (single run)", "Leaves",
               [("63", "lgbm_hist_leaves63"), ("255 (default)", "lgbm_hist"), ("1023", "lgbm_hist_leaves1023")]),
              (None, "Learning rate", [("0.05", "lgbm_hist_lr05"), ("0.1 (default)", "lgbm_hist")]),
              (None, "Min. rows per leaf", [("50", "lgbm_hist_minleaf50"), ("200 (default)", "lgbm_hist"),
                                            ("1000", "lgbm_hist_minleaf1000")])]
    row_h, xs = 0.34, [0.05, 2.6, 5.6, 6.9, 8.4]
    width = 9.3
    fig, ax = plt.subplots(figsize=(width, 12))
    serif = {"family": "serif", "fontsize": 10, "color": "black"}
    rule = lambda y, lw, x0=0.0: ax.plot([x0, width], [y, y], color="black", lw=lw, solid_capstyle="butt")
    y = 0.0
    rule(y, 1.2)
    y -= row_h * 0.75
    for x, h, ha in zip(xs, ["Setting", "Value", "Val. AUC", "Val. GAUC", "AUC vs. default"],
                        ["left", "left", "center", "center", "center"]):
        ax.text(x, y, h, ha=ha, va="center", **serif)
    y -= row_h * 0.75
    for title, setting, rows in groups:
        if title:
            rule(y, 0.7)
            y -= row_h * 0.62
            ax.text(xs[0], y, title, va="center", fontstyle="italic", **serif)
            y -= row_h * 0.2
            base = val_scores(("hp_base" if title == net else "lgbm_hist") + "_s0")[0]
        else:
            rule(y - row_h * 0.1, 0.3, 0.25)
            y -= row_h * 0.2
        scores = [val_scores(run + "_s0") for _, run in rows]
        best = max(round(a, 4) for a, _ in scores)
        for i, ((value, _), (auc, gauc)) in enumerate(zip(rows, scores)):
            y -= row_h
            if i == 0:
                ax.text(xs[0] + 0.2, y, setting, va="center", **serif)
            w = "bold" if round(auc, 4) == best else "normal"
            ax.text(xs[1], y, value, va="center", **serif)
            ax.text(xs[2], y, f"{auc:.4f}", ha="center", va="center", fontweight=w, **serif)
            ax.text(xs[3], y, f"{gauc:.4f}", ha="center", va="center", **serif)
            ax.text(xs[4], y, "" if "default" in value else f"{round(auc - base, 4) + 0.0:+.4f}".replace("-", "\u2212")
                    .replace("+0.0000", "0.0000"),
                    ha="center", va="center", **serif)
        y -= row_h * 0.62
    rule(y, 1.2)
    blank(ax, (0, width), (y - 0.12, 0.12))
    fig.set_size_inches(width, 0.24 - y)
    fig.savefig(Path("figures") / "table_search.png", dpi=300, facecolor="white")
    fig.savefig(Path("figures") / "table_search.pdf", facecolor="white")
    plt.close(fig)
    print("wrote figures/table_search.png and .pdf")


if __name__ == "__main__":
    want = sys.argv[1:] or ["split", "example", "model", "metrics", "results"]
    for name in want:
        if name == "results":
            results("auc"), results("gauc")
        else:
            globals()[name]()
