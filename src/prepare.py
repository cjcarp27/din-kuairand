"""Turn the raw KuaiRand-1K CSVs into one compact table of impressions.

Output: data/processed/<name>/impressions.npz  (rows sorted by user, then time)
        data/processed/<name>/meta.json        (vocabulary sizes, column names)

Run:  python -m src.prepare                                   # KuaiRand-1K
      python -m src.prepare --raw KuaiRand-27K/data --name 27k
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

# Time-based split (dates are inclusive upper bounds).
TRAIN_END, VAL_END = 20220428, 20220501

# IDs seen fewer than MIN_COUNT times in the *training* window share index 0 ("unknown").
# This is the "Filter" regularisation from the DIN paper (sec. 6.5): 65% of videos are
# shown exactly once, so a per-video embedding for them could only be memorised.
MIN_COUNT = 5

LOGGED_LABELS = ["is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"]
# Derived from watch time, so they mean the same thing in every tab. (is_click does not:
# it is a real click in the two-column feed but "watched >= 7s" in the single-column scroll.)
DERIVED_LABELS = {
    "quick_skip": pl.col("play_time_ms") < 3000,                       # left within 3 seconds
    "complete": (pl.col("duration_ms") > 0) & (pl.col("play_time_ms") >= pl.col("duration_ms")),
}
LABELS = LOGGED_LABELS + list(DERIVED_LABELS)

# Raw counts are dropped in favour of their pre-bucketed "*_range" versions.
USER_DROP = ["user_id", "follow_user_num", "fans_user_num", "friend_user_num", "register_days"]


def add_vocab(df: pl.DataFrame, col: str, min_count: int) -> tuple[pl.DataFrame, int]:
    """Replace `col` by an index: 1..K for values frequent in train, 0 for everything else."""
    vocab = (
        df.filter(pl.col("split") == 0)
        .group_by(col).len()
        .filter(pl.col("len") >= min_count)
        .sort(col)
        .with_row_index(col + "_idx", offset=1)
        .select(col, col + "_idx")
    )
    df = df.join(vocab, on=col, how="left").with_columns(pl.col(col + "_idx").fill_null(0))
    return df, len(vocab) + 1


# name used by the model -> column in the prepared table
ITEM_COLS = {
    "video": "video_id_idx", "author": "author_id_idx", "tag": "tag_idx", "dur": "dur",
    "upload_type": "upload_type_idx", "music_type": "music_type_idx", "music": "music_id_idx",
    "age": "age", "cat1": "cat1_idx", "cat2": "cat2_idx", "cat3": "cat3_idx",
}

LOG_COLS = ["user_id", "video_id", "date", "hourmin", "time_ms", "duration_ms", "play_time_ms", "tab"] + LOGGED_LABELS
# Compact dtypes: the 27K logs have 322M rows, so 4 bytes instead of 8 per value matters.
LOG_DTYPES = {c: pl.Int8 for c in LOGGED_LABELS} | {
    c: pl.Int32 for c in ["user_id", "video_id", "date", "hourmin", "duration_ms", "play_time_ms", "tab"]
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="KuaiRand-1K/data", help="folder with the KuaiRand CSVs")
    ap.add_argument("--name", default="1k", help="output goes to data/processed/<name>/")
    ap.add_argument("--categories", default="data/supplement/kuairand_video_categories.csv")
    args = ap.parse_args()
    RAW, OUT = Path(args.raw), Path("data/processed") / args.name

    # Globs cover both versions: 1K has one file per period, 27K splits each into parts.
    # Only the needed columns are read, which keeps the 27K logs (23 GB of CSV) in memory.
    read_logs = lambda pattern: pl.concat([
        pl.read_csv(f, columns=LOG_COLS, schema_overrides=LOG_DTYPES) for f in sorted(RAW.glob(pattern))
    ])
    # Random-exposure log: videos Kuaishou inserted at random instead of recommending them.
    # Only its test-window rows are kept, as a second test set (split 3). They are never
    # trained on and never enter anyone's history (see data.py).
    log = pl.concat([
        read_logs("log_standard_*.csv").with_columns(is_rand=pl.lit(False)),
        read_logs("log_random_*.csv").filter(pl.col("date") > VAL_END).with_columns(is_rand=pl.lit(True)),
    ])
    videos = pl.concat([
        pl.read_csv(f, columns=["video_id", "author_id", "tag", "upload_type", "music_type",
                                "music_id", "upload_dt"],
                    schema_overrides={"tag": pl.String})
        for f in sorted(RAW.glob("video_features_basic_*.csv"))
    ]).with_columns(
        # `tag` can hold several ids ("20,43"); we keep the first. Missing -> -1.
        pl.col("tag").str.split(",").list.first().cast(pl.Int32, strict=False).fill_null(-1),
        pl.col("upload_type").fill_null("NA"),
        pl.col("music_type").fill_null(-1),
        pl.col("music_id").fill_null(-1),
        pl.col("upload_dt").str.to_date("%Y-%m-%d", strict=False),
    )

    # Content categories (supplementary file): a 3-level hierarchy predicted by Kuaishou's
    # classifier, e.g. music > music commentary > music clips. -124 means "unknown".
    cat_cols = {f"{lvl}_level_category_id": f"cat{i}" for i, lvl in enumerate(["first", "second", "third"], 1)}
    if Path(args.categories).exists():
        cats = (
            pl.scan_csv(args.categories)
            .select(pl.col("final_video_id").alias("video_id"),
                    *[pl.col(c).cast(pl.Int32).alias(a) for c, a in cat_cols.items()])
            .filter(pl.col("video_id") <= videos["video_id"].max())
            .collect()
        )
        videos = videos.join(cats, on="video_id", how="left")
        print(f"categories: found for {videos['cat1'].is_not_null().mean():.3f} of videos")
    else:
        print(f"no category file at {args.categories}; category features will be empty")
        videos = videos.with_columns(pl.lit(None, dtype=pl.Int32).alias(a) for a in cat_cols.values())
    videos = videos.with_columns(pl.col(a).fill_null(-1) for a in cat_cols.values())

    df = log.join(videos, on="video_id", how="left").with_columns(
        *[expr.cast(pl.Int8).alias(name) for name, expr in DERIVED_LABELS.items()],
        split=pl.when(pl.col("is_rand")).then(3).when(pl.col("date") <= TRAIN_END).then(0)
               .when(pl.col("date") <= VAL_END).then(1).otherwise(2).cast(pl.Int8),
        hour=(pl.col("hourmin") // 100).cast(pl.Int8),
        # video length in log2-second buckets: 0-1s, 1-3s, 3-7s, ... capped at 11
        dur=((pl.col("duration_ms") / 1000 + 1).log(2).floor().clip(0, 11)).cast(pl.Int8),
        # how old the video was when it was shown, in log2-day buckets (0 = uploaded that day)
        age=(((pl.col("date").cast(pl.String).str.to_date("%Y%m%d") - pl.col("upload_dt"))
              .dt.total_days().fill_null(0).clip(0, None) + 1).log(2).floor().clip(0, 11)).cast(pl.Int8),
    )
    # Many rows of one user share a time_ms (one feed request returns several videos).
    # A stable sort keeps the logged order inside such a request.
    df = df.sort(["user_id", "time_ms"], maintain_order=True)

    cards = {}
    for col, min_count in [("video_id", MIN_COUNT), ("author_id", MIN_COUNT), ("music_id", MIN_COUNT),
                           ("tag", 1), ("upload_type", 1), ("music_type", 1),
                           ("cat1", 1), ("cat2", 1), ("cat3", 1)]:
        df, cards[col] = add_vocab(df, col, min_count)

    # Static user profile -> small integer codes per column.
    users = pl.read_csv(next(RAW.glob("user_features_*.csv"))).sort("user_id")
    assert users["user_id"].to_list() == list(range(len(users))), "user ids are not 0..n-1"
    user_cols = [c for c in users.columns if c not in USER_DROP]
    codes = users.select(
        pl.col(c).cast(pl.String).fill_null("NA").rank("dense").cast(pl.Int32) - 1 for c in user_cols
    ).to_numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / "impressions.npz",
        user=df["user_id"].to_numpy().astype(np.int32),
        time_ms=df["time_ms"].to_numpy(),
        split=df["split"].to_numpy(),
        # item features, in the order listed in meta["item_fields"]
        item=df.select(ITEM_COLS.values()).to_numpy().astype(np.int32),
        # context features, in the order listed in meta["ctx_fields"]
        ctx=df.select("tab", "hour").to_numpy().astype(np.int8),
        labels=df.select(LABELS).to_numpy().astype(np.uint8),
        user_feats=codes.astype(np.int16),
        raw_video_id=df["video_id"].to_numpy().astype(np.int32),
    )
    meta = {
        "labels": LABELS,
        "item_fields": list(ITEM_COLS),
        "item_cards": [cards.get(c.removesuffix("_idx"), 12) for c in ITEM_COLS.values()],
        "ctx_fields": ["tab", "hour"],
        "ctx_cards": [int(df["tab"].max()) + 1, 24],
        "user_fields": user_cols,
        "user_cards": [int(c) + 1 for c in codes.max(axis=0)],
        "n_users": len(users),
        "min_count": MIN_COUNT,
        "rows": {name: int((df["split"] == i).sum()) for i, name in enumerate(["train", "val", "test", "random"])},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "user_fields"}, indent=2))
    print("positive rates:", {l: round(df[l].mean(), 4) for l in LABELS})
    for i, name in enumerate(["train", "val", "test"]):
        part = df.filter(pl.col("split") == i)
        print(f"{name}: known video {(part['video_id_idx'] > 0).mean():.3f}  "
              f"known author {(part['author_id_idx'] > 0).mean():.3f}")


if __name__ == "__main__":
    main()
