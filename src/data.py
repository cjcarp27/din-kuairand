"""Load the prepared table onto the GPU and build batches (target + behaviour history)."""
import json
from pathlib import Path

import numpy as np
import torch

GAP_BUCKETS = 22
USER_SHIFT = 42  # time_ms < 2**41, so (user << 42) + time_ms sorts by user, then time


def history_index(key: torch.Tensor, user: torch.Tensor, is_behaviour: torch.Tensor):
    """Index a user's past behaviours without materialising any sequences.

    key          (n,) sorted int64, user << USER_SHIFT | time_ms
    is_behaviour (n,) bool, rows that count as a behaviour (e.g. a long view)

    Returns
      beh_rows   (m,) row numbers of all behaviours, in key order
      end        (n,) for row i, beh_rows[:end[i]] are the behaviours with a key
                      *strictly* smaller than key[i]
      start      (n,) where row i's own user begins inside beh_rows

    So the history of row i is beh_rows[start[i]:end[i]]. "Strictly smaller" matters:
    one feed request logs many videos with the same time_ms, and none of them may
    see the feedback of the others (or of itself).
    """
    beh_rows = torch.nonzero(is_behaviour).squeeze(1)
    beh_keys = key[beh_rows]
    end = torch.searchsorted(beh_keys, key, right=False)
    start = torch.searchsorted(beh_keys, user.long() << USER_SHIFT, right=False)
    return beh_rows, end, start


def past_rates(key, user, labels, counted):
    """Each user's running positive rate per label, over strictly earlier rows only.

    key (n,) sorted, labels (n, L), counted (n,) bool: rows that may be counted at all
    -> (n, L + 1) float32: the L rates (NaN when the user has no earlier row yet) and
       log(1 + number of earlier rows).
    """
    first_tie = torch.searchsorted(key, key, right=False)                    # first row with the same (user, time)
    user_start = torch.searchsorted(key, user.long() << USER_SHIFT, right=False)
    # column 0 counts rows, the others count positives
    csum = torch.zeros(len(key) + 1, labels.shape[1] + 1, dtype=torch.float64, device=key.device)
    csum[1:] = (torch.cat([torch.ones_like(labels[:, :1]), labels], dim=1).double() * counted[:, None]).cumsum(0)
    past = csum[first_tie] - csum[user_start]
    return torch.cat([past[:, 1:] / past[:, :1], torch.log1p(past[:, :1])], dim=1).float()


class Impressions:
    def __init__(self, path="data/processed/1k", device=None, history_label="long_view", max_len=50,
                 user_rates=False, min_gap_s=0):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")   # runs on CPU too, only slower
        path = Path(path)
        self.meta = json.loads((path / "meta.json").read_text())
        z = np.load(path / "impressions.npz")
        # Features stay in their compact dtypes on the device and are widened per batch.
        t = lambda a: torch.from_numpy(a).to(device)
        self.user, self.item, self.ctx = t(z["user"]), t(z["item"]), t(z["ctx"])
        self.user_feats = t(z["user_feats"])
        self.labels = torch.from_numpy(z["labels"]).to(device)
        self.split = torch.from_numpy(z["split"]).to(device)
        self.time_ms = t(z["time_ms"])
        self.key = (self.user.long() << USER_SHIFT) + self.time_ms
        del z
        assert bool((self.key[1:] >= self.key[:-1]).all()), "rows must be sorted by (user, time)"

        self.max_len = max_len
        # Strictness check: hide history items shown less than this many seconds ago, whose
        # feedback (e.g. watch time) might not have been known yet in a live system.
        self.min_gap_ms = int(min_gap_s * 1000)
        self.device = device
        # history_label="all": every earlier impression is a history item, whatever the user did
        is_beh = (torch.ones_like(self.user, dtype=torch.bool) if history_label == "all"
                  else self.labels[:, self.meta["labels"].index(history_label)] == 1)
        is_beh &= self.split != 3   # random-exposure rows are scored, but are nobody's history
        self.beh_rows, self.hist_end, self.hist_start = history_index(self.key, self.user, is_beh)
        self._offsets = torch.arange(-max_len, 0, device=device)
        # Optional dense user features: running rate of every label (0 while there is no past).
        self.rates = (past_rates(self.key, self.user, self.labels, self.split != 3).nan_to_num(0)
                      if user_rates else None)

    def rows(self, split: str) -> torch.Tensor:
        return torch.nonzero(self.split == ["train", "val", "test", "random"].index(split)).squeeze(1)

    def batch(self, rows: torch.Tensor, tasks: list[int]) -> dict:
        """The most recent `max_len` behaviours before each row, left-padded."""
        pos = self.hist_end[rows, None] + self._offsets            # (B, N) positions in beh_rows
        mask = pos >= self.hist_start[rows, None]                  # False = padding
        hist_rows = self.beh_rows[pos.clamp(min=0)]                # padded slots point anywhere; masked later
        if self.min_gap_ms:
            mask &= self.time_ms[rows, None] - self.time_ms[hist_rows] >= self.min_gap_ms
        extra = {} if self.rates is None else {"rates": self.rates[rows]}
        return extra | {
            "user": self.user[rows].long(),
            "user_feats": self.user_feats[self.user[rows].long()].long(),
            "ctx": self.ctx[rows].long(),
            "target": self.item[rows].long(),       # (B, F)
            "hist": self.item[hist_rows].long(),    # (B, N, F)
            "mask": mask,
            # what the user did with each history item (all labels), and how long ago it was
            # shown, as a log2-seconds bucket: 0 = under 1 s, 1 = 1-3 s, ... 21 = 24 days or more
            "hist_fb": self.labels[hist_rows].float(),                            # (B, N, labels)
            "hist_gap": (((self.time_ms[rows, None] - self.time_ms[hist_rows]).clamp(min=0) / 1000 + 1)
                         .log2().floor().clamp(max=GAP_BUCKETS - 1).long()),      # (B, N)
            "y": self.labels[rows][:, tasks].float(),
        }
