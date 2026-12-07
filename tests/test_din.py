import numpy as np
import torch

from src.data import USER_SHIFT, history_index
from src.metrics import gauc
from src.model import DIN

META = {"labels": ["a", "b", "c"], "item_fields": ["video", "author", "tag", "dur"], "item_cards": [10, 10, 5, 12],
        "ctx_cards": [15, 24], "user_cards": [3, 2], "n_users": 4}


def test_history_is_strictly_earlier_and_same_user():
    #                 user 0: t=1,2,2,3        user 1: t=1,5
    user = torch.tensor([0, 0, 0, 0, 1, 1])
    time = torch.tensor([1, 2, 2, 3, 1, 5])
    click = torch.tensor([1, 1, 1, 0, 0, 1]).bool()
    key = (user << USER_SHIFT) + time
    beh, end, start = history_index(key, user, click)
    hist = [beh[s:e].tolist() for s, e in zip(start, end)]
    assert hist == [
        [],          # first impression: nothing before it
        [0],         # t=2 sees only t=1 ...
        [0],         # ... and not the other t=2 row of the same request (or itself)
        [0, 1, 2],
        [],          # user 1 never sees user 0's clicks
        [],          # row 4 was not a click
    ]


def test_real_data_history_is_causal():
    from src.data import Impressions
    d = Impressions(device="cpu", max_len=20)
    rows = torch.randint(0, len(d.key), (20000,), generator=torch.Generator().manual_seed(0))
    pos = d.hist_end[rows, None] + d._offsets
    mask = pos >= d.hist_start[rows, None]
    h = d.beh_rows[pos.clamp(min=0)]
    assert mask.any()
    assert (d.key[h] < d.key[rows, None])[mask].all()            # strictly earlier
    assert (d.user[h] == d.user[rows, None])[mask].all()         # same user
    long_view = d.meta["labels"].index("long_view")
    assert (d.labels[h, long_view] == 1)[mask].all()             # only long-viewed items
    assert (mask[:, 1:] >= mask[:, :-1]).all()                   # left-padded


def test_padding_gets_zero_weight_and_does_not_change_output():
    torch.manual_seed(0)
    for softmax, rich, per_task in ((False, False, False), (True, False, False), (False, True, False),
                                    (False, True, True), (True, False, True)):
        m = DIN(META, 2, softmax=softmax, rich_history=rich, task_attention=per_task).eval()
        b = {"user": torch.tensor([0, 1]), "user_feats": torch.zeros(2, 2, dtype=torch.long),
             "ctx": torch.zeros(2, 2, dtype=torch.long), "target": torch.randint(0, 5, (2, 4)),
             "hist": torch.randint(0, 5, (2, 6, 4)),
             "mask": torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]]).bool(),
             "hist_fb": torch.randint(0, 2, (2, 6, 3)).float(), "hist_gap": torch.randint(0, 22, (2, 6))}
        out, w = m(b, return_weights=True)
        assert w.shape == ((2, 6, 2) if per_task else (2, 6))     # per task: one weight per item and task
        assert (w[~b["mask"]] == 0).all()
        b2 = dict(b, hist=torch.where(b["mask"][..., None], b["hist"], torch.randint(0, 5, (2, 6, 4))),
                  hist_fb=torch.where(b["mask"][..., None], b["hist_fb"], 1 - b["hist_fb"]),
                  hist_gap=torch.where(b["mask"], b["hist_gap"], 21 - b["hist_gap"]))
        assert torch.allclose(out, m(b2))
        assert torch.isfinite(out).all()


def test_all_impressions_history_feedback_and_gap():
    from src.data import Impressions
    d = Impressions(device="cpu", max_len=20, history_label="all")
    rows = torch.randint(0, len(d.key), (20000,), generator=torch.Generator().manual_seed(0))
    b = d.batch(rows, [0])
    pos = d.hist_end[rows, None] + d._offsets
    h, mask = d.beh_rows[pos.clamp(min=0)], b["mask"]
    assert (d.key[h] < d.key[rows, None])[mask].all()            # strictly earlier, so never the target itself
    assert (d.user[h] == d.user[rows, None])[mask].all()
    assert (b["hist_fb"] == d.labels[h].float())[mask].all()     # feedback belongs to the history row
    gap_s = (d.time_ms[rows, None] - d.time_ms[h]) / 1000
    assert (gap_s > 0)[mask].all()
    assert (b["hist_gap"] == (gap_s + 1).log2().floor().clamp(max=21))[mask].all()
    assert 0 < b["hist_fb"][mask].mean() < 1                     # skips and long views both present


def test_gauc_by_hand():
    y = np.array([1, 0, 0, 1, 1, 1])
    p = np.array([.9, .1, .8, .2, .5, .5])
    user = np.array([0, 0, 1, 1, 2, 2])
    # user 0: AUC 1 (2 rows); user 1: AUC 0 (2 rows); user 2 has one class -> skipped
    assert gauc(y, p, user) == 0.5


def test_past_rates_use_strictly_earlier_rows_only():
    from src.data import past_rates
    user = torch.tensor([0, 0, 0, 0, 1, 1])
    time = torch.tensor([1, 2, 2, 3, 1, 5])
    y = torch.tensor([[1], [0], [1], [1], [1], [0]], dtype=torch.uint8)
    r = past_rates((user << USER_SHIFT) + time, user, y, torch.ones(6, dtype=torch.bool))
    assert torch.isnan(r[[0, 4], 0]).all()                         # no past yet
    # the two t=2 rows see only t=1; t=3 sees all three; user 1 never sees user 0
    assert torch.allclose(r[[1, 2, 3, 5], 0], torch.tensor([1, 1, 2 / 3, 1]))
    assert torch.allclose(r[:, 1], torch.tensor([0., 1, 1, 3, 0, 1]).log1p())
