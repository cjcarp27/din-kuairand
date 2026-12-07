"""Deep Interest Network (Zhou et al., KDD 2018) with one output per task."""
import torch
from torch import nn

from .data import GAP_BUCKETS

ITEM_DIMS = {"video": 16, "author": 16, "tag": 8, "dur": 4, "upload_type": 4, "music_type": 4,
             "music": 8, "age": 4, "cat1": 8, "cat2": 8, "cat3": 8}


class Dice(nn.Module):
    """Data-adaptive activation, eq. 9: a PReLU whose switch point follows the batch mean."""

    def __init__(self, dim):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim, affine=False, eps=1e-8)
        self.alpha = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        p = torch.sigmoid(self.bn(x))
        return p * x + (1 - p) * self.alpha * x


class DIN(nn.Module):
    """history = "din"  : local activation unit (attention on the candidate), eq. 3
               = "sum"  : plain sum pooling -> the paper's BaseModel (Embedding&MLP)
               = "none" : ignore the behaviour history

    rich_history=True goes beyond the paper: every history item also carries what the user
    did with it (the feedback labels) and how long ago it was shown. The activation unit
    sees both, and both are pooled along with the item, for "din" and "sum" alike.

    task_attention=True (needs history="din"): the activation unit gives every history item
    one weight per task instead of one weight for all tasks, so "what will they watch" and
    "what will they like" can each look at different parts of the history. The rest of the
    network is shared as before: it is run once per task on that task's pooled history, and
    that task's output is kept.
    """

    def __init__(self, meta, n_tasks, history="din", softmax=False, use_user=True, item_fields=None, sparse=False,
                 hidden=(200, 80), rich_history=False, user_rates=False, task_attention=False,
                 emb_scale=1.0):
        super().__init__()
        self.history, self.softmax, self.use_user = history, softmax, use_user
        self.rich_history, self.user_rates = rich_history, user_rates
        assert not task_attention or history == "din", "task attention needs history='din'"
        self.task_attention = task_attention
        d_side = 16 if rich_history else 0
        if rich_history:
            self.fb_emb = nn.Linear(len(meta["labels"]), 8)     # feedback bits -> vector
            self.gap_emb = nn.Embedding(GAP_BUCKETS, 8)         # time since the item was shown
        # sparse=True: a step only touches the embedding rows that occur in the batch.
        emb = lambda cards, dims: nn.ModuleList(nn.Embedding(c, d, sparse=sparse) for c, d in zip(cards, dims))
        # The same item embeddings represent the candidate and every history item.
        # `item_fields` picks a subset of the prepared item features (default: all of them).
        fields = item_fields or meta["item_fields"]
        size = lambda d: max(2, round(d * emb_scale))   # emb_scale: all embedding widths, for the size search
        d_user, d_small = size(16), size(4)
        self.register_buffer("item_cols", torch.tensor([meta["item_fields"].index(f) for f in fields]))
        self.item_embs = emb([meta["item_cards"][i] for i in self.item_cols.tolist()],
                             [size(ITEM_DIMS[f]) for f in fields])
        self.user_emb = nn.Embedding(meta["n_users"], d_user, sparse=sparse)
        self.user_feat_embs = emb(meta["user_cards"], [d_small] * len(meta["user_cards"]))
        self.ctx_embs = emb(meta["ctx_cards"], [d_small] * len(meta["ctx_cards"]))
        for e in self.modules():
            if isinstance(e, nn.Embedding):
                nn.init.normal_(e.weight, std=0.1)

        d_item = sum(e.embedding_dim for e in self.item_embs)
        d_in = d_small * len(meta["ctx_cards"]) + d_item
        if use_user:  # switched off to test what the history alone knows about a user
            d_in += d_user + d_small * len(meta["user_cards"])
        if user_rates:  # the user's running rate of every label + log count of past impressions
            d_in += len(meta["labels"]) + 1
        if history != "none":
            d_in += 2 * d_item + d_side
        # Activation unit a(e_j, v_A): scores one history item against the candidate.
        self.att = nn.Sequential(
            nn.Linear(4 * d_item + d_side, 80), nn.PReLU(), nn.Linear(80, 40), nn.PReLU(),
            nn.Linear(40, n_tasks if task_attention else 1)
        )
        layers, d = [nn.BatchNorm1d(d_in)], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), Dice(h)]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, n_tasks))

    @staticmethod
    def _embed(embs, x):
        return torch.cat([e(x[..., i]) for i, e in enumerate(embs)], dim=-1)

    def attention_weights(self, target, hist, mask, side=None):
        """target (B, D), hist (B, N, D), mask (B, N), side (B, N, S) or None
        -> weights (B, N), exactly 0 on padding. With task attention: (B, N, tasks)."""
        if self.history == "sum":
            return mask.float()
        q = target.unsqueeze(1).expand_as(hist)
        x = [q, hist, q - hist, q * hist] + ([] if side is None else [side])
        w = self.att(torch.cat(x, dim=-1))                      # (B, N, 1 or tasks)
        mask = mask.unsqueeze(-1)
        if self.softmax:  # the paper deliberately skips this; the released code applies it
            w = torch.nan_to_num(w.masked_fill(~mask, float("-inf")).softmax(dim=1))
        w = w * mask
        return w if self.task_attention else w.squeeze(-1)

    def forward(self, b, return_weights=False):
        target = self._embed(self.item_embs, b["target"][..., self.item_cols])
        parts = [self._embed(self.ctx_embs, b["ctx"]), target]
        if self.use_user:
            parts += [self.user_emb(b["user"]), self._embed(self.user_feat_embs, b["user_feats"])]
        if self.user_rates:
            parts.append(b["rates"])
        w = None
        if self.history != "none":
            hist = self._embed(self.item_embs, b["hist"][..., self.item_cols])
            side = None
            if self.rich_history:
                side = torch.cat([self.fb_emb(b["hist_fb"]), self.gap_emb(b["hist_gap"])], dim=-1)
            w = self.attention_weights(target, hist, b["mask"], side)

            def pooled(w):   # w (B, N) -> the history-dependent inputs of the MLP
                interest = (w.unsqueeze(-1) * hist).sum(dim=1)   # user representation v_U(A)
                out = [interest, interest * target]
                if side is not None:
                    out.append((w.unsqueeze(-1) * side).sum(dim=1))
                return out

            if self.task_attention:   # one pass per task, each with its own view of the history
                logits = torch.stack([self.mlp(torch.cat(parts + pooled(w[..., k]), dim=-1))[:, k]
                                      for k in range(w.shape[-1])], dim=1)
                return (logits, w) if return_weights else logits
            parts += pooled(w)
        logits = self.mlp(torch.cat(parts, dim=-1))
        return (logits, w) if return_weights else logits
