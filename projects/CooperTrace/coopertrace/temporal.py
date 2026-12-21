"""Query update module (QIM) of the tracker.

During the training rollout the embedding of every kept track query passes through this block (attention layer,
feed-forward layer, two layer norms) before it is carried to the next frame.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .assoc_former import fourier_pe


class QIM(nn.Module):
    """Attention block and feed-forward layer applied to the track query embeddings."""

    def __init__(self, embed_dims=128, num_heads=4, feedforward_dims=512,
                 pe_bands=8):
        super().__init__()
        self.pos_mlp = nn.Sequential(
            nn.Linear(4 * pe_bands, embed_dims), nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims))
        self.self_attn = nn.MultiheadAttention(embed_dims, num_heads,
                                               dropout=0.0)
        self.linear1 = nn.Linear(embed_dims, feedforward_dims)
        self.linear2 = nn.Linear(feedforward_dims, embed_dims)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)

    def interact(self, emb, pos_local):
        """emb (M, D) track query embeddings, pos_local (M, 2) xy in the ego frame -> updated embeddings (M, D).
        The tensors enter the attention layer as (1, M, D), i.e. every track is a sequence of length one."""
        if emb.shape[0] == 0:
            return emb
        pos = self.pos_mlp(fourier_pe(pos_local))   # (M, D)
        q = k = (pos + emb)[None]                   # (1, M, D)
        tgt2 = self.self_attn(q, k, value=emb[None])[0][0]
        tgt = self.norm1(emb + tgt2)
        tgt2 = self.linear2(F.relu(self.linear1(tgt)))
        tgt = self.norm2(tgt + tgt2)
        return tgt
