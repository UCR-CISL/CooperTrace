"""SwapFusion: cross-agent attention that fuses the BEV features of the ego and its partners.

The cooperative detectors stack the per-agent BEV features, which are expected to be aligned in the ego frame,
and call `SwapFusionEncoder` to obtain the single fused BEV map that goes on to the detection head.
Adapted from CoBEVT (opv2v/opencood/models/fusion_modules/swap_fusion_modules.py).
"""

import torch
import torch.utils.checkpoint
import torch.nn as nn
from einops import rearrange

from mmdet3d.registry import MODELS


class FeedForward(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, **kwargs):
        return self.net(x)


class PreNormResidual(nn.Module):
    """Pre-LayerNorm with residual connection."""

    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs) + x


class Attention(nn.Module):
    """Multi-head self-attention over groups of agent_size x window_size x window_size tokens.

    A learned bias, indexed by the relative (agent, row, column) offset of two tokens, is added to the attention
    scores. The number of heads is dim // dim_head.
    """

    def __init__(self, dim, dim_head=32, dropout=0., agent_size=6,
                 window_size=7):
        super().__init__()
        assert (dim % dim_head) == 0, \
            'dimension should be divisible by dimension per head'

        self.heads = dim // dim_head
        self.scale = dim_head ** -0.5
        self.window_size = [agent_size, window_size, window_size]

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attend = nn.Sequential(nn.Softmax(dim=-1))
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.Dropout(dropout),
        )

        # One learned bias per head for every relative (agent, row, column) offset.
        self.relative_position_bias_table = nn.Embedding(
            (2 * self.window_size[0] - 1)
            * (2 * self.window_size[1] - 1)
            * (2 * self.window_size[2] - 1),
            self.heads)

        # Bias-table index of every token pair: (T, T) with T = agent_size * window_size ** 2.
        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(
            torch.meshgrid(coords_d, coords_h, coords_w, indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = (
            coords_flatten[:, :, None] - coords_flatten[:, None, :])
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()

        # Shift the three offsets to start at 0, then combine them into one flat index.
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= (
            (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1))
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer('relative_position_index',
                             relative_position_index)

    def forward(self, x, mask=None):
        """x: (B, N, X, Y, w1, w2, C), the maps of N agents cut into X x Y groups of w1 x w2 cells; same shape out.

        mask: (B, X, Y, w1, w2, 1, N) or None; agents with a zero entry are not attended to."""
        batch, agent_size, height, width, window_height, window_width, \
            _ = x.shape
        device = x.device
        h = self.heads

        # One token sequence per group: (B*X*Y, N*w1*w2, C).
        x = rearrange(x, 'b l x y w1 w2 d -> (b x y) (l w1 w2) d')

        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h),
            (q, k, v))
        q = q * self.scale

        sim = torch.einsum('b h i d, b h j d -> b h i j', q, k)

        bias = self.relative_position_bias_table(
            self.relative_position_index)
        sim = sim + rearrange(bias, 'i j h -> h i j')

        # The tokens of masked agents are excluded as keys, for every head and query.
        if mask is not None:
            mask = rearrange(mask, 'b x y w1 w2 e l -> (b x y) e (l w1 w2)')
            mask = mask.unsqueeze(1)
            sim = sim.masked_fill(mask == 0, -float('inf'))

        attn = self.attend(sim)

        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(
            out, 'b h (l w1 w2) d -> b l w1 w2 (h d)',
            l=agent_size, w1=window_height, w2=window_width)

        out = self.to_out(out)
        return rearrange(
            out, '(b x y) l w1 w2 d -> b l x y w1 w2 d',
            b=batch, x=height, y=width)


class SwapFusionBlockMask(nn.Module):
    """One SwapFusion block: window attention, then grid attention, each followed by a feed-forward layer.

    Window attention groups neighboring cells into window_size x window_size patches; grid attention groups cells
    that lie a fixed stride apart, so that every group spans the whole map. Both attend across all agents.
    """

    def __init__(self, input_dim, mlp_dim, dim_head, window_size,
                 agent_size, drop_out):
        super().__init__()
        self.window_size = window_size

        self.window_attention = PreNormResidual(
            input_dim,
            Attention(input_dim, dim_head, drop_out,
                      agent_size, window_size))
        self.window_ffd = PreNormResidual(
            input_dim, FeedForward(input_dim, mlp_dim, drop_out))
        self.grid_attention = PreNormResidual(
            input_dim,
            Attention(input_dim, dim_head, drop_out,
                      agent_size, window_size))
        self.grid_ffd = PreNormResidual(
            input_dim, FeedForward(input_dim, mlp_dim, drop_out))

    def forward(self, x, mask=None):
        """x: (B, N, C, H, W) BEV features of N agents; mask: (B, H, W, 1, N) agent validity, or None.

        Returns the updated (B, N, C, H, W) features. H and W must be multiples of the window size."""
        ws = self.window_size

        # Window attention: each group is a patch of ws x ws neighboring cells.
        if mask is not None:
            mask_swap = rearrange(
                mask, 'b (x w1) (y w2) e l -> b x y w1 w2 e l',
                w1=ws, w2=ws)
        else:
            mask_swap = None

        x = rearrange(x, 'b m d (x w1) (y w2) -> b m x y w1 w2 d',
                       w1=ws, w2=ws)
        x = self.window_attention(x, mask=mask_swap)
        x = self.window_ffd(x)
        x = rearrange(x, 'b m x y w1 w2 d -> b m d (x w1) (y w2)')

        # Grid attention: each group takes ws x ws cells spaced H / ws and W / ws apart.
        if mask is not None:
            mask_swap = rearrange(
                mask, 'b (w1 x) (w2 y) e l -> b x y w1 w2 e l',
                w1=ws, w2=ws)
        else:
            mask_swap = None

        x = rearrange(x, 'b m d (w1 x) (w2 y) -> b m x y w1 w2 d',
                       w1=ws, w2=ws)
        x = self.grid_attention(x, mask=mask_swap)
        x = self.grid_ffd(x)
        x = rearrange(x, 'b m x y w1 w2 d -> b m d (w1 x) (w2 y)')

        return x


@MODELS.register_module()
class SwapFusionEncoder(nn.Module):
    """Cross-agent attention encoder that fuses the BEV features of all agents into one map (after CoBEVT).

    Runs the SwapFusion blocks over the (B, N, C, H, W) agent features, averages the result over the present
    agents and applies a LayerNorm and a linear layer. N must equal `agent_size`: the caller pads samples that
    have fewer agents with zero maps and marks those slots as absent in the mask.

    Args:
        channels: Number of channels C of the BEV features.
        n_head: Not used; the number of attention heads is channels // dim_head.
        n_layers: Number of SwapFusion blocks.
        window_size: Side of the attention windows in BEV cells; must divide H and W.
        agent_size: Number of agent slots N (ego plus partners).
        mlp_dim: Hidden width of the feed-forward layers.
        dim_head: Channels per attention head.
        dropout: Dropout rate of the attention and feed-forward layers.
        use_mask: Keep the attention from reading absent agents (the final average skips them regardless).
        checkpoint_layers: Run every block under gradient checkpointing in training, which lowers the memory use.
    """

    def __init__(self, channels=256, n_head=8, n_layers=3, window_size=9,
                 agent_size=5, mlp_dim=256, dim_head=32, dropout=0.1,
                 use_mask=True, checkpoint_layers=False):
        super().__init__()

        self.layers = nn.ModuleList()
        self.use_mask = use_mask
        self.checkpoint_layers = checkpoint_layers

        for _ in range(n_layers):
            block = SwapFusionBlockMask(
                input_dim=channels,
                mlp_dim=mlp_dim,
                dim_head=dim_head,
                window_size=window_size,
                agent_size=agent_size,
                drop_out=dropout)
            self.layers.append(block)

        # Output head, applied after the mean over the agents.
        self.out_norm = nn.LayerNorm(channels)
        self.out_proj = nn.Linear(channels, channels)

        # Identity initialization: at the start the head only normalizes the pooled feature.
        nn.init.eye_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, mask):
        """x: (B, N, C, H, W) BEV features of N agents, aligned in the ego frame; mask: (B, N) bool, True = present.

        Returns the fused (B, C, H, W) BEV feature."""
        B, L, C, H, W = x.shape

        if self.use_mask and mask is not None:
            # (B, N) -> (B, H, W, 1, N), the mask layout of the blocks.
            com_mask = mask.view(B, 1, 1, 1, L).expand(
                B, H, W, 1, L).float()
        else:
            com_mask = None

        for layer in self.layers:
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                # The activations of the block are not stored; it is re-run in the backward pass.
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, com_mask, use_reentrant=False,
                    preserve_rng_state=True)
            else:
                x = layer(x, mask=com_mask)

        # Mean over the present agents.
        if mask is not None:
            mask_expand = mask.float().unsqueeze(2).unsqueeze(3).unsqueeze(4)
            # (B, N, 1, 1, 1)
            x_masked = x * mask_expand
            agent_count = mask.float().sum(dim=1, keepdim=True)
            agent_count = agent_count.unsqueeze(2).unsqueeze(3).unsqueeze(4)
            agent_count = agent_count.clamp(min=1)
            x_pooled = x_masked.sum(dim=1) / agent_count.squeeze(1)
        else:
            x_pooled = x.mean(dim=1)

        # LayerNorm and the linear layer act on the last axis.
        x_pooled = rearrange(x_pooled, 'b d h w -> b h w d')
        x_pooled = self.out_norm(x_pooled)
        x_pooled = self.out_proj(x_pooled)
        x_pooled = rearrange(x_pooled, 'b h w d -> b d h w')

        return x_pooled
