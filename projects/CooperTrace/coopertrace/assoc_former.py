"""Positional encoding shared by the tracker modules."""
import torch


def fourier_pe(xy: torch.Tensor, num_bands: int = 8, max_range: float = 160.0):
    """Sine / cosine features of BEV positions: (N, 2) meters -> (N, 4 * num_bands)."""
    freqs = (2.0 ** torch.arange(num_bands, device=xy.device)) * torch.pi / max_range
    ang = xy[:, :, None] * freqs[None, None, :]          # (N, 2, num_bands)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(1)
