"""STTF: warps per-agent BEV features with the agent-to-ego transform.

The 4x4 transform is reduced to a 2D affine map on the BEV grid and applied with a differentiable bilinear
warp. The cooperative LiDAR + camera detector applies it to the partners' camera BEV features.
Adapted from CoBEVT (corpbevt.py and sub_modules/torch_transformation_utils.py under opv2v/opencood/models).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def get_discretized_transformation_matrix(matrix, discrete_ratio,
                                          downsample_rate):
    """Reduce (B, N, 4, 4) transforms to (B, N, 2, 3) affine matrices on the BEV grid.

    Keeps the x/y rows and the x, y and translation columns; the translation is converted from meters to cells."""
    matrix = matrix[:, :, [0, 1], :][:, :, :, [0, 1, 3]]
    matrix[:, :, :, -1] = (
        matrix[:, :, :, -1] / (discrete_ratio * downsample_rate))
    return matrix.float()


def _torch_inverse_cast(input):
    """Matrix inverse; inputs that are not float32 / float64 are inverted in float32 and cast back."""
    dtype = input.dtype
    if dtype not in (torch.float32, torch.float64):
        dtype = torch.float32
    return torch.inverse(input.to(dtype)).to(input.dtype)


def normal_transform_pixel(height, width, device, dtype, eps=1e-14):
    """Return the (1, 3, 3) matrix that maps pixel coordinates (x, y, 1) of a height x width map to [-1, 1]."""
    tr_mat = torch.tensor(
        [[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]],
        device=device, dtype=dtype)
    width_denom = eps if width == 1 else width - 1.0
    height_denom = eps if height == 1 else height - 1.0
    tr_mat[0, 0] = tr_mat[0, 0] * 2.0 / width_denom
    tr_mat[1, 1] = tr_mat[1, 1] * 2.0 / height_denom
    return tr_mat.unsqueeze(0)


def normalize_homography(dst_pix_trans_src_pix, dsize_src, dsize_dst=None):
    """Express a (B, 3, 3) pixel-space transform (source -> destination) in normalized [-1, 1] coordinates.

    dsize_src and dsize_dst are the (H, W) sizes of the two maps; dsize_dst defaults to dsize_src."""
    if dsize_dst is None:
        dsize_dst = dsize_src
    src_h, src_w = dsize_src
    dst_h, dst_w = dsize_dst
    device = dst_pix_trans_src_pix.device
    dtype = dst_pix_trans_src_pix.dtype

    src_norm_trans_src_pix = normal_transform_pixel(
        src_h, src_w, device, dtype).to(dst_pix_trans_src_pix)
    src_pix_trans_src_norm = _torch_inverse_cast(src_norm_trans_src_pix)
    dst_norm_trans_dst_pix = normal_transform_pixel(
        dst_h, dst_w, device, dtype).to(dst_pix_trans_src_pix)

    dst_norm_trans_src_norm = (
        dst_norm_trans_dst_pix
        @ (dst_pix_trans_src_pix @ src_pix_trans_src_norm))
    return dst_norm_trans_src_norm


def get_rotation_matrix2d(M, dsize):
    """Return the (B, 2, 3) affine matrix that applies the 2x2 block of M about the map center.

    M: (B, 2, 3); dsize: (H, W) of the map. The translation column of M is ignored."""
    H, W = dsize
    B = M.shape[0]
    center = torch.tensor(
        [W / 2, H / 2], dtype=M.dtype, device=M.device).unsqueeze(0)

    eye = torch.eye(3, device=M.device, dtype=M.dtype).unsqueeze(0).repeat(
        B, 1, 1)

    shift_m = eye.clone()
    shift_m[:, :2, 2] = center

    shift_m_inv = eye.clone()
    shift_m_inv[:, :2, 2] = -center

    rotat_m = eye.clone()
    rotat_m[:, :2, :2] = M[:, :2, :2]

    affine_m = shift_m @ rotat_m @ shift_m_inv
    return affine_m[:, :2, :]


def get_transformation_matrix(M, dsize):
    """Return the (B, 2, 3) pixel-space affine for M: its 2x2 block applied about the map center, plus its translation.

    M: (B, 2, 3) with the translation in cells; dsize: (H, W) of the map."""
    T = get_rotation_matrix2d(M, dsize)
    T[..., 2] += M[..., 2]
    return T


def convert_affinematrix_to_homography(A):
    """Pad (B, 2, 3) affine matrices to (B, 3, 3) by appending the row (0, 0, 1)."""
    H = F.pad(A, [0, 0, 0, 1], 'constant', value=0.0)
    H[..., -1, -1] += 1.0
    return H


def warp_affine(src, M, dsize, mode='bilinear', padding_mode='zeros',
                align_corners=True):
    """Warp (B, C, H, W) maps with (B, 2, 3) affine matrices M that map source pixels to output pixels.

    dsize is the (H, W) of the output. Sampling uses F.grid_sample; the result is float32."""
    B, C, H, W = src.size()
    M_3x3 = convert_affinematrix_to_homography(M)
    dst_norm_trans_src_norm = normalize_homography(M_3x3, (H, W), dsize)
    src_norm_trans_dst_norm = _torch_inverse_cast(dst_norm_trans_src_norm)
    grid = F.affine_grid(
        src_norm_trans_dst_norm[:, :2, :],
        [B, C, dsize[0], dsize[1]],
        align_corners=align_corners)
    return F.grid_sample(
        src.float(), grid.float(),
        align_corners=align_corners, mode=mode,
        padding_mode=padding_mode)


class STTF(nn.Module):
    """Warps the BEV feature of every agent with its agent-to-ego transform (the STTF module of CoBEVT).

    Only the upper-left 2x2 block and the x/y translation of each 4x4 transform are used. The warp is bilinear;
    output cells that map outside the source map are zero.

    Args:
        discrete_ratio: Size of a BEV cell in meters.
        downsample_rate: Factor multiplied onto discrete_ratio; the cell size of the warped map is their product.
    """

    def __init__(self, discrete_ratio, downsample_rate):
        super().__init__()
        self.discrete_ratio = discrete_ratio
        self.downsample_rate = downsample_rate

    def forward(self, x, spatial_correction_matrix):
        """x: (B, N, C, H, W) BEV features, one map per agent; spatial_correction_matrix: (B, N, 4, 4) agent-to-ego
        transforms. Returns the warped (B, N, C, H, W) features."""
        dist_correction_matrix = get_discretized_transformation_matrix(
            spatial_correction_matrix.clone(),
            self.discrete_ratio,
            self.downsample_rate)

        # The warp runs on the transposed map with the H axis reversed (CoBEVT image layout).
        x = rearrange(x, 'b l c h w -> b l c w h')
        x = torch.flip(x, dims=(4,))

        B, L, C, H, W = x.shape

        T = get_transformation_matrix(
            dist_correction_matrix.reshape(-1, 2, 3), (H, W))
        cav_features = warp_affine(
            x.reshape(-1, C, H, W), T, (H, W))
        cav_features = cav_features.reshape(B, L, C, H, W)

        # Back to the input layout.
        x = torch.flip(cav_features, dims=(4,))
        x = rearrange(x, 'b l c w h -> b l c h w')

        return x
