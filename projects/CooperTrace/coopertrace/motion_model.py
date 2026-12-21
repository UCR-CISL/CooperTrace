"""Motion head: multi-modal trajectory forecasting for every track.

`LearnedMotion` is called by the tracking model once per frame. For each track
it reads the track query and the tracker-generated position history, plus the
fused BEV feature and lane tokens when enabled, and predicts K scored
trajectories. Gradients flow back through the track query and the BEV feature."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Output grid (H, W) of the raster-map CNN; each cell becomes one map token.
RASTER_GRID = (2, 4)


class LearnedMotion(nn.Module):
    """Motion head: K scored trajectory modes for every track of a frame.

    The track query and the GRU-encoded position history form a shared context;
    adding a learned embedding per mode gives K mode queries. Optional stages
    let the queries read lane tokens, the history, the fused BEV feature and
    the other tracks; a shared MLP then regresses one trajectory per query.

    Args:
        dim: Size D of the track query embedding.
        hidden: Width of the mode queries and of the internal layers.
        num_modes: Number of trajectory modes K.
        fut_steps: Number of future steps T per trajectory.
        cumsum: Accumulate the regressed per-step displacements into positions.
        delta_clamp: If > 0, bound in m per step on history displacements and regressed steps.
        anchor_path: .npy with anchor trajectories (K, T, 2); agent frame if agent_frame is set.
        use_map: Let the mode queries attend to lane tokens.
        map_dim: Size of a lane token.
        map_zero_init: Zero-initialize the map attention output and omit its LayerNorm.
        agent_frame: Decode in a per-track frame with +x along the heading, then rotate back.
        heading_snap: Take the heading from the nearest lane tangent when the track is on a lane.
        latent_dim: If > 0, add a CVAE latent of this size to the mode queries.
        latent_prior_p: Training probability of using the prior mean instead of a posterior sample.
        refine: With use_map, let every predicted waypoint attend to the lane tokens for a residual.
        mode_lane_bind: With use_map, add the k-th nearest lane token to mode query k.
        use_decoder: Run a transformer decoder over the mode queries.
        use_interaction: Add self-attention across the tracks of a frame.
        dec_layers: Number of decoder layers.
        dec_heads: Attention heads of the decoder, interaction and BEV attention layers.
        use_bev_attn: Let the mode queries read the fused BEV feature.
        bev_kdim: Channels of the BEV feature (0: same as hidden).
        bev_attn_mode: 'mha' attends to all BEV cells; 'deform' samples around the track position.
        bev_num_points: Sampling points per mode query in 'deform' mode.
        use_pos_hist: If False, the position history is not encoded.
        use_emb: If False, the track query is replaced by zeros in the context.
        yaw_heading: With use_pos_hist=False, take the heading from the box yaw.
        heading_from_hist: With use_pos_hist=False, still take the heading from the history.
        map_source: 'polyline' (PointNet over lane polylines) or 'raster' (CNN over a lane image).
        query_fusion: 'concat' feeds [query, history] to one layer; 'gated' gates the query term.
        query_gate_bias: Initial bias of the query gate.
        query_dropout: Training probability of closing the query gate of a track ('gated' only).
        detach_upstream: Detach the track query and the BEV feature during training.
    """

    def __init__(self, dim=128, hidden=128, num_modes=6, fut_steps=12,
                 cumsum=True, delta_clamp=0.0, anchor_path=None,
                 use_map=False, map_dim=64, map_zero_init=False,
                 agent_frame=False, heading_snap=False, latent_dim=0,
                 latent_prior_p=0.0, refine=False, mode_lane_bind=False,
                 use_decoder=False, use_interaction=False,
                 dec_layers=2, dec_heads=4,
                 use_bev_attn=False, bev_kdim=0,
                 bev_attn_mode='mha', bev_num_points=4,
                 use_pos_hist=True,
                 use_emb=True, yaw_heading=False, heading_from_hist=False,
                 map_source='polyline',
                 query_fusion='concat', query_gate_bias=5.0, query_dropout=0.0,
                 detach_upstream=False):
        super().__init__()
        assert query_fusion in ('concat', 'gated'), query_fusion
        self.query_fusion = query_fusion
        self.query_dropout = float(query_dropout)
        self.detach_upstream = bool(detach_upstream)
        self.emb_dim = dim
        assert map_source in ('polyline', 'raster'), map_source
        self.map_source = map_source
        self.use_emb = bool(use_emb)
        self.yaw_heading = bool(yaw_heading)
        self.heading_from_hist = bool(heading_from_hist)
        self.num_modes = num_modes
        self.fut_steps = fut_steps
        self.hidden = hidden
        self.use_pos_hist = use_pos_hist
        self._nh_logged = False       # forecast() logs use_pos_hist=False once
        self.latent_dim = latent_dim
        self.latent_prior_p = latent_prior_p
        if latent_dim > 0:
            # Gaussian posterior from the GT future (training) and prior from the context
            self.fut_enc = nn.GRU(2, hidden, batch_first=True)
            self.fut_to_z = nn.Linear(hidden, 2 * latent_dim)
            self.ctx_to_z = nn.Linear(hidden, 2 * latent_dim)
            # zero-init output: a no-op at initialization (same for the optional branches below)
            self.z_proj = nn.Linear(latent_dim, hidden)
            nn.init.zeros_(self.z_proj.weight)
            nn.init.zeros_(self.z_proj.bias)
        self.last_kl = None      # KL term, set by forecast() when gt_fut is given
        self.cumsum = cumsum
        self.delta_clamp = delta_clamp
        self.disp_enc = nn.GRU(2, hidden, batch_first=True)   # over history displacements
        # shared context: [track query, history encoding] -> hidden
        self.ctx = nn.Sequential(nn.Linear(dim + hidden, hidden),
                                 nn.ReLU(inplace=True))
        if self.query_fusion == 'gated':
            # zero weight: the gate starts at sigmoid(query_gate_bias) for every track
            self.q_gate = nn.Linear(hidden + dim, 1)
            nn.init.zeros_(self.q_gate.weight)
            nn.init.constant_(self.q_gate.bias, float(query_gate_bias))
        # one learned embedding per mode, added to the shared context
        self.anchor_embed = nn.Embedding(num_modes, hidden)
        nn.init.orthogonal_(self.anchor_embed.weight)
        self.anchor_embed.weight.data.mul_(0.1)
        # regression and scoring branches, shared by all modes
        self.reg_branch = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, fut_steps * 2))
        self.cls_branch = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 1))
        # anchor trajectories (K, T, 2), e.g. K-means centers of GT futures; a buffer, not trained
        bias = None
        if anchor_path is not None:
            a = np.load(anchor_path)                          # (K, T, 2)
            assert a.shape[0] == num_modes and a.shape[1] == fut_steps, \
                f'anchor {a.shape} != ({num_modes},{fut_steps},2)'
            bias = torch.tensor(a, dtype=torch.float32)
        self.register_buffer('_anchor_bias', bias)
        self.use_map = use_map
        self.map_zero_init = map_zero_init
        self.agent_frame = agent_frame
        self.heading_snap = heading_snap
        if use_map:
            # lane token = point-wise MLP, max-pooled over the points of a polyline in forecast()
            self.map_pointnet = nn.Sequential(
                nn.Linear(2, map_dim), nn.ReLU(inplace=True),
                nn.Linear(map_dim, map_dim))
            self.map_attn = nn.MultiheadAttention(
                hidden, num_heads=4, kdim=map_dim, vdim=map_dim,
                batch_first=True)
            if map_zero_init:
                # zero output projection and no LayerNorm: the map branch starts as an exact no-op
                nn.init.zeros_(self.map_attn.out_proj.weight)
                nn.init.zeros_(self.map_attn.out_proj.bias)
                self.map_norm = None
            else:
                self.map_norm = nn.LayerNorm(hidden)
            if map_source == 'raster':
                # CNN over per-track lane image crops (M, 3, S, S); GroupNorm because M can be 1
                chs = (3, 16, 32, 64, map_dim)
                self.map_cnn = nn.Sequential(
                    *[nn.Sequential(
                        nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1,
                                  bias=False),
                        nn.GroupNorm(8, chs[i + 1]), nn.ReLU(inplace=True))
                      for i in range(4)],
                    nn.AdaptiveAvgPool2d(RASTER_GRID))
                # learned positional embedding of the grid cells
                self.map_pos = nn.Parameter(
                    0.02 * torch.randn(1, RASTER_GRID[0] * RASTER_GRID[1],
                                       map_dim))
        self.mode_lane_bind = mode_lane_bind and use_map
        if self.mode_lane_bind:
            self.lane_bind = nn.Linear(map_dim, hidden)
            nn.init.zeros_(self.lane_bind.weight)
            nn.init.zeros_(self.lane_bind.bias)
        self.refine = refine and use_map
        if self.refine:
            # waypoint xy -> query -> attention over the lane tokens -> xy residual (zero-init)
            self.refine_q = nn.Linear(2, hidden)
            self.refine_attn = nn.MultiheadAttention(
                hidden, num_heads=4, kdim=map_dim, vdim=map_dim,
                batch_first=True)
            self.refine_out = nn.Linear(hidden, 2)
            nn.init.zeros_(self.refine_out.weight)
            nn.init.zeros_(self.refine_out.bias)
        self.use_decoder = use_decoder
        self.dec_layers = dec_layers
        if use_decoder:
            # per layer: mode self-attention, history cross-attention, FFN (residual, zero-init)
            self.dec_self, self.dec_cross, self.dec_ffn = (
                nn.ModuleList(), nn.ModuleList(), nn.ModuleList())
            for _ in range(dec_layers):
                sa = nn.MultiheadAttention(hidden, dec_heads, batch_first=True)
                nn.init.zeros_(sa.out_proj.weight)
                nn.init.zeros_(sa.out_proj.bias)
                ca = nn.MultiheadAttention(hidden, dec_heads, batch_first=True)
                nn.init.zeros_(ca.out_proj.weight)
                nn.init.zeros_(ca.out_proj.bias)
                ff = nn.Sequential(nn.Linear(hidden, hidden),
                                   nn.ReLU(inplace=True),
                                   nn.Linear(hidden, hidden))
                nn.init.zeros_(ff[-1].weight)
                nn.init.zeros_(ff[-1].bias)
                self.dec_self.append(sa)
                self.dec_cross.append(ca)
                self.dec_ffn.append(ff)
        self.use_interaction = use_interaction
        if use_interaction:
            # self-attention across the tracks of a frame; social_pos encodes their centered xy
            self.social_pos = nn.Linear(2, hidden)
            self.social_attn = nn.MultiheadAttention(
                hidden, dec_heads, batch_first=True)
            nn.init.zeros_(self.social_attn.out_proj.weight)
            nn.init.zeros_(self.social_attn.out_proj.bias)
        self.use_bev_attn = use_bev_attn
        self.bev_attn_mode = bev_attn_mode
        self.bev_num_points = bev_num_points
        if use_bev_attn:
            kd = bev_kdim if bev_kdim > 0 else hidden
            self.bev_kdim = kd
            if bev_attn_mode == 'deform':
                # each mode query predicts sampling offsets and weights around the track position
                self.bev_val = nn.Linear(kd, hidden)
                self.bev_off = nn.Linear(hidden, bev_num_points * 2)
                self.bev_w = nn.Linear(hidden, bev_num_points)
                self.bev_out = nn.Linear(hidden, hidden)
                nn.init.zeros_(self.bev_off.weight); nn.init.zeros_(self.bev_off.bias)
                nn.init.zeros_(self.bev_out.weight); nn.init.zeros_(self.bev_out.bias)
            else:
                # attention over all BEV cells; bev_pe encodes the cell positions
                self.bev_pe = nn.Linear(2, kd)
                self.bev_attn = nn.MultiheadAttention(
                    hidden, dec_heads, kdim=kd, vdim=kd, batch_first=True)
                nn.init.zeros_(self.bev_attn.out_proj.weight)
                nn.init.zeros_(self.bev_attn.out_proj.bias)

    def _raster_tokens(self, map_img):
        """Encode lane image crops (M, 3, S, S) into map tokens (M, 8, map_dim)."""
        f = self.map_cnn(map_img)                          # (M, map_dim, 2, 4)
        return f.flatten(2).transpose(1, 2) + self.map_pos  # (M, 8, map_dim)

    def _encode(self, emb, pos_hist):
        """Encode emb (M, D) and pos_hist (M, Tp, 2) into mode queries (M, K, hidden),
        the shared context (M, hidden) and history tokens (M, Tp - 1, hidden)."""
        if not self.use_pos_hist:
            # same context layer with a zero history encoding; no history tokens
            ctx = self.ctx(torch.cat(
                [emb, emb.new_zeros(emb.shape[0], self.hidden)], -1))
            out = emb.new_zeros(emb.shape[0], 0, self.hidden)
            return ctx[:, None, :] + self.anchor_embed.weight[None], ctx, out
        disp = pos_hist[:, 1:] - pos_hist[:, :-1]             # (M, Tp-1, 2)
        if self.delta_clamp > 0:      # clip jumps caused by association errors
            disp = disp.clamp(-self.delta_clamp, self.delta_clamp)
        out, h = self.disp_enc(disp)                          # out (M, Tp-1, hidden)
        if not self.use_emb:   # history-only context
            emb = torch.zeros_like(emb)
        if self.query_fusion == 'gated':
            # ctx = ReLU(W_h h + b + g * W_q emb); W_q, W_h are the column blocks of the ctx Linear
            lin = self.ctx[0]; D = self.emb_dim
            pre_h = F.linear(h[0], lin.weight[:, D:], lin.bias)
            q = F.linear(emb, lin.weight[:, :D])
            g = torch.sigmoid(self.q_gate(torch.cat([h[0], emb], -1)))  # (M, 1)
            if self.training and self.query_dropout > 0:
                g = g * (torch.rand_like(g) >= self.query_dropout).to(g.dtype)
            self.last_gate = g.detach()
            ctx = F.relu(pre_h + g * q)
        else:
            ctx = self.ctx(torch.cat([emb, h[0]], -1))        # (M, hidden)
        # mode query = shared context + mode embedding
        return ctx[:, None, :] + self.anchor_embed.weight[None], ctx, out

    def forecast(self, emb, pos_hist, map_pts=None, map_mask=None,
                 gt_fut=None, map_pts_wide=None, map_mask_wide=None,
                 cur_pos=None, bev_kv=None, bev_pos=None,
                 bev_hw=None, bev_range=None, map_img=None, yaw=None):
        """Forecast K modes for M tracks. emb (M, D): track queries; pos_hist (M, Tp, 2): xy history
        (oldest first, last row = current position). Returns traj (M, K, T, 2), xy offsets from the
        current position, and mode logits (M, K). All xy: ego frame at the current time step."""
        self.last_kl = None
        if self.detach_upstream and self.training:   # no forecast gradient into perception
            emb = emb.detach()
            bev_kv = bev_kv.detach() if bev_kv is not None else None
        if emb.shape[0] == 0:
            return (emb.new_zeros(0, self.num_modes, self.fut_steps, 2),
                    emb.new_zeros(0, self.num_modes))
        if not self.use_pos_hist and not self._nh_logged:
            self._nh_logged = True
            ph = None if pos_hist is None else tuple(pos_hist.shape)
            print(f'[LearnedMotion] use_pos_hist=False ACTIVE: pos_hist {ph} '
                  f'IGNORED (no disp/GRU encoding, no displacement heading -> '
                  f'agent_frame identity); ctx = track-query emb only through '
                  f'the shared ctx Linear (zeros history half).', flush=True)
        R = None
        disp_heading = self.agent_frame and (self.use_pos_hist or (self.heading_from_hist and pos_hist is not None))
        yaw_heading = (self.agent_frame and not self.use_pos_hist
                       and self.yaw_heading and yaw is not None)
        if disp_heading or yaw_heading:
            if disp_heading:
                # heading = displacement over the last 3 steps
                v = pos_hist[:, -1, :] - pos_hist[:, -4, :]       # (M, 2)
                sp = v.norm(dim=-1, keepdim=True)
                if (self.heading_snap and map_pts is not None
                        and map_pts.shape[1] > 0):
                    # snap to the lane tangent at the nearest lane point
                    Mn, L, P, _ = map_pts.shape
                    d2 = map_pts.pow(2).sum(-1)                   # (M, L, P) distance^2 to track
                    d2 = d2.masked_fill(map_mask[:, :, None], float('inf'))
                    flat = d2.view(Mn, -1).argmin(1)
                    li, pi = flat // P, flat % P
                    ar = torch.arange(Mn, device=v.device)
                    near_d = d2.view(Mn, -1).gather(
                        1, flat[:, None]).sqrt()                  # (M, 1)
                    tan = (map_pts[ar, li, (pi + 1).clamp(max=P - 1)]
                           - map_pts[ar, li, (pi - 1).clamp(min=0)])
                    tan = tan / tan.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    dot = (tan * v).sum(-1, keepdim=True)
                    tan = torch.where(dot < 0, -tan, tan)         # point along the motion
                    cosang = dot.abs() / sp.clamp(min=1e-6)
                    # moving, within 3 m of the lane and within 30 degrees of its direction
                    ok = (sp > 0.15) & (near_d < 3.0) & (cosang > 0.866)
                    v = torch.where(ok, tan * sp, v)
                # tracks that moved less than 0.15 m keep the ego-frame axes
                c = torch.where(sp > 0.15, v[:, :1] / sp, torch.ones_like(sp))
                s = torch.where(sp > 0.15, v[:, 1:] / sp, torch.zeros_like(sp))
            else:
                # heading = box yaw (M,) in the ego frame, radians
                yw = yaw.reshape(-1, 1).to(emb.dtype)
                c, s = torch.cos(yw), torch.sin(yw)
            # R rotates ego-frame vectors into the agent frame (+x = heading); R^T rotates back
            R = torch.stack([torch.cat([c, s], -1),
                             torch.cat([-s, c], -1)], dim=1)  # (M, 2, 2)
            if pos_hist is not None:
                pos_hist = torch.einsum('mij,mpj->mpi', R, pos_hist)
            if map_pts is not None:
                map_pts = torch.einsum('mij,mlpj->mlpi', R, map_pts)
            if map_pts_wide is not None:
                map_pts_wide = torch.einsum('mij,mlpj->mlpi', R,
                                            map_pts_wide)
            if map_img is not None:
                # rotate the crop into the agent frame (crop axes: column = +y, row = -x)
                z = torch.zeros_like(c)
                th = torch.stack([torch.cat([c, -s, z], -1),
                                  torch.cat([s, c, z], -1)], dim=1)  # (M, 2, 3)
                grid = F.affine_grid(th, list(map_img.shape),
                                     align_corners=False)
                map_img = F.grid_sample(map_img, grid, mode='bilinear',
                                        padding_mode='zeros',
                                        align_corners=False)
        q, ctx, hist_out = self._encode(emb, pos_hist)        # q (M, K, hidden)
        ctx_summary = ctx                                     # (M, hidden); ctx is reassigned below
        if self.latent_dim > 0:
            mu_c, lv_c = self.ctx_to_z(ctx).chunk(2, -1)
            lv_c = lv_c.clamp(-8, 8)
            if gt_fut is not None:
                # gt_fut (M, T, 2): ground-truth future in the convention of traj (training only)
                gf = gt_fut
                if R is not None:
                    gf = torch.einsum('mij,mtj->mti', R, gf)
                gdisp = torch.cat([gf[:, :1], gf[:, 1:] - gf[:, :-1]], 1)
                _, hf = self.fut_enc(gdisp)
                mu_f, lv_f = self.fut_to_z(hf[0]).chunk(2, -1)
                lv_f = lv_f.clamp(-8, 8)
                z = mu_f + torch.randn_like(mu_f) * (0.5 * lv_f).exp()
                if self.latent_prior_p > 0:
                    use_p = (torch.rand(z.shape[0], 1, device=z.device)
                             < self.latent_prior_p)
                    z = torch.where(use_p, mu_c.detach(), z)
                # KL(prior || posterior), mean over latent dimensions and tracks
                self.last_kl = 0.5 * (
                    (lv_f - lv_c)
                    + ((lv_c - lv_f).exp() - 1.0)
                    + (mu_c - mu_f).pow(2) / lv_f.exp()).mean()
            else:
                z = mu_c
            q = q + self.z_proj(z)[:, None, :]
        tok = safe_mask = all_pad = None
        raster = self.map_source == 'raster' and map_img is not None
        if self.use_map and (raster or (map_pts is not None
                                        and map_pts.shape[1] > 0)):
            if raster:   # map_img (M, 3, S, S) -> tokens (M, 8, map_dim), none padded
                tok = self._raster_tokens(map_img)
                if map_mask is None:
                    map_mask = torch.zeros(tok.shape[:2], dtype=torch.bool,
                                           device=tok.device)
            else:
                # map_pts (M, L, P, 2): track-relative lane points; map_mask (M, L): True = padding
                tok = self.map_pointnet(map_pts).max(dim=2).values  # (M, L, map_dim)
            # a fully padded row would give NaN attention: unmask it here, zero its output below
            all_pad = map_mask.all(dim=1)                       # (M,)
            safe_mask = map_mask & ~all_pad[:, None]
            ctx, _ = self.map_attn(q, tok, tok,
                                   key_padding_mask=safe_mask)
            ctx = torch.where(all_pad[:, None, None], torch.zeros_like(ctx),
                              ctx)
            q = q + ctx if self.map_norm is None else self.map_norm(q + ctx)
            # mode k also receives the k-th lane token (lanes are passed nearest first)
            if self.mode_lane_bind and not raster:
                Km, Lt = self.num_modes, tok.shape[1]
                bi = torch.arange(Km, device=tok.device).clamp(max=Lt - 1)
                bind = tok[:, bi, :]                        # (M, K, map_dim)
                pad = map_mask[:, bi] | all_pad[:, None]
                bind = bind.masked_fill(pad[:, :, None], 0.0)
                q = q + self.lane_bind(bind)
        if self.use_decoder:
            # memory = history tokens + context token; every track is decoded independently
            mem = torch.cat([hist_out, ctx_summary[:, None, :]], dim=1)  # (M, Tp, hidden)
            for i in range(self.dec_layers):
                q = q + self.dec_self[i](q, q, q, need_weights=False)[0]
                q = q + self.dec_cross[i](q, mem, mem,
                                          need_weights=False)[0]
                q = q + self.dec_ffn[i](q)
        if (self.use_bev_attn and bev_kv is not None and bev_kv.shape[0] > 0):
            # bev_kv (H*W, C): fused BEV feature of the frame, flattened with x along H, y along W
            Mb, Kb = q.shape[0], q.shape[1]
            if (self.bev_attn_mode == 'deform' and bev_hw is not None
                    and bev_range is not None):
                # bev_hw = (H, W); bev_range = (xmin, ymin, xmax, ymax) in meters, ego frame
                Hs, Ws = int(bev_hw[0]), int(bev_hw[1])
                val = self.bev_val(bev_kv).permute(1, 0).reshape(
                    1, self.hidden, Hs, Ws)                    # (1, hidden, H, W)
                base = (cur_pos if cur_pos is not None
                        else pos_hist[:, -1, :]).detach()      # (M, 2) current xy, ego frame
                off = self.bev_off(q).view(Mb, Kb, self.bev_num_points, 2)
                w = self.bev_w(q).softmax(-1)                  # (M, K, pts)
                samp = base[:, None, None, :] + off            # (M, K, pts, 2) meters
                xmin, ymin, xmax, ymax = bev_range
                nx = (samp[..., 0] - xmin) / (xmax - xmin) * 2 - 1   # normalized x, along H
                ny = (samp[..., 1] - ymin) / (ymax - ymin) * 2 - 1   # normalized y, along W
                grid = torch.stack([ny, nx], -1).reshape(            # grid_sample order: (W, H)
                    1, Mb * Kb * self.bev_num_points, 1, 2)
                s = F.grid_sample(val, grid, mode='bilinear',
                                  padding_mode='zeros', align_corners=False)
                s = s[0, :, :, 0].permute(1, 0).view(
                    Mb, Kb, self.bev_num_points, self.hidden)
                s = (s * w[..., None]).sum(2)                  # (M, K, hidden)
                q = q + self.bev_out(s)
            else:
                # bev_pos (H*W, 2): cell centers in meters, ego frame; bev_pe adds them to the keys
                keys = bev_kv
                if bev_pos is not None:
                    keys = keys + self.bev_pe(bev_pos)         # (H*W, kdim)
                qf = q.reshape(1, Mb * Kb, self.hidden)        # (1, M*K, hidden)
                ba = self.bev_attn(qf, keys[None], bev_kv[None],
                                   need_weights=False)[0]      # (1, M*K, hidden)
                q = q + ba.view(Mb, Kb, self.hidden)
        if (self.use_interaction and cur_pos is not None
                and q.shape[0] >= 2):
            # cur_pos (M, 2): current xy in the ego frame; the result is added to every mode
            pe = self.social_pos(cur_pos - cur_pos.mean(0, keepdim=True))
            si = q.mean(1) + pe                              # (M, hidden)
            s = self.social_attn(si[None], si[None], si[None],
                                 need_weights=False)[0][0]   # (M, hidden)
            q = q + s[:, None, :]
        M = q.shape[0]
        delta = self.reg_branch(q).view(M, self.num_modes, self.fut_steps, 2)
        if self.delta_clamp > 0:      # smooth bound on the regressed steps
            c = self.delta_clamp
            delta = c * torch.tanh(delta / c)
        traj = torch.cumsum(delta, dim=2) if self.cumsum else delta
        if self._anchor_bias is not None:   # each mode is a residual to its anchor
            traj = traj + self._anchor_bias[None]
        if self.refine and (tok is not None or map_pts_wide is not None):
            # each waypoint queries the lane tokens, or the wider lane set (map_pts_wide) if given
            if map_pts_wide is not None and map_pts_wide.shape[1] > 0:
                rtok = self.map_pointnet(map_pts_wide).max(dim=2).values
                r_allpad = map_mask_wide.all(dim=1)
                r_mask = map_mask_wide & ~r_allpad[:, None]
            else:
                rtok, r_allpad, r_mask = tok, all_pad, safe_mask
            K, T = self.num_modes, self.fut_steps
            rq = self.refine_q(traj.reshape(M, K * T, 2))       # (M, K*T, hidden)
            ra, _ = self.refine_attn(rq, rtok, rtok,
                                     key_padding_mask=r_mask)
            res = self.refine_out(ra).view(M, K, T, 2)
            res = torch.where(r_allpad[:, None, None, None],
                              torch.zeros_like(res), res)
            traj = traj + res
        logits = self.cls_branch(q).squeeze(-1)               # (M, K)
        if R is not None:                   # agent frame -> ego frame
            traj = torch.einsum('mji,mktj->mkti', R, traj)
        return traj, logits

    def forward(self, emb, pos_hist):
        """Return the first-step offset (M, 2) of the highest-scoring mode of each track."""
        if emb.shape[0] == 0:
            return emb.new_zeros(0, 2)
        traj, logits = self.forecast(emb, pos_hist)
        best = logits.argmax(1)                               # (M,)
        M = emb.shape[0]
        return traj[torch.arange(M, device=emb.device), best, 0]   # (M, 2)
