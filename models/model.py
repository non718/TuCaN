import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.corenet import CoreNet
import torch
import torch.nn as nn
import torch.nn.functional as F


def log1p_transform(x):
    pos = torch.log1p(x.clamp(min=0))
    neg = torch.log1p((-x).clamp(min=0))
    return torch.where(x >= 0, pos, -neg)


def log1p_inverse(x):
    _EXP_MAX = 20.0
    pos = torch.expm1(x.clamp(min=0, max=_EXP_MAX))
    neg = torch.expm1((-x).clamp(min=0, max=_EXP_MAX))
    return torch.where(x >= 0, pos, -neg)


def cbrt_transform(x):
    pos = x.clamp(min=1e-12).pow(1.0 / 3.0)
    neg = (-x).clamp(min=1e-12).pow(1.0 / 3.0)
    return torch.where(x >= 0, pos, -neg)


def cbrt_inverse(x):
    return x * x * x


def dlog_transform(x):
    pos = torch.log1p(torch.log1p(x.clamp(min=0)))
    neg = torch.log1p(torch.log1p((-x).clamp(min=0)))
    return torch.where(x >= 0, pos, -neg)


def dlog_inverse(x):
    _EXP_MAX = 20.0
    pos_inner = torch.expm1(x.clamp(min=0, max=_EXP_MAX))
    neg_inner = torch.expm1((-x).clamp(min=0, max=_EXP_MAX))
    pos = torch.expm1(pos_inner.clamp(max=_EXP_MAX))
    neg = torch.expm1(neg_inner.clamp(max=_EXP_MAX))
    return torch.where(x >= 0, pos, -neg)


class CausalConv3d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.temporal_pad = kernel_size - 1
        self.spatial_pad = kernel_size // 2
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, padding=0)

    def forward(self, x):
        x = F.pad(x, (self.spatial_pad, self.spatial_pad,
                       self.spatial_pad, self.spatial_pad,
                       self.temporal_pad, 0))
        return self.conv(x)


class ReconRefiner(nn.Module):
    def __init__(self, in_ch=3, hidden_ch=16):
        super().__init__()
        self.conv1 = CausalConv3d(in_ch, hidden_ch, 3)
        self.conv2 = CausalConv3d(hidden_ch, hidden_ch, 3)
        self.out_conv = CausalConv3d(hidden_ch, in_ch, 3)
        nn.init.zeros_(self.out_conv.conv.weight)
        nn.init.zeros_(self.out_conv.conv.bias)

    def _refine(self, x):
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        return self.out_conv(h)

    def forward(self, recon):
        x = recon.permute(0, 4, 1, 2, 3)
        if self.training:
            h = torch.utils.checkpoint.checkpoint(self._refine, x, use_reentrant=False)
        else:
            h = self._refine(x)
        return (x + h).permute(0, 2, 3, 4, 1)


class FrameEncoder(nn.Module):
    def __init__(self, in_channels=6, out_channels=64, film_dim=256,
                 target_h=64, target_w=64, fe_base_ch=128):
        super().__init__()
        self.target_h = target_h
        self.target_w = target_w
        c1, c2, c3 = fe_base_ch, fe_base_ch * 2, fe_base_ch * 4

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, 1, 1),
            nn.GroupNorm(8, c1),
            nn.GELU(),
            ResBlock2d(c1),
            ResBlock2d(c1),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, 2, 1),
            nn.GroupNorm(8, c2),
            nn.GELU(),
            ResBlock2d(c2),
            ResBlock2d(c2),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, 1, 1),
            nn.GroupNorm(8, c3),
            nn.GELU(),
            ResBlock2d(c3),
        )

        self.cond_head = nn.Sequential(
            nn.Conv2d(c2 + c3, c2, 3, 1, 1),
            nn.GroupNorm(8, c2),
            nn.GELU(),
            nn.Conv2d(c2, out_channels, 1),
        )

        self.film_pool = nn.AdaptiveAvgPool2d(1)
        self.film_fc = nn.Sequential(
            nn.Linear(c3, film_dim),
            nn.GELU(),
            nn.Linear(film_dim, film_dim),
        )

    def forward(self, frames):
        s1 = self.stage1(frames)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)

        cond = self.cond_head(torch.cat([s2, s3], dim=1))
        if cond.shape[2] != self.target_h or cond.shape[3] != self.target_w:
            cond = F.interpolate(cond, size=(self.target_h, self.target_w),
                                 mode='bilinear', align_corners=False)

        film_feat = self.film_fc(self.film_pool(s3).flatten(1))
        return cond, film_feat, s1, s2


def batch_qr(M):
    Q, R = torch.linalg.qr(M)
    sign = torch.sign(R.diagonal(dim1=-2, dim2=-1))
    sign[sign == 0] = 1
    return Q * sign.unsqueeze(-2)


class ResBlock2d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv(x))


class SEBlock(nn.Module):
    def __init__(self, ch, reduction=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // reduction),
            nn.GELU(),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(self.pool(x).flatten(1)).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResBlock1d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv(x))


class DeltaNet(nn.Module):
    def __init__(self, in_channels, H, rank_h, W, rank_w, C, rank_c,
                 enc_ch=64, n_res=2, film_dim=0):
        super().__init__()
        self.H, self.rank_h = H, rank_h
        self.W, self.rank_w = W, rank_w
        self.C, self.rank_c = C, rank_c
        self.enc_stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.enc_body = nn.Sequential(
            nn.Conv2d(64, enc_ch, 3, 1, 1),
            nn.GroupNorm(8, enc_ch),
            nn.GELU(),
            *[ResBlock2d(enc_ch) for _ in range(n_res)],
            SEBlock(enc_ch),
        )
        self.use_film = film_dim > 0
        if self.use_film:
            self.film = nn.Sequential(
                nn.Linear(film_dim, enc_ch * 2),
            )
        branch_in = enc_ch * 2
        self.uh_branch = nn.Sequential(
            nn.Conv1d(branch_in, enc_ch, 3, padding=1),
            nn.GroupNorm(8, enc_ch),
            nn.GELU(),
            ResBlock1d(enc_ch),
            ResBlock1d(enc_ch),
            nn.Conv1d(enc_ch, rank_h, 1),
        )
        self.uw_branch = nn.Sequential(
            nn.Conv1d(branch_in, enc_ch, 3, padding=1),
            nn.GroupNorm(8, enc_ch),
            nn.GELU(),
            ResBlock1d(enc_ch),
            ResBlock1d(enc_ch),
            nn.Conv1d(enc_ch, rank_w, 1),
        )
        self.uc_branch = nn.Sequential(
            nn.Linear(branch_in, enc_ch),
            nn.LayerNorm(enc_ch),
            nn.GELU(),
            nn.Linear(enc_ch, 64),
            nn.GELU(),
            nn.Linear(64, C * rank_c),
        )

    def forward(self, frames, film_feat=None):
        B = frames.shape[0]

        x = self.enc_stem(frames)
        feat = self.enc_body(x)
        if self.use_film and film_feat is not None:
            params = self.film(film_feat)
            gamma, beta = params.chunk(2, dim=1)
            feat = feat * (1 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        uh_mean = feat.mean(dim=3)
        uh_max = feat.amax(dim=3)
        uh_feat = torch.cat([uh_mean, uh_max], dim=1)
        delta_uh = self.uh_branch(uh_feat).permute(0, 2, 1)
        uw_mean = feat.mean(dim=2)
        uw_max = feat.amax(dim=2)
        uw_feat = torch.cat([uw_mean, uw_max], dim=1)
        delta_uw = self.uw_branch(uw_feat).permute(0, 2, 1)
        uc_mean = feat.mean(dim=[2, 3])
        uc_max = feat.amax(dim=[2, 3])
        uc_feat = torch.cat([uc_mean, uc_max], dim=1)
        delta_uc = self.uc_branch(uc_feat).view(B, self.C, self.rank_c)

        return delta_uh, delta_uw, delta_uc


class TuCaN(nn.Module):
    def __init__(self, tucker_rank, img_shape, target_T,
                 cond_ch=16, film_dim=256,
                 base_ch=64, n_enc_res=2,
                 n_spatial_bases=32, temporal_ch=128, n_temporal_res=2,
                 n_attn_layers=2, n_heads=4, spatial_pool=8, n_refine_res=1,
                 delta_enc_ch=128, delta_n_res=4, fe_base_ch=128,
                 factor_ch_mult=2, factor_n_res=5,
                 use_motion_hint=True,
                 predict_space="raw",
                 refiner_ch=32,
                 dropout=0.0,
                 causal=True):
        super(TuCaN, self).__init__()
        self.tucker_rank = tucker_rank
        self.img_shape = img_shape
        self.target_T = target_T
        self.use_motion_hint = use_motion_hint
        self.predict_space = predict_space
        self.drop = nn.Dropout(dropout)

        C, H, W = img_shape
        rank_h, rank_w, rank_c = tucker_rank

        self.base_uh = nn.Parameter(torch.randn(H, rank_h) * 0.1)
        self.base_uw = nn.Parameter(torch.randn(W, rank_w) * 0.1)
        self.base_uc = nn.Parameter(torch.randn(C, rank_c) * 0.1)

        fe_in_ch = 3 * C if use_motion_hint else 2 * C
        self.frame_encoder = FrameEncoder(
            in_channels=fe_in_ch, out_channels=cond_ch,
            film_dim=film_dim,
            target_h=rank_h, target_w=rank_w,
            fe_base_ch=fe_base_ch,
        )
        fh_ch = fe_base_ch * factor_ch_mult
        s2_ch = fe_base_ch * 2
        self.factor_fuse = nn.Sequential(
            nn.Conv2d(fe_base_ch + s2_ch, fh_ch, 1),
            nn.GroupNorm(8, fh_ch), nn.SiLU(),
            ResBlock2d(fh_ch),
        )
        self.factor_film = nn.Linear(film_dim, fh_ch * 2)
        nn.init.zeros_(self.factor_film.weight)
        nn.init.zeros_(self.factor_film.bias)
        uh_res_blocks = [ResBlock1d(fh_ch) for _ in range(factor_n_res)]
        uw_res_blocks = [ResBlock1d(fh_ch) for _ in range(factor_n_res)]
        self.uh_head = nn.Sequential(
            nn.Conv1d(fh_ch * 2, fh_ch, 3, padding=1),
            nn.GroupNorm(8, fh_ch), nn.SiLU(),
            *uh_res_blocks,
            nn.Conv1d(fh_ch, rank_h, 1),
            nn.Conv1d(rank_h, rank_h, 3, padding=1),
            nn.GroupNorm(min(8, rank_h), rank_h), nn.SiLU(),
            nn.Conv1d(rank_h, rank_h, 1),
            nn.Conv1d(rank_h, rank_h, 1),
        )
        self.uw_head = nn.Sequential(
            nn.Conv1d(fh_ch * 2, fh_ch, 3, padding=1),
            nn.GroupNorm(8, fh_ch), nn.SiLU(),
            *uw_res_blocks,
            nn.Conv1d(fh_ch, rank_w, 1),
            nn.Conv1d(rank_w, rank_w, 3, padding=1),
            nn.GroupNorm(min(8, rank_w), rank_w), nn.SiLU(),
            nn.Conv1d(rank_w, rank_w, 1),
            nn.Conv1d(rank_w, rank_w, 1),
        )
        uc_h1 = max(128, fh_ch * 2)
        uc_h2 = max(64, fh_ch)
        out_c = C * rank_c
        self.uc_head = nn.Sequential(
            nn.Linear(film_dim, uc_h1), nn.SiLU(),
            nn.Linear(uc_h1, uc_h2), nn.SiLU(),
            nn.Linear(uc_h2, out_c),
            nn.Linear(out_c, out_c), nn.SiLU(),
            nn.Linear(out_c, out_c),
            nn.Linear(out_c, out_c),
        )
        self.anchor_proj = nn.Sequential(
            nn.Conv2d(rank_c, cond_ch, 1),
            nn.GroupNorm(8, cond_ch), nn.SiLU(),
        )
        self.anchor_fuse = nn.Sequential(
            nn.Conv2d(cond_ch * 2, cond_ch, 1),
            nn.GroupNorm(8, cond_ch), nn.SiLU(),
        )
        self.corenet = CoreNet(
            in_channels=cond_ch,
            target_T=target_T,
            n_spatial_bases=n_spatial_bases,
            base_ch=base_ch, n_enc_res=n_enc_res,
            temporal_ch=temporal_ch, n_temporal_res=n_temporal_res,
            n_attn_layers=n_attn_layers, n_heads=n_heads,
            spatial_pool=spatial_pool, n_refine_res=n_refine_res,
            film_dim=film_dim,
            dropout=dropout,
            causal=causal,
        )
        self.core_post_refine = nn.Sequential(
            nn.Conv2d(target_T, target_T, 3, 1, 1),
            nn.Conv2d(target_T, target_T, 1),
        )
        nn.init.zeros_(self.core_post_refine[-1].weight)
        nn.init.zeros_(self.core_post_refine[-1].bias)

        C_img = img_shape[0]
        self.recon_refiner = ReconRefiner(in_ch=C_img, hidden_ch=refiner_ch)

    def forward(self, frames):
        B = frames.shape[0]
        C = self.img_shape[0]
        if self.use_motion_hint:
            motion_hint = (frames[:, C:] - frames[:, :C]).abs()
            fe_input = torch.cat([frames, motion_hint], dim=1)
        else:
            fe_input = frames
        cond, film_feat, s1, s2 = self.frame_encoder(fe_input)
        s2_up = F.interpolate(s2, size=s1.shape[2:], mode='bilinear', align_corners=False)
        factor_feat = self.factor_fuse(torch.cat([s1, s2_up], dim=1))
        fp = self.factor_film(film_feat)
        gamma, beta = fp.chunk(2, dim=1)
        factor_feat = factor_feat * (1 + gamma[..., None, None]) + beta[..., None, None]
        uh_feat = torch.cat([factor_feat.mean(dim=3), factor_feat.amax(dim=3)], dim=1)
        delta_uh = self.uh_head(uh_feat).permute(0, 2, 1)
        uw_feat = torch.cat([factor_feat.mean(dim=2), factor_feat.amax(dim=2)], dim=1)
        delta_uw = self.uw_head(uw_feat).permute(0, 2, 1)

        delta_uc = self.uc_head(film_feat).view(B, C, self.tucker_rank[2])

        raw_uh = self.base_uh.unsqueeze(0).expand(B, -1, -1) + delta_uh
        raw_uw = self.base_uw.unsqueeze(0).expand(B, -1, -1) + delta_uw
        raw_uc = self.base_uc.unsqueeze(0).expand(B, -1, -1) + delta_uc
        uh = batch_qr(raw_uh)
        uw = batch_qr(raw_uw)
        uc = batch_qr(raw_uc)
        uh_d, uw_d, uc_d = uh.detach(), uw.detach(), uc.detach()
        gt_t0 = frames[:, :C].permute(0, 2, 3, 1)
        anchor_core = torch.einsum('bhwc,bhj,bwk,bcl->bjkl', gt_t0, uh_d, uw_d, uc_d)
        anchor_cond = self.anchor_proj(anchor_core.permute(0, 3, 1, 2))
        cond_fused = self.anchor_fuse(torch.cat([cond, anchor_cond], dim=1))
        cond_fused = self.drop(cond_fused)
        delta_core = self.corenet(cond_fused, None).unsqueeze(-1)
        anchor_t0 = anchor_core.unsqueeze(1)
        merged = anchor_t0 + delta_core
        merged_2d = merged.squeeze(-1)
        pred_core_raw = (merged_2d + self.core_post_refine(merged_2d)).unsqueeze(-1)
        _to_space = {'raw': lambda x: x, 'log1p': log1p_transform, 'cbrt': cbrt_transform, 'dlog': dlog_transform}
        pred_core = _to_space[self.predict_space](pred_core_raw)
        pred_recon = torch.einsum('btjkl,bhj,bwk,bcl->bthwc',
                                  pred_core_raw, uh, uw, uc)
        pred_recon = self.recon_refiner(pred_recon)

        return (uh, uw, uc), pred_core, pred_recon
