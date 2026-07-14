import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch):
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ResBlock(nn.Module):
    def __init__(self, channels, act_cls=nn.SiLU, final_act=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            _gn(channels),
            act_cls(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            _gn(channels),
        )
        self.act = act_cls() if final_act else None

    def forward(self, x):
        h = x + self.conv(x)
        return self.act(h) if self.act is not None else h


class TemporalSelfAttention(nn.Module):
    def __init__(self, T, n_heads=4, spatial_pool=8, causal=True):
        super().__init__()
        self.causal = causal
        self.d = spatial_pool ** 2
        self.pool = nn.AdaptiveAvgPool2d(spatial_pool)
        self.norm1 = nn.LayerNorm(self.d)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.d, num_heads=n_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(self.d)
        self.ffn = nn.Sequential(
            nn.Linear(self.d, self.d * 4),
            nn.SiLU(),
            nn.Linear(self.d * 4, self.d),
        )

    def forward(self, x):
        B, T, H, W = x.shape
        x_pool = self.pool(x)
        sp = x_pool.shape[-1]
        tokens = x_pool.reshape(B, T, sp * sp)
        tokens_in = tokens
        h = self.norm1(tokens)
        attn_mask = None
        if self.causal:
            attn_mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
            )
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        delta = tokens - tokens_in
        delta = delta.reshape(B, T, sp, sp)
        delta = F.interpolate(
            delta, size=(H, W), mode='bilinear', align_corners=False
        )
        return x + delta


class ResBlock1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.conv(x))


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=0, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CausalResBlock1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, 3)
        self.gn1 = nn.GroupNorm(8, channels)
        self.act = nn.SiLU()
        self.conv2 = CausalConv1d(channels, channels, 3)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x):
        h = self.conv1(x)
        h = self.gn1(h)
        h = self.act(h)
        h = self.conv2(h)
        h = self.gn2(h)
        return self.act(x + h)


class FiLMLayer(nn.Module):
    def __init__(self, film_dim, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(film_dim, channels),
            nn.SiLU(),
            nn.Linear(channels, channels * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, film_feat):
        params = self.net(film_feat)
        gamma, beta = params.chunk(2, dim=1)
        if x.dim() == 4:
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return x * (1 + gamma) + beta


class CoreNet(nn.Module):
    def __init__(
        self,
        in_channels:     int = 128,
        target_T:        int = 100,
        n_spatial_bases: int = 32,
        base_ch:         int = 128,
        n_enc_res:       int = 4,
        temporal_ch:     int = 128,
        n_temporal_res:  int = 2,
        n_attn_layers:   int = 4,
        n_heads:         int = 4,
        spatial_pool:    int = 8,
        n_refine_res:    int = 2,
        film_dim:        int = 0,
        dropout:         float = 0.0,
        causal:          bool = True,
    ):
        super().__init__()
        self.target_T = target_T
        self.n_spatial_bases = n_spatial_bases
        self.causal = causal
        self.drop = nn.Dropout(dropout)
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 3, 1, 1),
            _gn(base_ch),
            nn.SiLU(),
            *[ResBlock(base_ch) for _ in range(n_enc_res)],
        )
        self.spatial_head = nn.Sequential(
            nn.Conv2d(base_ch, n_spatial_bases, 1),
            nn.Conv2d(n_spatial_bases, n_spatial_bases, 3, 1, 1),
        )
        t_ch = temporal_ch * 4
        self.temporal_spatial_pool = nn.AdaptiveAvgPool2d(8)
        spatial_token_dim = in_channels
        self.temporal_spatial_proj = nn.Linear(spatial_token_dim, t_ch)
        self.temporal_init_film = nn.Sequential(
            nn.Linear(film_dim, t_ch * 2), nn.SiLU(),
            nn.Linear(t_ch * 2, t_ch),
        ) if film_dim > 0 else None
        self.temporal_init_spatial = nn.Sequential(
            nn.Linear(in_channels, t_ch * 2), nn.SiLU(),
            nn.Linear(t_ch * 2, t_ch),
        )
        self.temporal_pe = nn.Parameter(torch.randn(1, target_T, t_ch) * 0.02)
        n_cross = max(4, n_attn_layers)
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleDict({
                'norm_q': nn.LayerNorm(t_ch),
                'norm_kv': nn.LayerNorm(t_ch),
                'cross_attn': nn.MultiheadAttention(
                    embed_dim=t_ch, num_heads=max(1, t_ch // 64),
                    batch_first=True, dropout=dropout),
                'ffn_norm': nn.LayerNorm(t_ch),
                'ffn': nn.Sequential(
                    nn.Linear(t_ch, t_ch * 4), nn.SiLU(),
                    nn.Linear(t_ch * 4, t_ch)),
                'film': FiLMLayer(film_dim, t_ch) if film_dim > 0 else None,
            }) for _ in range(n_cross)
        ])
        n_sa = max(4, n_attn_layers)
        self.temporal_sa_layers = nn.ModuleList([
            nn.ModuleDict({
                'norm': nn.LayerNorm(t_ch),
                'attn': nn.MultiheadAttention(
                    embed_dim=t_ch, num_heads=max(1, t_ch // 64),
                    batch_first=True, dropout=dropout),
                'ffn': nn.Sequential(
                    nn.Linear(t_ch, t_ch * 4), nn.SiLU(),
                    nn.Linear(t_ch * 4, t_ch)),
                'ffn_norm': nn.LayerNorm(t_ch),
            }) for _ in range(n_sa)
        ])
        self.temporal_out = nn.Linear(t_ch, n_spatial_bases)
        self.core_sep_scale = nn.Parameter(torch.ones(1) * 0.1)
        mid_expand = max(base_ch, target_T)
        self.direct_expand = nn.Sequential(
            nn.Conv2d(in_channels, mid_expand, 3, 1, 1),
            _gn(mid_expand),
            nn.SiLU(),
            ResBlock(mid_expand),
            ResBlock(mid_expand),
            nn.Conv2d(mid_expand, target_T, 3, 1, 1),
        )
        self.use_refine = n_refine_res > 0 or n_attn_layers > 0
        if self.use_refine:
            self.refine_pe = nn.Parameter(torch.randn(1, target_T, 1, 1) * 0.02)
            self.temporal_attn = nn.ModuleList([
                TemporalSelfAttention(T=target_T, n_heads=n_heads, spatial_pool=spatial_pool, causal=causal)
                for _ in range(n_attn_layers)
            ])
            self.refine_res = nn.ModuleList([
                ResBlock(target_T, final_act=False) for _ in range(n_refine_res)
            ])
        self.use_film = film_dim > 0
        if self.use_film:
            self.film_spatial = FiLMLayer(film_dim, base_ch)
            self.film_direct = FiLMLayer(film_dim, target_T)
            if self.use_refine:
                n_film = n_attn_layers + n_refine_res
                self.film_layers = nn.ModuleList([
                    FiLMLayer(film_dim, target_T) for _ in range(n_film)
                ])
        self.output_head = nn.Sequential(
            nn.Conv2d(target_T, target_T, 3, 1, 1),
            nn.Conv2d(target_T, target_T, 1),
        )

    def forward(self, cond_core, film_feat=None):
        s = self.spatial_enc(cond_core)
        if self.use_film and film_feat is not None:
            s = self.film_spatial(s, film_feat)
        spatial_bases = self.spatial_head(s)
        B = cond_core.shape[0]
        sp_pooled = self.temporal_spatial_pool(cond_core)
        sp_tokens = sp_pooled.flatten(2).permute(0, 2, 1)
        sp_tokens = self.temporal_spatial_proj(sp_tokens)
        if self.use_film and film_feat is not None and self.temporal_init_film is not None:
            t_init = self.temporal_init_film(film_feat).unsqueeze(1)
        else:
            sp_global = F.adaptive_avg_pool2d(cond_core, 1).flatten(1)
            t_init = self.temporal_init_spatial(sp_global).unsqueeze(1)
        t_seq = t_init.expand(-1, self.target_T, -1) + self.temporal_pe
        for layer in self.cross_attn_layers:
            q = layer['norm_q'](t_seq)
            kv = layer['norm_kv'](sp_tokens)
            cross_out, _ = layer['cross_attn'](q, kv, kv)
            t_seq = t_seq + self.drop(cross_out)
            h = layer['ffn_norm'](t_seq)
            t_seq = t_seq + self.drop(layer['ffn'](h))
            if layer['film'] is not None and film_feat is not None:
                t_seq = layer['film'](t_seq, film_feat)
        attn_mask = None
        if self.causal:
            attn_mask = torch.triu(
                torch.ones(self.target_T, self.target_T, device=t_seq.device, dtype=torch.bool),
                diagonal=1
            )
        for sa_layer in self.temporal_sa_layers:
            h = sa_layer['norm'](t_seq)
            attn_out, _ = sa_layer['attn'](h, h, h, attn_mask=attn_mask)
            t_seq = t_seq + self.drop(attn_out)
            h2 = sa_layer['ffn_norm'](t_seq)
            t_seq = t_seq + self.drop(sa_layer['ffn'](h2))
        temporal_weights = self.temporal_out(t_seq)
        tw_norm = F.normalize(temporal_weights, dim=-1)
        sb_norm = F.normalize(spatial_bases.flatten(2), dim=-1).view_as(spatial_bases)
        core_sep = self.core_sep_scale * torch.einsum('btk,bkij->btij', tw_norm, sb_norm)
        core_direct = self.direct_expand(cond_core)
        if self.use_film and film_feat is not None:
            core_direct = self.film_direct(core_direct, film_feat)
        core = core_sep + core_direct

        if self.use_refine:
            core = core + self.refine_pe
            film_idx = 0
            for attn_layer in self.temporal_attn:
                core = attn_layer(core)
                if self.use_film and film_feat is not None:
                    core = self.film_layers[film_idx](core, film_feat)
                    film_idx += 1
            for res_block in self.refine_res:
                core = res_block(core)
                if self.use_film and film_feat is not None:
                    core = self.film_layers[film_idx](core, film_feat)
                    film_idx += 1

        return self.output_head(core)
