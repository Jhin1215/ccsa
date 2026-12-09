"""Multi-Temporal Change-Aware Text Aligner (MTCTA)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class UnifiedVisualTextRefiner(nn.Module):
    def __init__(self, text_dim, visual_dim, num_heads=8, dropout=0.1, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = text_dim

        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.vis_projector = nn.Sequential(
            nn.Conv2d(visual_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        self.text_projector = nn.Sequential(
            nn.Linear(text_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        self.v_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.t_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.t_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.t_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.cross_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.mag_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4)
        )

        self.out_proj = nn.Linear(hidden_dim, text_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.drop = nn.Dropout(dropout)

    def _mh(self, q, k, v):
        B, N, D = q.shape
        H = self.num_heads

        q = rearrange(q, 'b n (h d) -> b h n d', h=H)
        k = rearrange(k, 'b n (h d) -> b h n d', h=H)
        v = rearrange(v, 'b n (h d) -> b h n d', h=H)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.drop(attn)

        ctx = torch.matmul(attn, v)
        ctx = rearrange(ctx, 'b h n d -> b n (h d)')
        return ctx

    def forward(self, text_tokens, vis_feat):
        """
        text_tokens: [B, Nt, Dt]
        vis_feat:    [B, Cg, 1, 1]  (global visual)
        """
        B, N, Dt = text_tokens.shape

        vis_tok = self.vis_projector(vis_feat)          # [B, Hhid, 1, 1]
        vis_tok = rearrange(vis_tok, 'b c h w -> b (h w) c')  # [B, 1, Hhid]

        vis_q = self.v_q(vis_tok)
        vis_k = self.v_k(vis_tok)
        vis_v = self.v_v(vis_tok)
        vis_self = self._mh(vis_q, vis_k, vis_v)        # [B,1,Hhid]

        txt_tok = self.text_projector(text_tokens)
        txt_q = self.t_q(txt_tok)
        txt_k = self.t_k(txt_tok)
        txt_v = self.t_v(txt_tok)
        txt_self = self._mh(txt_q, txt_k, txt_v)        # [B,N,Hhid]

        g_vis = vis_self.mean(dim=1)
        g_txt = txt_self.mean(dim=1)
        mag = self.mag_mlp(torch.cat([g_vis, g_txt], dim=-1))

        gv, gt, w_self_raw, w_cross_raw = mag.chunk(4, dim=-1)
        gv = torch.sigmoid(gv).view(B, 1, 1)
        gt = torch.sigmoid(gt).view(B, 1, 1)

        fuse = torch.stack([w_self_raw, w_cross_raw], dim=-1)
        fuse = F.softmax(fuse, dim=-1)
        ws = fuse[..., 0].view(B, 1, 1)
        wc = fuse[..., 1].view(B, 1, 1)

        cq = self.cross_q(txt_self * gt)
        ck = self.cross_k(vis_self * gv)
        cv = self.cross_v(vis_self * gv)
        txt_from_vis = self._mh(cq, ck, cv)

        hidden = ws * txt_self + wc * txt_from_vis
        delta = self.out_proj(hidden)
        return text_tokens + delta


def gain_loss_maps(pre, post, txt_proj_pre, txt_proj_post):
    """Compute per-class semantic gains and losses between the two images."""
    vis_pre = F.normalize(pre, dim=1)
    vis_post = F.normalize(post, dim=1)
    txt_pre_norm = F.normalize(txt_proj_pre, dim=2)
    txt_post_norm = F.normalize(txt_proj_post, dim=2)

    score_pre = torch.einsum('bchw,bkc->bkhw', vis_pre, txt_pre_norm)
    score_post = torch.einsum('bchw,bkc->bkhw', vis_post, txt_post_norm)

    # 3. [核心改动] 计算 Gain 和 Loss (2K)
    # Gain: Post 比 Pre 强的部分 (出现)
    score_gain = F.relu(score_post - score_pre)
    # Loss: Pre 比 Post 强的部分 (消失)
    score_loss = F.relu(score_pre - score_post)
    return score_gain, score_loss
