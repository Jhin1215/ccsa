from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from einops import rearrange


class LayerNorm(nn.Module):
    """支持 channels_last / channels_first 的 LayerNorm。"""
    def __init__(self, normalized_shape, eps: float = 1e-6, data_format: str = "c_last"):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        else:
            normalized_shape = tuple(normalized_shape)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.data_format = data_format
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        self._c_first = (data_format == "c_first")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._c_first:
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        # channels_first: [B,C,H,W]
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x_hat = (x - u) / torch.sqrt(s + self.eps)
        view_shape = (1, -1) + (1,) * (x.dim() - 2)
        w = self.weight.to(dtype=x.dtype, device=x.device).view(view_shape)
        b = self.bias.to(dtype=x.dtype, device=x.device).view(view_shape)
        return w * x_hat + b


def _gn(num_channels: int) -> nn.GroupNorm:
    """自动选择可整除的 group 数。"""
    if num_channels % 32 == 0:
        g = 32
    else:
        g = max(1, num_channels // 8)
        while g > 1 and num_channels % g != 0:
            g -= 1
    return nn.GroupNorm(g, num_channels)


def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    x = torch.stack([-x2, x1], dim=-1)
    return x.flatten(-2)


def theta_shift(x, sin, cos):
    return (x * cos) + (rotate_every_two(x) * sin)


class RoPE(nn.Module):
    """2D RoPE（保持你原来的实现）。"""
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        d_head = embed_dim // num_heads
        assert d_head % 4 == 0, "head_dim 必须能被4整除"
        angle = 1.0 / (10000 ** torch.linspace(0, 1, d_head // 4))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.register_buffer("angle", angle)

    def forward(self, slen_hw: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = slen_hw
        idx_h = torch.arange(H, device=self.angle.device)
        idx_w = torch.arange(W, device=self.angle.device)

        sin_h = torch.sin(idx_h[:, None] * self.angle[None, :]).unsqueeze(1).repeat(1, W, 1)
        cos_h = torch.cos(idx_h[:, None] * self.angle[None, :]).unsqueeze(1).repeat(1, W, 1)

        sin_w = torch.sin(idx_w[:, None] * self.angle[None, :]).unsqueeze(0).repeat(H, 1, 1)
        cos_w = torch.cos(idx_w[:, None] * self.angle[None, :]).unsqueeze(0).repeat(H, 1, 1)

        sin = torch.cat([sin_h, sin_w], dim=-1).flatten(0, 1)  # [HW, d_head]
        cos = torch.cat([cos_h, cos_w], dim=-1).flatten(0, 1)
        return sin, cos


class LinearAttentionCore(nn.Module):
    """你原来的线性注意力核（创新点2的一部分）。"""
    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.elu = nn.ELU()

    def forward(self, q, k, v, hw, scale):
        # q,k,v: [B, H, N, Dh]
        q = self.elu(q) + 1
        k = self.elu(k) + 1
        k_spatial = k[:, :, :hw, :]
        k_mean = k_spatial.mean(dim=-2, keepdim=True)  # [B,H,1,Dh]
        gamma = torch.matmul(q, k_mean.transpose(-2, -1)) * scale  # [B,H,N,1]

        norm = (scale / hw) ** 0.5
        kv_mat = (k.transpose(-2, -1) * norm) @ (v * norm)  # [B,H,Dh,Dh]
        res = torch.matmul(q, kv_mat) * (1 + 1 / (gamma + 1e-6))
        v_mean = v.mean(dim=2, keepdim=True)
        res = res - gamma * v_mean
        return res


class VisualChangeGateLite(nn.Module):
    """
    Gate(A1, A2) 来源：pre/post 自身特征 + 各自全局向量
    （创新点2中的 Gate 组件）
    """
    def __init__(self, c_dim, g_dim, hidden=64, num_heads=1, tau=1.0):
        super().__init__()
        self.tau = tau
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.scale = self.head_dim ** -0.5

        self.pre_proj = nn.Conv2d(c_dim, hidden, kernel_size=1)
        self.post_proj = nn.Conv2d(c_dim, hidden, kernel_size=1)
        self.g_proj = nn.Linear(g_dim, hidden)
        self.attn_core = LinearAttentionCore(self.head_dim)
        self.to_score = nn.Linear(hidden, 1)

    def _branch_gate(self, feat, g_emb, proj):
        B, C, H, W = feat.shape
        HW = H * W
        feat_h = proj(feat)  # [B,hidden,H,W]
        feat_h = rearrange(feat_h, 'b c h w -> b (h w) c')  # [B,HW,hidden]
        g_tok = self.g_proj(g_emb).unsqueeze(1)             # [B,1,hidden]
        tokens = torch.cat([feat_h, g_tok], dim=1)          # [B,HW+1,hidden]

        qkv = rearrange(tokens, 'b n (h d) -> b h n d', h=self.num_heads)
        out = self.attn_core(qkv, qkv, qkv, hw=HW, scale=self.scale)
        spatial_out = out[:, :, :HW, :]
        spatial_out = rearrange(spatial_out, 'b h n d -> b n (h d)')
        scores = self.to_score(spatial_out).squeeze(-1)     # [B,HW]
        scores = scores.view(B, 1, H, W) / self.tau
        return torch.sigmoid(scores)

    def forward(self, pre, post, pre_img_global, post_img_global):
        A_pre = self._branch_gate(pre, pre_img_global, self.pre_proj)
        A_post = self._branch_gate(post, post_img_global, self.post_proj)
        return A_pre, A_post


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=2, drop=0.):
        super().__init__()
        dim_hid = int(dim * mlp_ratio)
        self.fc1 = nn.Sequential(
            nn.Conv2d(dim, dim_hid, 1),
            nn.GELU(),
            nn.Dropout(drop)
        )
        self.dwconv = nn.Sequential(
            nn.Conv2d(dim_hid, dim_hid, 3, groups=dim_hid, padding=1),
            nn.GELU(),
            nn.Dropout(drop)
        )
        self.fc2 = nn.Sequential(
            nn.Conv2d(dim_hid, dim, 1),
            nn.GELU(),
            nn.Dropout(drop)
        )

    def forward(self, x):
        x = self.fc1(x)
        x = x + self.dwconv(x)
        return self.fc2(x)


# -----------------------
# 创新点1：图文对齐相关模块
# -----------------------

class GlobalQModulator(nn.Module):
    """视觉 + 文本 -> q_bias（加法调制）（用于创新点2里“联合Q调制”，但依赖创新点1的 text_global）。"""
    def __init__(self, visual_dim, text_global_dim, out_dim):
        super().__init__()
        self.vis_style_mlp = nn.Sequential(
            nn.Linear(visual_dim, visual_dim // 2),
            nn.SiLU(),
            nn.Linear(visual_dim // 2, text_global_dim * 2)
        )
        self.text_norm = nn.LayerNorm(text_global_dim)

        self.fusion_proj = nn.Sequential(
            nn.Linear(visual_dim + text_global_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )
        nn.init.zeros_(self.fusion_proj[-1].weight)
        nn.init.zeros_(self.fusion_proj[-1].bias)

    def forward(self, vis_global, text_global):
        style = self.vis_style_mlp(vis_global)
        gamma, beta = style.chunk(2, dim=-1)
        text_normed = self.text_norm(text_global)
        text_mod = text_normed * (1.0 + gamma) + beta
        cat = torch.cat([vis_global, text_mod], dim=-1)
        q_bias = self.fusion_proj(cat)
        return q_bias


class UnifiedVisualTextRefiner(nn.Module):
    def __init__(
        self,
        text_dim,
        visual_dim,
        num_heads=8,
        dropout=0.1,
        hidden_dim=None,
        use_align_para: bool = True,   # <<< 消融变量：是否使用四参对齐
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = text_dim

        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_align_para = use_align_para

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

        # 仅在 use_align_para=True 时会用到（forward 中会跳过计算）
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

    def forward(self, text_tokens, vis_feat, use_align_para: Optional[bool] = None):
        """
        text_tokens: [B, Nt, Dt]
        vis_feat:    [B, Cg, 1, 1]  (global visual)
        """
        if use_align_para is None:
            use_align_para = self.use_align_para

        vis_tok = self.vis_projector(vis_feat)
        vis_tok = rearrange(vis_tok, 'b c h w -> b (h w) c')  # [B,1,Hhid]

        # self-attn (vis/text)
        vis_self = self._mh(self.v_q(vis_tok), self.v_k(vis_tok), self.v_v(vis_tok))
        txt_tok = self.text_projector(text_tokens)
        txt_self = self._mh(self.t_q(txt_tok), self.t_k(txt_tok), self.t_v(txt_tok))

        if not use_align_para:
            # -----------------------------
            # 消融：直接 cross-attn（不算 gv/gt/ws/wc）
            # -----------------------------
            txt_from_vis = self._mh(
                self.cross_q(txt_self),     # Q: text
                self.cross_k(vis_self),     # K: visual
                self.cross_v(vis_self)      # V: visual
            )
            delta = self.out_proj(txt_from_vis)
            return text_tokens + delta

        # -----------------------------
        # 原逻辑：4 参数对齐
        # -----------------------------
        g_vis = vis_self.mean(dim=1)
        g_txt = txt_self.mean(dim=1)
        mag = self.mag_mlp(torch.cat([g_vis, g_txt], dim=-1))

        gv, gt, w_self_raw, w_cross_raw = mag.chunk(4, dim=-1)
        gv = torch.sigmoid(gv).view(text_tokens.size(0), 1, 1)
        gt = torch.sigmoid(gt).view(text_tokens.size(0), 1, 1)

        fuse = torch.stack([w_self_raw, w_cross_raw], dim=-1)
        fuse = F.softmax(fuse, dim=-1)
        ws = fuse[..., 0].view(text_tokens.size(0), 1, 1)
        wc = fuse[..., 1].view(text_tokens.size(0), 1, 1)

        txt_from_vis = self._mh(
            self.cross_q(txt_self * gt),
            self.cross_k(vis_self * gv),
            self.cross_v(vis_self * gv)
        )

        hidden = ws * txt_self + wc * txt_from_vis
        delta = self.out_proj(hidden)
        return text_tokens + delta
