"""Change-Aware Query Attention (CAQA)."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LayerNorm(nn.Module):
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
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x_hat = (x - u) / torch.sqrt(s + self.eps)
        view_shape = (1, -1) + (1,) * (x.dim() - 2)
        w = self.weight.to(dtype=x.dtype, device=x.device).view(view_shape)
        b = self.bias.to(dtype=x.dtype, device=x.device).view(view_shape)
        return w * x_hat + b


def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    x = torch.stack([-x2, x1], dim=-1)
    return x.flatten(-2)


def theta_shift(x, sin, cos):
    return (x * cos) + (rotate_every_two(x) * sin)


class RoPE(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        d_head = embed_dim // num_heads
        assert d_head % 4 == 0, "head_dim 必须能被4整除"
        angle = 1.0 / (10000 ** torch.linspace(0, 1, d_head // 4))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.register_buffer("angle", angle)

    def forward(self, slen_hw: Tuple) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = slen_hw
        idx_h = torch.arange(H, device=self.angle.device)
        idx_w = torch.arange(W, device=self.angle.device)

        sin_h = torch.sin(idx_h[:, None] * self.angle[None, :]).unsqueeze(1).repeat(1, W, 1)
        cos_h = torch.cos(idx_h[:, None] * self.angle[None, :]).unsqueeze(1).repeat(1, W, 1)

        sin_w = torch.sin(idx_w[:, None] * self.angle[None, :]).unsqueeze(0).repeat(H, 1, 1)
        cos_w = torch.cos(idx_w[:, None] * self.angle[None, :]).unsqueeze(0).repeat(H, 1, 1)

        sin = torch.cat([sin_h, sin_w], dim=-1).flatten(0, 1)
        cos = torch.cat([cos_h, cos_w], dim=-1).flatten(0, 1)
        return sin, cos


class LinearAttentionCore(nn.Module):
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


class GlobalQModulator(nn.Module):
    """
    视觉 + 文本 -> q_bias（加法调制）
    """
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
        # vis_global: [B, Cv]
        # text_global: [B, Ct]
        style = self.vis_style_mlp(vis_global)
        gamma, beta = style.chunk(2, dim=-1)  # [B, Ct], [B, Ct]

        text_normed = self.text_norm(text_global)  # [B, Ct]
        text_mod = text_normed * (1.0 + gamma) + beta  # [B, Ct]

        cat = torch.cat([vis_global, text_mod], dim=-1)  # [B, Cv + Ct]
        q_bias = self.fusion_proj(cat)  # [B, out_dim]
        return q_bias


class AddLinearAttention(nn.Module):
    """
    - attn：delta -> q，查询 pre/post kv（线性注意力）
    - Gate(A1/A2)：来自 VisualChangeGateLite
    - 融合：使用 CADF 融合公式 (change/base 混合)
    """
    def __init__(
        self,
        dim,
        num_head,
        mlp_ratio=4,
        img_global_dim=None,
        text_global_dim=None,
        use_q_modulator: bool = True,
        drop=0.0
    ):
        super().__init__()
        self.dim = dim
        self.num_head = num_head
        self.head_dim = dim // num_head
        self.scale = self.head_dim ** -0.5

        self.ln1_pre = LayerNorm(dim, data_format='c_first')
        self.ln1_post = LayerNorm(dim, data_format='c_first')
        self.ln2 = LayerNorm(dim, data_format='c_first')

        # q: 输入通道是 dim + 1 （拼了 x_diff）
        self.q = nn.Sequential(
            nn.Conv2d(dim + 1, dim + 1, 3, padding=1, groups=dim + 1),
            nn.GELU(),
            nn.Conv2d(dim + 1, dim, 1)
        )

        self.pre_kvo = nn.Conv2d(dim, dim * 3, 1)
        self.pre_lepe = nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=1, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1)
        )
        self.pre_proj = nn.Conv2d(dim, dim, 1)
        self.pre_rope = RoPE(dim, num_head)

        self.post_kvo = nn.Conv2d(dim, dim * 3, 1)
        self.post_lepe = nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=1, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1)
        )
        self.post_proj = nn.Conv2d(dim, dim, 1)
        self.post_rope = RoPE(dim, num_head)

        # Q 调制：视觉全局 & 文本全局
        self.q_mod_visual = None
        self.q_mod_text = None

        self.v_gate = None
        self.q_scale_vis = nn.Parameter(torch.zeros(1))
        self.q_scale_text = nn.Parameter(torch.zeros(1))

        if img_global_dim is not None:
            # 视觉变化向量 -> Q bias
            self.q_mod_visual = nn.Linear(img_global_dim, dim)

            # 联合 Q 调制（visual + text）
            if text_global_dim is not None and use_q_modulator:
                self.q_mod_text = GlobalQModulator(img_global_dim, text_global_dim, dim)

            # 视觉 gate
            self.v_gate = VisualChangeGateLite(
                c_dim=dim,
                g_dim=img_global_dim,
                hidden=dim // 2,
                num_heads=num_head,
                tau=1.0
            )

        self.attn_core = LinearAttentionCore(self.head_dim)
        self.ffn = MLP(dim, mlp_ratio, drop)

    def forward(
        self,
        x,
        pre_img_global=None,
        post_img_global=None,
        pre_text_global=None,
        post_text_global=None
    ):
        """
        x: [pre, post, delta_sem, x_diff]
        pre/post: [B,C,H,W]
        pre_img_global/post_img_global: [B, Cg]
        pre_text_global/post_text_global: [B, Nt, Ct] or [B, Ct]
        """
        pre, post, delta_sem, x_diff = x
        pre = self.ln1_pre(pre)
        post = self.ln1_post(post)

        # 将 delta_sem 与 x_diff 在通道维拼接后送入 q
        q_in = torch.cat([delta_sem, x_diff], dim=1)   # [B, C+1, H, W]
        q = self.q(q_in)
        B = q.shape[0]

        # ---------------------------
        # 构造 visual global diff
        # ---------------------------
        img_global_diff = None
        if pre_img_global is not None and post_img_global is not None:
            img_global_diff = F.normalize(pre_img_global - post_img_global, dim=-1)

        # ---------------------------
        # 构造 text_global
        # ---------------------------
        pooled_pre_text = None
        pooled_post_text = None
        if pre_text_global is not None:
            if pre_text_global.dim() == 3:
                pooled_pre_text = pre_text_global.mean(dim=1)
            else:
                pooled_pre_text = pre_text_global
        if post_text_global is not None:
            if post_text_global.dim() == 3:
                pooled_post_text = post_text_global.mean(dim=1)
            else:
                pooled_post_text = post_text_global

        text_global = None
        if (pooled_pre_text is not None) and (pooled_post_text is not None):
            text_global = 0.5 * (pooled_pre_text + pooled_post_text)
        elif pooled_pre_text is not None:
            text_global = pooled_pre_text
        elif pooled_post_text is not None:
            text_global = post_text_global

        # 1) 纯视觉 Q 调制
        if (self.q_mod_visual is not None) and (img_global_diff is not None):
            v_bias = self.q_mod_visual(img_global_diff)  # [B, dim]
            q = q + torch.tanh(self.q_scale_vis) * v_bias.view(B, self.dim, 1, 1)

        # 2) 文本 + 视觉联合 Q 调制
        if (
            self.q_mod_text is not None
            and img_global_diff is not None
            and text_global is not None
        ):
            q_bias = self.q_mod_text(img_global_diff, text_global)  # [B, dim]
            q = q + torch.tanh(self.q_scale_text) * q_bias.view(B, self.dim, 1, 1)

        # ------------------------------------------------------------
        # 线性注意力（pre/post），delta -> q，pre/post -> kv
        # ------------------------------------------------------------
        pre_kvo = self.pre_kvo(pre)
        post_kvo = self.post_kvo(post)

        H1, W1 = pre.shape[-2:]
        H2, W2 = post.shape[-2:]

        sin1, cos1 = self.pre_rope((H1, W1))
        sin2, cos2 = self.post_rope((H2, W2))

        attn_pre = self.attn_forward(pre.shape, q, pre_kvo, self.pre_lepe, self.pre_proj, sin1, cos1)
        attn_post = self.attn_forward(post.shape, q, post_kvo, self.post_lepe, self.post_proj, sin2, cos2)

        # ------------------------------------------------------------
        # 视觉门控 A1/A2 + CADF 融合
        # ------------------------------------------------------------
        if (
            self.v_gate is not None
            and pre_img_global is not None
            and post_img_global is not None
        ):
            A1, A2 = self.v_gate(pre, post, pre_img_global, post_img_global)  # [B,1,H,W]

            eps = 1e-6

            # 对方 gate 抑制自己 → change 分量
            w_pre_raw = 1.0 - A2
            w_post_raw = 1.0 - A1
            w_sum = w_pre_raw + w_post_raw + eps

            change = (w_pre_raw * attn_pre + w_post_raw * attn_post) / w_sum

            # both-high：结构区域
            p_both = A1 * A2
            base = 0.5 * (attn_pre + attn_post)

            out = (1.0 - p_both) * change + p_both * base
        else:
            # 没有 gate 时，退化到简单平均
            out = 0.5 * (attn_pre + attn_post)

        out = self.ln2(out)
        out = out + self.ffn(out)
        return out

    def attn_forward(self, shape, q, kvo, make_lepe, make_proj, sin, cos):
        B, C, H, W = shape
        HW = H * W

        kv_spatial, o = torch.split(kvo, [2 * C, C], dim=1)
        lepe = make_lepe(kv_spatial[:, C:, :, :])

        q_heads = rearrange(q, 'b (h d) h0 w0 -> b h (h0 w0) d', h=self.num_head, d=self.head_dim)

        kv_reshape = kv_spatial.view(
            B, 2, self.num_head, self.head_dim, H, W
        ).permute(1, 0, 2, 4, 5, 3).contiguous().view(
            2, B, self.num_head, HW, self.head_dim
        )
        k_sp, v_sp = kv_reshape[0], kv_reshape[1]

        sin = sin.to(q_heads.device, q_heads.dtype)
        cos = cos.to(q_heads.device, q_heads.dtype)

        q_heads = theta_shift(q_heads, sin, cos)
        k_sp = theta_shift(k_sp, sin, cos)

        res_heads = self.attn_core(q_heads, k_sp, v_sp, hw=HW, scale=self.scale)

        res = rearrange(res_heads, 'b h (h0 w0) d -> b (h d) h0 w0', h0=H, w0=W)
        res = res + lepe

        gate = torch.sigmoid(o)
        out = make_proj(res * gate)
        return out
