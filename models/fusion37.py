import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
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


def _gn(num_channels: int) -> nn.GroupNorm:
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


class Fusion(nn.Module):
    def __init__(self,
                 text_global: int = 1024,
                 img_global: int = 1024,
                 num_classes: int = 5,
                 embed_dims: Tuple[int, ...] = (64, 128, 256, 512),
                 heads: Tuple[int, ...] = (1, 2, 4, 8),
                 mlp_ratios: Tuple[float, ...] = (3.5, 3.5, 3.5, 3.5),
                 drop: float = 0.1,
                 use_text: bool = True):
        super().__init__()
        self.use_text = use_text
        self.num_classes = num_classes # 记得保留这个修复
        self.img_global_dim = img_global
        self.text_global_dim = text_global

        num_stages = len(embed_dims)

        if num_stages >= 2:
            self.inject_indices = [num_stages - 2, num_stages - 1]
        else:
            self.inject_indices = [num_stages - 1]

        # [改动 1] 使用 2K 通道 (Gain + Loss)
        self.sem_channels = 2 * num_classes

        self.attn = nn.ModuleList()
        for i, (embed_dim, head, ratio) in enumerate(zip(embed_dims, heads, mlp_ratios)):
            use_q_mod = use_text and (i in self.inject_indices)
            self.attn.append(AddLinearAttention(
                dim=embed_dim,
                num_head=head,
                mlp_ratio=ratio,
                img_global_dim=img_global,
                text_global_dim=text_global if use_text else None,
                use_q_modulator=use_q_mod,
                drop=drop
            ))

        self.mv2s = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim + 1, dim + 1, 3, 1, 1, bias=False),
                nn.ReLU(True),
                _gn(dim + 1),
                nn.Conv2d(dim + 1, dim, 1, bias=False)
            ) for dim in embed_dims
        ])

        self.text_refiners = nn.ModuleList()
        self.text_projs = nn.ModuleList()
        self.pre_fuse = nn.ModuleList()
        self.post_fuse = nn.ModuleList()

        for i, dim in enumerate(embed_dims):
            if use_text and i in self.inject_indices:
                refiner = UnifiedVisualTextRefiner(
                    text_dim=text_global,
                    visual_dim=img_global,
                    num_heads=8,
                    dropout=0.1
                )
                if text_global != dim:
                    proj = nn.Linear(text_global, dim, bias=False)
                else:
                    proj = nn.Identity()
            else:
                refiner = None
                proj = None

            self.text_refiners.append(refiner)
            self.text_projs.append(proj)

            # [改动 2] extra 对应 2K
            extra = self.sem_channels if (use_text and i in self.inject_indices) else 0
            self.pre_fuse.append(nn.Conv2d(dim + extra, dim, 1, bias=False))
            self.post_fuse.append(nn.Conv2d(dim + extra, dim, 1, bias=False))

        self.dwpws = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                nn.ReLU(True),
                _gn(dim),
                nn.Conv2d(dim, dim, 1, bias=False),
                nn.ReLU(True),
                _gn(dim)
            ) for dim in embed_dims
        ])

        self.betas = nn.ParameterList([nn.Parameter(torch.tensor(0.0)) for _ in embed_dims])
        self.gammas = nn.ParameterList([nn.Parameter(torch.tensor(-2.0)) for _ in embed_dims])

        if use_text:
            # 保持简单的 global 输入
            self.temporal_vis_proj = nn.Linear(img_global * 2, img_global)
            # 语义调制：输入现在是 Gain+Loss 的 summary (K 维)
            # 因为我们关心的是"发生了什么变化"，而不是"现在是什么状态"
            self.sem_mlp_pre = nn.Linear(num_classes, img_global)
            self.sem_mlp_post = nn.Linear(num_classes, img_global)
        else:
            self.temporal_vis_proj = None
            self.sem_mlp_pre = None
            self.sem_mlp_post = None

    def forward(self,
                pre_feats: List[torch.Tensor],
                post_feats: List[torch.Tensor],
                pre_img_global: torch.Tensor,
                post_img_global: torch.Tensor,
                pre_text_tokens: Optional[torch.Tensor] = None,
                post_text_tokens: Optional[torch.Tensor] = None):

        outs = []
        cls_maps: List[torch.Tensor] = []
        # Read-only diagnostics consumed by mtcta_temporal_consistency.py.
        # Keeping these as attributes preserves the existing 3-value API.
        self.last_gain_maps = []
        self.last_loss_maps = []

        if self.use_text:
            if pre_text_tokens is None or post_text_tokens is None:
                raise ValueError("需要 pre_text_tokens 和 post_text_tokens")

        B = pre_feats[0].shape[0]

        for i, (pre, post, attn_block, mv2, pre_fuse, post_fuse, dwpw) in enumerate(
            zip(pre_feats, post_feats, self.attn, self.mv2s, self.pre_fuse, self.post_fuse, self.dwpws)
        ):
            # 1. 视觉特征差异
            abs_diff = torch.abs(pre - post)
            cos_sim = F.cosine_similarity(pre, post, dim=1, eps=1e-6)
            x_diff = (1.0 - cos_sim).unsqueeze(1).clamp(min=0.0)

            delta_sem = mv2(torch.cat([abs_diff, x_diff], dim=1))

            pre_cat = pre
            post_cat = post

            sem_pre_glb = None
            sem_post_glb = None

            if self.use_text and (i in self.inject_indices):
                refiner = self.text_refiners[i]
                proj = self.text_projs[i]

                # 2. 文本特征对齐
                v_concat = torch.cat([pre_img_global, post_img_global], dim=-1)
                vis_for_text = self.temporal_vis_proj(v_concat).unsqueeze(-1).unsqueeze(-1)

                refined_pre = refiner(pre_text_tokens, vis_for_text)
                refined_post = refiner(post_text_tokens, vis_for_text)

                txt_proj_pre = proj(refined_pre)
                txt_proj_post = proj(refined_post)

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
                self.last_gain_maps.append(score_gain.detach())
                self.last_loss_maps.append(score_loss.detach())
                
                # 拼接：[Gain, Loss] -> 2*K 通道
                semantic_change = torch.cat([score_gain, score_loss], dim=1)

                # 特征注入：把明确的变化方向注入给视觉特征
                pre_cat = torch.cat([pre, semantic_change], dim=1)
                post_cat = torch.cat([post, semantic_change], dim=1)

                # 4. 辅助监督 (Aux Loss)
                # 依然使用 Gain + Loss (等价于 L1 Diff)，代表总的变化强度
                cls_maps.append(score_gain + score_loss) 

                # 5. 门控调制
                # 这里我们汇聚 Gain+Loss 的信息，告诉 Gate 哪类物体发生了变化
                total_change = score_gain + score_loss
                sem_hint = F.adaptive_avg_pool2d(total_change, (1, 1)).view(B, self.num_classes)
                
                # 两边使用相同的 hint，因为我们关注的是"变化"，而变化对两图是共享的上下文
                sem_pre_glb = self.sem_mlp_pre(sem_hint)
                sem_post_glb = self.sem_mlp_post(sem_hint)

            pre_enh = pre_fuse(pre_cat)
            post_enh = post_fuse(post_cat)

            if sem_pre_glb is not None and sem_post_glb is not None:
                pre_glb_for_attn = pre_img_global + sem_pre_glb
                post_glb_for_attn = post_img_global + sem_post_glb
            else:
                pre_glb_for_attn = pre_img_global
                post_glb_for_attn = post_img_global

            attn_out = attn_block(
                x=[pre_enh, post_enh, delta_sem, x_diff],
                pre_img_global=pre_glb_for_attn,
                post_img_global=post_glb_for_attn,
                pre_text_global=pre_text_tokens,
                post_text_global=post_text_tokens
            )

            beta = torch.sigmoid(self.betas[i])
            fused = (1 - beta) * delta_sem + beta * attn_out

            gamma = torch.sigmoid(self.gammas[i])
            fused = fused + gamma * dwpw(fused)

            outs.append(fused)

        return outs, cls_maps
