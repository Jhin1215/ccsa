import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional, Tuple

from ablation.text import (
    LayerNorm, RoPE, theta_shift,
    LinearAttentionCore, VisualChangeGateLite,
    GlobalQModulator, MLP
)


class AddLinearAttention(nn.Module):
    """
    创新点2（你的版本） + 明确消融开关：
    - delta_sem + x_diff -> q
    - pre/post -> kv 走 LinearAttentionCore
    - VisualChangeGateLite -> A1/A2 （受 use_visual_gate 控制）
    - CADF 融合公式：change/base 混合（受 use_visual_gate 控制）
    """
    def __init__(
        self,
        dim: int,
        num_head: int,
        mlp_ratio: float = 4.0,
        img_global_dim: Optional[int] = None,
        text_global_dim: Optional[int] = None,
        use_q_modulator: bool = True,
        use_visual_gate: bool = True,   # <<< 消融变量：是否使用 visual gate
        drop: float = 0.0
    ):
        super().__init__()
        self.dim = dim
        self.num_head = num_head
        assert dim % num_head == 0, "dim must be divisible by num_head"
        self.head_dim = dim // num_head
        self.scale = self.head_dim ** -0.5

        self.use_visual_gate = use_visual_gate  # <<< 保存开关

        self.ln1_pre = LayerNorm(dim, data_format="c_first")
        self.ln1_post = LayerNorm(dim, data_format="c_first")
        self.ln2 = LayerNorm(dim, data_format="c_first")

        # q: 输入通道 dim + 1 （delta_sem 拼 x_diff）
        self.q = nn.Sequential(
            nn.Conv2d(dim + 1, dim + 1, 3, padding=1, groups=dim + 1),
            nn.GELU(),
            nn.Conv2d(dim + 1, dim, 1)
        )

        # pre
        self.pre_kvo = nn.Conv2d(dim, dim * 3, 1)
        self.pre_lepe = nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=1, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1)
        )
        self.pre_proj = nn.Conv2d(dim, dim, 1)
        self.pre_rope = RoPE(dim, num_head)

        # post
        self.post_kvo = nn.Conv2d(dim, dim * 3, 1)
        self.post_lepe = nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=1, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1)
        )
        self.post_proj = nn.Conv2d(dim, dim, 1)
        self.post_rope = RoPE(dim, num_head)

        # Q 调制（可选）
        self.q_mod_visual = None
        self.q_mod_text = None
        self.v_gate = None

        self.q_scale_vis = nn.Parameter(torch.zeros(1))
        self.q_scale_text = nn.Parameter(torch.zeros(1))

        if img_global_dim is not None:
            self.q_mod_visual = nn.Linear(img_global_dim, dim)

            if text_global_dim is not None and use_q_modulator:
                self.q_mod_text = GlobalQModulator(img_global_dim, text_global_dim, dim)

            # <<< 只在 use_visual_gate=True 时构建 gate（消融更干净）
            if use_visual_gate:
                self.v_gate = VisualChangeGateLite(
                    c_dim=dim,
                    g_dim=img_global_dim,
                    hidden=max(8, dim // 2),
                    num_heads=num_head,
                    tau=1.0
                )

        self.attn_core = LinearAttentionCore(self.head_dim)
        self.ffn = MLP(dim, mlp_ratio, drop)

    def forward(
        self,
        x,
        pre_img_global: Optional[torch.Tensor] = None,
        post_img_global: Optional[torch.Tensor] = None,
        pre_text_global: Optional[torch.Tensor] = None,
        post_text_global: Optional[torch.Tensor] = None,
        use_visual_gate: Optional[bool] = None,  # <<< 运行时覆盖（可选）
    ) -> torch.Tensor:
        """
        x: [pre, post, delta_sem, x_diff]
        pre/post: [B,C,H,W]
        pre_img_global/post_img_global: [B, Cg]
        pre_text_global/post_text_global: [B, Nt, Ct] or [B, Ct]
        """
        if use_visual_gate is None:
            use_visual_gate = self.use_visual_gate

        pre, post, delta_sem, x_diff = x
        pre = self.ln1_pre(pre)
        post = self.ln1_post(post)

        q_in = torch.cat([delta_sem, x_diff], dim=1)  # [B,C+1,H,W]
        q = self.q(q_in)
        B = q.size(0)

        # --------- visual global diff ----------
        img_global_diff = None
        if pre_img_global is not None and post_img_global is not None:
            img_global_diff = F.normalize(pre_img_global - post_img_global, dim=-1)

        # --------- text_global pooling ----------
        pooled_pre_text = None
        pooled_post_text = None
        if pre_text_global is not None:
            pooled_pre_text = pre_text_global.mean(dim=1) if pre_text_global.dim() == 3 else pre_text_global
        if post_text_global is not None:
            pooled_post_text = post_text_global.mean(dim=1) if post_text_global.dim() == 3 else post_text_global

        text_global = None
        if (pooled_pre_text is not None) and (pooled_post_text is not None):
            text_global = 0.5 * (pooled_pre_text + pooled_post_text)
        elif pooled_pre_text is not None:
            text_global = pooled_pre_text
        elif pooled_post_text is not None:
            text_global = pooled_post_text

        # 1) 纯视觉 Q 调制
        if (self.q_mod_visual is not None) and (img_global_diff is not None):
            v_bias = self.q_mod_visual(img_global_diff)  # [B,dim]
            q = q + torch.tanh(self.q_scale_vis) * v_bias.view(B, self.dim, 1, 1)

        # 2) 视觉 + 文本联合 Q 调制
        if (self.q_mod_text is not None) and (img_global_diff is not None) and (text_global is not None):
            q_bias = self.q_mod_text(img_global_diff, text_global)  # [B,dim]
            q = q + torch.tanh(self.q_scale_text) * q_bias.view(B, self.dim, 1, 1)

        # --------- pre/post linear attention ----------
        pre_kvo = self.pre_kvo(pre)
        post_kvo = self.post_kvo(post)

        H1, W1 = pre.shape[-2:]
        H2, W2 = post.shape[-2:]

        sin1, cos1 = self.pre_rope((H1, W1))
        sin2, cos2 = self.post_rope((H2, W2))

        attn_pre = self._attn_forward(pre.shape, q, pre_kvo, self.pre_lepe, self.pre_proj, sin1, cos1)
        attn_post = self._attn_forward(post.shape, q, post_kvo, self.post_lepe, self.post_proj, sin2, cos2)

        # --------- Gate + CADF 融合（受消融变量控制） ----------
        if (
            use_visual_gate
            and (self.v_gate is not None)
            and (pre_img_global is not None)
            and (post_img_global is not None)
        ):
            # 自注意力式 gate
            A1, A2 = self.v_gate(pre, post, pre_img_global, post_img_global)  # [B,1,H,W]
            eps = 1e-6

            w_pre_raw = 1.0 - A2
            w_post_raw = 1.0 - A1
            w_sum = w_pre_raw + w_post_raw + eps

            change = (w_pre_raw * attn_pre + w_post_raw * attn_post) / w_sum
            p_both = A1 * A2
            base = 0.5 * (attn_pre + attn_post)

            out = (1.0 - p_both) * change + p_both * base
        else:
            # 消融：最简单平均（保证 out 一定定义）
            out = 0.5 * (attn_pre + attn_post)

        out = self.ln2(out)
        out = out + self.ffn(out)
        return out

    def _attn_forward(
        self,
        shape: Tuple[int, int, int, int],
        q: torch.Tensor,
        kvo: torch.Tensor,
        make_lepe: nn.Module,
        make_proj: nn.Module,
        sin: torch.Tensor,
        cos: torch.Tensor
    ) -> torch.Tensor:
        B, C, H, W = shape
        HW = H * W

        kv_spatial, o = torch.split(kvo, [2 * C, C], dim=1)
        lepe = make_lepe(kv_spatial[:, C:, :, :])  # 用 v 生成 lepe

        # q -> heads
        q_heads = rearrange(q, "b (h d) h0 w0 -> b h (h0 w0) d", h=self.num_head, d=self.head_dim)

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
        res = rearrange(res_heads, "b h (h0 w0) d -> b (h d) h0 w0", h0=H, w0=W)

        res = res + lepe
        gate = torch.sigmoid(o)
        out = make_proj(res * gate)
        return out


class CrossSwapAttention(nn.Module):
    """
    消融创新点2：最普通的交叉注意力（pre/post 互换Q）
    - 不使用 delta_sem 产生 Q
    - 不使用 LinearAttentionCore
    - 不使用 VisualChangeGateLite / CADF 公式
    """
    def __init__(self, dim, num_head, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.dim = dim
        self.num_head = num_head
        self.head_dim = dim // num_head
        self.scale = self.head_dim ** -0.5

        self.ln_pre = LayerNorm(dim, data_format="c_first")
        self.ln_post = LayerNorm(dim, data_format="c_first")
        self.ln_out = LayerNorm(dim, data_format="c_first")

        self.pre_q = nn.Conv2d(dim, dim, 1, bias=False)
        self.pre_kv = nn.Conv2d(dim, dim * 2, 1, bias=False)

        self.post_q = nn.Conv2d(dim, dim, 1, bias=False)
        self.post_kv = nn.Conv2d(dim, dim * 2, 1, bias=False)

        self.out_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.drop = nn.Dropout(drop)
        self.ffn = MLP(dim, mlp_ratio, drop)

    def _mh_attn(self, q_tok, k_tok, v_tok):
        # q/k/v: [B, N, C]
        B, Nq, C = q_tok.shape
        Nk = k_tok.shape[1]
        H = self.num_head
        Dh = self.head_dim

        q = rearrange(q_tok, 'b n (h d) -> b h n d', h=H, d=Dh)
        k = rearrange(k_tok, 'b n (h d) -> b h n d', h=H, d=Dh)
        v = rearrange(v_tok, 'b n (h d) -> b h n d', h=H, d=Dh)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B,H,Nq,Nk]
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)

        ctx = torch.matmul(attn, v)  # [B,H,Nq,Dh]
        ctx = rearrange(ctx, 'b h n d -> b n (h d)')
        return ctx

    def forward(
        self,
        x,
        pre_img_global=None,
        post_img_global=None,
        pre_text_global=None,
        post_text_global=None
    ):
        """
        为了和 Fusion 兼容，接口保留 x=[pre, post, delta_sem, x_diff]，
        但这里 delta_sem/x_diff 彻底不参与 attention（满足“ban 掉创新点2”要求）。
        """
        pre, post, _, _ = x
        pre = self.ln_pre(pre)
        post = self.ln_post(post)

        B, C, H, W = pre.shape
        assert post.shape[-2:] == (H, W), "CrossSwapAttention 假设同尺度 pre/post"

        # 方向1：pre(Q) -> post(KV)
        q1 = self.pre_q(pre)
        k1v1 = self.post_kv(post)
        k1, v1 = torch.chunk(k1v1, 2, dim=1)

        q1 = rearrange(q1, 'b c h w -> b (h w) c')
        k1 = rearrange(k1, 'b c h w -> b (h w) c')
        v1 = rearrange(v1, 'b c h w -> b (h w) c')
        ctx1 = self._mh_attn(q1, k1, v1)  # [B,HW,C]
        ctx1 = rearrange(ctx1, 'b (h w) c -> b c h w', h=H, w=W)

        # 方向2：post(Q) -> pre(KV)
        q2 = self.post_q(post)
        k2v2 = self.pre_kv(pre)
        k2, v2 = torch.chunk(k2v2, 2, dim=1)

        q2 = rearrange(q2, 'b c h w -> b (h w) c')
        k2 = rearrange(k2, 'b c h w -> b (h w) c')
        v2 = rearrange(v2, 'b c h w -> b (h w) c')
        ctx2 = self._mh_attn(q2, k2, v2)
        ctx2 = rearrange(ctx2, 'b (h w) c -> b c h w', h=H, w=W)

        out = 0.5 * (ctx1 + ctx2)
        out = self.out_proj(out)

        out = self.ln_out(out)
        out = out + self.ffn(out)
        return out
