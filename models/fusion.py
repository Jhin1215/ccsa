"""Multi-scale fusion of MTCTA and CAQA outputs."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .caqa import AddLinearAttention
from .mtcta import UnifiedVisualTextRefiner, gain_loss_maps


def _gn(num_channels: int) -> nn.GroupNorm:
    if num_channels % 32 == 0:
        g = 32
    else:
        g = max(1, num_channels // 8)
        while g > 1 and num_channels % g != 0:
            g -= 1
    return nn.GroupNorm(g, num_channels)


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

                score_gain, score_loss = gain_loss_maps(pre, post, txt_proj_pre, txt_proj_post)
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
