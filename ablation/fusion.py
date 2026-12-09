import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Literal

from ablation.text import _gn, UnifiedVisualTextRefiner
from ablation.attn_blocks import AddLinearAttention, CrossSwapAttention


class Fusion(nn.Module):
    def __init__(
        self,
        text_global: int = 1024,
        img_global: int = 1024,
        num_classes: int = 5,
        embed_dims: Tuple[int, ...] = (64, 128, 256, 512),
        heads: Tuple[int, ...] = (1, 2, 4, 8),
        mlp_ratios: Tuple[float, ...] = (3.5, 3.5, 3.5, 3.5),
        drop: float = 0.1,
        use_text_alignment: bool = True,
        attention_mode: Literal["delta_linear", "cross"] = "delta_linear",
        use_visual_gate: bool = True,
        use_align_para: bool = True,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.img_global_dim = img_global
        self.text_global_dim = text_global
        self.use_text_alignment = use_text_alignment
        self.attention_mode = attention_mode

        num_stages = len(embed_dims)

        if self.use_text_alignment:
            self.inject_indices = [num_stages - 2, num_stages - 1] if num_stages >= 2 else [num_stages - 1]
            self.sem_channels = 2 * num_classes  # Gain+Loss
        else:
            self.inject_indices = []
            self.sem_channels = 0

        # -------------------
        # Attention Blocks
        # -------------------
        self.attn = nn.ModuleList()
        for i, (embed_dim, head, ratio) in enumerate(zip(embed_dims, heads, mlp_ratios)):
            if self.attention_mode == "delta_linear":
                use_q_mod = self.use_text_alignment and (i in self.inject_indices)
                self.attn.append(
                    AddLinearAttention(
                        dim=embed_dim,
                        num_head=head,
                        mlp_ratio=ratio,
                        img_global_dim=img_global,
                        text_global_dim=(text_global if self.use_text_alignment else None),
                        use_q_modulator=use_q_mod,
                        drop=drop,
                        use_visual_gate=use_visual_gate
                    )
                )
            elif self.attention_mode == "cross":
                self.attn.append(
                    CrossSwapAttention(
                        dim=embed_dim,
                        num_head=head,
                        mlp_ratio=ratio,
                        drop=drop,
                    )
                )
            else:
                raise ValueError(f"Unknown attention_mode={self.attention_mode}")

        # delta_sem 侧支：纯视觉差异（无论是否用 text，都保留）
        self.mv2s = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim + 1, dim + 1, 3, 1, 1, bias=False),
                    nn.ReLU(True),
                    _gn(dim + 1),
                    nn.Conv2d(dim + 1, dim, 1, bias=False),
                )
                for dim in embed_dims
            ]
        )

        # -------------------
        # 创新点1：Text Alignment 相关（仅在 use_text_alignment=True 时创建）
        # -------------------
        if self.use_text_alignment:
            self.text_refiners = nn.ModuleList()
            self.text_projs = nn.ModuleList()
            self.pre_fuse = nn.ModuleList()
            self.post_fuse = nn.ModuleList()

            for dim in embed_dims:
                refiner = UnifiedVisualTextRefiner(
                    text_dim=text_global,
                    visual_dim=img_global,
                    num_heads=8,
                    dropout=0.1,
                    use_align_para=use_align_para
                )
                proj = nn.Linear(text_global, dim, bias=False) if (text_global != dim) else nn.Identity()

                extra = self.sem_channels  # 2K
                self.text_refiners.append(refiner)
                self.text_projs.append(proj)

                # 只有文本模式才“融合回 dim”
                self.pre_fuse.append(nn.Conv2d(dim + extra, dim, 1, bias=False))
                self.post_fuse.append(nn.Conv2d(dim + extra, dim, 1, bias=False))

            self.temporal_vis_proj = nn.Linear(img_global * 2, img_global)
            self.sem_mlp_pre = nn.Linear(num_classes, img_global)
            self.sem_mlp_post = nn.Linear(num_classes, img_global)

        # 视觉增强支路（保持原结构）
        self.dwpws = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                    nn.ReLU(True),
                    _gn(dim),
                    nn.Conv2d(dim, dim, 1, bias=False),
                    nn.ReLU(True),
                    _gn(dim),
                )
                for dim in embed_dims
            ]
        )

        self.betas = nn.ParameterList([nn.Parameter(torch.tensor(0.0)) for _ in embed_dims])
        self.gammas = nn.ParameterList([nn.Parameter(torch.tensor(-2.0)) for _ in embed_dims])

    def forward(
        self,
        pre_feats: List[torch.Tensor],
        post_feats: List[torch.Tensor],
        pre_img_global: torch.Tensor,
        post_img_global: torch.Tensor,
        pre_text_tokens: Optional[torch.Tensor] = None,
        post_text_tokens: Optional[torch.Tensor] = None,
    ):
        outs: List[torch.Tensor] = []
        cls_maps: List[torch.Tensor] = []

        if self.use_text_alignment:
            if pre_text_tokens is None or post_text_tokens is None:
                raise ValueError("use_text_alignment=True 时需要 pre_text_tokens 和 post_text_tokens")

        B = pre_feats[0].shape[0]

        # 注意：这里不再把 pre_fuse/post_fuse 写进 zip 里
        for i, (pre, post, attn_block, mv2, dwpw) in enumerate(
            zip(pre_feats, post_feats, self.attn, self.mv2s, self.dwpws)
        ):
            # 1) 纯视觉差异：abs_diff + x_diff
            abs_diff = torch.abs(pre - post)
            cos_sim = F.cosine_similarity(pre, post, dim=1, eps=1e-6)
            x_diff = (1.0 - cos_sim).unsqueeze(1).clamp(min=0.0)  # [B,1,H,W]
            delta_sem = mv2(torch.cat([abs_diff, x_diff], dim=1))  # [B,dim,H,W]

            sem_pre_glb = None
            sem_post_glb = None

            # -----------------------------
            # 有文本：才做图文对齐、语义注入、融合回 dim
            # 没文本：就别融合，直接用 pre/post 原特征
            # -----------------------------
            if self.use_text_alignment and (i in self.inject_indices):
                refiner = self.text_refiners[i]
                proj = self.text_projs[i]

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

                score_pre = torch.einsum("bchw,bkc->bkhw", vis_pre, txt_pre_norm)
                score_post = torch.einsum("bchw,bkc->bkhw", vis_post, txt_post_norm)

                score_gain = F.relu(score_post - score_pre)
                score_loss = F.relu(score_pre - score_post)
                semantic_change = torch.cat([score_gain, score_loss], dim=1)  # [B,2K,H,W]

                pre_cat = torch.cat([pre, semantic_change], dim=1)
                post_cat = torch.cat([post, semantic_change], dim=1)

                cls_maps.append(score_gain + score_loss)

                total_change = score_gain + score_loss
                sem_hint = F.adaptive_avg_pool2d(total_change, (1, 1)).view(B, self.num_classes)
                sem_pre_glb = self.sem_mlp_pre(sem_hint)
                sem_post_glb = self.sem_mlp_post(sem_hint)

                pre_enh = self.pre_fuse[i](pre_cat)
                post_enh = self.post_fuse[i](post_cat)
            else:
                # 没文本（或不注入阶段）：不融合
                pre_enh = pre
                post_enh = post

            # global 输入（文本开启且有 sem_hint 才叠加）
            if sem_pre_glb is not None and sem_post_glb is not None:
                pre_glb_for_attn = pre_img_global + sem_pre_glb
                post_glb_for_attn = post_img_global + sem_post_glb
            else:
                pre_glb_for_attn = pre_img_global
                post_glb_for_attn = post_img_global

            # attention（创新点2可消融）
            attn_out = attn_block(
                x=[pre_enh, post_enh, delta_sem, x_diff],
                pre_img_global=pre_glb_for_attn,
                post_img_global=post_glb_for_attn,
                pre_text_global=(pre_text_tokens if self.use_text_alignment else None),
                post_text_global=(post_text_tokens if self.use_text_alignment else None),
            )

            beta = torch.sigmoid(self.betas[i])
            fused = (1 - beta) * delta_sem + beta * attn_out

            gamma = torch.sigmoid(self.gammas[i])
            fused = fused + gamma * dwpw(fused)

            outs.append(fused)

        return outs, cls_maps
