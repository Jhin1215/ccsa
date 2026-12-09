import contextlib
import os
from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ==============================================================================
# 1. 基础组件 (ReSample, Hooks, CLIP Wrappers)
# ==============================================================================

class ReSample(nn.Module):
    def __init__(self, 
                 C_in: int, 
                 C_out: int, 
                 scale: float = 1.0, 
                 mode: str = "bilinear", 
                 align_corners: bool = False):
        super().__init__()
        self.scale = float(scale)
        self.mode = mode
        self.align_corners = align_corners
        self.proj = nn.Conv2d(C_in, C_out, 1, bias=False)
        self.dw_pw = nn.Sequential(
            nn.Conv2d(C_out, C_out * 2, 3, padding=1, groups=C_out, bias=False),
            nn.GroupNorm(32 if C_out % 32 == 0 else max(1, C_out // 8), C_out * 2),
            nn.ReLU(inplace=True),

            nn.Conv2d(C_out * 2, C_out * 2, 1, bias=False),
            nn.GroupNorm(32 if C_out % 32 == 0 else max(1, C_out // 8), C_out * 2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(C_out * 2, C_out, 1, bias=False),
            nn.GroupNorm(32 if C_out % 32 == 0 else max(1, C_out // 8), C_out),
        )
        nn.init.zeros_(self.dw_pw[-1].weight)
        self.alpha = nn.Parameter(torch.zeros(1))

    def _interp(self, x, scale, mode):
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if mode in {"bilinear", "bicubic", "trilinear"}:
            x = F.interpolate(
                x, scale_factor=scale, mode=mode,
                align_corners=self.align_corners
            )
        else:
            x = F.interpolate(x, scale_factor=scale, mode=mode)
        return x.to(orig_dtype)

    def forward(self, x):
        x = self.proj(x)
        if self.scale != 1.0:
            if self.scale > 1.0:
                x = self._interp(x, self.scale, self.mode)
            else:
                x = self._interp(x, self.scale, "area")
        weight = torch.sigmoid(self.alpha)
        return weight * x + (1 - weight) * self.dw_pw(x)


def _make_hook(
        store: list, 
        idx: int, 
        B: int, 
        reshape_spatial: bool = False, 
        take_cls: bool = False):
    def hook(module, inp, out):
        y = out
        if isinstance(y, (list, tuple)):
            for cand in y:
                if isinstance(cand, torch.Tensor):
                    y = cand
                    break
        if not isinstance(y, torch.Tensor):
            raise RuntimeError(f"Hook output not tensor: {type(y)}")
        if y.dim() != 3:
            raise RuntimeError(
                f"Unexpected hook tensor dim: {y.dim()}, shape={tuple(y.shape)}")
        if y.shape[0] == B:
            pass
        elif y.shape[1] == B:
            y = y.permute(1, 0, 2)
        else:
            raise RuntimeError(
                f"Cannot infer batch dim from shape {tuple(y.shape)} (expected batch {B})")
        if take_cls:
            store[idx] = y[:, 0, :].contiguous()
            return
        if reshape_spatial:
            L = y.shape[1]
            H = int(round(L ** 0.5))
            if H * H == L:
                tok = y
            else:
                if L > 1 and int(round((L - 1) ** 0.5)) ** 2 == L - 1:
                    tok = y[:, 1:, :]
                    L = L - 1
                    H = int(round(L ** 0.5))
                else:
                    raise RuntimeError(
                        f"Token length {L} is not square nor square+1")
            store[idx] = tok.permute(0, 2, 1).reshape(
                B, tok.shape[2], H, H).contiguous()
            return
        store[idx] = y.contiguous()
    return hook


def _make_hook_rn(store: list, idx: int):
    def hook(module, inp, out):
        store[idx] = out.contiguous()
    return hook


class CLIPVisEncoderViT(nn.Module):
    def __init__(self, 
                 base_model: nn.Module, 
                 layer_ids: Tuple[int, ...], 
                 freeze_backbone: bool = True,
                 trainable_layers: Optional[Tuple[int, ...]] = None):
        super().__init__()
        self.full_model = base_model
        visual = base_model.visual
        self._blocks = visual.transformer.resblocks
        self.layer_ids = list(layer_ids)
        self.freeze_backbone = bool(freeze_backbone)
        self.trainable_layers = trainable_layers
        self.enable_backbone_grad = (
            not self.freeze_backbone or
            (self.trainable_layers is not None and len(self.trainable_layers) > 0)
        )

        if self.freeze_backbone:
            for p in visual.parameters():
                p.requires_grad = False
            if self.trainable_layers is not None:
                for lid in self.trainable_layers:
                    blk = self._blocks[lid]
                    for p in blk.parameters():
                        p.requires_grad = True
        
    def forward(self, x: torch.Tensor, return_global: bool = True):
        B = x.size(0)
        handles = []
        store = [None] * len(self.layer_ids)
        id2pos = {lid: p for p, lid in enumerate(self.layer_ids)}
        for i, blk in enumerate(self._blocks):
            if i in id2pos:
                pos = id2pos[i]
                handles.append(
                    blk.register_forward_hook(
                        _make_hook(store, pos, B, reshape_spatial=True))
                )

        grad_ctx = contextlib.nullcontext() if self.enable_backbone_grad else torch.no_grad()
        img_emb = None
        with grad_ctx:
            if return_global:
                img_emb = self.full_model.encode_image(x)
                img_emb = F.normalize(img_emb, dim=-1)
            else:
                _ = self.full_model.encode_image(x)
        for h in handles:
            h.remove()
        return store, img_emb


class CLIPVisEncoderRN(nn.Module):
    def __init__(self, 
                 base_model: nn.Module, 
                 layer_ids: Tuple[int, ...], 
                 freeze_backbone: bool = True,
                 trainable_layers: Optional[Tuple[int, ...]] = None):
        super().__init__()
        self.full_model = base_model
        visual = base_model.visual
    
        self.layers = [visual.layer1, visual.layer2, visual.layer3, visual.layer4]
        self.target_layers = [self.layers[i] for i in layer_ids]
        self.layer_ids = list(layer_ids)
        
        self.freeze_backbone = bool(freeze_backbone)
        self.trainable_layers = trainable_layers
        self.enable_backbone_grad = (
            not self.freeze_backbone or
            (self.trainable_layers is not None and len(self.trainable_layers) > 0)
        )

        if self.freeze_backbone:
            for p in visual.parameters():
                p.requires_grad = False
            if self.trainable_layers is not None:
                for lid in self.trainable_layers:
                    for p in self.layers[lid].parameters():
                        p.requires_grad = True

    def forward(self, x: torch.Tensor, return_global: bool = True):
        B = x.size(0)
        handles = []
        store = [None] * len(self.layer_ids)
        
        for i, layer in enumerate(self.target_layers):
            handles.append(
                layer.register_forward_hook(_make_hook_rn(store, i))
            )

        grad_ctx = contextlib.nullcontext() if self.enable_backbone_grad else torch.no_grad()
        img_emb = None
        
        with grad_ctx:
            if return_global:
                img_emb = self.full_model.encode_image(x)
                img_emb = F.normalize(img_emb, dim=-1)
            else:
                _ = self.full_model.encode_image(x)

        for h in handles:
            h.remove()
            
        return store, img_emb


class CLIPTextEncoder(nn.Module):
    def __init__(self, 
                 base_model: nn.Module, 
                 layer_ids: Tuple[int, ...], 
                 freeze_backbone: bool = True):
        super().__init__()
        self.full_model = base_model
        self.layer_ids = list(layer_ids)
        txt = base_model.transformer
        self._blocks = txt.resblocks
        self.freeze_backbone = bool(freeze_backbone)
        
        if self.freeze_backbone:
            for p in txt.parameters():
                p.requires_grad = False

    def forward(self, text_tokens: torch.LongTensor, return_global: bool = True):
        B = text_tokens.size(0)
        handles = []
        store = [None] * len(self.layer_ids)
        id2pos = {lid: p for p, lid in enumerate(self.layer_ids)}
        for i in self.layer_ids:
            blk = self._blocks[i]
            pos = id2pos[i]
            handles.append(
                blk.register_forward_hook(
                    _make_hook(store, pos, B, reshape_spatial=False, take_cls=True)
                )
            )
        grad_ctx = torch.no_grad() if self.freeze_backbone else contextlib.nullcontext()
        text_emb = None
        with grad_ctx:
            text_emb = self.full_model.encode_text(text_tokens)
            text_emb = F.normalize(text_emb, dim=-1)
        for h in handles:
            h.remove()
        if not return_global:
            text_emb = None
        return store, text_emb


class PromptLib(nn.Module):
    def __init__(self,  
                 tokenizer,
                 class_names: List[str], 
                 templates_pre: List[str], 
                 templates_post: List[str]):
        super().__init__()
        self.tokenizer = tokenizer
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.tokens_pre = self._build_tokens(templates_pre)
        self.tokens_post = self._build_tokens(templates_post)
        pre_all = torch.stack([toks for toks in self.tokens_pre], dim=0)
        post_all = torch.stack([toks for toks in self.tokens_post], dim=0)
        self.register_buffer("tok_pre_all", pre_all, persistent=False)
        self.register_buffer("tok_post_all", post_all, persistent=False)
        self.register_buffer(
            "tok_pre_single", pre_all[:, 0, :].contiguous(), persistent=False)
        self.register_buffer(
            "tok_post_single", post_all[:, 0, :].contiguous(), persistent=False)

    def encode_classes(self, 
                       model, 
                       device: str = "cpu", 
                       which_t: str = "pre", 
                       class_ids: List[int] = None):
        token_lib = self.tokens_pre if which_t == "pre" else self.tokens_post
        feats = []
        for cid in class_ids.tolist():
            toks = token_lib[cid]
            toks = toks.to(device)
            f = model.encode_text(toks)
            f = F.normalize(f, dim=-1)
            f = F.normalize(f.mean(dim=0), dim=-1)
            feats.append(f)
        return torch.stack(feats, dim=0)

    @staticmethod
    def from_list(tokenizer, class_names: List[str]):
        templates_pre = [
            "top-down satellite image before the change showing {}",
            "aerial orthophoto at an earlier time containing {}",
            "satellite view before construction or demolition featuring {}",
            "pre-change overhead imagery with {}",
            "remote sensing image at time t1 showing {}",
        ]
        templates_post = [
            "top-down satellite image after the change showing {}",
            "aerial orthophoto at a later time containing {}",
            "satellite view after construction or demolition featuring {}",
            "post-change overhead imagery with {}",
            "remote sensing image at time t2 showing {}",
        ]
        return PromptLib(tokenizer, class_names, templates_pre, templates_post)

    def _build_tokens(self, templates: List[str]) -> List[torch.Tensor]:
        import clip as _clip
        all_tok = []
        for name in self.class_names:
            prompts = [t.format(name) for t in templates]
            if self.tokenizer is None: 
                toks = _clip.tokenize(prompts)
            else:
                toks = self.tokenizer(prompts)
            if toks.dim() == 1:
                toks = toks.unsqueeze(0)
            all_tok.append(toks)
        return all_tok


# ==============================================================================
# 2. Encoder (去掉 SingleImageTextRefiner，只保留纯文本特征)
# ==============================================================================

class Encoder(nn.Module):
    """
    返回:
        vis_feats   : List[Tensor], 多尺度视觉特征 (B, C_i, H_i, W_i)
        img_emb     : (B, D_img), CLIP 图像全局 embedding（已归一化）
        text_global : (B, K+1, D_txt) 包含 K 个地物 embedding + 1 个加权先验
    """
    def __init__(self,
                 base_model: nn.Module,
                 tokenizer,
                 clip_name: str,
                 layer_ids: Tuple[int, ...],
                 out_dims: Tuple[int, ...],
                 up_rates: Tuple[float, ...] = (4, 2, 1, 1),
                 multi_template: bool = True,
                 freeze_backbone: bool = True,
                 class_names: Optional[List[str]] = None,
                 use_text: bool = False):
        super().__init__()
        self.layer_ids = list(layer_ids)
        self.full_model = base_model
        self.use_text = bool(use_text)

        # ------- 1. 骨干类型 & 通道数 -------
        self.backbone_type = "vit" if "ViT" in clip_name else (
            "rn" if "RN" in clip_name else "unknown"
        )

        if self.backbone_type == "vit":
            # ViT
            self.vis_enc = CLIPVisEncoderViT(
                base_model, layer_ids,
                freeze_backbone=freeze_backbone,
                trainable_layers=(3, 5, 8, 11)
            )
            embed_dim = base_model.visual.transformer.width
            in_channels_list = [embed_dim] * len(layer_ids)

            if len(up_rates) != len(out_dims):
                raise ValueError("up_rates length must match out_dims length")
            if len(in_channels_list) != len(out_dims):
                raise ValueError(
                    f"Layer IDs resulted in {len(in_channels_list)} channels "
                    f"but out_dims expects {len(out_dims)}"
                )
            self.ups = nn.ModuleList(
                [ReSample(cin, od, sc) for cin, od, sc in zip(in_channels_list, out_dims, up_rates)]
            )
            self.rn_proj = None

        elif self.backbone_type == "rn":
            # RN 多尺度
            self.vis_enc = CLIPVisEncoderRN(
                base_model, layer_ids,
                freeze_backbone=freeze_backbone,
                trainable_layers=(0, 1, 2, 3)
            )

            rn_visual = base_model.visual
            all_stages = [rn_visual.layer1, rn_visual.layer2,
                          rn_visual.layer3, rn_visual.layer4]

            def get_out_channels(layer_module):
                for m in reversed(list(layer_module.modules())):
                    if isinstance(m, nn.Conv2d):
                        return m.out_channels
                return 256  # fallback

            in_channels_list = [get_out_channels(all_stages[i]) for i in layer_ids]

            if len(in_channels_list) != len(out_dims):
                raise ValueError(
                    f"ResNet layer_ids -> {len(in_channels_list)} feature maps, "
                    f"but out_dims expects {len(out_dims)}"
                )

            rn_proj = []
            for cin, cout in zip(in_channels_list, out_dims):
                if cin == cout:
                    rn_proj.append(nn.Identity())
                else:
                    rn_proj.append(nn.Conv2d(cin, cout, kernel_size=1, bias=False))
            self.rn_proj = nn.ModuleList(rn_proj)
            self.ups = None

        else:
            raise ValueError(f"Unsupported clip_name: {clip_name}")

        # ------- 2. 文本编码器 -------
        if self.use_text:
            if class_names is None:
                class_names = ["building", "road", "water", "vegetation", "bare land"]

            self.prompt_lib = PromptLib.from_list(tokenizer, class_names)
            self.multi_template = bool(multi_template)
            self.text_enc = CLIPTextEncoder(
                base_model, layer_ids=(),
                freeze_backbone=freeze_backbone
            )

            if hasattr(base_model, "text_projection"):
                text_dim = base_model.text_projection.shape[1]
            else:
                text_dim = base_model.transformer.width
            self.text_dim = text_dim
        else:
            self.prompt_lib = None
            self.text_enc = None
            self.multi_template = False
            self.text_dim = None

    def forward(self,
                x: torch.Tensor,
                ids: Optional[torch.Tensor] = None,
                scores: Optional[torch.Tensor] = None,
                which_branch: str = 'pre',
                return_global: bool = True):
        device = x.device

        # ------- visual -------
        store_vis, img_emb = self.vis_enc(x, return_global=return_global)

        vis_feats: List[torch.Tensor] = []
        if self.backbone_type == "vit":
            for feat, up in zip(store_vis, self.ups):
                vis_feats.append(up(feat))
        elif self.backbone_type == "rn":
            for feat, proj in zip(store_vis, self.rn_proj):
                vis_feats.append(proj(feat))
        else:
            raise RuntimeError(f"Unknown backbone_type: {self.backbone_type}")

        # 视觉 context：默认用多尺度里的最后一层（语义最强）
        # visual_context = vis_feats[-1] if len(vis_feats) > 0 else None
        # 现在不再在这里使用 refiner，所以 visual_context 不再参与文本调制

        # ------- 只用视觉 -------
        if (not self.use_text) or (ids is None) or (scores is None):
            return vis_feats, img_emb, None

        # ------- 文本分支 -------
        B, K = ids.shape
        ids = ids.to(device=device, dtype=torch.long)
        scores = scores.to(device=device, dtype=torch.float32)

        # 提取基础文本特征 (CLIP Frozen)
        all_ids, inv = torch.unique(ids, sorted=True, return_inverse=True)
        pos_flat = inv.view(B, K)

        if self.multi_template:
            tok_table_all = (
                self.prompt_lib.tok_pre_all if which_branch == 'pre'
                else self.prompt_lib.tok_post_all
            )
            tokens_all = tok_table_all.index_select(0, all_ids)
            Nc, Tmpl, ctx = tokens_all.shape
            tokens_flat = tokens_all.view(Nc * Tmpl, ctx).to(device)
            _, text_all = self.text_enc(tokens_flat, return_global=True)
            Dt = text_all.shape[-1]
            cls_embs = text_all.view(Nc, Tmpl, Dt).mean(dim=1)
        else:
            tok_table = (
                self.prompt_lib.tok_pre_single if which_branch == 'pre'
                else self.prompt_lib.tok_post_single
            )
            tokens = tok_table.index_select(0, all_ids).to(device)
            _, cls_embs = self.text_enc(tokens, return_global=True)
            Dt = cls_embs.shape[-1]

        # f_bk: 每个样本 K 类别的文本 embedding (B, K, Dt)
        f_bk = cls_embs.index_select(0, pos_flat.reshape(-1)).view(B, K, Dt)

        intervention = os.environ.get("PROMPT_INTERVENTION", "").lower()
        if intervention == "zero":
            f_bk = torch.zeros_like(f_bk)
        elif intervention == "shuffle" and B > 1:
            f_bk = torch.roll(f_bk, shifts=1, dims=0)

        # 这里不再做 SingleImageTextRefiner 调制，直接用 CLIP 文本特征

        # text_global: 
        # 构造 K+1 维度：前 K 个是文本 embedding，第 K+1 个是基于 CLIP Score 加权的 Prior
        w = torch.softmax(scores, dim=1).unsqueeze(-1)   # (B, K, 1)
        prior_mean = (w * f_bk).sum(dim=1, keepdim=True) # (B, 1, Dt)

        # 最终输出 (B, K+1, Dt)
        text_global = torch.cat([f_bk, prior_mean], dim=1)
        
        return vis_feats, img_emb, f_bk
