from typing import Tuple, List, Any, Dict
from pathlib import Path

import torch, clip
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

# from models.encoder import Encoder  # 无文本
from models.encoder1 import Encoder
# from models.encoder2 import Encoder
# from models.encoder3 import Encoder
# from models.fusion import Fusion
# from models.fusion1 import Fusion
# from models.fusion2 import Fusion
#from models.fusion4 import Fusion
#from models.fusion5 import Fusion
#from models.fusion6 import Fusion
#from models.fusion7 import Fusion
# from models.fusion8 import Fusion
# from models.fusion11 import Fusion
# from models.fusion12 import Fusion # 视觉最好
# from models.fusion10 import Fusion # swin fusion
# from models.fusion13 import Fusion # 加入文本
# from models.fusion15 import Fusion # 加入文本
# from models.fusion16 import Fusion # 目前最好 92.01
# from models.fusion16all import Fusion 
# from models.fusion17 import Fusion # 方案1
# from models.fusion18 import Fusion # 方案1+2
#from models.fusion19 import Fusion # 加入se
#from models.fusion20 import Fusion # 改对抗公式，修复一下逻辑小bug
#from models.fusion21 import Fusion # 小改优化
# from models.fusion22 import Fusion # base16,替换对抗公式
# from models.fusion16bantiaozhi import Fusion 
# from models.fusion16banbiastiaozhi import Fusion 
# from models.fusion23 import Fusion
# from models.fusion24 import Fusion  
# from models.fusion12 import Fusion 
# from models.fusion26 import Fusion #不是居于16改的，就加入了一个对齐和图文交叉注意力（3个），没有调制
# from models.fusion27 import Fusion #3个交叉注意力，有q调制。
# from models.fusion28 import Fusion # 全局视文对齐，拼接到-1 -2.调整 bias。
# from models.fusion30 import Fusion # gemini优化28
# from models.fusion31 import Fusion # gemini优化28-交叉和q查询给了动态参数。
# from models.fusion32 import Fusion # gemini优化29-加了可学习残差
# from models.fusion33 import Fusion # gput优化公式(92.04)
# from models.fusion35 import Fusion # gput优化公式 + gpt优化对齐 3k 个通道
# from models.fusion36 import Fusion # gemini优化损失 k 个通道

# from models.fusion38 import Fusion # 优化37
# from models.fusion39 import Fusion # 在fusion37上,encoder2做可学习模板, 没有交叉注意力对齐了。
# from models.fusion40 import Fusion # base37+硕硕哥建议的adapter




class Net(nn.Module):
    def __init__(self, 
                output_nc: int,
                base_model: any,
                clip_name: str,
                tokenizer: any,
                embed_dims: Tuple[int, ...] = (64, 128, 256, 512),
                depths: Tuple[int, ...] = (2, 2, 6, 2),
                up_rates: Tuple[int, ...] =(4, 2, 1, 0.5),
                heads: Tuple[int, ...] = (1, 2, 4, 8),
                mlp_ratios: Tuple[int, ...] = (3.5, 3.5, 3.5, 3.5),
                # layer_ids: Tuple[int] = (3, 5, 7, 11),
                layer_ids: Tuple[int] = (3, 5, 8, 11),
                dropout: float = 0.1,
                net: str = 'cdclip',
                class_name_path: str = None,
                img_emb_dim: int = 1024,
                text_dim: int = 1024,
                ablation_setting: Dict = None,
                # topk: int = 5,
                # use_text: bool = True,
                # use_attn: bool = True
                ):
        super().__init__()
        if ablation_setting['use_text'] and class_name_path is not None:
            self.topk = ablation_setting['topk']
            class_names: List[str] = []
            with open(Path(class_name_path), "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    class_names.append(s.split(",")[0].strip())
        else:
            class_names = None

        # shared encoder
        self.enc = Encoder(
            base_model=base_model,
            clip_name=clip_name,
            tokenizer=tokenizer,
            layer_ids=layer_ids,
            out_dims=embed_dims,
            class_names=class_names,
            up_rates=up_rates,
            use_text=ablation_setting['use_text'],
            multi_template=ablation_setting['use_multi_t']
        )
        # cdclip
        if net == 'cdclip':
            from models.fusion37 import Fusion # 2k 个通道(92.05)
            from models.decoder_swin_text import SwinTextDecoder        
            self.fusion = Fusion(
                text_global=text_dim, 
                img_global=img_emb_dim,
                embed_dims=[64, 128, 256, 512],
                heads=heads,
                mlp_ratios=mlp_ratios,
                drop=0.1,
                use_text=ablation_setting['use_text'],
                num_classes=ablation_setting['topk'],
            )
            # decoder
            self.dec = SwinTextDecoder(num_classes=output_nc)
        else:
            # ablation
            from ablation.fusion import Fusion
            from ablation.decoder_swin_text import SwinTextDecoder
            # ban text
            if not ablation_setting['use_text']:
                self.fusion = Fusion(
                    text_global=text_dim, 
                    img_global=img_emb_dim,
                    embed_dims=[64, 128, 256, 512],
                    heads=heads,
                    mlp_ratios=mlp_ratios,
                    drop=0.1,
                    num_classes=ablation_setting['topk'],
                    use_text_alignment=ablation_setting['use_text'],
                    attention_mode='delta_linear')
                self.dec = SwinTextDecoder(num_classes=output_nc)
            # ban attn
            elif not ablation_setting['use_attn']:
                self.fusion = Fusion(
                    text_global=text_dim, 
                    img_global=img_emb_dim,
                    embed_dims=[64, 128, 256, 512],
                    heads=heads,
                    mlp_ratios=mlp_ratios,
                    drop=0.1,
                    num_classes=ablation_setting['topk'],
                    use_text_alignment=ablation_setting['use_text'],
                    attention_mode='cross')
                self.dec = SwinTextDecoder(num_classes=output_nc)
            
            # 其他消融
            else:
                self.fusion = Fusion(
                    text_global=text_dim, 
                    img_global=img_emb_dim,
                    embed_dims=[64, 128, 256, 512],
                    heads=heads,
                    mlp_ratios=mlp_ratios,
                    drop=0.1,
                    num_classes=ablation_setting['topk'],
                    use_text_alignment=ablation_setting['use_text'],
                    attention_mode='delta_linear',
                    use_visual_gate=ablation_setting['use_visual_gate'],
                    use_align_para=ablation_setting['use_align_para'])
                self.dec = SwinTextDecoder(num_classes=output_nc)

    def forward(self,
                x: Tuple[torch.Tensor, ...], 
                prompt: Tuple[torch.Tensor, ...] = None
                ) -> List[torch.Tensor]:
        if isinstance(x, tuple):
            x1, x2 = x
            idx_t1, idx_t2, sc_t1, sc_t2 = prompt
        else:
            x1 = x
            x2 = x
        
        vis_feat1, img_emb1, text_emb1 = self.enc(x1, idx_t1, sc_t1)
        vis_feat2, img_emb2, text_emb2 = self.enc(x2, idx_t2, sc_t2, which_branch='post')
        fusion_feat, cls_prior = self.fusion(
            vis_feat1, vis_feat2, 
            img_emb1, img_emb2,
            text_emb1, text_emb2
        )

        feats, d = self.dec(fusion_feat)
        vis_dict = {
            '1e64': vis_feat1[0],
            '1e32': vis_feat1[1],
            '1e16': vis_feat1[2],
            '1e8': vis_feat1[3],
            '2e64': vis_feat2[0],
            '2e32': vis_feat2[1],
            '2e16': vis_feat2[2],
            '2e8': vis_feat2[3],
            'f64': fusion_feat[0],
            'f32': fusion_feat[1],
            'f16': fusion_feat[2],
            'f8': fusion_feat[3],
            'd64': d[0],
            'd32': d[1],
            'd16': d[2],
        }
        return feats, vis_dict, cls_prior


def get_net(args):
    ablation_setting = {
        'use_text': True,
        'use_attn': True,
        'topk': 5,
        'clip_name': 'RN50',
        'use_visual_gate': True,
        'use_align_para': True,
        'use_multi_t': True,
    }
    if args.net == 'cdclip':
        pass
    
    elif args.net == 'ban_text':
        ablation_setting['use_text'] = False

    elif args.net == 'ban_attn':
        ablation_setting['use_attn'] = False

    elif args.net == 'base_vit':
        ablation_setting['clip_name'] = 'ViT-B/16'

    elif args.net == 'topk3':
        ablation_setting['topk'] = 3

    elif args.net == 'topk4':
        ablation_setting['topk'] = 4

    elif args.net == 'topk6':
        ablation_setting['topk'] = 6
    
    elif args.net == 'wo_visual_gate':
        ablation_setting['use_visual_gate'] = False

    elif args.net == 'wo_align_para':
        ablation_setting['use_align_para'] = False

    elif args.net == 'use_single_t':
        ablation_setting['use_multi_t'] = False
        
    else:
        raise "model not definition !!!"

    model, preprocess = clip.load(
        ablation_setting['clip_name'],
        device=args.device,
        download_root='./',
    )
    if 'ViT' in ablation_setting['clip_name']:
        resize_clip_pos_embed(model, new_img_size=256)
        layer_ids=(3, 5, 8, 11)
        img_emb_dim=512
        text_dim= 512
    else:
        resize_clip_rn_pos_embed(model, new_img_size=256)
        layer_ids=(0, 1, 2, 3)
        img_emb_dim=1024
        text_dim= 1024
        
    net = Net(
        args.output_nc, 
        base_model=model.float(),
        clip_name=ablation_setting['clip_name'],
        tokenizer=None,
        layer_ids=layer_ids,
        dropout=args.dropout,
        net=args.net,
        class_name_path=args.class_name_path,
        img_emb_dim=img_emb_dim,
        text_dim=text_dim,
        ablation_setting = ablation_setting
    )
    return net.to(args.device), preprocess


def resize_clip_pos_embed(model, new_img_size: int = 256):
    """
    将官方 CLIP ViT 的 visual.positional_embedding 从 (L0, C)
    插值到 (L1, C)，其中 L0 = 1 + H0*W0，L1 = 1 + H1*W1，
    H1 = W1 = new_img_size / patch_size.
    """
    pe = model.visual.positional_embedding      # (L0, C)
    assert pe.dim() == 2, f"expected 2D pos_embed, got {pe.dim()}D with shape {tuple(pe.shape)}"

    # 拆出 CLS 和 spatial 部分
    cls_pos = pe[:1, :]                         # (1, C)
    spatial_pos = pe[1:, :]                     # (L0-1, C)

    L = spatial_pos.shape[0]                    # L = H0*W0
    H0 = W0 = int(L ** 0.5)
    assert H0 * W0 == L, f"pos_embed length {L} 不是方形网格"

    C = spatial_pos.shape[-1]

    # (L, C) -> (1, C, H0, W0)
    spatial_pos = spatial_pos.reshape(1, H0, W0, C).permute(0, 3, 1, 2)

    # 从 conv1 拿 patch size
    patch = model.visual.conv1.kernel_size[0]   # ViT-B/16 是 16
    H1 = W1 = new_img_size // patch            # 256/16=16

    # 双三次插值到新的网格 (1, C, H1, W1)
    spatial_pos = F.interpolate(
        spatial_pos,
        size=(H1, W1),
        mode="bicubic",
        align_corners=False,
    )

    # (1, C, H1, W1) -> (H1*W1, C)
    spatial_pos = spatial_pos.permute(0, 2, 3, 1).reshape(H1 * W1, C)

    # 拼回 CLS：(1 + H1*W1, C)
    new_pe = torch.cat([cls_pos, spatial_pos], dim=0)

    # 替换掉原来的位置编码
    model.visual.positional_embedding = nn.Parameter(new_pe)

    # 顺手更新一下 image_resolution
    if hasattr(model.visual, "image_resolution"):
        model.visual.image_resolution = new_img_size

    print(f"[CLIP] resized positional_embedding: {L+1} -> {H1*W1+1}")


def resize_clip_rn_pos_embed(model, new_img_size: int = 256):
    """
    RN: 调整 ModifiedResNet.attnpool 的 positional_embedding.
    原来是 (HW0+1, C)，其中 HW0 = H0*W0 = 7*7=49（对 RN50 而言），
    我们要插值到新的 H1*W1，其中 H1 = W1 = new_img_size / stride.
    stride 一般等于 image_resolution / H0.
    """
    visual = model.visual
    attnpool = visual.attnpool

    pe = attnpool.positional_embedding  # (L0, C)
    assert pe.dim() == 2, f"expected 2D attnpool.positional_embedding, got {pe.dim()}D"

    L0, C = pe.shape
    HW0 = L0 - 1
    H0 = W0 = int(HW0 ** 0.5)
    assert H0 * W0 == HW0, f"RN attnpool pos_embed length {HW0} 不是方形网格"

    cls_pos = pe[:1, :]      # (1, C)
    spatial_pos = pe[1:, :]  # (HW0, C)

    # (HW0, C) -> (1, C, H0, W0)
    spatial_pos = spatial_pos.reshape(1, H0, W0, C).permute(0, 3, 1, 2)

    # 推出 stride，并计算新的 H1,W1
    if hasattr(visual, "image_resolution"):
        img_res0 = visual.image_resolution
    else:
        img_res0 = 224  # CLIP RN 默认

    stride = img_res0 // H0      # 对 RN50 是 224//7 = 32
    H1 = W1 = new_img_size // stride

    # 插值到 (H1, W1)
    spatial_pos = F.interpolate(
        spatial_pos,
        size=(H1, W1),
        mode="bicubic",
        align_corners=False,
    )

    # -> (H1*W1, C)
    spatial_pos = spatial_pos.permute(0, 2, 3, 1).reshape(H1 * W1, C)

    new_pe = torch.cat([cls_pos, spatial_pos], dim=0)  # (1+H1*W1, C)
    attnpool.positional_embedding = nn.Parameter(new_pe)

    # AttentionPool2d 里有一个 spatial_dim，也要更新一下
    if hasattr(attnpool, "spatial_dim"):
        attnpool.spatial_dim = H1

    if hasattr(visual, "image_resolution"):
        visual.image_resolution = new_img_size

    print(f"[CLIP][RN] resized attnpool.positional_embedding: {L0} -> {1 + H1*W1}, "
          f"grid {H0}x{W0} -> {H1}x{W1}")