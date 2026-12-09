import math
from typing import Any, List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import LambdaLR, SequentialLR, LinearLR, CosineAnnealingWarmRestarts
import torch.nn.functional as F


from typing import Tuple, List, Dict
import torch
import torch.nn as nn

def build_param_groups(
    model: nn.Module,
    base_lr: float,
    wd: float,
    backbone_layer_ids: Tuple[int, ...] = (),
    backbone_prefix: str = "backbone",
    backbone_lr_mult: float = 1.0,

    # ✅ 新增：prompt 学习率倍率
    prompt_lr_mult: float = 10.0,

    # ✅ 新增：prompt 参数命名关键词（覆盖 ctx_pre/ctx_post/prompt_learner）
    prompt_keywords: Tuple[str, ...] = ("prompt_learner", "ctx_pre", "ctx_post"),
) -> List[Dict]:

    decay: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []
    backbone_decay: List[torch.nn.Parameter] = []
    backbone_no_decay: List[torch.nn.Parameter] = []

    # ✅ 新增：prompt 单独两组（decay/no_decay）
    prompt_decay: List[torch.nn.Parameter] = []
    prompt_no_decay: List[torch.nn.Parameter] = []

    norm_types = (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm, nn.SyncBatchNorm)
    norm_param_set = set()
    for m in model.modules():
        if isinstance(m, norm_types):
            for p in m.parameters(recurse=False):
                norm_param_set.add(p)

    if backbone_layer_ids:
        layer_patterns = [f"{backbone_prefix}.{int(lid)}" for lid in backbone_layer_ids]
    else:
        layer_patterns = [backbone_prefix]

    def is_backbone_param(name: str) -> bool:
        return any(pat in name for pat in layer_patterns)

    def is_prompt_param(name: str) -> bool:
        return any(k in name for k in prompt_keywords)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        flag_prompt = is_prompt_param(name)
        flag_backbone = is_backbone_param(name) if layer_patterns else False

        # ✅ 不做 decay 的常见参数（你原本的保留）
        name_in_no_decay = any(s in name for s in (
            'relative_position_bias_table', 'pos_embed', 'absolute_pos_embed',
            'positional_embedding', 'token_embedding', 'cls_token',
            'contexts', 'context', 'contexts2', 'gate_alpha', 'gate_beta',
            'bias', 'gamma', 'beta'
        ))
        is_norm_or_bias = (p in norm_param_set) or name_in_no_decay

        # ✅ 优先把 prompt 参数拎出来（不要被 backbone/others 吃掉）
        if flag_prompt:
            if is_norm_or_bias:
                prompt_no_decay.append(p)
            else:
                prompt_decay.append(p)
            continue

        # backbone 分组
        if flag_backbone:
            if is_norm_or_bias:
                backbone_no_decay.append(p)
            else:
                backbone_decay.append(p)
        else:
            if is_norm_or_bias:
                no_decay.append(p)
            else:
                decay.append(p)

    param_groups: List[Dict] = []

    # -------------------------
    # 1) 普通参数
    # -------------------------
    if decay:
        param_groups.append({"params": decay, "weight_decay": wd, "lr": base_lr})
    if no_decay:
        param_groups.append({"params": no_decay, "weight_decay": 0.0, "lr": base_lr})

    # -------------------------
    # 2) Backbone 参数
    # -------------------------
    if backbone_decay:
        param_groups.append({"params": backbone_decay, "weight_decay": wd, "lr": base_lr * backbone_lr_mult})
    if backbone_no_decay:
        param_groups.append({"params": backbone_no_decay, "weight_decay": 0.0, "lr": base_lr * backbone_lr_mult})

    # -------------------------
    # 3) Prompt 参数（✅ 新增）
    #    一般建议 wd=0
    # -------------------------
    prompt_lr = base_lr * float(prompt_lr_mult)
    if prompt_decay:
        param_groups.append({"params": prompt_decay, "weight_decay": 0.0, "lr": prompt_lr})
    if prompt_no_decay:
        param_groups.append({"params": prompt_no_decay, "weight_decay": 0.0, "lr": prompt_lr})

    # 打印信息
    print(f">>>> Optimizer Groups (Base LR: {base_lr}, WD: {wd}, "
          f"Backbone Mult: {backbone_lr_mult}, Prompt Mult: {prompt_lr_mult})")
    for i, g in enumerate(param_groups):
        n_param = sum(p.numel() for p in g["params"])
        print(f"  Group {i}: lr={g['lr']:.2e}, wd={g['weight_decay']}, params={n_param}")

    return param_groups



def get_optimizer(args, model: nn.Module):
    opt = args.optimizer.lower()
    base_lr = float(getattr(args, "lr", 1e-4))
    weight_decay = float(getattr(args, "weight_decay", 0.01))

    backbone_lr_mult = float(getattr(args, "backbone_lr_mult", 1.0))

    # ✅ 新增：prompt_lr_mult（默认给 10x）
    prompt_lr_mult = float(getattr(args, "prompt_lr_mult", 10.0))

    backbone_layers_arg = getattr(args, "backbone_layers", None)
    backbone_layer_ids = ()
    if backbone_layers_arg:
        if isinstance(backbone_layers_arg, str):
            backbone_layer_ids = tuple(int(x.strip()) for x in backbone_layers_arg.split(",") if x.strip())
        else:
            backbone_layer_ids = tuple(int(x) for x in backbone_layers_arg)

    if opt == 'adamw':
        param_groups = build_param_groups(
            model,
            base_lr=base_lr,
            wd=weight_decay,
            backbone_layer_ids=backbone_layer_ids,
            backbone_prefix="backbone",
            backbone_lr_mult=backbone_lr_mult,

            # ✅ 把 prompt 倍率传进去
            prompt_lr_mult=prompt_lr_mult,

            # ✅ 可选：你项目里如果 prompt 名字不同，把关键词加进来
            prompt_keywords=("prompt_learner", "ctx_pre", "ctx_post"),
        )
        print("==== Trainable params containing 'prompt' / 'ctx_' ====")
        for n, p in model.named_parameters():
            if p.requires_grad and ("prompt" in n or "ctx_" in n):
                print(n, p.shape, p.dtype, p.device)
        optimizer = AdamW(
            param_groups,
            lr=base_lr,            # 这个全局 lr 不影响每组里自定义的 lr
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay
        )
        return optimizer

    elif opt == 'sgd':
        return SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=weight_decay)

    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")


class MyLambdaLR(LambdaLR):
    """
    支持 warmup 的 poly / linear LR：
    - total_iters: 用“iter”为单位（= optimizer.step 调用次数），这里直接用 args.all_iters
    - warmup_steps: 多少个 iter 用于线性升温
    """

    def __init__(
        self,
        optimizer,
        total_iters: int,
        lr_mode: str = "poly",
        power: float = 1.0,
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ):
        self.total_iters = int(max(1, total_iters))
        self.lr_mode = lr_mode
        self.power = float(power)
        self.warmup_steps = int(max(0, warmup_steps))
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        super().__init__(optimizer, self.lr_lambda, last_epoch=last_epoch)

    def lr_lambda(self, current_step: int):
        current_step = max(0, min(int(current_step), self.total_iters))
        
        # Warmup: 线性增加
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            alpha = float(current_step) / float(self.warmup_steps)
            return max(1e-6, alpha) 
        else:
            if self.lr_mode == "poly":
                curr_decay_step = current_step - self.warmup_steps
                total_decay_steps = max(1, self.total_iters - self.warmup_steps)
                factor = (1.0 - float(curr_decay_step) / float(total_decay_steps)) ** self.power
                
            elif self.lr_mode == "linear":
                t=1
                T=1
                lr = self.base_lr * (1.0 - float(t) / float(T))
            else:
                raise ValueError(f"Unsupported mode: {self.lr_mode}")

        return max(self.min_lr_ratio, factor)


class WarmupCosineLR(LambdaLR):
    def __init__(
        self,
        optimizer,
        total_steps: int,
        warmup_ratio: float = 0.05,
        min_lr_ratio: float = 1 / 300,
        last_epoch: int = -1,
    ):
        """
        total_steps: 同样按 iter（optimizer.step 调用次数）来
        warmup_ratio: 多少比例的 step 用于 warmup
        min_lr_ratio: 末尾 LR 相对于 base_lr 的比例
        """
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(1, int(self.total_steps * float(warmup_ratio)))
        self.min_lr_ratio = float(min_lr_ratio)

        def _lr_lambda(step: int):
            step = max(0, min(step, self.total_steps))
            if step < self.warmup_steps:
                # 线性 warmup：0 → 1
                return float(step) / float(self.warmup_steps)
            # 余弦退火到 min_lr_ratio
            t = (step - self.warmup_steps) / float(
                max(1, self.total_steps - self.warmup_steps)
            )
            return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
                1.0 + math.cos(math.pi * t)
            )

        super().__init__(optimizer, _lr_lambda, last_epoch=last_epoch)


def get_lr_scheduler(
    args: Any,
    optimizer: torch.optim.Optimizer,
    len_dl_train: int,
) -> Any:
    mode = getattr(args, "lr_mode", "poly").lower() # 默认为 poly
    total_steps = int(getattr(args, "all_iters", 40000))

    warmup_steps = 0
    if hasattr(args, "warmup_iters"):
        warmup_steps = int(args.warmup_iters)

    if mode == "cosine":
        warmup_ratio = warmup_steps / float(max(1, total_steps))
        return WarmupCosineLR(
            optimizer,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=float(getattr(args, "min_lr_ratio", 1 / 300)),
        )
    else:
        # Poly / Linear
        min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.0)) # 默认为 0.0 (eta_min)
        poly_power = float(getattr(args, "poly_power", 1.0))     # 默认为 1.0

        return MyLambdaLR(
            optimizer,
            total_iters=total_steps,
            lr_mode=mode,
            power=poly_power,
            min_lr_ratio=min_lr_ratio,
            warmup_steps=warmup_steps,
        )



def get_loss_fn(loss_fn_name):
    if loss_fn_name == 'ce':
        return cross_entropy
    elif loss_fn_name == 'cefocal':
        return CEFocalLoss()
    elif loss_fn_name == 'bcedice':
        return bce_with_logits_dice
    elif loss_fn_name == 'cedice':
        return CEDiceLoss()
    elif loss_fn_name == 'dice':
        return soft_dice_loss_with_logits
    elif loss_fn_name == 'bce':
        return bce_with_logits_loss
    else:
        raise NotImplementedError()


class CEFocalLoss(nn.Module):
    def __init__(self, 
                num_classes=2, 
                gamma=2.0, 
                alpha=0.75,   # <--- 关键点：调大 alpha 提升 Recall (默认0.25, 改为0.75偏向正样本)
                ce_weight=1.0, 
                focal_weight=1.0, # 建议 1:1 或 1:2，因为 Focal 数值较小
                ignore_index=255):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ce_weight = ce_weight
        self.focal_weight = focal_weight
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        
        # 基础 CE
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, inputs, targets):
        """
        inputs: [B, C, H, W] (Logits)
        targets: [B, H, W] (Long)
        """
        if targets.dim() == 4:
            targets = targets.squeeze(1)
        targets = targets.long()

        # 1. 计算标准 CE Loss (保底，提供稳定梯度)
        loss_ce = self.ce_loss(inputs, targets)

        # 2. 计算 Focal Loss (挖掘难例)
        # 2.1 获取概率 p
        logpt = F.log_softmax(inputs, dim=1) # Log Softmax
        pt = torch.exp(logpt)                # Softmax Prob
        
        # 2.2 准备 Target 的 Mask
        # 我们需要取出 target 对应类别的概率
        # 为了处理 ignore_index，我们先临时把 255 替换成 0，计算完再 mask 掉
        with torch.no_grad():
            mask = (targets != self.ignore_index)
            targets_safe = targets.clone()
            targets_safe[~mask] = 0 # 临时填充

        # gather: 选取 target 对应类别的 log_prob
        # [B, C, H, W] -> gather -> [B, 1, H, W]
        logpt = logpt.gather(1, targets_safe.unsqueeze(1))
        logpt = logpt.squeeze(1) # [B, H, W]
        pt = pt.gather(1, targets_safe.unsqueeze(1))
        pt = pt.squeeze(1)       # [B, H, W]

        # 2.3 计算 Focal Term: -alpha * (1-pt)^gamma * logpt
        # 动态设置 alpha:
        # 如果是二分类，targets=1 (变化) 时 alpha 取 self.alpha
        # targets=0 (背景) 时 alpha 取 1-self.alpha
        if self.num_classes == 2:
            alpha_t = torch.where(targets_safe == 1, self.alpha, 1.0 - self.alpha)
        else:
            alpha_t = self.alpha # 多分类暂时简化

        loss_focal = -alpha_t * (1 - pt).pow(self.gamma) * logpt

        # 2.4 Apply Ignore Mask
        if mask is not None:
            loss_focal = loss_focal[mask]
        
        # 平均化
        loss_focal = loss_focal.mean()

        # 3. 组合
        return self.ce_weight * loss_ce + self.focal_weight * loss_focal


class CEDiceLoss(nn.Module):
    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 0.5,
        label_smoothing: float = 0.0,
        ignore_index: int = 255,
        smooth: float = 1e-5,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )

    def forward(self, logits, targets):
        """
        logits:  [B, C, H, W]
        targets: [B, H, W]  (long)
        """
        if targets.dim() == 4:
            targets = targets.squeeze(1).long()

        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=targets.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # -------- CE --------
        ce_loss = self.ce(logits, targets)

        # -------- Dice --------
        probs = F.softmax(logits, dim=1)   # [B, C, H, W]
        num_classes = probs.shape[1]

        # mask ignore_index
        valid_mask = targets != self.ignore_index

        dice_loss = 0.0
        dice_cnt = 0

        for c in range(num_classes):
            if c == self.ignore_index:
                continue

            target_c = (targets == c).float()
            prob_c = probs[:, c]

            # apply valid mask
            target_c = target_c * valid_mask
            prob_c = prob_c * valid_mask

            intersection = torch.sum(prob_c * target_c)
            union = torch.sum(prob_c) + torch.sum(target_c)

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss += 1.0 - dice
            dice_cnt += 1

        dice_loss = dice_loss / max(dice_cnt, 1)

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def cross_entropy(output, target, weight=None, reduction='mean', ignore_index=255):
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    target = target.long()
    
    if output.shape[-2:] != target.shape[-2:]:
        output = F.interpolate(output, size=target.shape[-2:], mode='bilinear', align_corners=False)

    return F.cross_entropy(input=output, target=target, weight=weight, ignore_index=ignore_index, reduction=reduction)


def bce_with_logits_dice(
        inputs: torch.FloatTensor,
        targets: torch.FloatTensor,
        pos_weight: torch.Tensor | None = None,
        ignore_index: int = 255,
        bce_weight: float = None,
        dice_weight: float = None,
        eps: float = 1e-5,
):
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)
    if inputs.shape[-2:] != targets.shape[-2:]:
        orig_dtype = inputs.dtype
        if orig_dtype != torch.float32:
            inputs = inputs.float()
        inputs = F.interpolate(inputs, size=targets.shape[-2:], mode='bilinear', align_corners=False)
        inputs = inputs.to(orig_dtype)
            
    targets = targets.to(dtype=inputs.dtype)

    mask = None
    if ignore_index is not None:
        mask = (targets != float(ignore_index)).to(dtype=inputs.dtype)
        targets = (targets * mask).clamp(0, 1)

    if pos_weight is not None:
        pos_weight = pos_weight.to(device=inputs.device, dtype=inputs.dtype)

    # --- BCE with logits ---
    bce = F.binary_cross_entropy_with_logits(
        inputs,
        targets,
        pos_weight=pos_weight,
        reduction='none'
    )

    if mask is not None:
        valid = mask.sum()
        # 全部是 ignore 的极端情况：返回 0，不反向传播
        if valid < 1:
            return inputs.new_zeros(())
        bce = (bce * mask).sum() / (valid + eps)
    else:
        bce = bce.mean()

    # --- Soft Dice ---
    probs = torch.sigmoid(inputs)
    if mask is not None:
        probs = probs * mask
        targets = targets * mask

    inter = (probs * targets).sum(dtype=torch.float32)
    denom = probs.sum(dtype=torch.float32) + targets.sum(dtype=torch.float32)
    dice = 1.0 - (2 * inter + eps) / (denom + eps)

    if bce_weight is None and dice_weight is None:
        return bce + dice
    elif bce_weight is None:
        bce_weight = 1.0 - dice_weight
    elif dice_weight is None:
        dice_weight = 1.0 - bce_weight
    return bce_weight * bce + dice_weight * dice


def soft_dice_loss_with_logits(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Soft Dice Loss for binary segmentation (logits input).

    Args:
        inputs: (N, 1, H, W) logits
        targets: (N, 1, H, W) or (N, H, W)
        ignore_index: label value to ignore
        eps: numerical stability

    Returns:
        scalar dice loss
    """
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)

    # resize logits if needed
    if inputs.shape[-2:] != targets.shape[-2:]:
        orig_dtype = inputs.dtype
        if orig_dtype != torch.float32:
            inputs = inputs.float()
        inputs = F.interpolate(
            inputs,
            size=targets.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        inputs = inputs.to(orig_dtype)

    targets = targets.to(dtype=inputs.dtype)

    mask = None
    if ignore_index is not None:
        mask = (targets != float(ignore_index)).to(dtype=inputs.dtype)
        targets = (targets * mask).clamp(0, 1)

    probs = torch.sigmoid(inputs)

    if mask is not None:
        probs = probs * mask
        targets = targets * mask
        valid = mask.sum()
        # 全 ignore，直接返回 0（不反传）
        if valid < 1:
            return inputs.new_zeros(())

    inter = (probs * targets).sum(dtype=torch.float32)
    denom = probs.sum(dtype=torch.float32) + targets.sum(dtype=torch.float32)

    dice_loss = 1.0 - (2.0 * inter + eps) / (denom + eps)
    return dice_loss


def bce_with_logits_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    ignore_index: int = 255,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Binary Cross Entropy loss with logits for binary segmentation.

    Args:
        inputs: (N, 1, H, W) logits
        targets: (N, H, W) or (N, 1, H, W)
        pos_weight: weight for positive class
        ignore_index: label value to ignore
        eps: numerical stability

    Returns:
        scalar BCE loss
    """
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)

    # resize logits if needed
    if inputs.shape[-2:] != targets.shape[-2:]:
        orig_dtype = inputs.dtype
        if orig_dtype != torch.float32:
            inputs = inputs.float()
        inputs = F.interpolate(
            inputs,
            size=targets.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        inputs = inputs.to(orig_dtype)

    targets = targets.to(dtype=inputs.dtype)

    mask = None
    if ignore_index is not None:
        mask = (targets != float(ignore_index)).to(dtype=inputs.dtype)
        targets = (targets * mask).clamp(0, 1)

    if pos_weight is not None:
        pos_weight = pos_weight.to(device=inputs.device, dtype=inputs.dtype)

    bce = F.binary_cross_entropy_with_logits(
        inputs,
        targets,
        pos_weight=pos_weight,
        reduction="none",
    )

    if mask is not None:
        valid = mask.sum()
        # 全 ignore，直接返回 0（不反传）
        if valid < 1:
            return inputs.new_zeros(())
        bce = (bce * mask).sum() / (valid + eps)
    else:
        bce = bce.mean()

    return bce