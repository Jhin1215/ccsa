# visualize.py - 可视化工具函数

import os
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.model import get_net
from tools.dataloader import get_dataloader


def feature_to_heatmap_tensor(
    feats: torch.Tensor,
    output_shape=(256, 256),
    save_path: str | os.PathLike | None = None,
    overlay_image: torch.Tensor | None = None,
    alpha: float = 0.6,
) -> torch.Tensor:
    if feats.dim() == 3:
        feats = feats.unsqueeze(0)

    channel_mean = torch.mean(feats, dim=1, keepdim=True)
    channel_mean = F.interpolate(
        channel_mean,
        size=output_shape,
        mode="bilinear",
        align_corners=False,
    )

    arr = channel_mean.squeeze().detach().cpu().numpy().astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    arr_norm = (arr - mn) / (mx - mn + 1e-7)

    gray = (arr_norm * 255.0).round().astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    if overlay_image is not None:
        assert overlay_image.dim() == 3 and overlay_image.shape[0] == 3, \
            "overlay_image must be (3,H,W), RGB, [0,1]"

        img = (
            overlay_image
            .permute(1, 2, 0)
            .detach()
            .cpu()
            .numpy()
        )
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        heatmap_rgb = cv2.addWeighted(
            img,
            1.0 - alpha,
            heatmap_rgb,
            alpha,
            0
        )

    out_tensor = (
        torch.from_numpy(heatmap_rgb)
        .permute(2, 0, 1)
        .float() / 255.0
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(save_path),
            cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR)
        )

    return out_tensor


@torch.no_grad()
def visualize(args, split: str = "test"):
    iou_low = 0.97
    iou_high = 0.999

    model, preprocess = get_net(args)
    mean, std = preprocess.transforms[-1].mean, preprocess.transforms[-1].std
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)

    best_path = Path(args.checkpoint_root) / "best_model.pth"
    assert best_path.exists(), f"best_model.pth not found: {best_path}"

    ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt["model_dict"])
    del ckpt
    model.to(args.device)
    model.eval()

    dataloader = get_dataloader(args, split=split, mean=mean, std=std)
    print(f"=> visualize: split={split}, num_samples={len(dataloader.dataset)}")

    save_root = Path(args.save_path) / "heatmaps" / f"iou_{iou_low:.2f}_{iou_high:.2f}"
    save_root.mkdir(parents=True, exist_ok=True)

    global_idx = 0
    saved_cnt = 0
    default_alpha = getattr(args, "heatmap_alpha", 0.55)

    for batch in tqdm(dataloader, desc=f"Saving heatmaps (IoU∈[{iou_low:.2f},{iou_high:.2f}]"):
        pre_imgs = batch["pre_imgs"].to(args.device)
        post_imgs = batch["post_imgs"].to(args.device)
        labels = batch["labels"].to(args.device)

        if args.use_text:
            text = (
                batch["idx_a"].to(args.device),
                batch["idx_b"].to(args.device),
                batch["sc_a"].to(args.device),
                batch["sc_b"].to(args.device),
            )
        else:
            text = (None, None, None, None)

        img_names = batch["img_name"]

        logits, feat_dict, _ = model((pre_imgs, post_imgs), text)
        main_logits = logits[0] if isinstance(logits, (list, tuple)) else logits

        if main_logits.shape[1] == 1:
            probs = torch.sigmoid(main_logits)
            pred = (probs > 0.5).float().squeeze(1)
        else:
            probs = torch.softmax(main_logits, dim=1)
            pred = probs.argmax(dim=1).float()

        gt = labels.squeeze(1)
        B, _, H, W = pre_imgs.shape

        for b in range(B):
            p = pred[b]
            g = gt[b]

            inter = (p * g).sum()
            union = p.sum() + g.sum() - inter
            iou = float(((inter + 1e-6) / (union + 1e-6)).item())

            name = img_names[b] if isinstance(img_names, (list, tuple)) else img_names
            img_stem = Path(str(name)).stem

            if not (iou_low < iou < iou_high):
                global_idx += 1
                continue

            out_dir = save_root / img_stem
            out_dir.mkdir(parents=True, exist_ok=True)

            pre = (pre_imgs[b].cpu() * std_t + mean_t).clamp(0, 1)
            post = (post_imgs[b].cpu() * std_t + mean_t).clamp(0, 1)

            g3 = g.cpu().unsqueeze(0).repeat(3, 1, 1)
            p3 = p.cpu().unsqueeze(0).repeat(3, 1, 1)

            strip = torch.cat([pre, post, g3, p3], dim=-1)
            strip_np = (strip.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            cv2.imwrite(
                str(out_dir / f"overview__{img_stem}__iou{iou:.3f}.png"),
                cv2.cvtColor(strip_np, cv2.COLOR_RGB2BGR),
            )

            if isinstance(feat_dict, dict):
                for feat_name, feat_val in feat_dict.items():
                    if feat_val is None or (not torch.is_tensor(feat_val)):
                        continue

                    if feat_val.dim() == 4:
                        feat_one = feat_val[b]
                    elif feat_val.dim() == 3:
                        feat_one = feat_val
                    else:
                        continue

                    if isinstance(feat_name, str) and feat_name.startswith("1e"):
                        overlay_img = pre
                    elif isinstance(feat_name, str) and feat_name.startswith("2e"):
                        overlay_img = post
                    else:
                        overlay_img = post

                    save_path = out_dir / f"{feat_name}__{img_stem}__iou{iou:.3f}.png"

                    feature_to_heatmap_tensor(
                        feat_one,
                        output_shape=(H, W),
                        overlay_image=overlay_img,
                        alpha=default_alpha,
                        save_path=save_path
                    )

            saved_cnt += 1
            global_idx += 1

    print(f"=> visualize done. saved samples = {saved_cnt}")
    print(f"=> heatmaps saved to: {save_root}")
