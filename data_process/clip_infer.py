import os
import json
import argparse
from collections import OrderedDict
from typing import List
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import clip

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def read_class_names(path: str) -> List[str]:
    classes: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            classes.append(s.split(",")[0].strip())
    if not classes:
        raise ValueError(f"No class names found in {path}")
    return classes


@torch.inference_mode()
def predict_image_logits(image_path, model, preprocess, text_tokens, device):
    """
    修改点：只计算 Logits，不进行 Softmax。
    """
    # 图像预处理
    img = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    
    # model(img, text_tokens) 返回 (logits_per_image, logits_per_text)
    logits_per_image, _ = model(img, text_tokens)  # (1, C)
    
    # ⭐ 修改 1: 去掉 .softmax(dim=-1)，直接 squeeze 拿到 logits
    logits = logits_per_image.squeeze(0)  # (C,)
    return logits


def main():
    ap = argparse.ArgumentParser(description="Offline CLIP scoring (Logits Storage)")
    project_dir = Path(__file__).resolve().parents[1]
    ap.add_argument("--src_path", type=Path, required=True)
    ap.add_argument("--dataset_name", help="Output dataset name. Defaults to the source directory name.")
    ap.add_argument("--json_out", type=Path, default=project_dir / "assets" / "json")
    ap.add_argument("--split", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--img_split", nargs="+", default=["A", "B"])
    ap.add_argument("--class_names_path", type=Path, default=Path(__file__).with_name("rscls.txt"))
    ap.add_argument("--label2idx_out", type=Path, default=project_dir / "assets" / "label2idx.json")
    ap.add_argument("--model_name", default="ViT-B/16")
    ap.add_argument("--pretrained_root", type=Path, default=project_dir)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", type=str, default="nocls_logits") 
    args = ap.parse_args()

    device = args.device
    dataset_name = args.dataset_name or args.src_path.resolve().name

    # 1) 模型加载
    model, preprocess = clip.load(
        args.model_name,
        device=device,
        download_root=str(args.pretrained_root),
    )
    model.eval()

    # 2) 类别处理
    class_names = read_class_names(args.class_names_path)
    label2idx = OrderedDict((c, i) for i, c in enumerate(class_names))
    os.makedirs(os.path.dirname(os.path.abspath(args.label2idx_out)), exist_ok=True)
    with open(args.label2idx_out, "w", encoding="utf-8") as f:
        json.dump(label2idx, f, ensure_ascii=False, indent=2)
    print(f"[OK] label2idx saved → {args.label2idx_out}")

    # 3) 文本 Token 化
    text_tokens = clip.tokenize(class_names).to(device)

    # 4) 推理循环
    for sp in args.split:
        for isp in args.img_split:
            image_folder = os.path.join(args.src_path, sp, isp)
            if not os.path.isdir(image_folder):
                print(f"[WARN] skip missing dir: {image_folder}")
                continue

            print(f"[INFO] processing: {image_folder}")
            results = {}

            for filename in tqdm(sorted(os.listdir(image_folder))):
                if not filename.lower().endswith(VALID_EXTS):
                    continue
                image_path = os.path.join(image_folder, filename)
                try:
                    # ⭐ 修改 2: 调用返回 logits 的函数
                    logits = predict_image_logits(
                        image_path, model, preprocess, text_tokens, device
                    )  # (C,)
                except Exception as e:
                    print(f"[WARN] skip {image_path}: {e}")
                    continue

                # ⭐ 修改 3: 依然按从大到小排序 (Logits 越大，概率越大，顺序不变)
                order = torch.argsort(logits, descending=True)
                rec = {}
                for idx in order.tolist():
                    # 这里存的是 logit 值，可能是 25.4, 18.2 等，也可能是负数
                    rec[class_names[idx]] = f"{float(logits[idx]):.6f}"
                results[filename] = rec

            out_json_path = args.json_out / dataset_name / sp / f"{isp}.json"
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[INFO] saved → {out_json_path}")


if __name__ == "__main__":
    main()
