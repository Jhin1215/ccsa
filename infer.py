# infer.py - CCSA-Net 推理与可视化脚本
# 独立于 train.py，只做推理：加载模型 → 评估 → 可视化

import random
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from models.model import get_net
from tools.dataloader import get_dataloader
from tools import utils
from tools.visualize import visualize
from tools.logger import Logger
from tools.metric_tool import ConfusionMatrix


# ==================================================
# 推理主入口（仅加载模型 + 评估 + 可视化，不训练）
# ==================================================
def infer(args):
    """纯推理流程：加载最佳模型 → test 评估 → 可视化"""

    # 固定随机种子
    SEED = 2333
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    # CUDNN 设置
    if args.device.type != 'cpu':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    best_path = Path(args.checkpoint_root) / 'best_model.pth'
    if not best_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {best_path}')

    # 构建模型
    model, preprocess = get_net(args)
    mean, std = preprocess.transforms[-1].mean, preprocess.transforms[-1].std
    loss_fn = utils.get_loss_fn(args.loss_fn)

    # 加载最佳模型
    ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_dict'])
    print(f"=> loaded best_model: epoch {ckpt.get('epoch', '?')}")
    del ckpt

    # 日志
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    logger = Logger(name='infer_logger', log_path=Path(args.save_path) / 'infer_log.txt')

    # Test 评估
    dataloader_test = get_dataloader(args, split='test', mean=mean, std=std)
    f1_test, iou_test = val(args, dataloader_test, model, loss_fn, lr=0.0, epoch=-1, logger=logger)
    print(f"=> Test F1: {f1_test:.6f}, IoU: {iou_test:.6f}")

    # 可视化（heatmap）
    visualize(args)


# ==================================================
# 评估函数（从 train.py 复制，保持接口一致）
# ==================================================

@torch.no_grad()
def val(args, dataloader, model, loss_fn, lr, epoch, logger):
    model.eval()
    cm = ConfusionMatrix(n_class=2)
    mode = 'test' if epoch == -1 else 'valid'
    pbar = tqdm(enumerate(dataloader), total=len(dataloader),
                desc=f'Valid Epoch {epoch}' if mode == 'valid' else 'Testing')
    print("\nbegining to test!\n") if mode == 'test' else print("\nbegining to valid!\n")

    epoch_loss = []
    img_list = []
    for idx, batch in pbar:
        pre_imgs = batch['pre_imgs'].to(args.device, dtype=torch.float32, non_blocking=True)
        post_imgs = batch['post_imgs'].to(args.device, dtype=torch.float32, non_blocking=True)
        labels = batch['labels'].to(args.device, dtype=torch.float32, non_blocking=True)
        if args.use_text:
            idx_t1 = batch['idx_a'].to(args.device, dtype=torch.long, non_blocking=True)
            idx_t2 = batch['idx_b'].to(args.device, dtype=torch.long, non_blocking=True)
            sc_t1 = batch['sc_a'].to(args.device, dtype=torch.float32, non_blocking=True)
            sc_t2 = batch['sc_b'].to(args.device, dtype=torch.float32, non_blocking=True)
            text = (idx_t1, idx_t2, sc_t1, sc_t2)
        else:
            text = (None, None, None, None)
        img_name = batch['img_name'][0]

        outputs, _, _ = model((pre_imgs, post_imgs), text)
        loss = args.deep_weight[0] * loss_fn(outputs[0], labels)
        for i in range(1, len(outputs)):
            loss = loss + args.deep_weight[i] * loss_fn(outputs[i], labels)

        epoch_loss.append(loss.data.item())
        if outputs[0].shape[1] == 1:
            probs = torch.sigmoid(outputs[0])
            pred = (probs > 0.5).to(torch.long).squeeze(1)
        else:
            probs = torch.softmax(outputs[0], dim=1)
            pred = probs.argmax(dim=1)

        pred = pred.cpu().numpy()
        labels_np = labels.squeeze(1).long().cpu().numpy()
        f1 = cm.update_cm(pr=pred, gt=labels_np)
        pbar.set_postfix({
            'f1': f'{f1 * 100: .2f}',
            'loss': f'{loss.item():.4f}',
        })

        if mode == 'test':
            img_list.append({'f1': f1,
                             'img_name': img_name,
                             'pred': pred,
                             'label': labels_np})
        del pre_imgs, post_imgs, outputs, loss, labels

    avg_loss = round(sum(epoch_loss) / len(epoch_loss), 6)
    score_dict = cm.get_scores()
    text = (
        f"epoch={epoch}, f1={score_dict['f1'][1]:<.6f}, recall={score_dict['recall'][1]:<.6f}, "
        f"precision={score_dict['precision'][1]:<.6f}, iou={score_dict['iou'][1]:<.6f}, "
        f"oa={score_dict['oa']:<.6f}, kappa={score_dict['kappa']:<.6f}, loss={avg_loss:<.6f}, lr={lr:<.4e}"
    )
    logger.write(text)
    return round(score_dict['f1'][1], 6), round(score_dict['iou'][1], 6)

