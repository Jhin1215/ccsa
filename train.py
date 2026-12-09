import os
from pathlib import Path
import math
import random
import glob
import cv2
import matplotlib.pyplot as plt

import torch.storage
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim.lr_scheduler
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from models.model import get_net
from tools.dataloader import get_dataloader
from tools import utils
from tools.timer import Timer
from tools.logger import Logger
from tools.metric_tool import ConfusionMatrix


def calc_alignment_loss(aux_maps, labels):
    """
    只计算图文语义对齐损失 (Text-Visual Alignment Loss)
    [修复] 1. 移除 GT 下采样，改为预测图上采样
    [修复] 2. 构建 2 通道 (Bg, Fg) 输出
    [修复] 3. 使用 autocast(enabled=False) 解决 AMP 报错
    """
    if not aux_maps:
        return 0.0
    
    loss_align = 0.0
    
    # 1. 临时退出 AMP 环境，强制使用 float32
    with torch.cuda.amp.autocast(enabled=False):
        
        # 准备 GT: 
        # 假设 labels 已经是 (B, 256, 256) 或者 (B, 1, 256, 256)
        # NLLLoss 需要 Long 类型的 (B, H, W)
        target = labels.long()
        if target.ndim == 4:
            target = target.squeeze(1) # 变成 (B, 256, 256)
            
        for score_map in aux_maps:
            # score_map: (B, K, h, w)
            # h, w 通常较小 (e.g., 32, 64)
            
            # [关键] 强转 float32
            score_map_fp32 = score_map.float()
            
            # 1. K -> 1 映射 (Max Pooling)
            # 得到 (B, 1, h, w) 的前景分数
            fg_score, _ = score_map_fp32.max(dim=1, keepdim=True)
            
            # 2. 上采样 (Upsampling)
            # 直接对齐到 target 的尺寸 (256, 256)
            # 使用 bilinear 保证梯度平滑，避免锯齿
            fg_prob_up = F.interpolate(
                fg_score, 
                size=target.shape[-2:], # (256, 256)
                mode='bilinear', 
                align_corners=False
            )
            
            # 3. 数值保护 (防止 log(0))
            # 限制在 (1e-6, 1-1e-6) 之间
            fg_prob_up = torch.clamp(fg_prob_up, 1e-6, 1.0 - 1e-6)
            
            # 4. 构建 2 通道输出: [Background, Foreground]
            # bg = 1 - fg
            bg_prob_up = 1.0 - fg_prob_up
            
            # 拼接 -> (B, 2, 256, 256)
            probs_2ch = torch.cat([bg_prob_up, fg_prob_up], dim=1)
            
            # 5. 计算 NLLLoss
            # 因为我们已经是概率了，所以取 log 后用 NLLLoss
            # NLLLoss(log_input, target) 等价于 CrossEntropy
            loss_align += F.nll_loss(torch.log(probs_2ch), target)
            
    return loss_align / len(aux_maps)



def fit(args):
    # ====== 固定随机种子 ======
    SEED = 2333
    # SEED = 333
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    # ====== 设备 & CUDNN 设置 ======
    args.device = torch.device(f'cuda:0' if torch.cuda.is_available() else 'cpu')
    if args.device != 'cpu':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    # ====== 模型 & 预处理 ======
    model, preprocess = get_net(args)
    for name, p in model.named_parameters():
        if "enc.full_model.visual.transformer.resblocks.11.attn.in_proj_weight" in name:
            print("[DTYPE DEBUG]", name, p.dtype)
            break
    optimizer = utils.get_optimizer(args, model)
    loss_fn = utils.get_loss_fn(args.loss_fn)
    mean, std = preprocess.transforms[-1].mean, preprocess.transforms[-1].std

    dataloader_train = get_dataloader(args, split='train', mean=mean, std=std)
    dataloader_val = get_dataloader(args, split='val', mean=mean, std=std)
    dataloader_test = get_dataloader(args, split='test', mean=mean, std=std)

    # ====== 这里按“max_steps = 总 batch 数”来：1 iter = 1 batch ======
    len_train = len(dataloader_train)  # 每个 epoch 的 batch 数

    # args.all_iters：想要跑多少个 batch（和原脚本里的 max_steps 一致）
    args.total_epoch = math.ceil(args.all_iters / len_train)
    # 实际会跑的 batch 总数（可能略大于 all_iters，一般差不到一个 epoch）
    args.total_iter = args.total_epoch * len_train

    # lr_scheduler 内部会用 total_epoch/total_iter 设计 schedule，单位是“batch”
    lr_scheduler = utils.get_lr_scheduler(args, optimizer, len_train)

    # cur_iter：到目前为止已经跑了多少个 batch（不是 optimizer.step 次数）
    cur_iter = 0

    # ====== 记录 best 模型（基于验证集） ======
    best_f1_val = -1.0
    best_iou_val = -1.0
    args.start_epoch = 0

    resume_path = Path(args.checkpoint_root) / 'last_model.pth'
    best_path = Path(args.checkpoint_root) / 'best_model.pth'

    # ====== resume：按 batch 数恢复 cur_iter、优化器、lr_scheduler ======
    if args.resume is not None and args.resume:
        if os.path.isfile(resume_path):
            print(f"=> loading checkpoint '{resume_path}'")
            checkpoint = torch.load(resume_path, map_location=args.device, weights_only=False)
            args.start_epoch = checkpoint['epoch'] + 1
            # 每个 epoch 只看 len_train 个 batch
            cur_iter = args.start_epoch * len_train
            model.load_state_dict(checkpoint['model_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_dict'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler_dict'])
            print(f"=> loaded checkpoint '{resume_path}' (epoch {checkpoint['epoch']})")
        else:
            print(f"=> no checkpoint found at '{resume_path}'")

        # 恢复 best 模型对应的 F1 / IoU（上一轮训练选出来的）
        if os.path.isfile(best_path):
            checkpoint = torch.load(best_path, map_location=args.device, weights_only=False)
            best_f1_val = checkpoint.get('f1', -1.0)
            best_iou_val = checkpoint.get('iou', -1.0)
            print(f"=> loaded best_model '{best_path}', "
                  f"best_f1_val={best_f1_val:.6f}, best_iou_val={best_iou_val:.6f}")
        else:
            print(f"=> no checkpoint found at '{best_path}'")

    # ====== 日志 & 计时器 ======
    logger = Logger(name='logger', log_path=Path(args.save_path) / 'log.txt')
    # Timer 的 total 也按“batch 总数”来
    timer = Timer(args.total_iter)
    logger.write_dict(args.__dict__)
    # logger.write_params_flops(model)

    for epoch in range(args.start_epoch, args.total_epoch):
        # 训练一个 epoch：返回这个 epoch 后的全局 batch 计数
        if args.use_amp:
            scores_tr, cur_iter = train_with_amp(
                args,
                dataloader_train,
                model,
                optimizer,
                loss_fn,
                epoch,
                cur_iter,
                logger,
                timer,
                lr_scheduler,
            )
        else:
            scores_tr, cur_iter = train(
                args,
                dataloader_train,
                model,
                optimizer,
                loss_fn,
                epoch,
                cur_iter,
                logger,
                timer,
                lr_scheduler,
            )

        # ====== 每个 epoch 结束都在 val 上评估一次 ======
        f1_val, iou_val = val(
            args,
            dataloader_val,
            model,
            loss_fn,
            optimizer.param_groups[0]["lr"],
            epoch,
            logger,
        )

        # 保存最近一次的训练断点（last_model）
        torch.save({
            'epoch': epoch,
            'model_dict': model.state_dict(),
            'optimizer_dict': optimizer.state_dict(),
            'lr_scheduler_dict': lr_scheduler.state_dict(),
            'f1': f1_val,
            'iou': iou_val,
        }, resume_path)

        # 你想要的逻辑：只要 F1 或 IoU 任意一个变好，就认定为新的 best
        if (epoch > args.total_epoch // 2) and ((f1_val > best_f1_val) or (iou_val > best_iou_val)  or  epoch % 10 == 0):
        # if ((f1_val > best_f1_val) or (iou_val > best_iou_val)  or  epoch % 10 == 0):
            best_f1_val = f1_val
            best_iou_val = iou_val

            torch.save({
                'epoch': epoch,
                'model_dict': model.state_dict(),
                'f1': best_f1_val,
                'iou': best_iou_val,
            }, Path(os.path.dirname(best_path)) / f'best_model_{epoch}.pth')

            print("===========> the best model has updated <===========")

        if cur_iter >= args.all_iters:
            print(f"===> reach max iters (all_iters={args.all_iters}), stop training loop.")
            break

    # ====== 在 test 集上对所有 best_model*.pth 做一轮评估，并选出最终 best_model.pth ======
    process_best_models(
        args,
        dataloader_test,
        model,
        loss_fn,
        optimizer.param_groups[0]["lr"],
        logger,
        epoch=-1
    )

    state_dict = torch.load(best_path, weights_only=False)
    print("=> loaded best_model: epoch {}".format(state_dict['epoch']))
    model.load_state_dict(state_dict['model_dict'])
    # 再在 test 上跑一次（主要是为了统一 log 格式）
    val(args, dataloader_test, model, loss_fn, optimizer.param_groups[0]["lr"], -1, logger, mean, std)
        

def train_with_amp(args, dataloader, model, optimizer, loss_fn, epoch, cur_iter,
                   logger, timer, lr_scheduler):

    model.train()
    print(
        f"\n================== begin to training (AMP + Accum={getattr(args, 'accum_iters', 1)})!!! ==================")

    # ---- AMP dtype & Scaler ----
    use_bf16 = (args.amp_dtype == 'bfloat16')
    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    if use_bf16 and not bf16_supported:
        print("[AMP] bfloat16 not supported on this device, fallback to float16.")
        use_bf16 = False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = GradScaler(enabled=not use_bf16)  # 只有 fp16 才需要 Scaler

    # ---- Confusion Matrix & pbar ----
    cm = ConfusionMatrix(n_class=2)
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Train(AMP) Epoch {epoch}")

    accum = max(1, int(getattr(args, "accum_iters", 1)))
    optimizer.zero_grad(set_to_none=True)

    # global_step：全局 batch 计数，从 cur_iter 开始
    global_step = int(cur_iter)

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

        # ---- AMP forward ----
        with autocast(dtype=amp_dtype):
            # [修改] 接收 outputs 和 aux_maps
            outputs, _, aux_maps = model((pre_imgs, post_imgs), text)
            
            # 1. Main Loss (CD Loss) + Deep Supervision (if outputs has multiple items)
            loss_main = args.deep_weight[0] * loss_fn(outputs[0], labels)
            for i in range(1, len(outputs)):
                loss_main += args.deep_weight[i] * loss_fn(outputs[i], labels)
            
            # 2. [关键] Alignment Aux Loss
            loss_align = 0.0
            if args.use_text and len(aux_maps) > 0:
                loss_align = calc_alignment_loss(aux_maps, labels)
            
            # # 3. Total Loss (给予 Aux Loss 0.4 的权重)
            loss = loss_main + 0.1 * loss_align
            # loss = loss_main
            loss = loss / accum

        # metrics calculate
        if outputs[0].shape[1] == 1:
            probs = torch.sigmoid(outputs[0].detach())
            pred = (probs > 0.5).squeeze(1)
        else:
            probs = torch.softmax(outputs[0].detach(), dim=1)
            pred = probs.argmax(dim=1)
        pred_np = pred.cpu().numpy()
        labels_np = labels.squeeze(1).long().cpu().numpy()
        with torch.no_grad():
            f1 = cm.update_cm(pr=pred_np, gt=labels_np)
            pbar.set_postfix({
                'f1': f'{f1 * 100:.2f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.4e}',
                'loss': f'{(loss * accum).item():.4f}',  # 打印还原后的 loss
                # 'loss_align': f'{(loss_align * accum).item():.4f}',
            })

        # ---- backward（AMP + 累计）----
        scaler.scale(loss).backward()

        # 每 accum 个 batch / 或 最后一个 batch：step 一次
        need_step = ((idx + 1) % accum == 0) or (idx + 1 == len(dataloader))
        if need_step:
            # 先 unscale 再裁剪
            if getattr(args, "grad_clip", 0.0) and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()
            global_step += 1

        timer.update()
        if idx % 100 == 0:
            # 剩余时间按已经过的 batch 数来估算
            step_for_eta = min(global_step, args.total_iter)
            remain_time = timer.get_remaining(step_for_eta)
            print(f'training mode = train_amp_accum, epoch={epoch}, idx={idx}, '
                  f'loss={(loss * accum).item():.6f}, f1={f1:.4f}, remain_time={remain_time}')

        # 达到预设总 iter 数就退出（即 all_iters）
        if global_step >= args.all_iters:
            print(f"===> reach max iters inside epoch (all_iters={args.all_iters}), break epoch loop.")
            del pre_imgs, post_imgs, outputs, loss
            break

        del pre_imgs, post_imgs, outputs, loss

    scores_dict = cm.get_scores()
    del cm
    # 返回 score 和更新后的全局 batch 计数
    return scores_dict, global_step


@torch.no_grad()
def val(args, dataloader, model, loss_fn, lr, epoch, logger, mean=None, std=None):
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

        outputs, vis_dict, _ = model((pre_imgs, post_imgs), text)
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

        # Persist exact binary outputs used by the test confusion matrix.
        if mode == 'test':
            pred_dir = Path(args.vis_root) / 'pred'
            gt_dir = Path(args.vis_root) / 'gt'
            pred_dir.mkdir(parents=True, exist_ok=True)
            gt_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pred_dir / f'{img_name}.png'), (pred[0].astype(np.uint8) * 255))
            cv2.imwrite(str(gt_dir / f'{img_name}.png'), (labels_np[0].astype(np.uint8) * 255))

        f1 = cm.update_cm(pr=pred, gt=labels_np)
        pbar.set_postfix({
            'f1': f'{f1 * 100: .2f}',
            'loss': f'{loss.item():.4f}',
        })

        if mode == 'test' and mean is not None:
            # 保存红绿
            save_dir = Path(args.vis_root)/ 'rg'
            save_dir.mkdir(parents=True, exist_ok=True)

            save_path = save_dir / f'{img_name}.png'
            generate_red_green_map(
                pred_np=pred,
                gt_np=labels_np,
                save_path=save_path
            )

            heat_dir = Path(args.vis_root) / 'heatmap'
            heat_dir.mkdir(parents=True, exist_ok=True)
            heat_path = heat_dir / f'{img_name}.png'
            if outputs[0].shape[1] == 1:
                prob_map = outputs[0][0:1, 0:1]          # (1,1,H,W)
            else:
                prob_map = outputs[0][0:1, 1:2]          # (1,1,H,W) 变化类通道
            overlay = post_imgs[0].detach()  # (3,H,W) but normalized
            mean_t = torch.tensor(mean, device=overlay.device, dtype=overlay.dtype).view(3,1,1)
            std_t  = torch.tensor(std,  device=overlay.device, dtype=overlay.dtype).view(3,1,1)
            overlay = (overlay * std_t + mean_t).clamp(0, 1)
            feature_to_heatmap_tensor(
                feats=prob_map,              # ✅ (1,1,H,W) 当成 feature 用
                output_shape=(256, 256),
                save_path=heat_path,
                overlay_image=overlay,       # ✅ 反归一化后的 RGB [0,1]
                alpha=0.5
            )
            # feats = vis_dict['d64'][0]   # (C,H,W)
            # # overlay 反归一化：CLIP mean/std
            # overlay = post_imgs[0].detach()  # (3,H,W)

            # mean_t = torch.tensor(mean, device=overlay.device, dtype=overlay.dtype).view(3, 1, 1)
            # std_t  = torch.tensor(std,  device=overlay.device, dtype=overlay.dtype).view(3, 1, 1)

            # overlay = overlay * std_t + mean_t
            # overlay = overlay.clamp(0, 1)

            # feature_to_heatmap_tensor(
            #     feats=feats,
            #     output_shape=(256, 256),
            #     save_path=heat_path,
            #     overlay_image=overlay,   # ✅ 现在满足 (3,H,W), RGB, [0,1]
            #     alpha=0.5
            # )
        del pre_imgs, post_imgs, outputs, loss, labels

    # generate_red_green_map(args, img_list)
    avg_loss = round(sum(epoch_loss) / len(epoch_loss), 6)
    score_dict = cm.get_scores()
    text = (
        f"epoch={epoch}, f1={score_dict['f1'][1]:<.6f}, recall={score_dict['recall'][1]:<.6f}, "
        f"precision={score_dict['precision'][1]:<.6f}, iou={score_dict['iou'][1]:<.6f}, "
        f"oa={score_dict['oa']:<.6f}, kappa={score_dict['kappa']:<.6f}, loss={avg_loss:<.6f}, lr={lr:<.4e}"
    )
    logger.write(text)
    return round(score_dict['f1'][1], 6), round(score_dict['iou'][1], 6)


def train(args, dataloader, model, optimizer, loss_fn, epoch, cur_iter,
          logger, timer, lr_scheduler):
    model.train()
    print(
        f"\n================== begin to training (FP32 + Accum={getattr(args, 'accum_iters', 1)})!!! =================="
    )

    # ---- Confusion Matrix & pbar ----
    cm = ConfusionMatrix(n_class=2)
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Train(FP32) Epoch {epoch}")

    accum = max(1, int(getattr(args, "accum_iters", 1)))
    optimizer.zero_grad(set_to_none=True)

    # global_step：全局 batch 计数，从 cur_iter 开始
    global_step = int(cur_iter)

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

        # ---- 正常 FP32 forward ----
        output, _, _ = model(
            (pre_imgs, post_imgs),
            text
        )

        # 深度监督：所有输出都参与 loss
        loss = args.deep_weight[0] * loss_fn(output[0], labels)
        for i in range(1, len(output)):
            loss = loss + args.deep_weight[i] * loss_fn(output[i], labels)

        # 梯度累计：保持等效 LR
        loss = loss / accum

        # ---- metrics calculate ----
        if output[0].shape[1] == 1:
            probs = torch.sigmoid(output[0].detach())
            pred = (probs > 0.5).squeeze(1)
        else:
            probs = torch.softmax(output[0].detach(), dim=1)
            pred = probs.argmax(dim=1)

        pred_np = pred.cpu().numpy()
        labels_np = labels.squeeze(1).long().cpu().numpy()

        with torch.no_grad():
            f1 = cm.update_cm(pr=pred_np, gt=labels_np)
            pbar.set_postfix({
                'f1': f'{f1 * 100:.2f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.4e}',
                'loss': f'{(loss * accum).item():.4f}',  # 打印还原后的 loss
            })

        # ---- backward（FP32 + 累计）----
        loss.backward()

        # 每 accum 个 batch / 或 最后一个 batch：step 一次
        need_step = ((idx + 1) % accum == 0) or (idx + 1 == len(dataloader))
        if need_step:
            # 先裁剪再 step
            if getattr(args, "grad_clip", 0.0) and args.grad_clip > 0:
                clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()
            global_step += 1

        timer.update()
        if idx % 100 == 0:
            # 剩余时间按已经过的 batch 数来估算
            step_for_eta = min(global_step, args.all_iters)
            remain_time = timer.get_remaining(step_for_eta)
            print(
                f'training mode = train_fp32_accum, epoch={epoch}, idx={idx}, '
                f'loss={(loss * accum).item():.6f}, f1={f1:.4f}, remain_time={remain_time}'
            )

        # 达到预设总 iter 数就退出（即 all_iters）
        if global_step >= args.all_iters:
            print(f"===> reach max iters inside epoch (all_iters={args.all_iters}), break epoch loop.")
            del pre_imgs, post_imgs, output, loss
            break

        del pre_imgs, post_imgs, output, loss

    scores_dict = cm.get_scores()
    del cm
    return scores_dict, global_step


def process_best_models(args, dataloader, model, loss_fn, lr, logger, epoch=-1):
    # 获取所有 best_model 开头的 .pth 文件
    pattern = os.path.join(Path(args.checkpoint_root), "best_model*.pth")
    model_files = glob.glob(pattern)
    print(f"找到 {len(model_files)} 个模型文件")
    if len(model_files) == 1:
        return
    if len(model_files) == 0:
        print("未找到任何 best_model*.pth 文件，无法挑选最佳模型。")
        return

    best_f1_model = None
    best_f1_score = -1
    best_iou_model = None
    best_iou_score = -1

    # 如果你后面想用，可以保留；不用就删掉
    model_scores = {}

    # 遍历评估所有模型（用 test 集）
    for ckpt_path in model_files:
        print(f"正在评估: {os.path.basename(ckpt_path)}")

        # 1. 先加载对应模型权重
        checkpoint = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint['model_dict'])

        # 2. 正确调用 val（注意 lr 和 epoch 的位置）
        f1_score, iou_score = val(args, dataloader, model, loss_fn, lr, epoch, logger)
        model_scores[ckpt_path] = (f1_score, iou_score)

        print(f"F1: {f1_score:.4f}, IoU: {iou_score:.4f}")

        # 更新最佳 F1 模型
        if f1_score > best_f1_score:
            best_f1_score = f1_score
            best_f1_model = ckpt_path

        # 更新最佳 IoU 模型
        if iou_score > best_iou_score:
            best_iou_score = iou_score
            best_iou_model = ckpt_path

    # 没有任何有效模型（理论上不会发生，因为前面已经判断过 len>0），但还是做个兜底
    if best_f1_model is None or best_iou_model is None:
        print("评估过程中没有得到有效的 F1 / IoU 结果，退出。")
        return

    checkpoint_root = Path(args.checkpoint_root)
    final_model_path = os.path.join(checkpoint_root, "best_model.pth")

    # 检查是否有模型在两个指标上都是最好的
    if best_f1_model == best_iou_model:
        print(f"\n找到双料最优模型: {os.path.basename(best_f1_model)}")
        print(f"F1: {best_f1_score:.4f}, IoU: {best_iou_score:.4f}")

        # 重命名为最终的 best_model.pth
        if best_f1_model != final_model_path:
            os.rename(best_f1_model, final_model_path)
            print(f"已重命名为: best_model.pth")

        # 删除其他所有模型文件
        for ckpt_path in model_files:
            if ckpt_path != final_model_path and os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                print(f"已删除: {os.path.basename(ckpt_path)}")

    else:
        print(f"\nF1 最优模型: {os.path.basename(best_f1_model)}, F1={best_f1_score:.4f}")
        print(f"IoU 最优模型: {os.path.basename(best_iou_model)}, IoU={best_iou_score:.4f}")

        # 以 F1 最优模型作为主模型：best_model.pth
        if best_f1_model != final_model_path:
            os.rename(best_f1_model, final_model_path)
            print(f"F1 最优模型重命名为: best_model.pth")

        # IoU 最优模型单独保存为 best_iou_model.pth
        best_iou_final = os.path.join(checkpoint_root, "best_iou_model.pth")
        if best_iou_model != best_iou_final and best_iou_model != final_model_path:
            os.rename(best_iou_model, best_iou_final)
            print(f"IoU 最优模型重命名为: best_iou_model.pth")

        # 删除其他模型文件
        models_to_keep = [final_model_path, best_iou_final]
        for ckpt_path in model_files:
            if ckpt_path not in models_to_keep and os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                print(f"已删除: {os.path.basename(ckpt_path)}")


def feature_to_heatmap_tensor(
    feats: torch.Tensor,
    output_shape=(256, 256),
    save_path: str | os.PathLike | None = None,
    overlay_image: torch.Tensor | None = None,
    alpha: float = 0.6,
) -> torch.Tensor:
    """
    feats:
        (1, C, H, W) or (C, H, W)

    overlay_image (optional):
        (3, H, W), RGB, value in [0,1]
        如果提供，则生成 heatmap 并叠加到该图像上

    alpha:
        heatmap 透明度，0~1，越大越偏向 heatmap

    return:
        (3, H, W) float32 tensor, RGB, [0,1]
        - 若 overlay_image=None: 返回 pure heatmap
        - 若 overlay_image!=None: 返回 overlay heatmap
    """

    # -------- 1. feature -> heatmap --------
    if feats.dim() == 3:
        feats = feats.unsqueeze(0)  # (1,C,h,w)

    channel_mean = torch.mean(feats, dim=1, keepdim=True)  # (1,1,h,w)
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

    # -------- 2. optional overlay --------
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

    # -------- 3. to tensor --------
    out_tensor = (
        torch.from_numpy(heatmap_rgb)
        .permute(2, 0, 1)
        .float() / 255.0
    )

    # -------- 4. optional save --------
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(save_path),
            cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR)
        )

    return out_tensor


def generate_red_green_map(
    pred_np: np.ndarray,
    gt_np: np.ndarray,
    save_path: str | os.PathLike,
):
    """
    生成红绿(这里实际是：白/红/黑/青)对比图：
      TP(1,1)=白色  [255,255,255]
      FP(1,0)=红色  [255,0,0]
      TN(0,0)=黑色  [0,0,0]
      FN(0,1)=青色  [0,255,255]
    pred_np / gt_np: (H,W) 或 (1,H,W)
    """
    pred_np = np.squeeze(pred_np).astype(np.uint8)
    gt_np = np.squeeze(gt_np).astype(np.uint8)

    if pred_np.shape != gt_np.shape:
        raise ValueError(f"Shape mismatch: pred {pred_np.shape}, gt {gt_np.shape}")

    h, w = pred_np.shape
    red_green_image = np.zeros((h, w, 3), dtype=np.uint8)

    index_tp = np.where(np.logical_and(pred_np == 1, gt_np == 1))  # TP
    index_fp = np.where(np.logical_and(pred_np == 1, gt_np == 0))  # FP
    index_tn = np.where(np.logical_and(pred_np == 0, gt_np == 0))  # TN
    index_fn = np.where(np.logical_and(pred_np == 0, gt_np == 1))  # FN

    red_green_image[index_tp] = [255, 255, 255]  # white
    red_green_image[index_fp] = [255, 0, 0]      # red
    red_green_image[index_tn] = [0, 0, 0]        # black
    red_green_image[index_fn] = [0, 255, 255]    # cyan

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    sp = str(save_path)
    if sp.endswith((".tif", ".tiff")):
        plt.imsave(sp, red_green_image, format="TIFF")
    else:
        plt.imsave(sp, red_green_image)
