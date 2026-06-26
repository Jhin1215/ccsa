import os
import sys, warnings
import torch
from pathlib import Path
from argparse import ArgumentParser

sys.path.insert(0, 'tools')
warnings.filterwarnings("ignore", message="Applied workaround for CuDNN issue")


if __name__ == '__main__':
    parser = ArgumentParser()
    # net setting
    parser.add_argument('--gpu', default='0', type=str, help='GPU 设备 ID')
    parser.add_argument('--net', default='topk6', type=str)
    parser.add_argument('--topk', default=6, type=int)
    parser.add_argument('--input_img_size', default=256, type=int)
    parser.add_argument('--output_nc', default=1, type=int)
    # parser.add_argument('--loss_fn', default='ce', type=str)
    parser.add_argument('--loss_fn', default='bcedice', type=str)
    parser.add_argument('--resume', default=True, type=bool)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--dec_embed_dim', default=256, type=int)
    parser.add_argument('--accum_iters', default=1, type=int)
    parser.add_argument('--amp_dtype', default='bfloat16', type=str)
    parser.add_argument('--grad_clip', default=1.0, type=float, help='the limit of warmup grad clip')
    parser.add_argument('--use_amp', default=True, type=bool)

    # lr and optimizer setting
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_mode', default='poly', type=str)
    parser.add_argument('--poly_factor', default=1.0, type=float)
    parser.add_argument('--weight_decay', default=0.01, type=float)
    parser.add_argument('--optimizer', default='adamw', type=str)
    parser.add_argument('--warmup_iters', default=1500, type=int, help='the iters of warmup')
    parser.add_argument('--min_lr_ratio', default=0., type=float, help='the rate of cosine rate in the endding')
    parser.add_argument('--deep_weight', default=[1.0, 0.4, 0.1], type=list)
    # parser.add_argument('--backbone_layers', default=[3, 5], type=list)
    parser.add_argument('--backbone_layers', default=[0, 1, 2, 3], type=list)

    # dataset setting
    parser.add_argument('--all_iters', default=40000, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--dataset_name', default='CDD', type=str)
    parser.add_argument('--use_transform', default=True, type=bool)
    parser.add_argument('--drop_last', default=True, type=bool)
    parser.add_argument('--num_workers', default=16, type=int)
    parser.add_argument('--shuffle', default=True, type=bool)

    # path setting
    parser.add_argument('--checkpoint_root', default='checkpoint', type=str)
    parser.add_argument('--vis_root', default='vis', type=str)
    parser.add_argument('--save_path', default='results-cdd-topk6', type=str)
    parser.add_argument('--use_text', default=True, type=bool)
    parser.add_argument('--prompt_a_json_name', default='A_clipcls_vit16_ordered.json', type=str)
    parser.add_argument('--prompt_b_json_name', default='B_clipcls_vit16_ordered.json', type=str)
    parser.add_argument('--class_name_path', default='./data_process/rscls.txt', type=str)
    parser.add_argument('--module', default='', type=str)
    parser.add_argument('--mode', default='train', type=str, choices=['train', 'infer'],
                        help='train: 训练模型, infer: 推理评估+可视化')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 解析字符串格式的列表参数（支持 "[0,1,2,3]" 或 "0,1,2,3" 或 "1.0 0.4 0.1" 等格式）
    def _parse_str_list(s, dtype=float):
        if isinstance(s, str):
            # 去掉方括号，然后按逗号或空格分割
            s = s.strip().strip('[]')
            if not s:
                return []
            # 先尝试逗号分隔，否则尝试空格分隔
            parts = [x.strip() for x in s.split(',') if x.strip()]
            if len(parts) == 1:
                parts = [x.strip() for x in s.split() if x.strip()]
            return [dtype(x) for x in parts]
        return s

    # 处理 backbone_layers
    if isinstance(args.backbone_layers, str):
        args.backbone_layers = _parse_str_list(args.backbone_layers, dtype=int)

    # 处理 deep_weight
    if isinstance(args.deep_weight, str):
        args.deep_weight = _parse_str_list(args.deep_weight, dtype=float)

    # 自动拼接 save_path 和 vis_root（基于 dataset_name 和 net）
    args.save_path = Path(".") / f"results-{args.dataset_name}-{args.net}"
    args.vis_root = Path(".") / f"vis-{args.dataset_name}-{args.net}"

    print('Called with args:')
    print(args)
    print(args.save_path)
    
    # 创建断点保存目录
    args.checkpoint_root = Path(args.save_path) / 'checkpoint'
    os.makedirs(args.checkpoint_root, exist_ok=True)

    # 创建可视化目录
    args.pred_path = Path(args.vis_root) / 'pred'
    args.gt_path = Path(args.vis_root) / 'gt'
    args.rg_path = Path(args.vis_root) / 'rg'
    os.makedirs(args.pred_path, exist_ok=True)
    os.makedirs(args.gt_path, exist_ok=True)
    os.makedirs(args.rg_path, exist_ok=True)

    if args.mode == 'infer':
        from infer import infer
        infer(args)
    else:
        from train import fit
        fit(args)
    