import os
import warnings
from pathlib import Path
from argparse import ArgumentParser

warnings.filterwarnings("ignore", message="Applied workaround for CuDNN issue")


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--mode', choices=('train', 'infer'), default='train')
    parser.add_argument('--gpu', help='CUDA device index, overriding CUDA_VISIBLE_DEVICES')
    # net setting
    parser.add_argument('--net', default='cdclip', type=str)
    parser.add_argument('--topk', default=5, type=int)
    # parser.add_argument('--clip_name', default='RN50', type=str)
    parser.add_argument('--clip_name', default='ViT-B/16', type=str)
    parser.add_argument('--input_img_size', default=256, type=int)
    parser.add_argument('--loss_fn', default='bcedice', type=str)
    parser.add_argument('--output_nc', default=1, type=int)
    # parser.add_argument('--loss_fn', default='ce', type=str)
    # parser.add_argument('--output_nc', default=2, type=int)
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
    #parser.add_argument('--deep_weight', default=[1.0, 0.265, 0.130, 0, 0], type=list)
    # parser.add_argument('--deep_weight', default=[1.0, 0, 0], type=list)
    parser.add_argument('--deep_weight', default=[1.0, 0.4, 0.1], type=list)
    # parser.add_argument('--backbone_layers', default=[3, 5, 8, 11], type=list)
    parser.add_argument('--backbone_layers', default=[0, 1, 2, 3], type=list)

    # dataset setting
    parser.add_argument('--all_iters', default=40000, type=int)
    # parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--dataset_name', default='CDD', type=str)
    parser.add_argument('--data_root', type=Path, help='Dataset directory. Defaults to datasets/<dataset_name>.')
    parser.add_argument('--use_transform', default=True, type=bool)
    parser.add_argument('--drop_last', default=True, type=bool)
    parser.add_argument('--num_workers', default=16, type=int)
    parser.add_argument('--shuffle', default=True, type=bool)

    # path setting
    parser.add_argument('--checkpoint_root', type=Path, help='Checkpoint directory. Defaults to <save_path>/checkpoint.')
    parser.add_argument('--vis_root', default='vis', type=str)
    parser.add_argument('--save_path', type=Path, help='Results directory. Defaults to results-<dataset_name>-<net>.')
    parser.add_argument('--use_text', default=True, type=bool)
    parser.add_argument('--prompt_a_json_name', default='A_clipcls_vit16_ordered.json', type=str)
    parser.add_argument('--prompt_b_json_name', default='B_clipcls_vit16_ordered.json', type=str)
    parser.add_argument('--class_name_path', default='./tools/rscls.txt', type=str)
    parser.add_argument('--module', default='', type=str)

    args = parser.parse_args()
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    args.save_path = args.save_path or Path(f'results-{args.dataset_name}-{args.net}')
    args.checkpoint_root = args.checkpoint_root or args.save_path / 'checkpoint'
    args.vis_root = args.save_path / args.vis_root
    args.pred_path = args.vis_root / 'pred'
    args.gt_path = args.vis_root / 'gt'
    args.rg_path = args.vis_root / 'rg'

    if args.mode == 'infer':
        import torch
        from infer import infer

        args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        infer(args)
    else:
        from train import fit

        args.checkpoint_root.mkdir(parents=True, exist_ok=True)
        for output_dir in (args.pred_path, args.gt_path, args.rg_path):
            output_dir.mkdir(parents=True, exist_ok=True)
        fit(args)
