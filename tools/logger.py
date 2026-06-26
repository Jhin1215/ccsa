import logging
import sys
import torch
import torch.nn as nn
import contextlib
from ptflops import get_model_complexity_info
from thop import profile
import time


class Logger(logging.Logger):
    def __init__(self, name, log_path):
        super().__init__(name, logging.INFO)
        formatter = logging.Formatter('%(message)s\n')

        file_handler = logging.FileHandler(log_path, mode='a')
        file_handler.setFormatter(formatter)
        self.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self.addHandler(console_handler)

        self.log_path = log_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def write_dict(self, info_dict):
        config_msg = "trainning setting:\n"
        for k, v in info_dict.items():
            config_msg += f"{k}: {v}\n"
        self.info(config_msg + "\n")

    def write(self, msg):
        if isinstance(msg, list):
            copy = msg
            msg = [[f"{x.item():.2f}" for x in row] for i, row in enumerate(copy)]
        self.info(msg)

    def _clear_flops_attrs(self, model: torch.nn.Module):
        for m in model.modules():
            if hasattr(m, "__flops__"):
                delattr(m, "__flops__")
            if hasattr(m, "__params__"):
                delattr(m, "__params__")

    
    @contextlib.contextmanager
    def _preserve_train_mode(self, model: nn.Module):
        """统计前后恢复 model.training 状态（不破坏你外面的训练流程）"""
        was_training = model.training
        try:
            model.eval()
            yield
        finally:
            model.train(was_training)


    def _count_params(self, model: nn.Module):
        total = 0
        trainable = 0
        for p in model.parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
        frozen = total - trainable
        return total, trainable, frozen


    def write_params_flops(self, model: nn.Module, input_size=(3, 256, 256), use_thop: bool = False):
        # -------------------------
        # 0) 参数量：总/可训/冻结
        # -------------------------
        total, trainable, frozen = self._count_params(model)
        self.info(f"Total params:     {total/1e6:.4f}M")
        self.info(f"Trainable params: {trainable/1e6:.4f}M")
        self.info(f"Frozen params:    {frozen/1e6:.4f}M")

        # -------------------------
        # 1) ptflops（wrapper 单输入）
        # -------------------------
        flops_model = FlopsNetWrapper(model).to(self.device)

        # 清 ptflops 残留属性，减少重复统计 warning
        self._clear_flops_attrs(flops_model)

        with self._preserve_train_mode(flops_model), torch.no_grad():
            macs, params = get_model_complexity_info(
                flops_model,
                input_size,
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
            )

        self.info(f"[ptflops] params (all) = {params/1e6:.4f}M")  # 这是总参数（含冻结）
        self.info(f"[ptflops] flops       = {macs*2/1e9:.4f}G")
        fps, infer_ms = self.test_fps(
            model,
            input_size=(3, 256, 256),   # 你想测的分辨率
            device=self.device,
            num_warmup=10,
            num_test=100,
            use_prompt=True,            # 你的 Net enc 需要 prompt，就 True
            dual_input=True,            # 真实双分支，就 True
        )
        self.info(f"[speed] avg infer time = {infer_ms:.2f} ms/iter | FPS = {fps:.2f}")

    def write_params_flops_thop(self, model: torch.nn.Module, input_size=(3, 256, 256)):
        model = model.to(self.device).eval()

        B = 1
        C, H, W = input_size
        K = model.topk

        # 构造真实输入
        img = torch.randn(B, C, H, W, device=self.device)

        idx_t1 = torch.zeros((B, K), dtype=torch.long, device=self.device)
        idx_t2 = torch.zeros((B, K), dtype=torch.long, device=self.device)
        sc_t1  = torch.ones((B, K), dtype=torch.float32, device=self.device)
        sc_t2  = torch.ones((B, K), dtype=torch.float32, device=self.device)

        x = (img, img)
        prompt = (idx_t1, idx_t2, sc_t1, sc_t2)

        with torch.no_grad():
            macs, params = profile(
                model,
                inputs=(x, prompt),
                verbose=False
            )

        self.info(f"[thop] the parameters of model are {params / 1e6:.4f}M")
        self.info(f"[thop] the flops of model are {macs * 2 / 1e9:.4f}G")
        

    def test_fps(
        self,
        model: nn.Module,
        input_size=(3, 512, 512),
        device=None,
        num_warmup=10,
        num_test=100,
        use_prompt=True,
        dual_input=True,
        include_prepost=False,
    ):
        """
        适配你的 Net.forward(x, prompt=None)

        - dual_input=True: 真实双分支：x=(img1,img2)
        dual_input=False: 单图复制：x=img （Net 内部会 x2=x1）

        - use_prompt=True: 构造 dummy prompt (idx_t1, idx_t2, sc_t1, sc_t2)
        use_prompt=False: prompt=None（如果你的网络允许）
        """
        if device is None:
            device = self.device
        if isinstance(device, str):
            device = torch.device(device)

        model = model.to(device).eval()

        C, H, W = input_size
        B = 1
        K = int(getattr(model, "topk", 5))

        img1 = torch.randn(B, C, H, W, device=device)
        img2 = torch.randn(B, C, H, W, device=device)

        if use_prompt:
            idx_t1 = torch.zeros((B, K), dtype=torch.long, device=device)
            idx_t2 = torch.zeros((B, K), dtype=torch.long, device=device)
            sc_t1  = torch.ones((B, K), dtype=torch.float32, device=device)
            sc_t2  = torch.ones((B, K), dtype=torch.float32, device=device)
            prompt = (idx_t1, idx_t2, sc_t1, sc_t2)
        else:
            prompt = None

        def _maybe_prepost(x):
            if not include_prepost:
                return x
            return (x - x.mean()) / (x.std() + 1e-5)

        # ---------------- warmup ----------------
        with torch.no_grad():
            for _ in range(num_warmup):
                if dual_input:
                    x = (_maybe_prepost(img1), _maybe_prepost(img2))
                else:
                    x = _maybe_prepost(img1)  # Net 内部会自动复制成 x2=x1
                _ = model(x, prompt)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # ---------------- timed ----------------
        t0 = time.time()
        with torch.no_grad():
            for _ in range(num_test):
                if dual_input:
                    x = (_maybe_prepost(img1), _maybe_prepost(img2))
                else:
                    x = _maybe_prepost(img1)
                _ = model(x, prompt)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()

        avg_ms = (t1 - t0) / num_test * 1000.0
        fps = 1000.0 / avg_ms
        return fps, avg_ms

class FlopsNetWrapper(nn.Module):
    def __init__(self, net: nn.Module, topk: int = None):
        super().__init__()
        self.net = net
        self.topk = int(getattr(net, "topk", topk if topk is not None else 5))

    def forward(self, img: torch.Tensor):
        B = img.shape[0]
        K = self.topk
        device = img.device

        idx_t1 = torch.zeros((B, K), dtype=torch.long, device=device)
        idx_t2 = torch.zeros((B, K), dtype=torch.long, device=device)
        sc_t1  = torch.ones((B, K), dtype=torch.float32, device=device)
        sc_t2  = torch.ones((B, K), dtype=torch.float32, device=device)

        x = (img, img)
        prompt = (idx_t1, idx_t2, sc_t1, sc_t2)

        feats, vis_dict, cls_prior = self.net(x, prompt)

        # 保证返回 Tensor
        if isinstance(feats, (list, tuple)):
            feats = feats[0]
        if isinstance(feats, dict):
            feats = next(iter(feats.values()))
        return feats
