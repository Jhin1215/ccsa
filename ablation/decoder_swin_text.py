from typing import Tuple, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


from abc import ABCMeta, abstractmethod
class BaseDecodeHead(nn.Module, metaclass=ABCMeta):
    def __init__(self,
                 in_channels,
                 channels,
                 *,
                 num_classes,
                 dropout_ratio=0.1,
                 norm_cfg=None,
                 act_cfg=None,
                 in_index=-1,
                 input_transform=None,
                 loss_decode=None,
                 decoder_params=None,
                 ignore_index=255,
                 sampler=None,
                 align_corners=False):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.dropout_ratio = dropout_ratio
        self.input_transform = input_transform
        self.in_index = in_index
        self.ignore_index = ignore_index
        self.align_corners = align_corners

        # 初始化 Dropout 层（SwinTextDecode 中用到了 self.dropout）
        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

        # 保留 conv_seg 以兼容 BaseDecodeHead 接口
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def extra_repr(self):
        """Extra repr."""
        s = f'input_transform={self.input_transform}, ' \
            f'ignore_index={self.ignore_index}, ' \
            f'align_corners={self.align_corners}'
        return s

    def _transform_inputs(self, inputs):
        """
        处理多尺度输入，虽然你的 SwinTextDecode 手动处理了 inputs，
        但保留这个函数是 BaseDecodeHead 的标准做法。
        """
        if self.input_transform == 'resize_concat':
            inputs = [inputs[i] for i in self.in_index]
            upsampled_inputs = [
                F.interpolate(
                    input=x,
                    size=inputs[0].shape[2:],
                    mode='bilinear',
                    align_corners=self.align_corners) for x in inputs
            ]
            inputs = torch.cat(upsampled_inputs, dim=1)
        elif self.input_transform == 'multiple_select':
            inputs = [inputs[i] for i in self.in_index]
        else:
            inputs = inputs[self.in_index]

        return inputs

    def cls_seg(self, feat):
        """Classify each pixel."""
        if self.dropout is not None:
            feat = self.dropout(feat)
        output = self.conv_seg(feat)
        return output

    @abstractmethod
    def forward(self, inputs):
        """Placeholder of forward function."""
        pass


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = to_2tuple(window_size)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1), num_heads))
        
        # 坐标索引构建
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)
        trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj_drop(self.proj(x))
        return x

class LowRankBilinearAttention(nn.Module):
    def __init__(self, d_model=128, d_k=64, d_v=256):
        super().__init__()
        self.WQ = nn.Linear(d_model, d_k)
        self.WK = nn.Linear(d_model, d_k)
        self.WV = nn.Linear(d_model, d_v)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, Q, K):
        V = K
        q = self.WQ(Q)
        k = self.WK(K)
        v = self.WV(V)
        attn = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
        attn = self.softmax(attn)
        out = torch.matmul(attn, v)
        return out

class SwinTransformerBlock(nn.Module):
    """ 支持 text=None 的 Block """
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        
        # 文本交互相关
        self.proj = nn.Linear(256, 128) 
        self.proj_drop = nn.Dropout(drop)
        self.low_rank_bilinear = LowRankBilinearAttention(d_model=128, d_k=64, d_v=dim)

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        
        self.H = None
        self.W = None

    def forward(self, x, text, mask_matrix):
        # 1. 文本交互 (如果有文本)
        if text is not None:
            x_text = self.low_rank_bilinear(x, text)
            # 融合: 原特征 + 投影后的文本交互
            x = self.proj_drop(self.proj(x_text)) + x
        else:
            # 纯视觉: 跳过
            pass

        B, L, C = x.shape
        H, W = self.H, self.W
        assert L == H * W

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, downsample=None,
                 use_checkpoint=False):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        
        # dpr 必须是 list
        dpr = drop_path if isinstance(drop_path, list) else [drop_path] * depth

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        
        self.downsample = None  # 解码器不做进一步 downsample

    def forward(self, x, text, H, W):
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        for blk in self.blocks:
            blk.H, blk.W = H, W
            # 不开启 checkpoint，避免缺少 import
            x = blk(x, text, attn_mask)
        return x, H, W, x, H, W

# -------------------------
# 上采样与解码单元
# -------------------------
class up_conv(nn.Module):
    """
    Up Convolution Block
    修复 BFloat16 兼容性问题：Upsample 必须在 float32 下运行
    """
    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        # 将 Upsample 独立出来
        self.upsample = nn.Upsample(scale_factor=2)
        
        # 后续的卷积和归一化
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GroupNorm(num_channels=out_ch, num_groups=32),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 1. 记录原始数据类型
        input_dtype = x.dtype
        
        # 2. 强制转为 float32 进行上采样
        x = x.to(torch.float32)
        x = self.upsample(x)
        
        # 3. 转回原始类型
        x = x.to(dtype=input_dtype)
        
        # 4. 执行卷积
        x = self.conv_block(x)
        return x
    

class SwinDecoder(nn.Module):
    def __init__(self, embed_dim, patch_size=4, depths=2, num_heads=6, window_size=7, mlp_ratio=4.,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm, patch_norm=True, use_checkpoint=False):
        super(SwinDecoder, self).__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]
        self.layer = BasicLayer(
            dim=embed_dim // 2, depth=depths, num_heads=num_heads, window_size=window_size,
            mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr,
            norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint)

        self.up = up_conv(embed_dim, embed_dim // 2)
        self.conv_relu = nn.Sequential(
            nn.Conv2d(embed_dim // 2, embed_dim // 2, kernel_size=1, stride=1, padding=0),
            nn.ReLU()
        )

    def forward(self, x, text):
        B, C, H, W = x.shape
        x = self.up(x)  # B , C//2, 2H, 2W
        
        # 变形为 (B, L, C)
        x = x.flatten(2).transpose(1, 2)
        
        # Swin 处理 (Text=None 也没问题)
        _, _, _, x, _, _ = self.layer(x, text, H * 2, W * 2)

        x = x.transpose(1, 2).reshape(B, C // 2, H * 2, W * 2)
        x = self.conv_relu(x)
        return x

class Swin_Decoder(nn.Module):
    def __init__(self, deep_channels, skip_channels, out_channels, depths=2, num_heads=2):
        super(Swin_Decoder, self).__init__()
        # 1. 上采样模块：将 deep_channels 变为 deep_channels // 2
        self.up = SwinDecoder(deep_channels, depths=depths, num_heads=num_heads)
        
        # 2. 调整 Skip Connection 的通道数
        self.conv2 = nn.Sequential(
            nn.Conv2d(skip_channels, out_channels, kernel_size=1, stride=1, padding=0),
            nn.ReLU()
        )

        # 3. 融合卷积
        self.conv_relu = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2, text):
        # x1: 深层特征 (B, deep_ch, H, W)
        # x2: 浅层跳跃特征 (B, skip_ch, 2H, 2W)
        x1 = self.up(x1, text) 
        x2 = self.conv2(x2)
        x = torch.cat((x2, x1), dim=1)
        out = self.conv_relu(x)
        return out


class SwinTextDecoder(BaseDecodeHead):
    def __init__(self, 
                 text_dim=1024, 
                 num_classes=2, 
                 **kwargs):
        
        pyramid_channels = [64, 128, 256, 512]
        c1, c2, c3, c4 = pyramid_channels
        
        super().__init__( 
            in_channels=pyramid_channels, 
            channels=64, 
            num_classes=num_classes, 
            input_transform='multiple_select', 
            **kwargs
        )
        
        # Decoder Layers (保持不变)
        self.layer1 = Swin_Decoder(deep_channels=c4, skip_channels=c3, out_channels=c3, depths=2, num_heads=8) # d1: 256 ch
        self.layer2 = Swin_Decoder(deep_channels=c3, skip_channels=c2, out_channels=c2, depths=2, num_heads=4) # d2: 128 ch
        self.layer3 = Swin_Decoder(deep_channels=c2, skip_channels=c1, out_channels=c1, depths=2, num_heads=2) # d3: 64 ch
        
        # Text Layers (保持不变)
        self.text_dim = text_dim
        self.linearA = nn.Sequential(nn.Linear(self.text_dim, 128), nn.LayerNorm(128))
        self.linearB = nn.Sequential(nn.Linear(self.text_dim, 128), nn.LayerNorm(128))
        
        # =========================================================
        # 1. Main Head (d3 -> Output): 4x Upsample
        # Input: 64 ch -> Conv -> num_classes * 16 -> PixelShuffle(4)
        # =========================================================
        upscale_factor_d3 = 4
        in_ch_d3 = 64
        out_ch_d3 = num_classes * (upscale_factor_d3 ** 2)
        self.head_d3 = nn.Sequential(
            nn.Conv2d(in_ch_d3, out_ch_d3, kernel_size=3, padding=1),
            nn.PixelShuffle(upscale_factor_d3)
        )

        # =========================================================
        # 2. Aux Head (d2 -> Output): 8x Upsample (深度监督)
        # Input: 128 ch -> Conv -> num_classes * 64 -> PixelShuffle(8)
        # =========================================================
        upscale_factor_d2 = 8
        in_ch_d2 = 128
        out_ch_d2 = num_classes * (upscale_factor_d2 ** 2) 
        # 注意: 如果 num_classes=2, out_ch = 128. 刚好与输入维度接近，参数量很合理
        self.head_d2 = nn.Sequential(
            nn.Conv2d(in_ch_d2, out_ch_d2, kernel_size=3, padding=1),
            nn.PixelShuffle(upscale_factor_d2)
        )
        
        # =========================================================
        # 3. Aux Head (d1 -> Output): 16x Upsample (深度监督)
        # Input: 256 ch -> Conv -> num_classes * 256 -> PixelShuffle(16)
        # =========================================================
        upscale_factor_d1 = 16
        in_ch_d1 = 256
        out_ch_d1 = num_classes * (upscale_factor_d1 ** 2)
        # 注意: 如果 num_classes=2, out_ch = 512. 参数量稍微大一点但完全可以接受
        self.head_d1 = nn.Sequential(
            nn.Conv2d(in_ch_d1, out_ch_d1, kernel_size=3, padding=1),
            nn.PixelShuffle(upscale_factor_d1)
        )
        
        self._init_weights()

    def _init_weights(self):
        # 统一初始化所有 Head
        for m in [self.head_d3, self.head_d2, self.head_d1]:
            for layer in m.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                    if layer.bias is not None: nn.init.constant_(layer.bias, 0)

    def forward(self, inputs, textA=None, textB=None): 
        e1, e2, e3, e4 = inputs 
        
        if textA is not None and textB is not None:
            if textA.dim() == 3: textA = textA.mean(1)
            if textB.dim() == 3: textB = textB.mean(1)
            text = torch.cat([self.linearA(textA), self.linearB(textB)], dim=1)
        else:
            text = None
        
        # 解码路径
        d1 = self.layer1(e4, e3, text) # Stride 16
        d2 = self.layer2(d1, e2, text) # Stride 8
        d3 = self.layer3(d2, e1, text) # Stride 4

        if self.dropout is not None:
            d3 = self.dropout(d3)
            
        out_main = self.head_d3(d3)

        return [out_main], [d3, d2, d1]
        
    

