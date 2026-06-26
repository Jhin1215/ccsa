import torch
import torch.nn as nn
import torch.nn.functional as F


def resize(input, size, mode='bilinear', align_corners=False):
    """简化版 resize，替代 mmseg.utils.resize"""
    return F.interpolate(input, size=size, mode=mode, align_corners=align_corners)


class BaseDecodeHead(nn.Module):
    """纯 PyTorch 版本的 BaseDecodeHead"""

    def __init__(self,
                 in_channels,
                 channels,
                 num_classes,
                 dropout_ratio=0.1,
                 align_corners=False):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.align_corners = align_corners

        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None

        # 默认损失函数
        self.criterion = nn.CrossEntropyLoss(ignore_index=255)

    def cls_seg(self, feat):
        """分类每个像素"""
        if self.dropout is not None:
            feat = self.dropout(feat)
        return self.conv_seg(feat)

    def forward(self, x):
        """抽象方法，子类需要实现"""
        raise NotImplementedError

    def loss(self, seg_logits, seg_label):
        """计算损失"""
        seg_logits = resize(seg_logits, size=seg_label.shape[2:], mode='bilinear',
                            align_corners=self.align_corners)
        loss = self.criterion(seg_logits, seg_label.squeeze(1))
        return loss

    def predict(self, seg_logits, img_shape):
        """预测时 resize 回原图大小"""
        return resize(seg_logits, size=img_shape, mode='bilinear',
                      align_corners=self.align_corners)
