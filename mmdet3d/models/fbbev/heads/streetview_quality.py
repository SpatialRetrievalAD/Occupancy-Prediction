import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import HEADS



# --------------------------
# ZNCC Diff Map (BNCHW版)
# --------------------------
def zncc_diffmap_bn(x, y, k=9, eps=1e-5):
    """
    x, y: (B, N, C, H, W)
    return: diff (B, N, 1, H, W)  ∈[0,1]，越大越不同
    """
    B, N, C, H, W = x.shape
    if C != 1:
        x = x.mean(dim=2, keepdim=True)
        y = y.mean(dim=2, keepdim=True)

    x = x.view(B * N, 1, H, W)
    y = y.view(B * N, 1, H, W)
    pad = k // 2

    mx = F.avg_pool2d(x, k, 1, pad)
    my = F.avg_pool2d(y, k, 1, pad)
    vx = F.avg_pool2d((x - mx) ** 2, k, 1, pad)
    vy = F.avg_pool2d((y - my) ** 2, k, 1, pad)
    vxy = F.avg_pool2d((x - mx) * (y - my), k, 1, pad)

    zncc = vxy / (torch.sqrt(vx * vy) + eps)   # [-1, 1]
    diff = (1 - zncc) * 0.5                    # [0, 1]
    return diff.view(B, N, 1, H, W)


# --------------------------
# 等比例缩放 + 居中裁剪 (BNCHW)
# --------------------------
def resize_keep_ratio_center_crop_bn(ref, target_h, target_w):
    """
    ref: (B, N, C, H, W)  ->  (B, N, C, target_h, target_w)
    等比例缩放到不超过目标尺寸，居中填充并裁到精确尺寸
    """
    B, N, C, H, W = ref.shape
    ref_flat = ref.view(B * N, C, H, W)

    scale = max(target_h / H, target_w / W)
    new_h, new_w = int(round(H * scale)), int(round(W * scale))
    ref_resized = F.interpolate(ref_flat, size=(new_h, new_w),
                                mode='bilinear', align_corners=False)
    crop_h = (new_h - target_h) // 2
    crop_w = (new_w - target_w) // 2
    ref_cropped = ref_resized[:, :, crop_h:crop_h+target_h, crop_w:crop_w+target_w]
    return ref_cropped.view(B, N, C, target_h, target_w)


# --------------------------
# 小头：把diff+dist -> coef
# --------------------------
class CoefHeadRef(nn.Module):
    """
    输入:
        diff: (B, N, 1, H, W)
        dist: (B, N) 或 None
    输出:
        coef: (B, N) ∈ (0,1)
    """
    def __init__(self, dist_scale=10.0):
        super().__init__()
        self.dist_scale = dist_scale
        self.img_head = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1)
        )
        self.dist_head = nn.Linear(1, 1)

    def forward(self, diff, dist=None):
        B, N, _, H, W = diff.shape
        x = diff.view(B * N, 1, H, W)
        img_logit = self.img_head(x).view(B, N)  # (B,N)

        if dist is not None:
            d01 = torch.tanh(dist / self.dist_scale)        # (B,N)
            dist_logit = self.dist_head(d01.unsqueeze(-1)).squeeze(-1)  # (B,N)
        else:
            dist_logit = 0.0

        logit = img_logit + dist_logit    # [B, N]
        coef = torch.sigmoid(logit)  # (B,N)
        coef = coef.mean(dim=1)      # [B]
        return coef  # [B] ∈ (0,1)


# --------------------------
# MMDet3D注册模块
# --------------------------
@HEADS.register_module()
class QualityModule(BaseModule):
    """
    BNCHW 输入的一对一相似度模块（自动用外参xy作为dist）

    forward(
        img: (B, N, C, H, W),
        ref: (B, N, C, H, W),
        ego_img: (B, N, 4, 4) 或 None,
        ego_ref: (B, N, 4, 4) 或 None,
        dist: (B, N) 或 None     # 若传入将覆盖外参计算
    ) -> coef: (B, N) ∈ (0,1)
    """
    def __init__(self, zncc_k=9, dist_scale=10.0, init_cfg=None):
        super().__init__(init_cfg)
        self.zncc_k = zncc_k
        self.coef_head = CoefHeadRef(dist_scale=dist_scale)

    def forward(self, img, ref, dist=None):
        assert img.dim() == 5 and ref.dim() == 5, "img/ref 应为 (B,N,C,H,W)"
        B, N, C, H, W = img.shape

        # 1) 尺寸对齐（ref -> img 的 H,W）
        ref_resized = resize_keep_ratio_center_crop_bn(ref, H, W)

        # 2) ZNCC差异图
        diff = zncc_diffmap_bn(img, ref_resized, k=self.zncc_k)   # [B,N,1,H,W]

        # 4) 头部融合 -> 相似度
        coef = self.coef_head(diff, dist)                         # [6]
        return coef
