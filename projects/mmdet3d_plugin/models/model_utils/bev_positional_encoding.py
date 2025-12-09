from mmcv.runner.base_module import BaseModule
from mmcv.cnn.bricks.registry import POSITIONAL_ENCODING
import torch
import torch.nn as nn
from .key_positional_encoding import _PositionEncoder


@POSITIONAL_ENCODING.register_module()
class BEVKeyPositionalEncoding(BaseModule):
    """Geometry-aware positional encoding for BEV query features (applied on Q).

    Args:
        embed_dims (int): Output embedding dimension.
        grid_config (dict, optional): BEV grid definition.
        position_range (list, optional): [x_min, y_min, z_min, x_max, y_max, z_max].
        init_cfg (dict): mmcv initialization config.
    """

    def __init__(self,
                 embed_dims: int = 256,
                 grid_config: dict = None,
                 position_range: list = None,
                 init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.embed_dims = embed_dims

        # 获取坐标范围
        if position_range is not None:
            assert len(position_range) == 6, \
                "position_range must be [x_min, y_min, z_min, x_max, y_max, z_max]"
            self.position_range = position_range
        elif grid_config is not None:
            x_min, x_max = grid_config['x'][0], grid_config['x'][1]
            y_min, y_max = grid_config['y'][0], grid_config['y'][1]
            z_min, z_max = grid_config['z'][0], grid_config['z'][1]
            self.position_range = [x_min, y_min, z_min, x_max, y_max, z_max]
        else:
            raise ValueError("Either position_range or grid_config must be provided.")

        # 坐标编码器：3 → embed_dims
        self.position_encoder = _PositionEncoder(in_channels=3, embed_dims=self.embed_dims)

    def forward(self, bev_feats: torch.Tensor):
        """
        Args:
            bev_feats: [B, C, H, W]
        Returns:
            query_pos: [B, C, H, W]
        """
        B, _, H, W = bev_feats.shape
        device = bev_feats.device

        # 用 float32 构建坐标，防止 fp16 误差
        ys = torch.arange(H, device=device, dtype=torch.float32)
        xs = torch.arange(W, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # ✅ H在前W在后

        pr = self.position_range

        # 线性映射到物理坐标
        x = (grid_x / max(W - 1, 1)) * (pr[3] - pr[0]) + pr[0]
        y = (grid_y / max(H - 1, 1)) * (pr[4] - pr[1]) + pr[1]
        z = torch.zeros_like(x)

        # 对称归一化到 [-1, 1]，使 ego 居中
        x = 2 * (x - pr[0]) / (pr[3] - pr[0]) - 1
        y = 2 * (y - pr[1]) / (pr[4] - pr[1]) - 1
        z = 2 * (z - pr[2]) / (pr[5] - pr[2]) - 1

        coords3d = torch.stack([x, y, z], dim=0)  # [3, H, W]
        coords3d = coords3d.unsqueeze(0).expand(B, -1, -1, -1)  # [B, 3, H, W]
        coords3d = coords3d.to(dtype=bev_feats.dtype)  # 匹配特征精度
        coords3d = torch.nan_to_num(coords3d, nan=0.0, posinf=0.0, neginf=0.0)

        query_pos = self.position_encoder(coords3d)  # [B, C, H, W]
        return query_pos



