import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner.base_module import BaseModule
from mmcv.cnn import xavier_init
from mmcv.cnn.bricks.registry import POSITIONAL_ENCODING


class _PositionEncoder(BaseModule):
    """1x1 Conv MLP: map coord channels -> embed_dims.

    - For streetview: in_channels = 3 * depth_num
    - For satellite: in_channels = 3 (x, y, z=0)
    """

    def __init__(self, in_channels: int, embed_dims: int, init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dims * 4, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims * 4, embed_dims, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def init_weights(self) -> None:
        for m in self.proj.modules():
            if isinstance(m, nn.Conv2d):
                xavier_init(m, distribution='uniform', bias=0.)


def _build_pad_mask_from_metas(
    feats_hw, img_metas, num_cams, device
):
    """Construct [B, N, H, W] boolean mask from metas (True means invalid).

    Fallback to all False when shapes are unavailable.
    """
    B = len(img_metas)
    H, W = feats_hw
    masks = torch.zeros((B, num_cams, H, W), dtype=torch.bool, device=device)

    has_shapes = 'img_shape' in img_metas[0] and 'pad_shape' in img_metas[0]
    if not has_shapes:
        return masks

    for b in range(B):
        pad_h, pad_w, _ = img_metas[b]['pad_shape'][0]
        cam_mask = torch.ones((num_cams, pad_h, pad_w), dtype=torch.float32, device=device)
        for n in range(num_cams):
            img_h, img_w, _ = img_metas[b]['img_shape'][n]
            cam_mask[n, :img_h, :img_w] = 0.0
        cam_mask = F.interpolate(cam_mask.unsqueeze(0), size=(H, W), mode='nearest').squeeze(0)
        masks[b] = cam_mask.to(torch.bool)

    return masks


@POSITIONAL_ENCODING.register_module()
class StreetKeyPositionalEncoding(BaseModule):
    """PETR-style key positional encoding for streetview features (applied on K).

    Given per-camera streetview feature map [B, N, C, H, W] and calibration
    in img_metas (lidar2img / img_shape / pad_shape), construct geometry-aware
    key positional encodings and merged padding mask.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        depth_num: int = 64,
        depth_start: float = 1.0,
        use_lid: bool = True,
        position_range: list = None,
        init_cfg=None,
    ) -> None:
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.depth_num = depth_num
        self.depth_start = depth_start
        self.use_lid = use_lid
        if position_range is None:
            # default nuScenes range
            position_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
        self.position_range = position_range

        self.position_encoder = _PositionEncoder(in_channels=3 * self.depth_num, embed_dims=self.embed_dims)

    @torch.no_grad()
    def _discretize_depth(self, device: torch.device, dtype: torch.dtype):
        if self.use_lid:
            index = torch.arange(start=0, end=self.depth_num, step=1, device=device, dtype=dtype)
            index1 = index + 1
            bin_size = (self.position_range[3] - self.depth_start) / (self.depth_num * (1 + self.depth_num))
            coords_d = self.depth_start + bin_size * index * index1
        else:
            index = torch.arange(start=0, end=self.depth_num, step=1, device=device, dtype=dtype)
            bin_size = (self.position_range[3] - self.depth_start) / self.depth_num
            coords_d = self.depth_start + bin_size * index
        return coords_d  # [D]

    def forward(self, img_feats: torch.Tensor, img_metas):
        """Compute key_pos and merged mask for streetview.

        Args:
            img_feats: [B, N, C, H, W]
            img_metas: list[dict] with keys 'lidar2img', 'img_shape', 'pad_shape'

        Returns:
            key_pos: [B, N, embed_dims, H, W]
            merged_mask: [B, N, H, W] (True means invalid)
        """
        B, N, _, H, W = img_feats.shape
        device = img_feats.device
        dtype = img_feats.dtype

        # pad mask from metas
        pad_mask = _build_pad_mask_from_metas((H, W), img_metas, N, device) # [B, N, H, W]

        # depth samples
        coords_d = self._discretize_depth(device=device, dtype=dtype)
        D = coords_d.shape[0]

        # scale grids by pad size to mirror PETR
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        coords_h = torch.arange(H, device=device, dtype=dtype) * (pad_h / H)
        coords_w = torch.arange(W, device=device, dtype=dtype) * (pad_w / W)
        # [W, H, D, 3]
        grid = torch.stack(torch.meshgrid(coords_w, coords_h, coords_d)).permute(1, 2, 3, 0)
        grid = torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1)  # [W,H,D,4]
        eps = torch.tensor(1e-5, device=device, dtype=dtype)
        grid[..., :2] = grid[..., :2] * torch.maximum(grid[..., 2:3], eps)

        # img2lidar per batch & camera
        img2lidars = []
        for b in range(B):
            per_cam = []
            for i in range(len(img_metas[b]['lidar2img'])):
                per_cam.append(np.linalg.inv(img_metas[b]['lidar2img'][i]))
            img2lidars.append(np.asarray(per_cam))
        img2lidars = torch.as_tensor(np.asarray(img2lidars), device=device, dtype=torch.float32)  # [B,N,4,4]

        # Broadcast and transform
        coords = grid.view(1, 1, W, H, D, 4, 1).repeat(B, N, 1, 1, 1, 1, 1)
        img2lidars = img2lidars.view(B, N, 1, 1, 1, 4, 4).repeat(1, 1, W, H, D, 1, 1)
        coords3d = torch.matmul(img2lidars, coords).squeeze(-1)[..., :3]  # [B,N,W,H,D,3]

        # normalize to [0,1]
        pr = self.position_range
        coords3d[..., 0] = (coords3d[..., 0] - pr[0]) / (pr[3] - pr[0])
        coords3d[..., 1] = (coords3d[..., 1] - pr[1]) / (pr[4] - pr[1])
        coords3d[..., 2] = (coords3d[..., 2] - pr[2]) / (pr[5] - pr[2])
        
        # coords3d[..., 0] = 2 * (coords3d[..., 0] - pr[0]) / (pr[3] - pr[0]) - 1
        # coords3d[..., 1] = 2 * (coords3d[..., 1] - pr[1]) / (pr[4] - pr[1]) - 1
        # coords3d[..., 2] = 2 * (coords3d[..., 2] - pr[2]) / (pr[5] - pr[2]) - 1

        # OOB mask reduced along depth
        oob = (coords3d > 1.0) | (coords3d < 0.0) # [B,N,W,H,D]
        oob = oob.flatten(-2).sum(-1) == D  # [B,N,W,H]
        merged_mask = pad_mask | oob.permute(0, 1, 3, 2) # [B,N,H,W]

        # prepare coord tensor for 1x1 conv MLP
        coords3d = coords3d.permute(0, 1, 4, 5, 3, 2).contiguous().view(B * N, 3 * D, H, W)
        # we remove inverse_sigmoid from petr
        coords3d = torch.nan_to_num(coords3d, nan=0.0, posinf=0.0, neginf=0.0)

        key_pos = self.position_encoder(coords3d)  # [B*N, C, H, W]
        key_pos = key_pos.view(B, N, self.embed_dims, H, W)
        return key_pos, merged_mask


@POSITIONAL_ENCODING.register_module()
class StreetKeyPositionalEncoding_v2(BaseModule):
    """PETR-style key positional encoding for streetview features (applied on K) - Simplified version.

    Given per-camera streetview feature map [B, N, C, H, W] and calibration
    in img_metas (lidar2img / img_shape / pad_shape), construct geometry-aware
    key positional encodings. The mask is simplified: directly mask the upper half
    of the feature map and keep the lower half.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        depth_num: int = 64,
        depth_start: float = 1.0,
        use_lid: bool = True,
        position_range: list = None,
        init_cfg=None,
    ) -> None:
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.depth_num = depth_num
        self.depth_start = depth_start
        self.use_lid = use_lid
        if position_range is None:
            # default nuScenes range
            position_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
        self.position_range = position_range

        self.position_encoder = _PositionEncoder(in_channels=3 * self.depth_num, embed_dims=self.embed_dims)

    @torch.no_grad()
    def _discretize_depth(self, device: torch.device, dtype: torch.dtype):
        if self.use_lid:
            index = torch.arange(start=0, end=self.depth_num, step=1, device=device, dtype=dtype)
            index1 = index + 1
            bin_size = (self.position_range[3] - self.depth_start) / (self.depth_num * (1 + self.depth_num))
            coords_d = self.depth_start + bin_size * index * index1
        else:
            index = torch.arange(start=0, end=self.depth_num, step=1, device=device, dtype=dtype)
            bin_size = (self.position_range[3] - self.depth_start) / self.depth_num
            coords_d = self.depth_start + bin_size * index
        return coords_d  # [D]

    def forward(self, img_feats: torch.Tensor, img_metas):
        """Compute key_pos and merged mask for streetview.

        Args:
            img_feats: [B, N, C, H, W]
            img_metas: list[dict] with keys 'lidar2img', 'img_shape', 'pad_shape'

        Returns:
            key_pos: [B, N, embed_dims, H, W]
            merged_mask: [B, N, H, W] (True means invalid - upper half masked)
        """
        B, N, _, H, W = img_feats.shape
        device = img_feats.device
        dtype = img_feats.dtype

        # depth samples
        coords_d = self._discretize_depth(device=device, dtype=dtype)
        D = coords_d.shape[0]

        # scale grids by pad size to mirror PETR
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        coords_h = torch.arange(H, device=device, dtype=dtype) * (pad_h / H)
        coords_w = torch.arange(W, device=device, dtype=dtype) * (pad_w / W)
        # [W, H, D, 3]
        grid = torch.stack(torch.meshgrid(coords_w, coords_h, coords_d)).permute(1, 2, 3, 0)
        grid = torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1)  # [W,H,D,4]
        eps = torch.tensor(1e-5, device=device, dtype=dtype)
        grid[..., :2] = grid[..., :2] * torch.maximum(grid[..., 2:3], eps)

        # img2lidar per batch & camera
        img2lidars = []
        for b in range(B):
            per_cam = []
            for i in range(len(img_metas[b]['lidar2img'])):
                per_cam.append(np.linalg.inv(img_metas[b]['lidar2img'][i]))
            img2lidars.append(np.asarray(per_cam))
        img2lidars = torch.as_tensor(np.asarray(img2lidars), device=device, dtype=torch.float32)  # [B,N,4,4]

        # Broadcast and transform
        coords = grid.view(1, 1, W, H, D, 4, 1).repeat(B, N, 1, 1, 1, 1, 1)
        img2lidars = img2lidars.view(B, N, 1, 1, 1, 4, 4).repeat(1, 1, W, H, D, 1, 1)
        coords3d = torch.matmul(img2lidars, coords).squeeze(-1)[..., :3]  # [B,N,W,H,D,3]

        # normalize to [0,1]
        pr = self.position_range
        coords3d[..., 0] = (coords3d[..., 0] - pr[0]) / (pr[3] - pr[0])
        coords3d[..., 1] = (coords3d[..., 1] - pr[1]) / (pr[4] - pr[1])
        coords3d[..., 2] = (coords3d[..., 2] - pr[2]) / (pr[5] - pr[2])

        # Simplified mask: mask upper half, keep lower half
        merged_mask = torch.zeros((B, N, H, W), dtype=torch.bool, device=device)
        merged_mask[:, :, 1:, :] = True  #几乎全部mask

        # prepare coord tensor for 1x1 conv MLP
        coords3d = coords3d.permute(0, 1, 4, 5, 3, 2).contiguous().view(B * N, 3 * D, H, W)
        # we remove inverse_sigmoid from petr
        coords3d = torch.nan_to_num(coords3d, nan=0.0, posinf=0.0, neginf=0.0)

        key_pos = self.position_encoder(coords3d)  # [B*N, C, H, W]
        key_pos = key_pos.view(B, N, self.embed_dims, H, W)
        return key_pos, merged_mask


@POSITIONAL_ENCODING.register_module()
class SatKeyPositionalEncoding(BaseModule):
    """Geometry-aware key positional encoding for satellite features (applied on K).

    If pixel->lidar mapping (homography) is provided in metas, project pixel grid
    to BEV (z=0 plane) and encode (x,y,0). Otherwise fallback to 2D sine-like PE
    by treating (x,y) as normalized pixel coordinates and z=0.
    """

    def __init__(self, embed_dims: int = 256, position_range: list = None, init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        if position_range is None:
            position_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
        self.position_range = position_range
        self.position_encoder = _PositionEncoder(in_channels=3, embed_dims=self.embed_dims)

    def forward(self, sat_feats: torch.Tensor, sat_metas):
        """Compute key_pos and key_pad for satellite.

        Args:
            sat_feats: [B, C, H, W]
            sat_metas: list[dict], supports keys:
                - 'sat_pix2lidar' (3x3 or 4x4) OR 'lidar3d_to_sat_pix' (invertible 3x3)
                - 'img_shape' / 'pad_shape' (optional)

        Returns:
            key_pos: [B, C, H, W]
            key_pad: [B, H, W] (bool)
        """
        B, _, H, W = sat_feats.shape
        device = sat_feats.device
        dtype = sat_feats.dtype

        # default: all valid
        key_pad = torch.zeros((B, H, W), dtype=torch.bool, device=device)

        # build pixel grid [W,H,3]
        xs = torch.arange(W, device=device, dtype=dtype)
        ys = torch.arange(H, device=device, dtype=dtype)
        grid = torch.stack(torch.meshgrid(xs, ys)).permute(1, 2, 0)  # [W,H,2]
        grid = torch.cat([grid, torch.ones_like(grid[..., :1])], dim=-1)  # [W,H,3]

        has_all = isinstance(sat_metas, (list, tuple)) and all('lidar3d_to_sat_pix' in m for m in sat_metas)
        if has_all:
            M = np.stack([np.asarray(m['lidar3d_to_sat_pix'], dtype=np.float32) for m in sat_metas], axis=0)
            if M.ndim == 4 and M.shape[1] == 1:
                M = M.squeeze(1)  # -> (B, 3, 4)
            if M.shape[-2:] == (3, 4):
                H_np = M[:, :, [0, 1, 3]]  # [B,3,3]
            elif M.shape[-2:] == (3, 3):
                H_np = M  # [B,3,3]
            else:
                raise ValueError(f'Unexpected lidar3d_to_sat_pix shape: {M.shape}')
            H_np = torch.as_tensor(H_np, device=device, dtype=torch.float32)  # [B,3,3]

            H_inv = torch.linalg.inv(H_np)  # [B,3,3]

            xy1 = grid.view(W * H, 3).t().unsqueeze(0).expand(B, -1, -1)  # [B,3,HW]
            xyz = (H_inv @ xy1).transpose(1, 2).view(B, W, H, 3)
            x = xyz[..., 0] / torch.clamp_min(xyz[..., 2], 1e-6)
            y = xyz[..., 1] / torch.clamp_min(xyz[..., 2], 1e-6)
        else:
            x = grid[..., 0] / max(W - 1, 1)
            y = grid[..., 1] / max(H - 1, 1)
            x = x.unsqueeze(0).expand(B, -1, -1)  # [B,W,H]
            y = y.unsqueeze(0).expand(B, -1, -1)  # [B,W,H]

        pr = self.position_range
        x = (x - pr[0]) / (pr[3] - pr[0])  # [B,W,H]
        y = (y - pr[1]) / (pr[4] - pr[1])  # [B,W,H]
        # [-1, 1]
        # x = 2 * (x - pr[0]) / (pr[3] - pr[0]) - 1
        # y = 2 * (y - pr[1]) / (pr[4] - pr[1]) - 1
        z = torch.zeros_like(x)            # [B,W,H]
        coords3d = torch.stack([x, y, z], dim=1)         # [B,3,W,H]
        coords3d = coords3d.permute(0, 1, 3, 2).contiguous()  # [B,3,H,W]
        coords3d = torch.nan_to_num(coords3d, nan=0.0, posinf=0.0, neginf=0.0)

        key_pos = self.position_encoder(coords3d)  # [B,C,H,W]
        return key_pos, key_pad
