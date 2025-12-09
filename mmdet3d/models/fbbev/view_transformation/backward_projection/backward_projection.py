# Copyright (c) 2022-2023, NVIDIA Corporation & Affiliates. All rights reserved. 
# 
# This work is made available under the Nvidia Source Code License-NC. 
# To view a copy of this license, visit 
# https://github.com/NVlabs/FB-BEV/blob/main/LICENSE


# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear, bias_init_with_prob
from mmcv.utils import TORCH_VERSION, digit_version
from mmcv.runner.base_module import BaseModule
from mmdet.core import (multi_apply, multi_apply, reduce_mean)
from mmdet.models.utils.transformer import inverse_sigmoid
from mmdet.models import HEADS
from mmdet.models.dense_heads import DETRHead
from mmdet3d.core.bbox.coders import build_bbox_coder
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmcv.runner import force_fp32, auto_fp16
import numpy as np
import mmcv
import cv2 as cv
from mmcv.cnn.bricks.transformer import FFN, build_positional_encoding
from mmdet.models.utils import build_transformer
import copy
from typing import Tuple, List, Dict


@HEADS.register_module()
class BackwardProjection(BaseModule):
    """Head of Detr3D.
    Args:
        with_box_refine (bool): Whether to refine the reference points
            in the decoder. Defaults to False.
        as_two_stage (bool) : Whether to generate the proposal from
            the outputs of encoder.
        transformer (obj:`ConfigDict`): ConfigDict is used for building
            the Encoder and Decoder.
        bev_h, bev_w (int): spatial shape of BEV queries.
    """

    def __init__(self,
                 *args,
                 transformer=None,
                 positional_encoding=None,
                 pc_range=None,
                 in_channels=64,
                 out_channels=64,
                 use_zero_embedding=False,
                 bev_h=30,
                 bev_w=30,
                 street_pe_cfg=None,
                 sat_pe_cfg=None,
                 street_feat_shape=(16, 16),
                 **kwargs):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.fp16_enabled = False
        self.pc_range = pc_range
        self.use_zero_embedding = use_zero_embedding
        self.real_w = self.pc_range[3] - self.pc_range[0]
        self.real_h = self.pc_range[4] - self.pc_range[1]
       
        self.positional_encoding = build_positional_encoding(
            positional_encoding)
        self.transformer = build_transformer(transformer)
        self.embed_dims = self.transformer.embed_dims
        
        
        self.street_pe_cfg = street_pe_cfg
        self.sat_pe_cfg = sat_pe_cfg
        self.street_feat_shape = street_feat_shape


        self._init_layers()

    def _init_layers(self):
        self.bev_embedding = nn.Embedding(
                self.bev_h * self.bev_w, self.embed_dims)

        # initialize street and satellite positional encodings
        if self.street_pe_cfg is not None:
            street_cfg = self.street_pe_cfg.copy()
            street_cfg['embed_dims'] = self.embed_dims
            self.street_pe = build_positional_encoding(street_cfg)
        else:
            self.street_pe = None
        
        if self.sat_pe_cfg is not None:
            sat_cfg = self.sat_pe_cfg.copy()
            sat_cfg['embed_dims'] = self.embed_dims
            self.sat_pe = build_positional_encoding(sat_cfg)
        else:
            self.sat_pe = None

    def init_weights(self):
        """Initialize weights of the DeformDETR head."""
        self.transformer.init_weights()


    def get_streetsat_pe(self, **kwargs):
        street_feats = kwargs.get('street_feats', None)  # [B,N,C,Hs,Ws]
        street_metas = kwargs.get('street_metas', None)
        sat_feats = kwargs.get('satellite_feats', None)        # [B,C,Ht,Wt]
        sat_metas = kwargs.get('sat_metas', None)
        use_street_cross = kwargs.get('use_street_cross', True)
        use_sat_cross = kwargs.get('use_sat_cross', True)
        bs = kwargs.get('batch_size', None)
        
        if isinstance(street_metas[0], list):
            street_metas = street_metas[0]
        if isinstance(sat_metas[0], list):
            sat_metas = sat_metas[0]

        if use_street_cross and self.street_pe is not None:
            if street_feats is None:
                Hs, Ws = self.street_feat_shape
                street_feats, street_metas = self._create_dummy_street_data(bs, Hs, Ws)
            B, N, C_s, Hs, Ws = street_feats.shape
            street_kpos, street_pad = self.street_pe(street_feats, street_metas)
            # 展平为 [B, Lk, C]
            street_k = street_feats.view(B, N, C_s, Hs * Ws).permute(0, 1, 3, 2).reshape(B, N * Hs * Ws, C_s)
            street_v = street_k
            street_k_pos = street_kpos.view(B, N, self.embed_dims, Hs * Ws).permute(0, 1, 3, 2).reshape(B, N * Hs * Ws, self.embed_dims)
            street_k_pad = street_pad.view(B, -1)  # [B, N*Hs*Ws]
            kwargs['street_k'] = street_k
            kwargs['street_v'] = street_v
            kwargs['street_k_pos'] = street_k_pos
            kwargs['street_k_pad'] = street_k_pad
        else:
            kwargs['street_k'] = None
            kwargs['street_v'] = None
            kwargs['street_k_pos'] = None
            kwargs['street_k_pad'] = None

        if sat_feats is not None and use_sat_cross and self.sat_pe is not None:
            B, C_t, Ht, Wt = sat_feats.shape
            sat_kpos, sat_pad = self.sat_pe(sat_feats, sat_metas)
            sat_k = sat_feats.flatten(2).transpose(1, 2)          # [B, Ht*Wt, C]
            sat_v = sat_k
            sat_k_pos = sat_kpos.flatten(2).transpose(1, 2)        # [B, Ht*Wt, C]
            sat_k_pad = sat_pad.view(B, -1)                        # [B, Ht*Wt]
            kwargs['sat_k'] = sat_k
            kwargs['sat_v'] = sat_v
            kwargs['sat_k_pos'] = sat_k_pos
            kwargs['sat_k_pad'] = sat_k_pad
        else:
            kwargs['sat_k'] = None
            kwargs['sat_v'] = None
            kwargs['sat_k_pos'] = None
            kwargs['sat_k_pad'] = None

        return kwargs


    @auto_fp16(apply_to=('mlvl_feats'))
    def forward(self, mlvl_feats, img_metas, lss_bev=None, gt_bboxes_3d=None, cam_params=None, pred_img_depth=None, bev_mask=None, **kwargs):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """

        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype = mlvl_feats[0].dtype
        bev_queries = self.bev_embedding.weight.to(dtype)
        bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
        
        if lss_bev is not None:
            lss_bev = lss_bev.flatten(2).permute(2, 0, 1)
            bev_queries = bev_queries + lss_bev
        
        if bev_mask is not None:
            bev_mask = bev_mask.reshape(bs, -1)

        bev_pos = self.positional_encoding(bs, self.bev_h, self.bev_w, bev_queries.device).to(dtype)

        if self.street_pe is not None or self.sat_pe is not None:
            kwargs = self.get_streetsat_pe(**kwargs)

        bev =  self.transformer(
                mlvl_feats,
                bev_queries,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h,
                             self.real_w / self.bev_w),
                bev_pos=bev_pos,
                img_metas=img_metas,
                cam_params=cam_params,
                gt_bboxes_3d=gt_bboxes_3d,
                pred_img_depth=pred_img_depth,
                prev_bev=None,
                bev_mask=bev_mask,
                **kwargs
            )

        bev = bev.permute(0, 2, 1).view(bs, -1, self.bev_h, self.bev_w).contiguous()


        return bev


    def _create_dummy_street_data(self, B: int, H: int, W: int) -> Tuple[torch.Tensor, List[Dict]]:
        """Create dummy street features and metas for missing streetview data."""
        device = next(self.parameters()).device
        N = self.num_cams
        
        # Create zero features with street feature dimensions
        street_feats = torch.zeros(B, N, self.embed_dims, H, W, 
                                device=device, dtype=torch.float32)
        
        # Create dummy metas that generate all-False masks (all valid positions)
        dummy_metas = []
        for b in range(B):
            orig_h, orig_w = 512, 512
            fx = fy = 512.0  # 焦距设为图像尺寸
            cx = orig_w / 2.0  # 主点在图像中心 (256)
            cy = orig_h / 2.0  # 主点在图像中心 (256)

            # 内参矩阵
            K = np.array([
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

            meta = {
                'lidar2img': [np.eye(4) for _ in range(N)],
                'pad_shape': [(orig_h, orig_w, 3) for _ in range(N)],  # 使用原始图像尺寸 512*512
                'img_shape': [(orig_h, orig_w, 3) for _ in range(N)],   # 使用原始图像尺寸 512*512
                'available': [False] * N,  # Mark as unavailable
                'streetview_intrinsics': [K.copy() for _ in range(N)],  # 使用合理的内参
                'streetview_extrinsics': [np.eye(4) for _ in range(N)],
            }
            dummy_metas.append(meta)
        
        return street_feats, dummy_metas


@HEADS.register_module()
class BackwardProjectionTRT(BaseModule):
    def __init__(self,
                 *args,
                 transformer=None,
                 positional_encoding=None,
                 pc_range=None,
                 in_channels=64,
                 out_channels=64,
                 use_zero_embedding=False,
                 bev_h=30,
                 bev_w=30,
                 
                 **kwargs):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.fp16_enabled = False
        self.pc_range = pc_range
        self.use_zero_embedding = use_zero_embedding
        self.real_w = self.pc_range[3] - self.pc_range[0]
        self.real_h = self.pc_range[4] - self.pc_range[1]
       
        self.positional_encoding = build_positional_encoding(
            positional_encoding)
        self.transformer = build_transformer(transformer)
        self.embed_dims = self.transformer.embed_dims
        self._init_layers()


    def _init_layers(self):
        self.bev_embedding = nn.Embedding(
                self.bev_h * self.bev_w, self.embed_dims)

    def init_weights(self):
        """Initialize weights of the DeformDETR head."""
        self.transformer.init_weights()

    @auto_fp16(apply_to=('mlvl_feats'))
    def forward(self, mlvl_feats, lss_bev=None, gt_bboxes_3d=None, cam_params=None, pred_img_depth=None, bev_mask=None):
        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype = mlvl_feats[0].dtype
        bev_queries = self.bev_embedding.weight.to(dtype)
        bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
        
        if lss_bev is not None:
            lss_bev = lss_bev.flatten(2).permute(2, 0, 1)
            bev_queries = bev_queries + lss_bev
        
        if bev_mask is not None:
            bev_mask = bev_mask.reshape(bs, -1)

        bev_pos = self.positional_encoding(bs, self.bev_h, self.bev_w, bev_queries.device).to(dtype)

        bev =  self.transformer(
                mlvl_feats,
                bev_queries,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h,
                             self.real_w / self.bev_w),
                bev_pos=bev_pos,
                cam_params=cam_params,
                gt_bboxes_3d=gt_bboxes_3d,
                pred_img_depth=pred_img_depth,
                prev_bev=None,
                bev_mask=bev_mask,
            )

        bev = bev.permute(0, 2, 1).view(bs, -1, self.bev_h, self.bev_w).contiguous()


        return bev