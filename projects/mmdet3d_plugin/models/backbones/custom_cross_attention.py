from typing import Optional, Dict, Any, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.registry import ATTENTION

from mmcv.cnn.bricks.transformer import build_attention, build_positional_encoding

# -----------------------------
# CustomCrossAttention
# -----------------------------
@ATTENTION.register_module()
class CustomCrossAttention(nn.Module):
    def __init__(self,
                 embed_dims,
                 use_geography,
                 bev_pe = None,
                 street_pe = None,
                 sat_pe = None,
                 street_attn = None,
                 sat_attn = None
                 ):
        super().__init__()

        # ---- Build sub-modules from registry
        self.bev_pe = build_positional_encoding(bev_pe) if bev_pe is not None else None
        self.bev_pe_type = bev_pe['type'] if bev_pe is not None else None

        self.street_pe = build_positional_encoding(street_pe) if street_pe is not None else None
        self.sat_pe = build_positional_encoding(sat_pe) if sat_pe is not None else None

        self.street_attn = build_attention(street_attn) if street_attn is not None else None
        self.sat_attn = build_attention(sat_attn) if sat_attn is not None else None

        if street_attn is None or sat_attn is None:
            self.use_geography = False
        else:
            self.use_geography = use_geography
        self.embed_dims = embed_dims


    def forward(self, x, **kwargs):
        """
        x: Tensor 或 List[Tensor]
        kwargs:
            streetview_feats, street_metas, satellite_feats, sat_metas
        """
        street_feats = kwargs.get('streetview_feats', None)
        street_metas = kwargs.get('street_metas', None)
        sat_feats = kwargs.get('satellite_feats', None)
        sat_metas = kwargs.get('sat_metas', None)
        street_quality = kwargs.get('streetview_quality', None)
        if isinstance(street_metas[0], list):
            street_metas = street_metas[0]
        if isinstance(sat_metas[0], list):
            sat_metas = sat_metas[0]


        if isinstance(x, list):
            if len(x) == 3 and self.embed_dims in (128, 256, 512):
                if self.embed_dims == 128:
                    bev_feats = x[0]
                elif self.embed_dims == 256:
                    bev_feats = x[1]
                elif self.embed_dims == 512:
                    bev_feats = x[2]
            else:
                bev_feats = x[-1]
        else:
            bev_feats = x  # 单尺度

        B, C, H, W = bev_feats.shape
        device = bev_feats.device
        dtype = bev_feats.dtype

        # Query: BEV tokens (B, Lq, C)
        bev_query = bev_feats.flatten(2).transpose(1, 2)

        # BEV 位置编码
        if self.bev_pe is not None:
            if self.bev_pe_type == 'BEVKeyPositionalEncoding':
                bev_pos = self.bev_pe(bev_feats).flatten(2).transpose(1, 2).to(dtype)
            elif self.bev_pe_type == 'CustormLearnedPositionalEncoding':
                # (B, C, H, W)
                bev_pos = self.bev_pe(B, H, W, device).to(dtype).flatten(2).transpose(1, 2)
            else:
                raise ValueError(f'Unsupported bev_pe_type: {self.bev_pe_type}')
        else:
            bev_pos = None

        bev_fused = bev_query  # 初始化

        # ---------- Street Cross-Attention ----------
        if self.use_geography:
            if street_feats is None:
                raise ValueError('street_feats is required')
                
            # (B, N, C_s, Hs, Ws)
            B_, N, C_s, Hs, Ws = street_feats.shape
            assert B_ == B, 'Batch size mismatch between BEV and street feats'

            if self.street_pe is not None:
                # 位置编码与 padding（实现由你的 StreetKeyPositionalEncoding 提供）
                street_kpos, street_pad = self.street_pe(street_feats, street_metas)  # (B, N, Cpos, Hs, Ws), (B, N, Hs*Ws_bool)
                _, _, C_pos, _, _ = street_kpos.shape
                # street_k_pos = street_kpos.view(B, N, C_pos, Hs * Ws).permute(0, 1, 3, 2).reshape(B, N * Hs * Ws, C_pos)
                street_k_pos = street_kpos.flatten(3).transpose(2, 3).reshape(B, N * Hs * Ws, C_pos)
                street_k_pad = street_pad.view(B, -1)
            else:
                street_k_pos = None
                street_k_pad = None

            # street_k = street_feats.view(B, N, C_s, Hs * Ws).permute(0, 1, 3, 2).reshape(B, N * Hs * Ws, C_s)
            street_k = street_feats.flatten(3).transpose(2, 3).reshape(B, N * Hs * Ws, C_s)
            street_v = street_k

            bev_fused = self.street_attn(
                query=bev_fused,
                key=street_k,
                value=street_v,
                query_pos=bev_pos,
                key_pos=street_k_pos,
                key_padding_mask=street_k_pad,
                save_attn_stats=True,
                attn_modality='street',
                quality=street_quality,
            )

        # ---------- Satellite Cross-Attention ----------
        if self.use_geography and (sat_feats is not None):
            # (B, C_t, Ht, Wt)
            B_t, C_t, Ht, Wt = sat_feats.shape
            assert B_t == B, 'Batch size mismatch between BEV and satellite feats'
            
            if self.sat_pe is not None:
                sat_kpos, sat_pad = self.sat_pe(sat_feats, sat_metas)  # (B, Cpos, Ht, Wt), (B, Ht*Wt_bool)
                sat_k_pos = sat_kpos.flatten(2).transpose(1, 2)   # (B, Ht*Wt, Cpos)
                sat_k_pad = sat_pad.view(B, -1)
            else:
                sat_k_pos = None
                sat_k_pad = None

            sat_k = sat_feats.flatten(2).transpose(1, 2)     # (B, Ht*Wt, C_t)
            sat_v = sat_k

            bev_fused = self.sat_attn(
                query=bev_fused,
                key=sat_k,
                value=sat_v,
                query_pos=bev_pos,
                key_pos=sat_k_pos,
                key_padding_mask=sat_k_pad,
                save_attn_stats=True,
                attn_modality='sat',
            )

        if not self.use_geography:
            return x

        bev_out = bev_fused.transpose(1, 2).reshape(B, C, H, W).contiguous()

        if isinstance(x, list):
            if len(x) == 3 and self.embed_dims in (128, 256, 512):
                if self.embed_dims == 128:
                    x[0] = bev_out
                elif self.embed_dims == 256:
                    x[1] = bev_out
                elif self.embed_dims == 512:
                    x[2] = bev_out
                return x
            else:
                x[-1] = bev_out
                return x
        else:
            return bev_out

