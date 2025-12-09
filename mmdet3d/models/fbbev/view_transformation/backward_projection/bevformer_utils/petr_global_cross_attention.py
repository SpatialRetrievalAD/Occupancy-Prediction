import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule
from mmcv.cnn.bricks.registry import ATTENTION
from mmcv.cnn import xavier_init


@ATTENTION.register_module()
class PetrGlobalCrossAttention(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.0,
                 batch_first=True,
                 init_cfg=None,
                 from_scratch=False,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=batch_first)
        self.proj_drop = nn.Dropout(dropout)
        self.zero_init_gate = nn.Linear(embed_dims, embed_dims)
        self.from_scratch = from_scratch
        self.init_weight()

    def init_weight(self):
        if hasattr(self.attn, 'in_proj_weight') and self.attn.in_proj_weight is not None:
            xavier_init(self.attn.in_proj_weight, distribution='uniform')
        if hasattr(self.attn, 'in_proj_bias') and self.attn.in_proj_bias is not None:
            nn.init.zeros_(self.attn.in_proj_bias)
        if hasattr(self.attn, 'out_proj'):
            xavier_init(self.attn.out_proj, distribution='uniform', bias=0.)
        if not self.from_scratch:
            nn.init.zeros_(self.zero_init_gate.weight)
            if self.zero_init_gate.bias is not None:
                nn.init.zeros_(self.zero_init_gate.bias)
        else:
            xavier_init(self.zero_init_gate, distribution='uniform', bias=0.)

    def forward(self,
                query: torch.Tensor,   # [B, Lq, C]
                key: torch.Tensor,     # [B, Lk, C]
                value: torch.Tensor,   # [B, Lk, C]
                identity: torch.Tensor = None,
                query_pos: torch.Tensor = None,
                key_pos: torch.Tensor = None,
                attn_mask: torch.Tensor = None,
                key_padding_mask: torch.Tensor = None,
                **kwargs) -> torch.Tensor:
        q = query + query_pos if query_pos is not None else query
        k = key + key_pos if key_pos is not None else key

        q = torch.nan_to_num(q)
        k = torch.nan_to_num(k)
        value = torch.nan_to_num(value)

        if key_padding_mask is not None and key_padding_mask.dim() == 2:
            if key_padding_mask.dtype is not torch.bool:
                key_padding_mask = key_padding_mask.to(torch.bool)
            all_masked = key_padding_mask.all(dim=1)  # [B]
            if all_masked.any():
                k = k.clone()
                value = value.clone()
                bidx = torch.nonzero(all_masked, as_tuple=False).squeeze(-1)
                k[bidx] = 0
                value[bidx] = 0
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_masked] = False

        out = self.attn(q, k, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)[0]
        out = torch.nan_to_num(out)
        out = self.proj_drop(out)
        out = self.zero_init_gate(out)
        if identity is None:
            identity = query
        out = out + identity
        return out


@ATTENTION.register_module()
class PetrGlobalCrossAttention_v2(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.0,
                 batch_first=True,
                 init_cfg=None,
                 from_scratch=False,
                 input_dims_kv=256,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.from_scratch = from_scratch
        
        self.q_norm = nn.LayerNorm(embed_dims)
        self.feat_norm = nn.LayerNorm(embed_dims)
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=batch_first)
        self.proj_drop = nn.Dropout(dropout)
        self.zero_init_gate = nn.Linear(embed_dims, embed_dims)

        self.kv_proj = nn.Linear(input_dims_kv, embed_dims) if input_dims_kv != embed_dims else nn.Identity()

        self.init_weight()

    def init_weight(self):
        if hasattr(self.attn, 'in_proj_weight') and self.attn.in_proj_weight is not None:
            xavier_init(self.attn.in_proj_weight, distribution='uniform')
        if hasattr(self.attn, 'in_proj_bias') and self.attn.in_proj_bias is not None:
            nn.init.zeros_(self.attn.in_proj_bias)
        if hasattr(self.attn, 'out_proj'):
            xavier_init(self.attn.out_proj, distribution='uniform', bias=0.)

        if isinstance(self.kv_proj, nn.Linear):
            xavier_init(self.kv_proj.weight, distribution='uniform')
            if self.kv_proj.bias is not None:
                nn.init.zeros_(self.kv_proj.bias)

        if not self.from_scratch:
            nn.init.zeros_(self.zero_init_gate.weight)
            if self.zero_init_gate.bias is not None:
                nn.init.zeros_(self.zero_init_gate.bias)
        else:
            xavier_init(self.zero_init_gate, distribution='uniform', bias=0.)

    def forward(self,
                query: torch.Tensor,   # [B, Lq, C]
                key: torch.Tensor,     # [B, Lk, C]
                value: torch.Tensor,   # [B, Lk, C]
                identity: torch.Tensor = None,
                query_pos: torch.Tensor = None,
                key_pos: torch.Tensor = None,
                attn_mask: torch.Tensor = None,
                key_padding_mask: torch.Tensor = None,
                **kwargs) -> torch.Tensor:
        q = query + query_pos if query_pos is not None else query
        q = self.q_norm(q)

        key = key.to(self.kv_proj.weight.dtype)

        feat = self.feat_norm(self.kv_proj(key))
        k = feat
        v = feat
        k = k + key_pos if key_pos is not None else k

        q = torch.nan_to_num(q)
        k = torch.nan_to_num(k)
        v = torch.nan_to_num(v)

        if key_padding_mask is not None and key_padding_mask.dim() == 2:
            if key_padding_mask.dtype is not torch.bool:
                key_padding_mask = key_padding_mask.to(torch.bool)
            all_masked = key_padding_mask.all(dim=1)  # [B]
            if all_masked.any():
                k = k.clone()
                v = v.clone()
                bidx = torch.nonzero(all_masked, as_tuple=False).squeeze(-1)
                k[bidx] = 0
                v[bidx] = 0
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_masked] = False

        out = self.attn(q, k, v, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)[0]
        out = torch.nan_to_num(out)
        out = self.proj_drop(out)
        out = self.zero_init_gate(out)
        
        quality = kwargs.get('streetview_quality', None)
        if quality is not None:
            # out = out * quality.detach()[:, None, None]
            out = out * quality[:, None, None]
            
            
        if identity is None:
            identity = query
        out = out + identity
        return out
