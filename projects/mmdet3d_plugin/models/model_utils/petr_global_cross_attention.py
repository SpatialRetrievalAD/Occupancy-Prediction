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
                 norm_q=True,
                 input_dims_kv=256,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.from_scratch = from_scratch
        self.norm_q = norm_q
        
        self.q_norm = nn.LayerNorm(embed_dims) if norm_q else None
        self.feat_norm = nn.LayerNorm(embed_dims)
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=batch_first)
        self.proj_drop = nn.Dropout(dropout)
        self.zero_init_gate = nn.Linear(embed_dims, embed_dims)

        self.proj_kv = nn.Linear(input_dims_kv, embed_dims) if input_dims_kv != embed_dims else nn.Identity()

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

        if isinstance(self.proj_kv, nn.Linear):
            xavier_init(self.proj_kv.weight, distribution='uniform')
            if self.proj_kv.bias is not None:
                nn.init.zeros_(self.proj_kv.bias)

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
        if self.norm_q:
            q = self.q_norm(q)
        feat = self.feat_norm(self.proj_kv(key))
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

        # 检查是否需要保存attention统计量
        save_attn_stats = kwargs.get('save_attn_stats', False)
        need_weights = save_attn_stats
        
        attn_output = self.attn(q, k, v, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=need_weights)
        out = attn_output[0]
        
        # 如果需要保存统计量，计算并存储
        if save_attn_stats and len(attn_output) > 1:
            attn_weights = attn_output[1]  # [B, Lq, Lk] or [B, num_heads, Lq, Lk]
            
            with torch.no_grad():
                # 如果是多头attention，平均所有头
                if attn_weights.dim() == 4:
                    attn_weights = attn_weights.mean(dim=1)  # [B, Lq, Lk]
                
                # 计算统计量（在Lk维度上）
                B, Lq, Lk = attn_weights.shape
                
                # s_peak: 最大attention权重
                s_peak, _ = attn_weights.max(dim=-1)  # [B, Lq]
                
                # s_margin: 最大和次大的差值
                topk_values, _ = attn_weights.topk(k=min(2, Lk), dim=-1)  # [B, Lq, 2]
                if topk_values.shape[-1] >= 2:
                    s_margin = topk_values[..., 0] - topk_values[..., 1]  # [B, Lq]
                else:
                    s_margin = topk_values[..., 0]  # [B, Lq]
                
                # s_entropy: -sum(a * log(a))
                # 添加小的epsilon避免log(0)
                eps = 1e-10
                attn_weights_safe = attn_weights + eps
                s_entropy = -(attn_weights * torch.log(attn_weights_safe)).sum(dim=-1)  # [B, Lq]
                
                # ESS: 1 / sum(a^2)
                ess = 1.0 / (attn_weights ** 2).sum(dim=-1).clamp(min=eps)  # [B, Lq]
                
                # normalized版本
                normalized_entropy = s_entropy / (torch.log(torch.tensor(float(Lk), device=attn_weights.device)) + eps)
                normalized_ess = ess / float(Lk)
                
                # 存储统计量到kwargs（通过字典返回）
                stats = {
                    's_peak': s_peak.cpu(),  # [B, Lq]
                    's_margin': s_margin.cpu(),
                    's_entropy': s_entropy.cpu(),
                    'ess': ess.cpu(),
                    'normalized_entropy': normalized_entropy.cpu(),
                    'normalized_ess': normalized_ess.cpu(),
                    'attn_weights': attn_weights.cpu()  # 保存完整的attention weights用于可视化
                }
                
                # 将统计量存储到kwargs中（需要在外部访问）
                if 'attn_stats_dict' not in kwargs:
                    kwargs['attn_stats_dict'] = {}
                
                # 根据调用者标识存储（street或sat）
                modality = kwargs.get('attn_modality', 'unknown')
                kwargs['attn_stats_dict'][modality] = stats
        
        out = out.to(torch.float32)
        out = torch.nan_to_num(out)
        out = self.proj_drop(out)
        out = self.zero_init_gate(out)
        
        quality = kwargs.get('quality', None)
        if quality is not None:
            # out = out * quality.detach()[:, None, None]
            out = out * quality[:, None, None]

        if identity is None:
            identity = query
        out = out + identity
        return out


@ATTENTION.register_module()
class AdaptiveKVCrossAttention(BaseModule):
    """
    Cross attention with adaptive KV feature updating.
    
    This module extends PetrGlobalCrossAttention by adding:
    1. BottleneckAdapter: adapts frozen backbone features with residual connection (Conv2d version)
    2. Per-token LayerNorm: normalizes adapted features
    3. KV Projection: projects features to attention embedding dimension
    4. Query pre-normalization: stabilizes attention computation
    
    Args:
        embed_dims (int): Embedding dimension for attention. Default: 256
        kv_dims (int): Input KV feature dimension. Default: None (same as embed_dims)
        num_heads (int): Number of attention heads. Default: 8
        dropout (float): Dropout rate. Default: 0.0
        bottleneck_ratio (float): Bottleneck ratio for adapter. Default: 0.25
        feat_spatial_shape (tuple): (H, W) of the feature map. Required for Conv2d adapter
        batch_first (bool): Whether batch is the first dimension. Default: True
        init_cfg (dict): Initialization config. Default: None
        from_scratch (bool): Whether training from scratch. Default: False
    """
    def __init__(self,
                 embed_dims=256,
                 kv_dims=None,
                 num_heads=8,
                 dropout=0.0,
                 bottleneck_ratio=0.25,
                 feat_spatial_shape=None,  # (H, W)
                 batch_first=True,
                 init_cfg=None,
                 from_scratch=False,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.kv_dims = kv_dims if kv_dims is not None else embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.bottleneck_ratio = bottleneck_ratio
        self.from_scratch = from_scratch
        
        # 必须提供空间形状
        assert feat_spatial_shape is not None, "feat_spatial_shape (H, W) is required for Conv2d adapter"
        self.feat_h, self.feat_w = feat_spatial_shape

        # BottleneckAdapter: ResNet-style with Conv2d
        # 1×1 conv: C → C/4
        # 3×3 conv: C/4 → C/4 (spatial feature extraction)
        # 1×1 conv: C/4 → C
        bottleneck_dims = int(self.kv_dims * bottleneck_ratio)
        self.adapter_conv1 = nn.Conv2d(self.kv_dims, bottleneck_dims, 
                                       kernel_size=1, bias=False)
        self.adapter_bn1 = nn.BatchNorm2d(bottleneck_dims)
        
        self.adapter_conv2 = nn.Conv2d(bottleneck_dims, bottleneck_dims, 
                                       kernel_size=3, padding=1, bias=False)
        self.adapter_bn2 = nn.BatchNorm2d(bottleneck_dims)
        
        self.adapter_conv3 = nn.Conv2d(bottleneck_dims, self.kv_dims, 
                                       kernel_size=1, bias=False)
        self.adapter_bn3 = nn.BatchNorm2d(self.kv_dims)
        
        self.adapter_relu = nn.ReLU(inplace=True)
        
        # Per-token LayerNorm for adapted features
        self.feat_norm = nn.LayerNorm(self.kv_dims)
        
        # KV Projection: project adapted features to embed_dims
        self.k_proj = nn.Linear(self.kv_dims, embed_dims)
        self.v_proj = nn.Linear(self.kv_dims, embed_dims)
        
        # Query pre-normalization
        self.query_norm = nn.LayerNorm(embed_dims)
        
        # Multi-head attention
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=batch_first)
        self.proj_drop = nn.Dropout(dropout)
        
        # Zero-init gate for stable finetuning
        self.zero_init_gate = nn.Linear(embed_dims, embed_dims)
        self.init_weight()

    def init_weight(self):
        """Initialize weights."""
        # KV projections: xavier init
        xavier_init(self.k_proj, distribution='uniform')
        xavier_init(self.v_proj, distribution='uniform')
        
        # Adapter convs: xavier init for conv1 and conv2
        xavier_init(self.adapter_conv1, distribution='uniform')
        xavier_init(self.adapter_conv2, distribution='uniform')
        # conv3 depends on from_scratch flag (see below)
        
        # Attention weights
        if hasattr(self.attn, 'in_proj_weight') and self.attn.in_proj_weight is not None:
            xavier_init(self.attn.in_proj_weight, distribution='uniform')
        if hasattr(self.attn, 'in_proj_bias') and self.attn.in_proj_bias is not None:
            nn.init.zeros_(self.attn.in_proj_bias)
        if hasattr(self.attn, 'out_proj'):
            xavier_init(self.attn.out_proj, distribution='uniform', bias=0.)
        
        # 如果 not from scratch 就 zero init adapter输出和gate，否则正常 init
        if self.from_scratch:
            xavier_init(self.adapter_conv3, distribution='uniform')
            xavier_init(self.zero_init_gate, distribution='uniform', bias=0.)
        else:
            # Zero-init adapter_conv3 for stable initial training
            nn.init.zeros_(self.adapter_conv3.weight)
            # Zero-init gate
            nn.init.zeros_(self.zero_init_gate.weight)
            if self.zero_init_gate.bias is not None:
                nn.init.zeros_(self.zero_init_gate.bias)

    def forward(self,
                query: torch.Tensor,   # [B, Lq, embed_dims]
                key: torch.Tensor,     # [B, Lk, kv_dims]
                value: torch.Tensor,   # [B, Lk, kv_dims]
                identity: torch.Tensor = None,
                query_pos: torch.Tensor = None,
                key_pos: torch.Tensor = None,
                attn_mask: torch.Tensor = None,
                key_padding_mask: torch.Tensor = None,
                **kwargs) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            query: BEV query features [B, Lq, embed_dims]
            key: Image features from frozen backbone [B, Lk, kv_dims]
            value: Image features from frozen backbone [B, Lk, kv_dims]
            identity: Identity for residual connection
            query_pos: Positional encoding for query
            key_pos: Positional encoding for key
            attn_mask: Attention mask
            key_padding_mask: Key padding mask
            
        Returns:
            Updated query features [B, Lq, embed_dims]
        """
        B, Lk, C = key.shape
        H, W = self.feat_h, self.feat_w
        assert Lk == H * W, f"Sequence length {Lk} must equal H*W={H*W}"
        
        # 1. KV Processing: Reshape to image format
        # [B, Lk, C] -> [B, H, W, C] -> [B, C, H, W]
        feat = key.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        
        # 2. BottleneckAdapter with Conv2d (ResNet-style)
        # 1×1 conv: downsample
        out = self.adapter_relu(self.adapter_bn1(self.adapter_conv1(feat)))
        # 3×3 conv: spatial feature extraction
        out = self.adapter_relu(self.adapter_bn2(self.adapter_conv2(out)))
        # 1×1 conv: upsample
        out = self.adapter_bn3(self.adapter_conv3(out))
        # Residual connection
        feat_adapted = feat + out
        
        # 3. Reshape back to sequence format
        # [B, C, H, W] -> [B, H, W, C] -> [B, Lk, C]
        feat_adapted = feat_adapted.permute(0, 2, 3, 1).contiguous().view(B, Lk, C)
        
        # 4. Per-token LayerNorm
        feat_adapted = self.feat_norm(feat_adapted)
        
        # 5. KV Projection
        k = self.k_proj(feat_adapted)  # [B, Lk, embed_dims]
        v = self.v_proj(feat_adapted)  # [B, Lk, embed_dims]
        
        # 6. Query Processing with pre-norm
        q = query + query_pos if query_pos is not None else query
        q = self.query_norm(q)
        
        # 7. Add positional encoding to key if provided
        if key_pos is not None:
            k = k + key_pos
        
        # 8. Multi-head Attention
        out = self.attn(q, k, v, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)[0]
        out = self.proj_drop(out)
        
        # 9. Zero-init gate for stable training
        out = self.zero_init_gate(out)
        
        # 10. Residual connection
        if identity is None:
            identity = query
        out = out + identity
        
        return out
