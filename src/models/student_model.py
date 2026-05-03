"""
单步扩散学生模型
支持毫秒级单步推理的极速图像生成核心
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple
from dataclasses import dataclass


@dataclass
class StudentModelOutput:
    """学生模型输出"""
    sample: torch.Tensor
    noise_pred: Optional[torch.Tensor] = None
    latent: Optional[torch.Tensor] = None
    hidden_states: Optional[List[torch.Tensor]] = None


class TimestepEmbedding(nn.Module):
    """
    时间步嵌入
    单步扩散使用简化的时间嵌入
    """
    
    def __init__(
        self,
        time_embed_dim: int = 256,
        max_period: float = 10000
    ):
        super().__init__()
        
        self.time_embed_dim = time_embed_dim
        self.max_period = max_period
        
        half = time_embed_dim // 2
        self.register_buffer(
            'freqs',
            torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        )
        
        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, time_embed_dim)
        )
    
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        timesteps: 形状 (batch_size,) 或 (batch_size, 1)
        """
        if timesteps.dim() == 1:
            timesteps = timesteps.unsqueeze(-1)
        
        args = timesteps.to(self.freqs.dtype)
        embedding = torch.cat([
            torch.sin(args @ self.freqs.unsqueeze(0)),
            torch.cos(args @ self.freqs.unsqueeze(0))
        ], dim=-1)
        
        return self.time_embed(embedding)


class ResnetBlock2D(nn.Module):
    """
    2D残差块
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int = 256,
        dropout: float = 0.0,
        groups: int = 32
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.time_emb_proj = nn.Linear(temb_channels, out_channels)
        
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
        
        self.activation = nn.SiLU()
    
    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        residual = x
        
        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)
        
        temb = self.activation(temb)
        temb = self.time_emb_proj(temb)[:, :, None, None]
        h = h + temb
        
        h = self.norm2(h)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.shortcut(residual)


class CrossAttention(nn.Module):
    """
    交叉注意力
    支持文本上下文嵌入
    """
    
    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0
    ):
        super().__init__()
        
        inner_dim = dim_head * heads
        context_dim = context_dim if context_dim is not None else query_dim
        
        self.scale = dim_head ** -0.5
        self.heads = heads
        
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """前向传播"""
        batch_size, seq_len, _ = x.shape
        
        q = self.to_q(x)
        context = context if context is not None else x
        k = self.to_k(context)
        v = self.to_v(context)
        
        q = q.reshape(batch_size, seq_len, self.heads, -1).permute(0, 2, 1, 3)
        k = k.reshape(batch_size, -1, self.heads, -1).permute(0, 2, 1, 3)
        v = v.reshape(batch_size, -1, self.heads, -1).permute(0, 2, 1, 3)
        
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        if mask is not None:
            mask = mask[:, None, None, :]
            attn = attn.masked_fill(mask == 0, -torch.finfo(attn.dtype).max)
        
        attn = attn.softmax(dim=-1)
        
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        
        return self.to_out(out)


class SpatialTransformer(nn.Module):
    """
    空间变换器
    结合自注意力和交叉注意力
    """
    
    def __init__(
        self,
        in_channels: int,
        n_heads: int,
        d_head: int,
        depth: int = 1,
        context_dim: Optional[int] = None,
        use_linear_projection: bool = False
    ):
        super().__init__()
        
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        
        self.norm = nn.GroupNorm(32, in_channels)
        
        if use_linear_projection:
            self.proj_in = nn.Linear(in_channels, inner_dim)
        else:
            self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                inner_dim,
                n_heads,
                d_head,
                context_dim=context_dim
            ) for _ in range(depth)
        ])
        
        if use_linear_projection:
            self.proj_out = nn.Linear(inner_dim, in_channels)
        else:
            self.proj_out = nn.Conv2d(inner_dim, in_channels, kernel_size=1)
        
        self.use_linear_projection = use_linear_projection
    
    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """前向传播"""
        batch_size, channels, height, width = x.shape
        
        residual = x
        
        x = self.norm(x)
        
        if self.use_linear_projection:
            x = x.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)
            x = self.proj_in(x)
        else:
            x = self.proj_in(x)
            x = x.permute(0, 2, 3, 1).reshape(batch_size, height * width, -1)
        
        for block in self.transformer_blocks:
            x = block(x, context)
        
        if self.use_linear_projection:
            x = self.proj_out(x)
            x = x.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
        else:
            x = x.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2)
            x = self.proj_out(x)
        
        return x + residual


class TransformerBlock(nn.Module):
    """
    Transformer块
    """
    
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        context_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.attn1 = CrossAttention(
            query_dim=dim,
            heads=n_heads,
            dim_head=d_head
        )
        self.norm1 = nn.LayerNorm(dim)
        
        self.attn2 = CrossAttention(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head
        )
        self.norm2 = nn.LayerNorm(dim)
        
        self.ff = FeedForward(dim)
        self.norm3 = nn.LayerNorm(dim)
    
    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """前向传播"""
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class FeedForward(nn.Module):
    """
    前馈网络
    """
    
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Downsample(nn.Module):
    """
    下采样
    """
    
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        else:
            self.pool = nn.AvgPool2d(2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_conv:
            return self.conv(x)
        return self.pool(x)


class Upsample(nn.Module):
    """
    上采样
    """
    
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        if self.use_conv:
            return self.conv(x)
        return x


class SingleStepUNet(nn.Module):
    """
    单步扩散UNet
    专为单步推理优化的极速架构
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        latent_channels: int = 4,
        time_embed_dim: int = 256,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = None,
        channel_mult: List[int] = None,
        num_heads: int = 8,
        use_spatial_transformer: bool = True,
        transformer_depth: int = 1,
        context_dim: int = 768,
        use_checkpoint: bool = True
    ):
        super().__init__()
        
        if attention_resolutions is None:
            attention_resolutions = [4, 2, 1]
        if channel_mult is None:
            channel_mult = [1, 2, 4, 4]
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.latent_channels = latent_channels
        self.time_embed_dim = time_embed_dim
        self.use_checkpoint = use_checkpoint
        
        self.time_embedding = TimestepEmbedding(time_embed_dim)
        
        self.conv_in = nn.Conv2d(in_channels, latent_channels * channel_mult[0], kernel_size=3, padding=1)
        
        self.down_blocks = nn.ModuleList()
        self.mid_block = None
        self.up_blocks = nn.ModuleList()
        
        current_channels = latent_channels * channel_mult[0]
        output_channel = current_channels
        
        for i, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResnetBlock2D(
                        in_channels=current_channels,
                        out_channels=latent_channels * mult,
                        temb_channels=time_embed_dim
                    )
                ]
                current_channels = latent_channels * mult
                
                if mult in attention_resolutions and use_spatial_transformer:
                    layers.append(
                        SpatialTransformer(
                            in_channels=current_channels,
                            n_heads=num_heads,
                            d_head=current_channels // num_heads,
                            depth=transformer_depth,
                            context_dim=context_dim
                        )
                    )
                
                self.down_blocks.append(nn.ModuleList(layers))
            
            if i != len(channel_mult) - 1:
                self.down_blocks.append(
                    nn.ModuleList([Downsample(current_channels)])
                )
                output_channel = current_channels
        
        mid_channels = latent_channels * channel_mult[-1]
        self.mid_block = nn.ModuleList([
            ResnetBlock2D(
                in_channels=mid_channels, out_channels=mid_channels, temb_channels=time_embed_dim),
            SpatialTransformer(
                in_channels=mid_channels,
                n_heads=num_heads,
                d_head=mid_channels // num_heads,
                depth=transformer_depth,
                context_dim=context_dim
            ) if use_spatial_transformer else None,
            ResnetBlock2D(
                in_channels=mid_channels, out_channels=mid_channels, temb_channels=time_embed_dim)
        ])
        
        reversed_channel_mult = list(reversed(channel_mult))
        for i, mult in enumerate(reversed_channel_mult):
            for j in range(num_res_blocks + 1):
                prev_channels = latent_channels * (
                    reversed_channel_mult[i + 1] if i < len(reversed_channel_mult) - 1 and j == num_res_blocks 
                    else mult
                )
                
                layers = [
                    ResnetBlock2D(
                        in_channels=current_channels + prev_channels,
                        out_channels=latent_channels * mult,
                        temb_channels=time_embed_dim
                    )
                ]
                current_channels = latent_channels * mult
                
                if mult in attention_resolutions and use_spatial_transformer:
                    layers.append(
                        SpatialTransformer(
                            in_channels=current_channels,
                            n_heads=num_heads,
                            d_head=current_channels // num_heads,
                            depth=transformer_depth,
                            context_dim=context_dim
                        )
                    )
                
                self.up_blocks.append(nn.ModuleList(layers))
            
            if i != len(reversed_channel_mult) - 1:
                self.up_blocks.append(
                    nn.ModuleList([Upsample(current_channels)])
                )
        
        self.conv_norm_out = nn.GroupNorm(32, current_channels)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1)
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        return_dict: bool = True
    ) -> Union[StudentModelOutput, torch.Tensor]:
        """
        前向传播
        单步推理优化
        """
        if timesteps.dim() == 0:
            timesteps = timesteps.expand(x.shape[0])
        
        t_emb = self.time_embedding(timesteps)
        
        hs = []
        h = self.conv_in(x)
        hs.append(h)
        
        for block in self.down_blocks:
            for layer in block:
                if isinstance(layer, ResnetBlock2D):
                    h = layer(h, t_emb)
                elif isinstance(layer, SpatialTransformer):
                    h = layer(h, context)
                elif isinstance(layer, Downsample):
                    h = layer(h)
            hs.append(h)
        
        for layer in self.mid_block:
            if layer is None:
                continue
            if isinstance(layer, ResnetBlock2D):
                h = layer(h, t_emb)
            elif isinstance(layer, SpatialTransformer):
                h = layer(h, context)
        
        for block in self.up_blocks:
            for layer in block:
                if isinstance(layer, ResnetBlock2D):
                    if hs:
                    skip = hs.pop()
                    h = torch.cat([h, skip], dim=1)
                h = layer(h, t_emb)
                elif isinstance(layer, SpatialTransformer):
                    h = layer(h, context)
                elif isinstance(layer, Upsample):
                    h = layer(h)
        
        h = self.conv_norm_out(h)
        h = self.conv_act(h)
        output = self.conv_out(h)
        
        if return_dict:
            return StudentModelOutput(
                sample=output,
                noise_pred=output,
                latent=x
            )
        
        return output


class SingleStepDiffusionModel(nn.Module):
    """
    单步扩散模型
    核心极速图像生成引擎
    """
    
    def __init__(
        self,
        unet: Optional[SingleStepUNet] = None,
        image_size: int = 512,
        latent_channels: int = 4,
        **kwargs
    ):
        super().__init__()
        
        self.image_size = image_size
        self.latent_channels = latent_channels
        self.latent_size = image_size // 8
        
        if unet is None:
            self.unet = SingleStepUNet(
                in_channels=latent_channels,
                out_channels=latent_channels,
                latent_channels=latent_channels,
                **kwargs
            )
        else:
            self.unet = unet
        
        self.register_buffer(
            'sigmas',
            torch.tensor([1.0, 0.0])
        )
        
        self._init_schedule()
    
    def _init_schedule(self):
        """初始化单步扩散调度"""
        self.register_buffer('sqrt_alpha_cumprod_start', torch.tensor(0.999))
        self.register_buffer('sqrt_alpha_cumprod_end', torch.tensor(0.001))
    
    def predict_noise(
        self,
        x_start: torch.Tensor,
        context: torch.Tensor,
        timestep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        预测噪声
        单步扩散直接预测噪声
        """
        if timestep is None:
            timestep = torch.ones(x_start.shape[0], device=x_start.device)
        
        return self.unet(x_start, timestep, context).noise_pred
        
        return self.unet(x_start, timestep, context).noise_pred
    
    def denoise(
        self,
        x_noisy: torch.Tensor,
        context: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        guidance_scale: float = 3.0
    ) -> torch.Tensor:
        """
        单步去噪
        极速推理的核心
        """
        if timestep is None:
            timestep = torch.ones(x_noisy.shape[0], device=x_noisy.device)
        
        noise_pred = self.unet(x_noisy, timestep, context).noise_pred
        
        if guidance_scale > 1.0:
            unconditional_context = torch.zeros_like(context)
            noise_pred_uncond = self.unet(x_noisy, timestep, unconditional_context).noise_pred
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred - noise_pred_uncond)
        
        alpha_cumprod = self.sqrt_alpha_cumprod_start ** 2
        alpha_cumprod_prev = self.sqrt_alpha_cumprod_end ** 2
        
        alpha = alpha_cumprod / alpha_cumprod_prev
        beta = 1 - alpha
        
        pred_x0 = (x_noisy - torch.sqrt(1 - alpha_cumprod) * noise_pred) / torch.sqrt(alpha_cumprod)
        
        mean = torch.sqrt(alpha_cumprod_prev) * beta / (1 - alpha_cumprod) * pred_x0 + \
               torch.sqrt(alpha) * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod) * x_noisy
        
        return mean
    
    def sample(
        self,
        context: torch.Tensor,
        batch_size: int = 1,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True
    ) -> Union[StudentModelOutput, torch.Tensor]:
        """
        单步采样
        极速图像生成
        """
        device = context.device
        
        x = torch.randn(
            batch_size,
            self.latent_channels,
            self.latent_size,
            self.latent_size,
            device=device,
            generator=generator
        )
        
        sample = self.denoise(x, context, guidance_scale=guidance_scale)
        
        if return_dict:
            return StudentModelOutput(
                sample=sample,
                noise_pred=None,
                latent=sample
            )
        
        return sample
    
    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        return_dict: bool = True
    ) -> Union[StudentModelOutput, torch.Tensor]:
        """
        前向传播
        """
        if timesteps is None:
            timesteps = torch.ones(x.shape[0], device=x.device)
        
        return self.unet(x, timesteps, context, return_dict=return_dict)
