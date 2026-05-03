"""
动态卷积核生成器
根据输入语义动态生成卷积核参数
剥离固定ResnetBlock，实现完全动态的特征处理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Callable
from dataclasses import dataclass
import math


@dataclass
class DynamicKernelConfig:
    """动态卷积核配置"""
    max_kernel_size: int = 7
    base_channels: int = 64
    max_channels: int = 1024
    context_dim: int = 768
    hidden_dim: int = 512
    num_kernel_heads: int = 4


class KernelAttention(nn.Module):
    """
    卷积核注意力机制
    根据输入特征选择最合适的卷积核参数
    """
    
    def __init__(
        self,
        feature_dim: int,
        kernel_dim: int,
        num_heads: int = 4
    ):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = kernel_dim // num_heads
        
        self.feature_proj = nn.Linear(feature_dim, kernel_dim)
        self.kernel_proj = nn.Linear(kernel_dim, kernel_dim)
        
        self.attention = nn.MultiheadAttention(
            embed_dim=kernel_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.output_proj = nn.Sequential(
            nn.Linear(kernel_dim, kernel_dim),
            nn.LayerNorm(kernel_dim)
        )
    
    def forward(
        self,
        features: torch.Tensor,
        kernel_bank: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            features: (batch_size, feature_dim) 输入特征
            kernel_bank: (num_kernels, kernel_dim) 卷积核库
        
        Returns:
            选择的卷积核参数, 注意力权重
        """
        batch_size = features.shape[0]
        num_kernels = kernel_bank.shape[0]
        
        feat_proj = self.feature_proj(features).unsqueeze(1)
        kernel_proj = self.kernel_proj(kernel_bank).unsqueeze(0).expand(batch_size, -1, -1)
        
        attn_output, attn_weights = self.attention(
            query=feat_proj,
            key=kernel_proj,
            value=kernel_proj
        )
        
        attn_output = attn_output.squeeze(1)
        selected_kernel = self.output_proj(attn_output)
        
        return selected_kernel, attn_weights


class DynamicKernelGenerator(nn.Module):
    """
    动态卷积核生成器
    根据上下文嵌入动态生成卷积核参数
    """
    
    def __init__(
        self,
        context_dim: int = 768,
        hidden_dim: int = 512,
        max_kernel_size: int = 7,
        base_channels: int = 64,
        max_channels: int = 1024,
        num_kernel_heads: int = 4
    ):
        super().__init__()
        
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.max_kernel_size = max_kernel_size
        self.base_channels = base_channels
        self.max_channels = max_channels
        self.num_kernel_heads = num_kernel_heads
        
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.kernel_size_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, max_kernel_size // 2)
        )
        
        self.channel_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, int(math.log2(max_channels // base_channels)) + 1)
        )
        
        self.kernel_weight_generator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.GELU()
        )
        
        self.kernel_bank = nn.ParameterDict({
            f'head_{i}': nn.Parameter(
                torch.randn(num_kernel_heads, max_channels, max_channels, max_kernel_size, max_kernel_size) * 0.01
            ) for i in range(num_kernel_heads)
        })
        
        self.bias_generator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, max_channels)
        )
        
        self.stride_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 3),
            nn.Softmax(dim=-1)
        )
        
        self.dilation_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 3),
            nn.Softmax(dim=-1)
        )
        
        self.groups_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 4),
            nn.Softmax(dim=-1)
        )
    
    def _gumbel_softmax_sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False
    ) -> torch.Tensor:
        """Gumbel-Softmax采样"""
        gumbels = -torch.empty_like(logits).exponential_().log()
        y_soft = F.softmax((logits + gumbels) / temperature, dim=-1)
        
        if hard:
            index = y_soft.max(-1, keepdim=True)[1]
            y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
            y = y_hard - y_soft.detach() + y_soft
            return y
        
        return y_soft
    
    def generate_kernel_params(
        self,
        context_embedding: torch.Tensor,
        temperature: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        生成卷积核参数
        
        Args:
            context_embedding: (batch_size, context_dim) 上下文嵌入
        
        Returns:
            包含所有卷积核参数的字典
        """
        batch_size = context_embedding.shape[0]
        
        context_h = self.context_encoder(
            context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding
        )
        
        kernel_size_logits = self.kernel_size_predictor(context_h)
        kernel_size_probs = self._gumbel_softmax_sample(kernel_size_logits, temperature)
        
        channel_logits = self.channel_predictor(context_h)
        channel_probs = self._gumbel_softmax_sample(channel_logits, temperature)
        
        stride_probs = self._gumbel_softmax_sample(self.stride_predictor(context_h), temperature)
        dilation_probs = self._gumbel_softmax_sample(self.dilation_predictor(context_h), temperature)
        groups_probs = self._gumbel_softmax_sample(self.groups_predictor(context_h), temperature)
        
        kernel_base = self.kernel_weight_generator(context_h)
        
        all_kernels = []
        for head_name in self.kernel_bank:
            head_kernels = self.kernel_bank[head_name]
            
            kernel_weights = torch.einsum(
                'bh, hcijkl -> bcijkl',
                kernel_base[:, :self.num_kernel_heads],
                head_kernels
            )
            all_kernels.append(kernel_weights)
        
        combined_kernels = sum(all_kernels) / len(all_kernels)
        
        biases = self.bias_generator(context_h)
        
        return {
            'kernel_weights': combined_kernels,
            'biases': biases,
            'kernel_size_probs': kernel_size_probs,
            'channel_probs': channel_probs,
            'stride_probs': stride_probs,
            'dilation_probs': dilation_probs,
            'groups_probs': groups_probs,
            'context_hidden': context_h
        }
    
    def select_kernel_size(
        self,
        kernel_size_probs: torch.Tensor,
        use_hard: bool = True
    ) -> torch.Tensor:
        """选择卷积核大小"""
        possible_sizes = [1, 3, 5, 7]
        
        if use_hard:
            indices = kernel_size_probs.argmax(dim=-1)
            sizes = torch.tensor(
                [possible_sizes[i] for i in indices.cpu().numpy()],
                device=kernel_size_probs.device
            )
        else:
            sizes = sum(
                kernel_size_probs[:, i] * possible_sizes[i]
                for i in range(len(possible_sizes))
            )
        
        return sizes
    
    def select_channels(
        self,
        channel_probs: torch.Tensor,
        use_hard: bool = True
    ) -> torch.Tensor:
        """选择通道数"""
        possible_channels = [
            self.base_channels * (2 ** i)
            for i in range(channel_probs.shape[-1])
        ]
        possible_channels = [min(c, self.max_channels) for c in possible_channels]
        
        if use_hard:
            indices = channel_probs.argmax(dim=-1)
            channels = torch.tensor(
                [possible_channels[i] for i in indices.cpu().numpy()],
                device=channel_probs.device
            )
        else:
            channels = sum(
                channel_probs[:, i] * possible_channels[i]
                for i in range(len(possible_channels))
            )
        
        return channels


class DynamicConvolution(nn.Module):
    """
    动态卷积层
    使用动态生成的卷积核进行卷积操作
    """
    
    def __init__(
        self,
        kernel_generator: DynamicKernelGenerator,
        default_in_channels: int = 64,
        default_out_channels: int = 64,
        default_kernel_size: int = 3
    ):
        super().__init__()
        
        self.kernel_generator = kernel_generator
        self.default_in_channels = default_in_channels
        self.default_out_channels = default_out_channels
        self.default_kernel_size = default_kernel_size
        
        self.norm = nn.GroupNorm(32, default_out_channels)
        self.activation = nn.SiLU()
    
    def forward(
        self,
        x: torch.Tensor,
        context_embedding: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (batch_size, channels, height, width) 输入特征图
            context_embedding: (batch_size, context_dim) 上下文嵌入
        
        Returns:
            卷积后的特征图
        """
        batch_size = x.shape[0]
        
        kernel_params = self.kernel_generator.generate_kernel_params(
            context_embedding, temperature
        )
        
        kernel_weights = kernel_params['kernel_weights']
        biases = kernel_params['biases']
        
        kernel_size_probs = kernel_params['kernel_size_probs']
        channel_probs = kernel_params['channel_probs']
        stride_probs = kernel_params['stride_probs']
        dilation_probs = kernel_params['dilation_probs']
        groups_probs = kernel_params['groups_probs']
        
        stride_idx = stride_probs.argmax(dim=-1)
        dilation_idx = dilation_probs.argmax(dim=-1)
        groups_idx = groups_probs.argmax(dim=-1)
        
        possible_strides = [1, 2, 4]
        possible_dilations = [1, 2, 4]
        possible_groups = [1, 2, 4, 8]
        
        stride = possible_strides[stride_idx[0].item()] if batch_size == 1 else 1
        dilation = possible_dilations[dilation_idx[0].item()] if batch_size == 1 else 1
        groups = possible_groups[groups_idx[0].item()] if batch_size == 1 else 1
        
        in_channels = x.shape[1]
        out_channels_idx = channel_probs.argmax(dim=-1)
        possible_channels = [
            self.kernel_generator.base_channels * (2 ** i)
            for i in range(channel_probs.shape[-1])
        ]
        out_channels = possible_channels[out_channels_idx[0].item()] if batch_size == 1 else self.default_out_channels
        
        kernel_size_idx = kernel_size_probs.argmax(dim=-1)
        possible_sizes = [1, 3, 5, 7]
        kernel_size = possible_sizes[kernel_size_idx[0].item()] if batch_size == 1 else self.default_kernel_size
        
        start_idx = (self.kernel_generator.max_kernel_size - kernel_size) // 2
        end_idx = start_idx + kernel_size
        
        selected_kernel = kernel_weights[
            :, :out_channels, :in_channels, 
            start_idx:end_idx, start_idx:end_idx
        ]
        
        selected_bias = biases[:, :out_channels]
        
        outputs = []
        for i in range(batch_size):
            out = F.conv2d(
                x[i:i+1],
                selected_kernel[i],
                bias=selected_bias[i],
                stride=stride,
                padding=(kernel_size * dilation - dilation) // 2,
                dilation=dilation,
                groups=groups
            )
            outputs.append(out)
        
        y = torch.cat(outputs, dim=0)
        
        y = self.norm(y)
        y = self.activation(y)
        
        return y


class DynamicResidualBlock(nn.Module):
    """
    动态残差块
    完全动态的残差连接，替代固定的ResnetBlock
    """
    
    def __init__(
        self,
        kernel_generator: DynamicKernelGenerator,
        channels: int = 64,
        use_attention: bool = True,
        context_dim: int = 768
    ):
        super().__init__()
        
        self.channels = channels
        self.use_attention = use_attention
        
        self.conv1 = DynamicConvolution(kernel_generator, channels, channels)
        self.conv2 = DynamicConvolution(kernel_generator, channels, channels)
        
        if use_attention:
            self.attention = DynamicAttention(
                channels=channels,
                context_dim=context_dim
            )
        
        self.shortcut_conv = DynamicConvolution(
            kernel_generator, channels, channels, default_kernel_size=1
        )
    
    def forward(
        self,
        x: torch.Tensor,
        context_embedding: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        前向传播
        """
        residual = x
        
        h = self.conv1(x, context_embedding, temperature)
        h = self.conv2(h, context_embedding, temperature)
        
        if self.use_attention:
            h = self.attention(h, context_embedding)
        
        if h.shape != residual.shape:
            residual = self.shortcut_conv(residual, context_embedding, temperature)
        
        return h + residual


class DynamicAttention(nn.Module):
    """
    动态注意力层
    根据上下文动态调整注意力头数和维度
    """
    
    def __init__(
        self,
        channels: int,
        context_dim: int = 768,
        max_heads: int = 16
    ):
        super().__init__()
        
        self.channels = channels
        self.context_dim = context_dim
        self.max_heads = max_heads
        
        self.head_predictor = nn.Sequential(
            nn.Linear(context_dim, context_dim // 2),
            nn.GELU(),
            nn.Linear(context_dim // 2, max_heads),
            nn.Softmax(dim=-1)
        )
        
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        
        self.out_proj = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
    
    def forward(
        self,
        x: torch.Tensor,
        context_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        """
        batch_size, channels, height, width = x.shape
        seq_len = height * width
        
        x_flat = x.permute(0, 2, 3, 1).reshape(batch_size, seq_len, channels)
        
        context_h = context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding
        head_probs = self.head_predictor(context_h)
        
        num_heads = head_probs.argmax(dim=-1).item() + 1 if batch_size == 1 else 8
        num_heads = min(num_heads, self.max_heads)
        head_dim = channels // num_heads
        
        Q = self.q_proj(x_flat).reshape(batch_size, seq_len, num_heads, head_dim).permute(0, 2, 1, 3)
        K = self.k_proj(x_flat).reshape(batch_size, seq_len, num_heads, head_dim).permute(0, 2, 1, 3)
        V = self.v_proj(x_flat).reshape(batch_size, seq_len, num_heads, head_dim).permute(0, 2, 1, 3)
        
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / (head_dim ** 0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)
        
        out = torch.matmul(attn_probs, V)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, channels)
        
        out = self.out_proj(out)
        out = self.norm(out + x_flat)
        
        out = out.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
        
        return out
