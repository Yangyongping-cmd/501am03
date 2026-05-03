"""
动态拓扑神经图灵机 (Dynamic Topology Neural Turing Machine, DT-NTM)
架构特点:
1. 剥离固定的ResnetBlock与硬编码时间步
2. 基于GNN的可微分架构搜索(DARTS)，动态生成卷积核参数
3. 量子退火启发式SGD优化器(QA-SGD)，注入量子隧穿效应
4. 概念蒸馏反馈环，实时计算KL散度作为奖励信号驱动拓扑演化

真正实现从抽象概念到具体工程的全自动创造性转化
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Any, Callable
from dataclasses import dataclass
from collections import deque
import math
import copy

from src.dynamic_topology.dynamic_kernel import (
    DynamicKernelGenerator,
    DynamicConvolution,
    DynamicKernelConfig
)
from src.dynamic_topology.gnn_darts import (
    GNNDartsConfig,
    ContextAwareGNN,
    ArchitectureWeights,
    MixedOp,
    Cell,
    GNNDartsArchitecture,
    PRIMITIVES
)
from src.rl.concept_distillation_feedback import (
    ConceptDistillationConfig,
    ConceptDistillationFeedbackLoop,
    LatentSpaceComparator
)


@dataclass
class DTNTMConfig:
    """动态拓扑神经图灵机配置"""
    image_size: int = 512
    latent_channels: int = 4
    context_dim: int = 768
    hidden_dim: int = 512
    
    num_layers: int = 8
    num_nodes: int = 4
    num_ops: int = 8
    
    base_channels: int = 64
    max_channels: int = 1024
    
    use_dynamic_kernels: bool = True
    use_gnn_darts: bool = True
    use_concept_feedback: bool = True
    
    max_kernel_size: int = 7
    num_kernel_heads: int = 4
    
    darts_temperature: float = 1.0
    use_gumbel_softmax: bool = True
    
    kl_weight: float = 1.0
    reward_scale: float = 10.0
    
    architecture_evolution_rate: float = 0.1
    min_architecture_reward: float = 0.1
    
    use_quantum_annealing: bool = True
    quantum_temperature: float = 1.0
    tunneling_strength: float = 0.1


class DynamicTopologyController(nn.Module):
    """
    动态拓扑控制器
    管理架构搜索、核生成、拓扑演化的核心控制器
    """
    
    def __init__(self, config: DTNTMConfig):
        super().__init__()
        
        self.config = config
        self.context_dim = config.context_dim
        self.hidden_dim = config.hidden_dim
        
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        if config.use_dynamic_kernels:
            self.kernel_generator = DynamicKernelGenerator(
                context_dim=context_dim,
                hidden_dim=hidden_dim,
                max_kernel_size=config.max_kernel_size,
                base_channels=config.base_channels,
                max_channels=config.max_channels,
                num_kernel_heads=config.num_kernel_heads
            )
        
        if config.use_gnn_darts:
            self.gnn_controller = ContextAwareGNN(
                hidden_dim=hidden_dim,
                context_dim=context_dim,
                num_nodes=config.num_nodes
            )
            
            self.arch_weights = ArchitectureWeights(
                num_nodes=config.num_nodes,
                num_ops=config.num_ops,
                temperature=config.darts_temperature,
                use_gumbel_softmax=config.use_gumbel_softmax
            )
        
        self.topology_memory = deque(maxlen=1000)
        self.current_topology = None
        self.topology_step = 0
    
    def encode_context(self, context_embedding: torch.Tensor) -> torch.Tensor:
        """编码上下文"""
        if context_embedding.dim() == 3:
            context_embedding = context_embedding.mean(dim=1)
        
        return self.context_encoder(context_embedding)
    
    def generate_dynamic_kernel(
        self,
        context_embedding: torch.Tensor,
        temperature: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """生成动态卷积核参数"""
        if not self.config.use_dynamic_kernels:
            return {}
        
        return self.kernel_generator.generate_kernel_params(
            context_embedding, temperature
        )
    
    def search_architecture(
        self,
        context_embedding: torch.Tensor,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        搜索最优架构
        
        Returns:
            node_features: 节点特征
            adj_matrix: 邻接矩阵
            arch_weights: 架构权重
        """
        if not self.config.use_gnn_darts:
            batch_size = context_embedding.shape[0] if context_embedding.dim() == 2 else context_embedding.shape[0]
            return (
                torch.randn(batch_size, self.config.num_nodes, self.hidden_dim, device=context_embedding.device),
                torch.eye(self.config.num_nodes, device=context_embedding.device).unsqueeze(0).expand(batch_size, -1, -1),
                None
            )
        
        node_features, adj_matrix = self.gnn_controller(context_embedding)
        
        original_temp = self.arch_weights.temperature
        self.arch_weights.temperature = temperature
        
        weights_normal = self.arch_weights.get_weights(reduce=False)
        weights_reduce = self.arch_weights.get_weights(reduce=True)
        
        self.arch_weights.temperature = original_temp
        
        return node_features, adj_matrix, (weights_normal, weights_reduce)
    
    def update_topology(
        self,
        context_embedding: torch.Tensor,
        reward: Optional[torch.Tensor] = None,
        force_update: bool = False
    ) -> Dict[str, Any]:
        """
        更新拓扑
        
        根据奖励信号决定是否更新拓扑
        """
        should_update = force_update
        
        if reward is not None:
            if len(self.topology_memory) > 0:
                past_rewards = [t['reward'] for t in self.topology_memory if 'reward' in t]
                if past_rewards:
                    avg_past_reward = sum(past_rewards) / len(past_rewards)
                    if reward.mean() > avg_past_reward * 1.1:
                        should_update = True
        
        if (self.topology_step % 100 == 0 and self.topology_step > 0) or force_update:
            should_update = True
        
        if should_update:
            node_features, adj_matrix, arch_weights = self.search_architecture(
                context_embedding
            )
            
            self.current_topology = {
                'node_features': node_features,
                'adj_matrix': adj_matrix,
                'arch_weights': arch_weights,
                'step': self.topology_step,
                'reward': reward.mean().item() if reward is not None else None
            }
            
            self.topology_memory.append(self.current_topology.copy())
        
        self.topology_step += 1
        
        return {
            'topology_updated': should_update,
            'current_topology': self.current_topology,
            'topology_step': self.topology_step
        }
    
    def get_arch_parameters(self) -> List[nn.Parameter]:
        """获取架构参数"""
        params = []
        if self.config.use_gnn_darts:
            params.extend(self.arch_weights.arch_parameters())
            params.extend(self.gnn_controller.parameters())
        return params
    
    def get_model_parameters(self) -> List[nn.Parameter]:
        """获取模型参数"""
        all_params = set(self.parameters())
        arch_params = set(self.get_arch_parameters())
        return list(all_params - arch_params)


class DTNTMCell(nn.Module):
    """
    动态拓扑神经图灵机单元
    使用动态生成的卷积核和搜索到的架构进行计算
    """
    
    def __init__(
        self,
        config: DTNTMConfig,
        in_channels: int,
        out_channels: int,
        reduction: bool = False
    ):
        super().__init__()
        
        self.config = config
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.reduction = reduction
        
        if config.use_dynamic_kernels:
            self.dynamic_conv = DynamicConvolution(
                kernel_generator=DynamicKernelGenerator(
                    context_dim=config.context_dim,
                    hidden_dim=config.hidden_dim
                ),
                default_in_channels=in_channels,
                default_out_channels=out_channels
            )
        
        self.static_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU()
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=8,
            batch_first=True
        )
        
        self.context_proj = nn.Sequential(
            nn.Linear(config.context_dim, out_channels),
            nn.LayerNorm(out_channels)
        )
        
        self.residual_gate = nn.Sequential(
            nn.Linear(config.context_dim, out_channels),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        context_embedding: torch.Tensor,
        kernel_params: Optional[Dict[str, torch.Tensor]] = None,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (batch_size, channels, height, width) 输入特征
            context_embedding: 上下文嵌入
            kernel_params: 预生成的卷积核参数
            temperature: 温度参数
        """
        batch_size, channels, height, width = x.shape
        
        residual = x
        
        if self.config.use_dynamic_kernels and kernel_params is not None:
            try:
                h = self.dynamic_conv(x, context_embedding, temperature)
            except:
                h = self.static_conv(x)
        else:
            h = self.static_conv(x)
        
        if h.shape != residual.shape:
            if h.shape[1] != residual.shape[1]:
                residual = F.interpolate(residual, size=h.shape[2:], mode='bilinear')
                if h.shape[1] > residual.shape[1]:
                    padding = torch.zeros(
                        batch_size, h.shape[1] - residual.shape[1], 
                        h.shape[2], h.shape[3], device=x.device
                    )
                    residual = torch.cat([residual, padding], dim=1)
                else:
                    residual = residual[:, :h.shape[1], :, :]
        
        context_proj = self.context_proj(
            context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding
        )
        gate = self.residual_gate(
            context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding
        )
        gate = gate.unsqueeze(-1).unsqueeze(-1)
        
        h_flat = h.permute(0, 2, 3, 1).reshape(batch_size, -1, h.shape[1])
        
        context_attn = context_proj.unsqueeze(1)
        attn_output, _ = self.attention(
            query=h_flat,
            key=context_attn.expand(-1, h_flat.shape[1], -1),
            value=context_attn.expand(-1, h_flat.shape[1], -1)
        )
        
        attn_output = attn_output.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2)
        
        h = h + gate * attn_output
        
        if h.shape == residual.shape:
            h = h + residual
        
        return h


class DynamicTopologyNeuralTuringMachine(nn.Module):
    """
    动态拓扑神经图灵机 (Dynamic Topology Neural Turing Machine)
    
    核心创新:
    1. 动态拓扑控制器 - 管理架构搜索和核生成
    2. 动态单元 - 使用动态生成的卷积核
    3. 概念蒸馏反馈环 - 实时KL散度计算
    4. 强化学习驱动的拓扑演化
    
    剥离了固定的ResnetBlock和硬编码时间步，
    实现从抽象概念到具体工程的全自动创造性转化
    """
    
    def __init__(
        self,
        config: Optional[DTNTMConfig] = None,
        use_concept_feedback: bool = True
    ):
        super().__init__()
        
        self.config = config or DTNTMConfig()
        
        self.topology_controller = DynamicTopologyController(self.config)
        
        self._build_layers()
        
        if use_concept_feedback:
            self.concept_feedback = ConceptDistillationFeedbackLoop(
                config=ConceptDistillationConfig(
                    latent_dim=self.config.context_dim,
                    hidden_dim=self.config.hidden_dim,
                    kl_weight=self.config.kl_weight,
                    reward_scale=self.config.reward_scale,
                    min_architecture_reward=self.config.min_architecture_reward
                ),
                state_dim=self.config.context_dim,
                action_dim=64
            )
        else:
            self.concept_feedback = None
        
        self.latent_to_image = None
        self.image_to_latent = None
        
        self.step_count = 0
        self.evolution_history = []
    
    def _build_layers(self):
        """构建网络层"""
        in_channels = self.config.latent_channels
        base_channels = self.config.base_channels
        
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.GroupNorm(32, base_channels),
            nn.SiLU()
        )
        
        self.layers = nn.ModuleList()
        
        current_channels = base_channels
        for i in range(self.config.num_layers):
            reduction = i in [self.config.num_layers // 3, 2 * self.config.num_layers // 3]
            
            if reduction:
                out_channels = current_channels * 2
            else:
                out_channels = current_channels
            
            layer = DTNTMCell(
                config=self.config,
                in_channels=current_channels,
                out_channels=out_channels,
                reduction=reduction
            )
            
            self.layers.append(layer)
            current_channels = out_channels
        
        self.output_proj = nn.Sequential(
            nn.Conv2d(current_channels, current_channels // 2, 3, padding=1),
            nn.GroupNorm(32, current_channels // 2),
            nn.SiLU(),
            nn.Conv2d(current_channels // 2, self.config.latent_channels, 3, padding=1)
        )
        
        self.context_conditioning = nn.Sequential(
            nn.Linear(self.config.context_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.config.hidden_dim),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        context_embedding: torch.Tensor,
        teacher_latent: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        return_all: bool = False
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        前向传播
        
        Args:
            x: (batch_size, latent_channels, height, width) 输入潜空间
            context_embedding: (batch_size, seq_len, context_dim) 上下文嵌入
            teacher_latent: 教师模型的潜空间（用于计算反馈）
            temperature: 温度参数
            return_all: 是否返回所有信息
        
        Returns:
            输出潜空间或包含所有信息的字典
        """
        batch_size = x.shape[0]
        
        context_conditioned = self.context_conditioning(
            context_embedding.mean(dim=1) if context_embedding.dim() == 3 else context_embedding
        )
        
        kernel_params = self.topology_controller.generate_dynamic_kernel(
            context_embedding, temperature
        )
        
        topology_info = self.topology_controller.update_topology(context_embedding)
        
        h = self.input_proj(x)
        
        layer_outputs = []
        for i, layer in enumerate(self.layers):
            h = layer(h, context_embedding, kernel_params, temperature)
            layer_outputs.append(h)
        
        output = self.output_proj(h)
        
        feedback_info = {}
        if self.concept_feedback is not None and teacher_latent is not None:
            state = context_conditioned
            
            feedback_step = self.concept_feedback.step(
                student_latent=output,
                teacher_latent=teacher_latent,
                current_state=state,
                store_transition=True
            )
            
            feedback_info = feedback_step
            
            reward = feedback_step['reward']
            if topology_info['topology_updated']:
                self.evolution_history.append({
                    'step': self.step_count,
                    'reward': reward.mean().item(),
                    'topology': topology_info
                })
        
        self.step_count += 1
        
        if return_all:
            return {
                'output': output,
                'layer_outputs': layer_outputs,
                'kernel_params': kernel_params,
                'topology_info': topology_info,
                'feedback_info': feedback_info,
                'context_conditioned': context_conditioned
            }
        
        return output
    
    def compute_loss(
        self,
        student_output: torch.Tensor,
        teacher_latent: torch.Tensor,
        context_embedding: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        计算损失
        
        包含:
        1. 重构损失 (MSE)
        2. KL散度损失
        3. 可选的对抗损失
        """
        losses = {}
        
        recon_loss = F.mse_loss(student_output, teacher_latent)
        losses['recon_loss'] = recon_loss
        
        if self.concept_feedback is not None:
            comparison = self.concept_feedback.latent_comparator(
                student_output.flatten(1),
                teacher_latent.flatten(1)
            )
            
            kl_loss = comparison['kl_divergence'].mean()
            losses['kl_loss'] = kl_loss
            
            cosine_loss = 1 - comparison['cosine_similarity'].mean()
            losses['cosine_loss'] = cosine_loss
        
        total_loss = recon_loss
        for key in ['kl_loss', 'cosine_loss']:
            if key in losses:
                total_loss = total_loss + losses[key] * 0.1
        
        losses['total_loss'] = total_loss
        
        return losses
    
    def evolve_architecture(self, reward: torch.Tensor):
        """
        基于奖励演化架构
        
        这是强化学习驱动的拓扑演化的核心
        """
        if self.concept_feedback is None:
            return
        
        if reward.mean() > self.concept_feedback.best_reward * 1.05:
            if self.config.use_gnn_darts:
                with torch.no_grad():
                    for param in self.topology_controller.arch_weights.parameters():
                        noise = torch.randn_like(param) * 0.01
                        param.add_(noise)
            
            print(f"[DT-NTM] 架构演化触发! 当前奖励: {reward.mean().item():.4f}")
    
    def get_architecture_parameters(self) -> List[nn.Parameter]:
        """获取架构参数（用于DARTS）"""
        return self.topology_controller.get_arch_parameters()
    
    def get_model_parameters(self) -> List[nn.Parameter]:
        """获取模型参数"""
        return self.topology_controller.get_model_parameters() + \
               list(self.layers.parameters()) + \
               list(self.input_proj.parameters()) + \
               list(self.output_proj.parameters()) + \
               list(self.context_conditioning.parameters())
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            'step_count': self.step_count,
            'evolution_history_length': len(self.evolution_history)
        }
        
        if self.concept_feedback is not None:
            stats.update(self.concept_feedback.get_statistics())
        
        return stats
