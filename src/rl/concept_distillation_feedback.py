"""
概念蒸馏反馈环与强化学习驱动的拓扑演化
在前向传播中实时计算教师模型与学生模型在高维潜在空间的KL散度，
并以此作为奖励信号驱动架构生成器进行拓扑演化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from typing import Optional, List, Dict, Union, Tuple, Any, Callable
from dataclasses import dataclass
from collections import deque
import math
import random


@dataclass
class ConceptDistillationConfig:
    """概念蒸馏反馈环配置"""
    latent_dim: int = 768
    hidden_dim: int = 512
    num_layers: int = 2
    
    kl_weight: float = 1.0
    reward_scale: float = 10.0
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    
    clip_epsilon: float = 0.2
    ppo_epochs: int = 4
    batch_size: int = 32
    
    memory_size: int = 10000
    update_frequency: int = 10
    
    use_kl_divergence: bool = True
    use_cosine_similarity: bool = True
    use_mse: bool = False
    
    architecture_evolution_rate: float = 0.1
    min_architecture_reward: float = 0.1


class LatentSpaceComparator(nn.Module):
    """
    高维潜在空间比较器
    计算教师模型与学生模型在潜在空间的差异
    """
    
    def __init__(
        self,
        latent_dim: int = 768,
        hidden_dim: int = 512
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        
        self.student_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.teacher_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.comparison_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1)
        )
    
    def compute_kl_divergence(
        self,
        student_latent: torch.Tensor,
        teacher_latent: torch.Tensor,
        student_log_std: Optional[torch.Tensor] = None,
        teacher_log_std: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算KL散度
        
        KL(p || q) 其中 p 是教师分布，q 是学生分布
        """
        if student_log_std is None:
            student_log_std = torch.zeros_like(student_latent)
        if teacher_log_std is None:
            teacher_log_std = torch.zeros_like(teacher_latent)
        
        student_std = torch.exp(student_log_std)
        teacher_std = torch.exp(teacher_log_std)
        
        kl = teacher_log_std - student_log_std + \
             (student_std.pow(2) + (student_latent - teacher_latent).pow(2)) / \
             (2 * teacher_std.pow(2)) - 0.5
        
        return kl.sum(dim=-1)
    
    def compute_cosine_similarity(
        self,
        student_latent: torch.Tensor,
        teacher_latent: torch.Tensor
    ) -> torch.Tensor:
        """计算余弦相似度"""
        student_norm = F.normalize(student_latent, dim=-1)
        teacher_norm = F.normalize(teacher_latent, dim=-1)
        
        return F.cosine_similarity(student_norm, teacher_norm, dim=-1)
    
    def compute_mse(
        self,
        student_latent: torch.Tensor,
        teacher_latent: torch.Tensor
    ) -> torch.Tensor:
        """计算均方误差"""
        return F.mse_loss(student_latent, teacher_latent, reduction='none').mean(dim=-1)
    
    def forward(
        self,
        student_latent: torch.Tensor,
        teacher_latent: torch.Tensor,
        student_log_std: Optional[torch.Tensor] = None,
        teacher_log_std: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Returns:
            包含各种相似度/差异度指标的字典
        """
        batch_size = student_latent.shape[0]
        
        student_proj = self.student_proj(
            student_latent.mean(dim=1) if student_latent.dim() == 3 else student_latent
        )
        teacher_proj = self.teacher_proj(
            teacher_latent.mean(dim=1) if teacher_latent.dim() == 3 else teacher_latent
        )
        
        kl_div = self.compute_kl_divergence(
            student_latent, teacher_latent, student_log_std, teacher_log_std
        )
        
        cosine_sim = self.compute_cosine_similarity(student_proj, teacher_proj)
        
        mse = self.compute_mse(student_proj, teacher_proj)
        
        combined = torch.cat([
            student_proj,
            teacher_proj,
            student_proj - teacher_proj
        ], dim=-1)
        
        similarity_score = torch.sigmoid(self.comparison_net(combined)).squeeze(-1)
        
        return {
            'kl_divergence': kl_div,
            'cosine_similarity': cosine_sim,
            'mse': mse,
            'similarity_score': similarity_score,
            'student_proj': student_proj,
            'teacher_proj': teacher_proj
        }


class ArchitectureActorCritic(nn.Module):
    """
    架构搜索的Actor-Critic网络
    使用强化学习驱动拓扑演化
    """
    
    def __init__(
        self,
        state_dim: int = 768,
        action_dim: int = 64,
        hidden_dim: int = 512,
        num_layers: int = 2
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )
        
        self.actor_layers = nn.ModuleList()
        current_dim = hidden_dim
        for _ in range(num_layers):
            self.actor_layers.append(nn.Sequential(
                nn.Linear(current_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim)
            ))
            current_dim = hidden_dim
        
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        self.critic_layers = nn.ModuleList()
        current_dim = hidden_dim
        for _ in range(num_layers):
            self.critic_layers.append(nn.Sequential(
                nn.Linear(current_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim)
            ))
            current_dim = hidden_dim
        
        self.critic_head = nn.Linear(hidden_dim, 1)
    
    def get_action_distribution(self, state: torch.Tensor) -> Normal:
        """获取动作分布"""
        state_h = self.state_encoder(state)
        
        actor_h = state_h
        for layer in self.actor_layers:
            actor_h = layer(actor_h)
        
        mean = self.actor_mean(actor_h)
        std = torch.exp(self.actor_log_std.clamp(-5, 2))
        
        return Normal(mean, std)
    
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """获取状态价值"""
        state_h = self.state_encoder(state)
        
        critic_h = state_h
        for layer in self.critic_layers:
            critic_h = layer(critic_h)
        
        value = self.critic_head(critic_h).squeeze(-1)
        return value
    
    def forward(
        self,
        state: torch.Tensor,
        action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Returns:
            action, log_prob, value
        """
        dist = self.get_action_distribution(state)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.get_value(state)
        
        return action, log_prob, value
    
    def evaluate_actions(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估动作（用于PPO更新）
        
        Returns:
            log_prob, entropy, value
        """
        dist = self.get_action_distribution(state)
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(state)
        
        return log_prob, entropy, value


class ConceptDistillationFeedbackLoop(nn.Module):
    """
    概念蒸馏反馈环
    实时计算教师模型与学生模型的差异，驱动架构演化
    """
    
    def __init__(
        self,
        config: Optional[ConceptDistillationConfig] = None,
        state_dim: int = 768,
        action_dim: int = 64
    ):
        super().__init__()
        
        self.config = config or ConceptDistillationConfig()
        
        self.latent_comparator = LatentSpaceComparator(
            latent_dim=self.config.latent_dim,
            hidden_dim=self.config.hidden_dim
        )
        
        self.actor_critic = ArchitectureActorCritic(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers
        )
        
        self.memory = deque(maxlen=self.config.memory_size)
        
        self.step_count = 0
        self.episode_rewards = []
        self.best_reward = float('-inf')
        
        self.architecture_history = []
    
    def compute_reward(
        self,
        student_latent: torch.Tensor,
        teacher_latent: torch.Tensor,
        student_log_std: Optional[torch.Tensor] = None,
        teacher_log_std: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算奖励信号
        
        奖励基于:
        1. KL散度（越小越好）
        2. 余弦相似度（越大越好）
        3. MSE（越小越好）
        
        综合奖励 = -KL_weight * KL + cosine_weight * cosine - mse_weight * MSE
        """
        comparison = self.latent_comparator(
            student_latent, teacher_latent, student_log_std, teacher_log_std
        )
        
        kl_div = comparison['kl_divergence']
        cosine_sim = comparison['cosine_similarity']
        mse = comparison['mse']
        similarity_score = comparison['similarity_score']
        
        reward = torch.zeros_like(kl_div)
        
        if self.config.use_kl_divergence:
            reward = reward - self.config.kl_weight * kl_div
        
        if self.config.use_cosine_similarity:
            reward = reward + cosine_sim
        
        if self.config.use_mse:
            reward = reward - mse
        
        reward = reward * self.config.reward_scale
        
        reward_info = {
            'reward': reward,
            'kl_divergence': kl_div,
            'cosine_similarity': cosine_sim,
            'mse': mse,
            'similarity_score': similarity_score
        }
        
        return reward, reward_info
    
    def store_transition(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        done: bool = False
    ):
        """
        存储过渡（用于强化学习）
        """
        self.memory.append({
            'state': state.detach().cpu() if state.is_cuda else state,
            'action': action.detach().cpu() if action.is_cuda else action,
            'reward': reward.detach().cpu() if reward.is_cuda else reward,
            'next_state': next_state.detach().cpu() if next_state.is_cuda else next_state,
            'log_prob': log_prob.detach().cpu() if log_prob.is_cuda else log_prob,
            'value': value.detach().cpu() if value.is_cuda else value,
            'done': done
        })
    
    def compute_gae(
        self,
        rewards: List[torch.Tensor],
        values: List[torch.Tensor],
        dones: List[bool],
        next_value: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        计算广义优势估计（GAE）
        
        GAE = sum_{l=0}^{∞} (γλ)^l δ_{t+l}
        其中 δ_t = r_t + γ V(s_{t+1}) - V(s_t)
        """
        gae = 0
        advantages = []
        returns = []
        
        rewards = rewards[::-1]
        values = values[::-1]
        dones = dones[::-1]
        
        for step, (reward, value, done) in enumerate(zip(rewards, values, dones)):
            if step == 0:
                next_val = next_value
            else:
                next_val = values[step - 1]
            
            if done:
                delta = reward - value
                gae = delta
            else:
                delta = reward + self.config.discount_factor * next_val - value
                gae = delta + self.config.discount_factor * self.config.gae_lambda * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + value)
        
        return advantages, returns
    
    def sample_batch(self) -> Dict[str, torch.Tensor]:
        """
        从记忆库中采样批次
        """
        batch_size = min(self.config.batch_size, len(self.memory))
        
        indices = random.sample(range(len(self.memory)), batch_size)
        
        batch = {
            'states': [],
            'actions': [],
            'rewards': [],
            'next_states': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
        
        for idx in indices:
            transition = self.memory[idx]
            batch['states'].append(transition['state'])
            batch['actions'].append(transition['action'])
            batch['rewards'].append(transition['reward'])
            batch['next_states'].append(transition['next_state'])
            batch['log_probs'].append(transition['log_prob'])
            batch['values'].append(transition['value'])
            batch['dones'].append(transition['done'])
        
        for key in batch:
            if key == 'dones':
                batch[key] = torch.tensor(batch[key], dtype=torch.bool)
            else:
                batch[key] = torch.stack(batch[key])
        
        return batch
    
    def update_ppo(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor
    ) -> Dict[str, float]:
        """
        PPO 更新
        """
        losses = {'policy_loss': 0.0, 'value_loss': 0.0, 'entropy': 0.0}
        
        for _ in range(self.config.ppo_epochs):
            new_log_probs, entropy, new_values = self.actor_critic.evaluate_actions(
                states, actions
            )
            
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon) * advantages
            
            policy_loss = -torch.min(surr1, surr2).mean()
            
            value_loss = F.mse_loss(new_values, returns)
            
            entropy_loss = -entropy.mean()
            
            total_loss = (
                policy_loss +
                self.config.value_coef * value_loss +
                self.config.entropy_coef * entropy_loss
            )
            
            losses['policy_loss'] += policy_loss.item()
            losses['value_loss'] += value_loss.item()
            losses['entropy'] += entropy.mean().item()
        
        for key in losses:
            losses[key] /= self.config.ppo_epochs
        
        return losses
    
    def evolve_architecture(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor
    ) -> Dict[str, Any]:
        """
        根据动作演化架构
        
        Args:
            state: 当前状态（通常是文本/概念嵌入）
            action: RL策略输出的动作
            reward: 奖励信号
        
        Returns:
            架构演化信息
        """
        if reward.mean() < self.config.min_architecture_reward:
            return {'architecture_changed': False, 'reason': 'reward_too_low'}
        
        action_np = action.detach().cpu().numpy()
        
        evolution_info = {
            'architecture_changed': True,
            'action': action_np,
            'reward': reward.mean().item(),
            'changes': []
        }
        
        self.architecture_history.append({
            'step': self.step_count,
            'action': action_np.copy(),
            'reward': reward.mean().item()
        })
        
        return evolution_info
    
    def step(
        self,
        student_latent: torch.Tensor,
        teacher_latent: torch.Tensor,
        current_state: torch.Tensor,
        student_log_std: Optional[torch.Tensor] = None,
        teacher_log_std: Optional[torch.Tensor] = None,
        store_transition: bool = True
    ) -> Dict[str, Any]:
        """
        执行一步反馈环
        
        流程:
        1. 计算学生和教师潜在空间的差异
        2. 基于差异计算奖励
        3. 使用RL策略选择架构演化动作
        4. 可选：存储过渡用于后续更新
        
        Returns:
            包含奖励、动作、架构变化等信息的字典
        """
        device = student_latent.device
        
        reward, reward_info = self.compute_reward(
            student_latent, teacher_latent, student_log_std, teacher_log_std
        )
        
        with torch.no_grad():
            action, log_prob, value = self.actor_critic(current_state)
        
        if reward.mean() > self.best_reward:
            self.best_reward = reward.mean().item()
        
        architecture_change = self.evolve_architecture(current_state, action, reward)
        
        next_state = current_state
        
        if store_transition:
            self.store_transition(
                state=current_state,
                action=action,
                reward=reward,
                next_state=next_state,
                log_prob=log_prob,
                value=value,
                done=False
            )
        
        self.step_count += 1
        
        if self.step_count % self.config.update_frequency == 0 and len(self.memory) >= self.config.batch_size:
            batch = self.sample_batch()
            self._update_from_batch(batch)
        
        return {
            'reward': reward,
            'reward_info': reward_info,
            'action': action,
            'log_prob': log_prob,
            'value': value,
            'architecture_change': architecture_change,
            'step_count': self.step_count,
            'best_reward': self.best_reward
        }
    
    def _update_from_batch(self, batch: Dict[str, torch.Tensor]):
        """从批次更新模型"""
        pass
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            'step_count': self.step_count,
            'memory_size': len(self.memory),
            'best_reward': self.best_reward,
            'architecture_history_length': len(self.architecture_history)
        }
        
        if self.episode_rewards:
            recent_rewards = self.episode_rewards[-10:]
            stats['recent_reward_mean'] = sum(recent_rewards) / len(recent_rewards)
        
        return stats
