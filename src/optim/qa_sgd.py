"""
量子退火启发式随机梯度下降 (QA-SGD)
在反向传播中注入量子隧穿效应以跳出局部最优
"""

import torch
from torch.optim import Optimizer
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union
from dataclasses import dataclass
import math
import random


@dataclass
class QASGDConfig:
    """QA-SGD 配置"""
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 0.01
    dampening: float = 0.0
    nesterov: bool = False
    
    quantum_temperature: float = 1.0
    tunneling_strength: float = 0.1
    annealing_rate: float = 0.999
    min_temperature: float = 0.01
    
    barrier_height: float = 0.5
    fluctuation_scale: float = 0.01
    use_quantum_fluctuation: bool = True
    
    escape_threshold: float = 1e-4
    escape_probability: float = 0.1
    max_escape_attempts: int = 5


class QuantumAnnealingSGD(Optimizer):
    """
    量子退火启发式随机梯度下降优化器
    
    核心特性:
    1. 量子隧穿效应 - 帮助跳出局部最优
    2. 模拟退火 - 温度逐渐降低，收敛到全局最优
    3. 量子涨落 - 在参数空间引入随机波动
    """
    
    def __init__(
        self,
        params: Iterable,
        config: Optional[QASGDConfig] = None,
        **kwargs
    ):
        if config is None:
            config = QASGDConfig()
        
        defaults = dict(
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            dampening=config.dampening,
            nesterov=config.nesterov,
            quantum_temperature=config.quantum_temperature,
            tunneling_strength=config.tunneling_strength,
            annealing_rate=config.annealing_rate,
            min_temperature=config.min_temperature,
            barrier_height=config.barrier_height,
            fluctuation_scale=config.fluctuation_scale,
            use_quantum_fluctuation=config.use_quantum_fluctuation,
            escape_threshold=config.escape_threshold,
            escape_probability=config.escape_probability,
            max_escape_attempts=config.max_escape_attempts
        )
        
        for key in kwargs:
            if key in defaults:
                defaults[key] = kwargs[key]
        
        super().__init__(params, defaults)
        
        self.current_temperature = defaults['quantum_temperature']
        self.step_count = 0
        self.loss_history = []
        self.local_optimum_detected = False
        self.escape_attempts = 0
    
    def __setstate__(self, state: Dict[str, Any]):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)
    
    def _compute_quantum_tunneling(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        group: Dict[str, Any]
    ) -> torch.Tensor:
        """
        计算量子隧穿效应
        
        量子隧穿原理:
        - 当系统接近局部最优时，梯度会变得很小
        - 隧穿效应允许参数"穿越"能量势垒
        - 隧穿概率与温度和势垒高度相关
        """
        temperature = self.current_temperature
        tunneling_strength = group['tunneling_strength']
        barrier_height = group['barrier_height']
        
        grad_norm = grad.norm()
        
        if grad_norm < group['escape_threshold']:
            self.local_optimum_detected = True
            
            tunneling_probability = self._compute_tunneling_probability(
                temperature, barrier_height, grad_norm
            )
            
            if random.random() < tunneling_probability:
                noise_scale = tunneling_strength * temperature * (1.0 + barrier_height)
                
                noise = torch.randn_like(param) * noise_scale
                
                return noise
        
        self.local_optimum_detected = False
        return torch.zeros_like(grad)
    
    def _compute_tunneling_probability(
        self,
        temperature: float,
        barrier_height: float,
        grad_norm: torch.Tensor
    ) -> float:
        """
        计算隧穿概率
        
        使用类似量子力学中的隧穿概率公式:
        P ≈ exp(-2 * sqrt(2m(V-E)) * L / hbar)
        
        这里简化为温度相关的概率:
        P ≈ exp(-barrier_height / temperature) * (1 - exp(-grad_norm))
        """
        if isinstance(grad_norm, torch.Tensor):
            grad_norm = grad_norm.item()
        
        barrier_term = math.exp(-barrier_height / max(temperature, 1e-8))
        
        gradient_term = 1.0 - math.exp(-max(grad_norm, 1e-8))
        
        tunneling_prob = barrier_term * gradient_term
        
        return max(tunneling_prob, 0.01)
    
    def _quantum_fluctuation(
        self,
        param: torch.Tensor,
        group: Dict[str, Any]
    ) -> torch.Tensor:
        """
        量子涨落
        
        在参数空间引入随机波动，模拟量子效应
        波动幅度与温度成正比
        """
        if not group['use_quantum_fluctuation']:
            return torch.zeros_like(param)
        
        temperature = self.current_temperature
        fluctuation_scale = group['fluctuation_scale']
        
        noise_scale = fluctuation_scale * math.sqrt(temperature)
        
        noise = torch.randn_like(param) * noise_scale
        
        return noise
    
    def _anneal_temperature(self, group: Dict[str, Any]):
        """
        模拟退火 - 降低温度
        
        温度随时间降低，使得系统逐渐收敛
        高温时允许更多探索，低温时更多利用
        """
        annealing_rate = group['annealing_rate']
        min_temperature = group['min_temperature']
        
        self.current_temperature = max(
            self.current_temperature * annealing_rate,
            min_temperature
        )
    
    def _attempt_escape(
        self,
        loss_value: float,
        group: Dict[str, Any]
    ) -> bool:
        """
        尝试跳出局部最优
        
        当检测到可能陷入局部最优时，
        增加温度并引入更强的随机性
        """
        if not self.local_optimum_detected:
            return False
        
        if self.escape_attempts >= group['max_escape_attempts']:
            return False
        
        self.escape_attempts += 1
        
        temperature_boost = 2.0
        self.current_temperature = min(
            self.current_temperature * temperature_boost,
            group['quantum_temperature'] * 5
        )
        
        print(f"[QA-SGD] 检测到局部最优，尝试跳出 (尝试 {self.escape_attempts}/{group['max_escape_attempts']})")
        
        return True
    
    def step(
        self,
        closure: Optional[Callable[[], float]] = None,
        loss_value: Optional[float] = None
    ) -> Optional[float]:
        """
        执行一步优化
        
        Args:
            closure: 计算损失的闭包函数
            loss_value: 当前损失值（用于检测局部最优）
        
        Returns:
            损失值（如果提供了closure）
        """
        loss = None
        if closure is not None:
            loss = closure()
        
        if loss_value is not None:
            self.loss_history.append(loss_value)
            if len(self.loss_history) > 100:
                self.loss_history.pop(0)
        
        for group in self.param_groups:
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            lr = group['lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                d_p = p.grad.data
                
                if weight_decay != 0:
                    d_p = d_p.add(p.data, alpha=weight_decay)
                
                tunneling_noise = self._compute_quantum_tunneling(p.data, d_p, group)
                d_p = d_p + tunneling_noise
                
                fluctuation_noise = self._quantum_fluctuation(p.data, group)
                
                if momentum != 0:
                    param_state = self.state[p]
                    
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                    
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf
                
                p.data.add_(d_p, alpha=-lr)
                
                p.data.add_(fluctuation_noise)
        
        self._anneal_temperature(group)
        
        if self.local_optimum_detected and loss_value is not None:
            self._attempt_escape(loss_value, group)
        
        self.step_count += 1
        
        return loss
    
    def get_temperature(self) -> float:
        """获取当前温度"""
        return self.current_temperature
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取优化器统计信息"""
        stats = {
            'step_count': self.step_count,
            'current_temperature': self.current_temperature,
            'local_optimum_detected': self.local_optimum_detected,
            'escape_attempts': self.escape_attempts
        }
        
        if len(self.loss_history) > 0:
            recent_losses = self.loss_history[-10:]
            stats['recent_loss_mean'] = sum(recent_losses) / len(recent_losses)
            if len(self.loss_history) >= 20:
                older_losses = self.loss_history[-20:-10]
                stats['loss_trend'] = (
                    sum(recent_losses) / len(recent_losses) - 
                    sum(older_losses) / len(older_losses)
                )
        
        return stats
    
    def reset_temperature(self, group: Optional[Dict[str, Any]] = None):
        """重置温度到初始值"""
        if group is None:
            for g in self.param_groups:
                self.current_temperature = g['quantum_temperature']
                break
        else:
            self.current_temperature = group['quantum_temperature']
        
        self.escape_attempts = 0


class QuantumAdamW(Optimizer):
    """
    量子退火启发式AdamW优化器
    
    结合AdamW的自适应学习率和量子退火的全局搜索能力
    """
    
    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        quantum_temperature: float = 1.0,
        tunneling_strength: float = 0.1,
        annealing_rate: float = 0.999,
        min_temperature: float = 0.01,
        barrier_height: float = 0.5,
        fluctuation_scale: float = 0.01,
        use_quantum_fluctuation: bool = True,
        escape_threshold: float = 1e-4
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            quantum_temperature=quantum_temperature,
            tunneling_strength=tunneling_strength,
            annealing_rate=annealing_rate,
            min_temperature=min_temperature,
            barrier_height=barrier_height,
            fluctuation_scale=fluctuation_scale,
            use_quantum_fluctuation=use_quantum_fluctuation,
            escape_threshold=escape_threshold
        )
        
        super().__init__(params, defaults)
        
        self.current_temperature = quantum_temperature
        self.step_count = 0
        self.loss_history = []
    
    def __setstate__(self, state: Dict[str, Any]):
        super().__setstate__(state)
    
    def _compute_tunneling_noise(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        group: Dict[str, Any]
    ) -> torch.Tensor:
        """计算隧穿噪声"""
        temperature = self.current_temperature
        tunneling_strength = group['tunneling_strength']
        barrier_height = group['barrier_height']
        
        grad_norm = grad.norm()
        
        if grad_norm < group['escape_threshold']:
            tunneling_prob = math.exp(-barrier_height / max(temperature, 1e-8))
            
            if random.random() < tunneling_prob:
                noise_scale = tunneling_strength * temperature
                return torch.randn_like(param) * noise_scale
        
        return torch.zeros_like(grad)
    
    def _quantum_fluctuation(
        self,
        param: torch.Tensor,
        group: Dict[str, Any]
    ) -> torch.Tensor:
        """量子涨落"""
        if not group['use_quantum_fluctuation']:
            return torch.zeros_like(param)
        
        temperature = self.current_temperature
        fluctuation_scale = group['fluctuation_scale']
        
        noise_scale = fluctuation_scale * math.sqrt(temperature)
        return torch.randn_like(param) * noise_scale
    
    def _anneal(self, group: Dict[str, Any]):
        """模拟退火"""
        self.current_temperature = max(
            self.current_temperature * group['annealing_rate'],
            group['min_temperature']
        )
    
    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], float]] = None,
        loss_value: Optional[float] = None
    ) -> Optional[float]:
        """执行一步优化"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        if loss_value is not None:
            self.loss_history.append(loss_value)
            if len(self.loss_history) > 100:
                self.loss_history.pop(0)
        
        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []
            state_steps = []
            
            beta1, beta2 = group['betas']
            
            for p in group['params']:
                if p.grad is not None:
                    params_with_grad.append(p)
                    
                    if p.grad.is_sparse:
                        raise RuntimeError('QuantumAdamW does not support sparse gradients')
                    
                    grads.append(p.grad)
                    
                    state = self.state[p]
                    
                    if len(state) == 0:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    
                    exp_avgs.append(state['exp_avg'])
                    exp_avg_sqs.append(state['exp_avg_sq'])
                    
                    state['step'] += 1
                    state_steps.append(state['step'])
            
            if not params_with_grad:
                continue
            
            lr = group['lr']
            weight_decay = group['weight_decay']
            eps = group['eps']
            
            for i, param in enumerate(params_with_grad):
                grad = grads[i]
                exp_avg = exp_avgs[i]
                exp_avg_sq = exp_avg_sqs[i]
                step_t = state_steps[i]
                
                if weight_decay != 0:
                    param.mul_(1 - lr * weight_decay)
                
                tunneling_noise = self._compute_tunneling_noise(param, grad, group)
                grad = grad + tunneling_noise
                
                exp_avg.lerp_(grad, weight=1 - beta1)
                exp_avg_sq.lerp_(grad * grad, weight=1 - beta2)
                
                bias_correction1 = 1 - beta1 ** step_t
                bias_correction2 = 1 - beta2 ** step_t
                
                step_size = lr * (bias_correction2 ** 0.5) / bias_correction1
                
                denom = exp_avg_sq.sqrt().add_(eps)
                
                param.addcdiv_(exp_avg, denom, value=-step_size)
                
                fluctuation_noise = self._quantum_fluctuation(param, group)
                param.add_(fluctuation_noise)
            
            self._anneal(group)
        
        self.step_count += 1
        
        return loss
    
    def get_temperature(self) -> float:
        """获取当前温度"""
        return self.current_temperature
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            'step_count': self.step_count,
            'current_temperature': self.current_temperature
        }
        
        if len(self.loss_history) > 0:
            stats['recent_loss'] = self.loss_history[-1]
        
        return stats
