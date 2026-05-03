"""
双向反馈机制与概念互馈闭环
实现教师模型与学生模型之间的双向知识流动
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import math


@dataclass
class FeedbackOutput:
    """反馈输出"""
    student_to_teacher_feedback: Optional[torch.Tensor] = None
    teacher_to_student_knowledge: Optional[torch.Tensor] = None
    concept_distillation_loss: Optional[torch.Tensor] = None
    alignment_loss: Optional[torch.Tensor] = None
    student_features: Optional[List[torch.Tensor]] = None
    teacher_features: Optional[List[torch.Tensor]] = None


class ConceptMemoryBank(nn.Module):
    """
    概念记忆库
    存储和检索高质量概念嵌入
    支持概念互馈闭环
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        memory_size: int = 1024,
        temperature: float = 0.07
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.memory_size = memory_size
        self.temperature = temperature
        
        self.register_buffer('memory_embeddings', torch.randn(memory_size, embedding_dim))
        self.register_buffer('memory_labels', torch.zeros(memory_size, dtype=torch.long))
        self.register_buffer('memory_counts', torch.zeros(memory_size, dtype=torch.float32))
        self.register_buffer('memory_ptr', torch.tensor(0, dtype=torch.long))
        
        self._init_memory()
    
    def _init_memory(self):
        """初始化记忆库"""
        nn.init.normal_(self.memory_embeddings, std=0.02)
    
    def update_memory(
        self,
        embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None
    ):
        """
        更新记忆库
        使用动量更新策略
        """
        batch_size = embeddings.shape[0]
        
        if weights is None:
            weights = torch.ones(batch_size, device=embeddings.device)
        
        ptr = int(self.memory_ptr)
        if ptr + batch_size > self.memory_size:
            remaining = self.memory_size - ptr
            self.memory_embeddings[ptr:] = embeddings[:remaining]
            self.memory_counts[ptr:] = weights[:remaining]
            if labels is not None:
                self.memory_labels[ptr:] = labels[:remaining]
            
            ptr = 0
            embeddings = embeddings[remaining:]
            weights = weights[remaining:]
            if labels is not None:
                labels = labels[remaining:]
            batch_size = embeddings.shape[0]
        
        if batch_size > 0:
            self.memory_embeddings[ptr:ptr+batch_size] = embeddings
            self.memory_counts[ptr:ptr+batch_size] = weights
            if labels is not None:
                self.memory_labels[ptr:ptr+batch_size] = labels
        
        self.memory_ptr[0] = (ptr + batch_size) % self.memory_size
    
    def retrieve(
        self,
        query_embeddings: torch.Tensor,
        top_k: int = 5,
        return_similarities: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        从记忆库检索相似概念
        """
        batch_size = query_embeddings.shape[0]
        
        similarities = torch.matmul(
            query_embeddings,
            self.memory_embeddings.transpose(0, 1)
        ) / math.sqrt(self.embedding_dim)
        
        top_similarities, top_indices = similarities.topk(top_k, dim=-1)
        
        retrieved_embeddings = self.memory_embeddings[top_indices]
        
        if return_similarities:
            return retrieved_embeddings, top_similarities
        
        return retrieved_embeddings
    
    def get_memory_statistics(self) -> Dict[str, float]:
        """获取记忆库统计信息"""
        return {
            'memory_utilization': float((self.memory_counts > 0).float().mean()),
            'avg_memory_count': float(self.memory_counts.mean()),
            'memory_ptr_position': int(self.memory_ptr)
        }


class FeatureAlignmentLoss(nn.Module):
    """
    特征对齐损失
    用于对齐教师模型和学生模型的中间特征
    """
    
    def __init__(
        self,
        loss_type: str = "mse",
        use_attention: bool = True,
        temperature: float = 0.1
    ):
        super().__init__()
        
        self.loss_type = loss_type
        self.use_attention = use_attention
        self.temperature = temperature
        
        if loss_type == "mse":
            self.loss_fn = F.mse_loss
        elif loss_type == "l1":
            self.loss_fn = F.l1_loss
        elif loss_type == "cosine":
            self.loss_fn = lambda x, y: 1 - F.cosine_similarity(x, y, dim=-1).mean()
        else:
            self.loss_fn = F.mse_loss
    
    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
        weights: Optional[List[float]] = None
    ) -> torch.Tensor:
        """
        计算特征对齐损失
        """
        if len(student_features) != len(teacher_features):
            raise ValueError(
                f"学生特征数量 ({len(student_features)}) 与教师特征数量 ({len(teacher_features)}) 不匹配"
            )
        
        if weights is None:
            weights = [1.0] * len(student_features)
        
        total_loss = 0.0
        for i, (s_feat, t_feat, w) in enumerate(zip(student_features, teacher_features, weights)):
            if s_feat.shape != t_feat.shape:
                s_feat = F.interpolate(
                    s_feat,
                    size=t_feat.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            
            if self.use_attention:
                s_feat_flat = s_feat.flatten(2).transpose(1, 2)
                t_feat_flat = t_feat.flatten(2).transpose(1, 2)
                
                attn_map = torch.matmul(
                    s_feat_flat, t_feat_flat.transpose(-1, -2)
                ) / math.sqrt(s_feat_flat.shape[-1])
                attn_map = torch.softmax(attn_map / self.temperature, dim=-1)
                
                s_feat_aligned = torch.matmul(attn_map, t_feat_flat)
                s_feat_aligned = s_feat_aligned.transpose(1, 2).reshape_as(s_feat)
                
                loss = self.loss_fn(s_feat_aligned, t_feat)
            else:
                loss = self.loss_fn(s_feat, t_feat)
            
            total_loss = total_loss + w * loss
        
        return total_loss / sum(weights)


class ConceptDistillationLoss(nn.Module):
    """
    概念蒸馏损失
    实现概念层面的知识蒸馏
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        temperature: float = 2.0,
        use_hard_labels: bool = False
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.use_hard_labels = use_hard_labels
    
    def forward(
        self,
        student_embeddings: torch.Tensor,
        teacher_embeddings: torch.Tensor,
        hard_labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算概念蒸馏损失
        """
        student_embeddings = F.normalize(student_embeddings, dim=-1)
        teacher_embeddings = F.normalize(teacher_embeddings, dim=-1)
        
        sim_student = torch.matmul(
            student_embeddings, student_embeddings.transpose(-1, -2)
        ) / self.temperature
        
        sim_teacher = torch.matmul(
            teacher_embeddings, teacher_embeddings.transpose(-1, -2)
        ) / self.temperature
        
        sim_teacher = torch.softmax(sim_teacher, dim=-1)
        sim_student_logprob = torch.log_softmax(sim_student, dim=-1)
        
        kd_loss = F.kl_div(
            sim_student_logprob,
            sim_teacher,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        if self.use_hard_labels and hard_labels is not None:
            hard_loss = F.cross_entropy(
                sim_student,
                hard_labels
            )
            total_loss = kd_loss + hard_loss
        else:
            total_loss = kd_loss
        
        return total_loss


class BidirectionalFeedbackMechanism(nn.Module):
    """
    双向反馈机制
    实现教师模型与学生模型之间的双向知识流动
    """
    
    def __init__(
        self,
        student_embedding_dim: int = 768,
        teacher_embedding_dim: int = 768,
        concept_distillation_weight: float = 1.0,
        student_to_teacher_weight: float = 0.1,
        teacher_to_student_weight: float = 1.0,
        use_concept_embedding: bool = True,
        concept_embedding_dim: int = 768,
        num_concept_tokens: int = 8,
        use_memory_bank: bool = True,
        memory_bank_size: int = 1024,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.concept_distillation_weight = concept_distillation_weight
        self.student_to_teacher_weight = student_to_teacher_weight
        self.teacher_to_student_weight = teacher_to_student_weight
        self.use_memory_bank = use_memory_bank
        
        self._student_to_teacher_proj = None
        self._teacher_to_student_proj = None
        if student_embedding_dim != teacher_embedding_dim:
            self._student_to_teacher_proj = nn.Linear(
                student_embedding_dim, teacher_embedding_dim
            )
            self._teacher_to_student_proj = nn.Linear(
                teacher_embedding_dim, student_embedding_dim
            )
        
        self.concept_distillation_loss = ConceptDistillationLoss(
            embedding_dim=concept_embedding_dim
        )
        
        self.feature_alignment_loss = FeatureAlignmentLoss(
            loss_type="mse",
            use_attention=True
        )
        
        if use_memory_bank:
            self.concept_memory_bank = ConceptMemoryBank(
                embedding_dim=concept_embedding_dim,
                memory_size=memory_bank_size
            )
        else:
            self.concept_memory_bank = None
        
        self.feedback_gate = nn.Sequential(
            nn.Linear(student_embedding_dim * 2, student_embedding_dim),
            nn.Sigmoid()
        )
        
        self.feedback_transform = nn.Sequential(
            nn.Linear(student_embedding_dim, student_embedding_dim * 2),
            nn.GELU(),
            nn.Linear(student_embedding_dim * 2, student_embedding_dim),
            nn.LayerNorm(student_embedding_dim)
        )
        
        self._iteration = 0
    
    def _project_embeddings(
        self,
        embeddings: torch.Tensor,
        direction: str = "student_to_teacher"
    ) -> torch.Tensor:
        """
        投影嵌入到目标空间
        """
        if direction == "student_to_teacher":
            if self._student_to_teacher_proj is not None:
                return self._student_to_teacher_proj(embeddings)
        else:
            if self._teacher_to_student_proj is not None:
                return self._teacher_to_student_proj(embeddings)
        return embeddings
    
    def compute_teacher_to_student_knowledge(
        self,
        teacher_embeddings: torch.Tensor,
        student_embeddings: torch.Tensor,
        teacher_features: Optional[List[torch.Tensor]] = None,
        student_features: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算教师到学生的知识传递
        """
        projected_teacher_emb = self._project_embeddings(
            teacher_embeddings, "teacher_to_student"
        )
        
        concept_loss = self.concept_distillation_loss(
            student_embeddings,
            projected_teacher_emb
        )
        
        alignment_loss = torch.tensor(0.0, device=teacher_embeddings.device)
        if teacher_features is not None and student_features is not None:
            alignment_loss = self.feature_alignment_loss(
                student_features,
                teacher_features
            )
        
        total_knowledge_loss = (
            self.teacher_to_student_weight * concept_loss +
            self.concept_distillation_weight * alignment_loss
        )
        
        return total_knowledge_loss, projected_teacher_emb
    
    def compute_student_to_teacher_feedback(
        self,
        student_embeddings: torch.Tensor,
        teacher_embeddings: torch.Tensor,
        student_sample: Optional[torch.Tensor] = None,
        teacher_sample: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算学生到教师的反馈
        利用学生模型的快速生成能力优化教师输出
        """
        projected_student_emb = self._project_embeddings(
            student_embeddings, "student_to_teacher"
        )
        
        feedback = self.feedback_transform(projected_student_emb)
        
        combined = torch.cat([projected_student_emb, teacher_embeddings], dim=-1)
        gate = self.feedback_gate(combined)
        
        weighted_feedback = gate * feedback
        
        sample_consistency_loss = torch.tensor(0.0, device=student_embeddings.device)
        if student_sample is not None and teacher_sample is not None:
            if student_sample.shape != teacher_sample.shape:
                teacher_sample = F.interpolate(
                    teacher_sample,
                    size=student_sample.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            sample_consistency_loss = F.mse_loss(student_sample, teacher_sample)
        
        feedback_loss = (
            self.student_to_teacher_weight * sample_consistency_loss
        )
        
        return feedback_loss, weighted_feedback
    
    def update_concept_memory(
        self,
        embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        is_teacher: bool = True
    ):
        """
        更新概念记忆库
        """
        if self.concept_memory_bank is None:
            return
        
        self.concept_memory_bank.update_memory(embeddings, labels)
    
    def retrieve_similar_concepts(
        self,
        query_embeddings: torch.Tensor,
        top_k: int = 5
    ) -> Optional[torch.Tensor]:
        """
        从记忆库检索相似概念
        """
        if self.concept_memory_bank is None:
            return None
        
        return self.concept_memory_bank.retrieve(query_embeddings, top_k=top_k)
    
    def forward(
        self,
        student_embeddings: torch.Tensor,
        teacher_embeddings: torch.Tensor,
        student_features: Optional[List[torch.Tensor]] = None,
        teacher_features: Optional[List[torch.Tensor]] = None,
        student_sample: Optional[torch.Tensor] = None,
        teacher_sample: Optional[torch.Tensor] = None,
        update_memory: bool = True,
        return_features: bool = False
    ) -> FeedbackOutput:
        """
        完整的双向反馈流程
        """
        teacher_to_student_loss, teacher_knowledge = self.compute_teacher_to_student_knowledge(
            teacher_embeddings,
            student_embeddings,
            teacher_features,
            student_features
        )
        
        student_to_teacher_loss, student_feedback = self.compute_student_to_teacher_feedback(
            student_embeddings,
            teacher_embeddings,
            student_sample,
            teacher_sample
        )
        
        if update_memory and self.concept_memory_bank is not None:
            with torch.no_grad():
                combined_embeddings = torch.cat([student_embeddings, teacher_embeddings], dim=0)
                self.update_concept_memory(combined_embeddings)
        
        self._iteration += 1
        
        return FeedbackOutput(
            student_to_teacher_feedback=student_feedback,
            teacher_to_student_knowledge=teacher_knowledge,
            concept_distillation_loss=teacher_to_student_loss,
            alignment_loss=student_to_teacher_loss,
            student_features=student_features if return_features else None,
            teacher_features=teacher_features if return_features else None
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取反馈机制统计信息"""
        stats = {
            'iteration': self._iteration,
            'concept_distillation_weight': self.concept_distillation_weight,
            'student_to_teacher_weight': self.student_to_teacher_weight,
            'teacher_to_student_weight': self.teacher_to_student_weight,
        }
        
        if self.concept_memory_bank is not None:
            stats['memory_bank'] = self.concept_memory_bank.get_memory_statistics()
        
        return stats


class ConceptFeedbackLoop(nn.Module):
    """
    概念互馈闭环
    实现个性化概念的持续学习和优化
    """
    
    def __init__(
        self,
        concept_embedding_dim: int = 768,
        num_concept_tokens: int = 8,
        feedback_frequency: int = 100,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.feedback_frequency = feedback_frequency
        self.concept_embedding_dim = concept_embedding_dim
        self.num_concept_tokens = num_concept_tokens
        
        self.concept_optimizer = None
        self._step_count = 0
        
        self.concept_refiner = nn.Sequential(
            nn.Linear(concept_embedding_dim, concept_embedding_dim * 2),
            nn.GELU(),
            nn.Linear(concept_embedding_dim * 2, concept_embedding_dim),
            nn.LayerNorm(concept_embedding_dim)
        )
        
        self.semantic_judge = nn.Sequential(
            nn.Linear(concept_embedding_dim * 2, concept_embedding_dim),
            nn.GELU(),
            nn.Linear(concept_embedding_dim, 1),
            nn.Sigmoid()
        )
    
    def refine_concept(
        self,
        concept_embedding: torch.Tensor,
        text_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        优化概念嵌入
        """
        refined = self.concept_refiner(concept_embedding)
        
        combined = torch.cat([refined, text_embedding], dim=-1)
        semantic_score = self.semantic_judge(combined)
        
        refined = refined * semantic_score + concept_embedding * (1 - semantic_score)
        
        return refined
    
    def compute_concept_feedback_loss(
        self,
        original_concept: torch.Tensor,
        refined_concept: torch.Tensor,
        text_embedding: torch.Tensor,
        generated_image_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算概念反馈损失
        """
        semantic_loss = 1 - F.cosine_similarity(
            refined_concept.mean(dim=1),
            text_embedding.mean(dim=1),
            dim=-1
        ).mean()
        
        consistency_loss = F.mse_loss(refined_concept, original_concept)
        
        total_loss = semantic_loss + 0.1 * consistency_loss
        
        if generated_image_features is not None:
            concept_flat = refined_concept.flatten(1)
            image_flat = generated_image_features.flatten(1)
            
            min_len = min(concept_flat.shape[-1], image_flat.shape[-1])
            concept_flat = concept_flat[..., :min_len]
            image_flat = image_flat[..., :min_len]
            
            image_alignment_loss = 1 - F.cosine_similarity(
                concept_flat, image_flat, dim=-1
            ).mean()
            
            total_loss = total_loss + 0.05 * image_alignment_loss
        
        return total_loss
    
    def step(
        self,
        concept_embedding: torch.Tensor,
        text_embedding: torch.Tensor,
        generated_image_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        执行一次概念互馈步骤
        """
        refined_concept = self.refine_concept(concept_embedding, text_embedding)
        
        loss = self.compute_concept_feedback_loss(
            concept_embedding,
            refined_concept,
            text_embedding,
            generated_image_features
        )
        
        self._step_count += 1
        
        return refined_concept, loss
    
    def should_trigger_feedback(self) -> bool:
        """检查是否应该触发反馈"""
        return self._step_count % self.feedback_frequency == 0 and self._step_count > 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'step_count': self._step_count,
            'feedback_frequency': self.feedback_frequency,
            'next_feedback_step': (
                (self._step_count // self.feedback_frequency + 1) * self.feedback_frequency
            )
        }
