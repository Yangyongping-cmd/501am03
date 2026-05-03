"""
动态拓扑神经图灵机 (DT-NTM) 训练脚本
基于GNN-DARTS、QA-SGD优化器、概念蒸馏反馈环的端到端训练
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from config.config import EchoDistillConfig
from models.text_encoder import SharedTextEncoder
from models.teacher_model import TeacherDiffusionModel
from dynamic_topology.neural_turing_machine import (
    DynamicTopologyNeuralTuringMachine,
    DTNTMConfig
)
from optim.qa_sgd import QuantumAnnealingSGD, QuantumAdamW, QASGDConfig
from rl.concept_distillation_feedback import ConceptDistillationConfig


class DTNTMTrainer:
    """
    动态拓扑神经图灵机训练器
    
    核心特点:
    1. 使用QA-SGD优化器（量子退火启发式）
    2. 架构搜索（DARTS风格）与模型权重分离优化
    3. 概念蒸馏反馈环驱动拓扑演化
    """
    
    def __init__(
        self,
        dtntm_config: Optional[DTNTMConfig] = None,
        base_config: Optional[EchoDistillConfig] = None,
        device: Optional[str] = None
    ):
        self.dtntm_config = dtntm_config or DTNTMConfig()
        self.base_config = base_config or EchoDistillConfig()
        
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        
        self.output_dir = Path(self.base_config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._setup_models()
        self._setup_optimizers()
        
        self.global_step = 0
        self.architecture_update_step = 0
        self.best_reward = float('-inf')
    
    def _setup_models(self):
        """设置所有模型"""
        print("=" * 50)
        print("初始化动态拓扑神经图灵机 (DT-NTM)")
        print("=" * 50)
        
        print("\n[1/5] 加载共享文本编码器...")
        self.text_encoder = SharedTextEncoder(
            model_name=self.base_config.text_encoder.model_name,
            hidden_size=self.base_config.text_encoder.hidden_size,
            max_length=self.base_config.text_encoder.max_length,
            use_lora=self.base_config.text_encoder.use_lora,
            lora_rank=self.base_config.text_encoder.lora_rank,
            lora_alpha=self.base_config.text_encoder.lora_alpha,
            use_concept_embedding=self.base_config.bidirectional_feedback.use_concept_embedding,
            concept_embedding_dim=self.base_config.bidirectional_feedback.concept_embedding_dim,
            num_concept_tokens=self.base_config.bidirectional_feedback.num_concept_tokens,
            freeze_encoder=True
        ).to(self.device)
        self.text_encoder.eval()
        
        print("\n[2/5] 初始化动态拓扑神经图灵机核心...")
        self.dtntm = DynamicTopologyNeuralTuringMachine(
            config=self.dtntm_config,
            use_concept_feedback=True
        ).to(self.device)
        
        print("\n[3/5] 加载教师模型 (用于蒸馏)...")
        self.teacher_model = TeacherDiffusionModel(
            model_name=self.base_config.teacher_model.model_name,
            num_inference_steps=self.base_config.teacher_model.num_inference_steps,
            guidance_scale=self.base_config.teacher_model.guidance_scale,
            image_size=self.base_config.teacher_model.image_size,
            freeze_unet=True,
            use_lora=False,
            device=str(self.device)
        ).to(self.device)
        self.teacher_model.eval()
        
        print("\n[4/5] 模型参数统计...")
        total_params = sum(p.numel() for p in self.dtntm.parameters())
        trainable_params = sum(p.numel() for p in self.dtntm.parameters() if p.requires_grad)
        arch_params = sum(p.numel() for p in self.dtntm.get_architecture_parameters())
        
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  架构参数: {arch_params:,}")
        
        print("\n[5/5] 配置混合精度...")
        if self.base_config.training.mixed_precision == "fp16":
            self.scaler = torch.cuda.amp.GradScaler()
            print("  启用 FP16 混合精度训练")
        else:
            self.scaler = None
        
        print("\n" + "=" * 50)
        print("DT-NTM 初始化完成!")
        print("=" * 50)
    
    def _setup_optimizers(self):
        """设置优化器"""
        print("\n设置优化器...")
        
        model_params = self.dtntm.get_model_parameters()
        arch_params = self.dtntm.get_architecture_parameters()
        
        print(f"  模型参数组数: {len(model_params)}")
        print(f"  架构参数组数: {len(arch_params)}")
        
        if self.dtntm_config.use_quantum_annealing:
            print("  使用 QA-SGD 优化器 (量子退火启发式)")
            
            qa_config = QASGDConfig(
                lr=self.base_config.training.learning_rate,
                momentum=0.9,
                weight_decay=0.01,
                quantum_temperature=self.dtntm_config.quantum_temperature,
                tunneling_strength=self.dtntm_config.tunneling_strength,
                annealing_rate=0.999,
                min_temperature=0.01,
                barrier_height=0.5
            )
            
            self.optimizer_w = QuantumAnnealingSGD(
                model_params,
                config=qa_config
            )
            
            self.optimizer_alpha = QuantumAdamW(
                arch_params,
                lr=self.base_config.training.learning_rate * 0.1,
                quantum_temperature=self.dtntm_config.quantum_temperature * 0.5
            ) if arch_params else None
            
            print(f"    量子初始温度: {qa_config.quantum_temperature}")
            print(f"    隧穿强度: {qa_config.tunneling_strength}")
        else:
            print("  使用标准 AdamW 优化器")
            
            from torch.optim import AdamW
            
            self.optimizer_w = AdamW(
                model_params,
                lr=self.base_config.training.learning_rate,
                weight_decay=0.01
            )
            
            self.optimizer_alpha = AdamW(
                arch_params,
                lr=self.base_config.training.learning_rate * 0.1,
                weight_decay=0.01
            ) if arch_params else None
        
        print("\n设置学习率调度器...")
        from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
        
        warmup_steps = self.base_config.training.warmup_steps
        max_steps = self.base_config.training.max_train_steps
        
        def lr_lambda_warmup(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        
        import math
        
        self.scheduler_w = LambdaLR(self.optimizer_w, lr_lambda=lr_lambda_warmup)
        self.scheduler_alpha = LambdaLR(self.optimizer_alpha, lr_lambda=lr_lambda_warmup) if self.optimizer_alpha else None
    
    def training_step(
        self,
        batch: Dict[str, Any],
        step_idx: int
    ) -> Dict[str, float]:
        """
        单个训练步骤
        
        DARTS风格的二阶优化:
        1. 使用训练集更新模型权重 w
        2. 使用验证集更新架构参数 α
        """
        self.optimizer_w.zero_grad()
        if self.optimizer_alpha is not None:
            self.optimizer_alpha.zero_grad()
        
        images = batch.get('images', None)
        texts = batch.get('texts', None)
        
        batch_size = images.shape[0] if images is not None else 1
        
        with torch.cuda.amp.autocast(enabled=self.scaler is not None):
            with torch.no_grad():
                if texts is not None:
                    text_output = self.text_encoder(texts=texts)
                    context_embedding = text_output.last_hidden_state
                else:
                    context_embedding = torch.randn(
                        batch_size, 77, self.dtntm_config.context_dim,
                        device=self.device
                    )
                
                if images is not None:
                    teacher_latent = self.teacher_model.encode_image(images)
                else:
                    teacher_output = self.teacher_model.sample(
                        prompt=texts if texts else ["a photo"] * batch_size,
                        output_type="latent"
                    )
                    teacher_latent = teacher_output.sample
                
                latent_shape = (
                    batch_size,
                    self.dtntm_config.latent_channels,
                    self.dtntm_config.image_size // 8,
                    self.dtntm_config.image_size // 8
                )
                student_input = torch.randn(latent_shape, device=self.device)
            
            dtntm_output = self.dtntm(
                x=student_input,
                context_embedding=context_embedding,
                teacher_latent=teacher_latent,
                return_all=True
            )
            
            student_latent = dtntm_output['output']
            
            losses = self.dtntm.compute_loss(
                student_output=student_latent,
                teacher_latent=teacher_latent,
                context_embedding=context_embedding
            )
            
            total_loss = losses['total_loss']
            
            feedback_info = dtntm_output.get('feedback_info', {})
            reward = feedback_info.get('reward')
            
            if reward is not None:
                if reward.mean() > self.best_reward:
                    self.best_reward = reward.mean().item()
                
                if self.global_step % 100 == 0 and self.global_step > 0:
                    self.dtntm.evolve_architecture(reward)
        
        loss_components = {k: float(v.item()) for k, v in losses.items()}
        
        if self.scaler is not None:
            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer_w)
            if self.optimizer_alpha is not None:
                self.scaler.step(self.optimizer_alpha)
            self.scaler.update()
        else:
            total_loss.backward()
            self.optimizer_w.step()
            if self.optimizer_alpha is not None:
                self.optimizer_alpha.step()
        
        self.scheduler_w.step()
        if self.scheduler_alpha is not None:
            self.scheduler_alpha.step()
        
        if hasattr(self.optimizer_w, 'step_count'):
            pass
        
        self.global_step += 1
        
        if self.global_step % 10 == 0:
            qa_stats = {}
            if hasattr(self.optimizer_w, 'get_statistics'):
                qa_stats = self.optimizer_w.get_statistics()
                loss_components.update({
                    'qa_temperature': qa_stats.get('current_temperature', self.dtntm_config.quantum_temperature),
                    'qa_step': qa_stats.get('step_count', 0)
                })
        
        dtntm_stats = self.dtntm.get_statistics()
        loss_components.update({
            'dtntm_step': dtntm_stats.get('step_count', 0),
            'best_reward': self.best_reward
        })
        
        return loss_components
    
    def save_checkpoint(self, path: Optional[str] = None):
        """保存检查点"""
        if path is None:
            path = str(self.output_dir / f"checkpoint-{self.global_step}")
        
        os.makedirs(path, exist_ok=True)
        
        torch.save({
            'dtntm': self.dtntm.state_dict(),
            'optimizer_w': self.optimizer_w.state_dict(),
            'optimizer_alpha': self.optimizer_alpha.state_dict() if self.optimizer_alpha else None,
            'scheduler_w': self.scheduler_w.state_dict(),
            'scheduler_alpha': self.scheduler_alpha.state_dict() if self.scheduler_alpha else None,
            'global_step': self.global_step,
            'best_reward': self.best_reward,
            'dtntm_config': self.dtntm_config.__dict__ if hasattr(self.dtntm_config, '__dict__') else None
        }, os.path.join(path, 'dtntm_model.pt'))
        
        print(f"检查点已保存到: {path}")
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.dtntm.load_state_dict(checkpoint['dtntm'])
        self.optimizer_w.load_state_dict(checkpoint['optimizer_w'])
        
        if checkpoint['optimizer_alpha'] is not None and self.optimizer_alpha is not None:
            self.optimizer_alpha.load_state_dict(checkpoint['optimizer_alpha'])
        
        self.scheduler_w.load_state_dict(checkpoint['scheduler_w'])
        
        if checkpoint['scheduler_alpha'] is not None and self.scheduler_alpha is not None:
            self.scheduler_alpha.load_state_dict(checkpoint['scheduler_alpha'])
        
        self.global_step = checkpoint['global_step']
        self.best_reward = checkpoint.get('best_reward', float('-inf'))
        
        print(f"检查点已从 {path} 加载, 从步骤 {self.global_step} 继续")
    
    def train(
        self,
        train_dataloader: Optional[DataLoader] = None,
        max_steps: Optional[int] = None
    ):
        """
        训练循环
        """
        print("\n" + "=" * 60)
        print("开始训练动态拓扑神经图灵机 (DT-NTM)")
        print(f"设备: {self.device}")
        print(f"总步数: {max_steps or self.base_config.training.max_train_steps}")
        print("=" * 60)
        
        if max_steps is None:
            max_steps = self.base_config.training.max_train_steps
        
        start_time = time.time()
        
        for step in range(self.global_step, max_steps):
            if train_dataloader is not None:
                try:
                    batch = next(iter(train_dataloader))
                except StopIteration:
                    batch = {'texts': ["a beautiful photo"] * self.base_config.training.batch_size}
            else:
                batch = {
                    'images': torch.randn(
                        self.base_config.training.batch_size, 3, 512, 512,
                        device=self.device
                    ),
                    'texts': ["a beautiful photo"] * self.base_config.training.batch_size
                }
            
            if 'images' in batch and isinstance(batch['images'], torch.Tensor):
                batch['images'] = batch['images'].to(self.device)
            
            try:
                loss_components = self.training_step(batch, step)
            except Exception as e:
                print(f"警告: 训练步骤出错: {e}")
                continue
            
            if step % self.base_config.training.logging_steps == 0:
                elapsed = time.time() - start_time
                steps_per_sec = (step - self.global_step + 1) / elapsed if elapsed > 0 else 0
                
                print(f"\n[步骤 {step}/{max_steps}]")
                for loss_name, loss_value in loss_components.items():
                    if isinstance(loss_value, float):
                        print(f"  {loss_name}: {loss_value:.6f}")
                    else:
                        print(f"  {loss_name}: {loss_value}")
                print(f"  速度: {steps_per_sec:.2f} steps/s")
                print(f"  学习率 (w): {self.scheduler_w.get_last_lr()[0]:.2e}")
                if self.scheduler_alpha is not None:
                    print(f"  学习率 (α): {self.scheduler_alpha.get_last_lr()[0]:.2e}")
            
            if step % self.base_config.training.save_steps == 0 and step > 0:
                self.save_checkpoint()
            
            if step % self.base_config.training.eval_steps == 0 and step > 0:
                print("\n执行评估...")
                eval_stats = self.evaluate()
                for k, v in eval_stats.items():
                    print(f"  {k}: {v}")
        
        self.save_checkpoint(str(self.output_dir / "final_dtntm_checkpoint"))
        
        total_time = time.time() - start_time
        print(f"\n训练完成! 总耗时: {total_time/3600:.2f} 小时")
    
    def evaluate(self, num_samples: int = 4) -> Dict[str, Any]:
        """
        快速评估
        """
        self.dtntm.eval()
        
        with torch.no_grad():
            prompts = [
                "a beautiful sunset over the ocean",
                "a portrait of a cat wearing sunglasses",
                "a futuristic cityscape at night",
                "a mountain landscape with flowers"
            ]
            
            text_output = self.text_encoder(texts=prompts[:num_samples])
            context_embedding = text_output.last_hidden_state
            
            latent_shape = (
                num_samples,
                self.dtntm_config.latent_channels,
                self.dtntm_config.image_size // 8,
                self.dtntm_config.image_size // 8
            )
            student_input = torch.randn(latent_shape, device=self.device)
            
            teacher_output = self.teacher_model.sample(
                prompt=prompts[:num_samples],
                output_type="latent"
            )
            teacher_latent = teacher_output.sample
            
            dtntm_output = self.dtntm(
                x=student_input,
                context_embedding=context_embedding,
                teacher_latent=teacher_latent,
                return_all=True
            )
            
            student_latent = dtntm_output['output']
            
            mse = F.mse_loss(student_latent, teacher_latent).item()
            
            student_flat = student_latent.flatten(1)
            teacher_flat = teacher_latent.flatten(1)
            cosine_sim = F.cosine_similarity(student_flat, teacher_flat, dim=1).mean().item()
            
            feedback_info = dtntm_output.get('feedback_info', {})
            reward = feedback_info.get('reward')
        
        self.dtntm.train()
        
        stats = {
            'eval_mse': mse,
            'eval_cosine_similarity': cosine_sim,
        }
        
        if reward is not None:
            stats['eval_reward'] = reward.mean().item()
        
        dtntm_stats = self.dtntm.get_statistics()
        stats.update({
            'dtntm_step': dtntm_stats.get('step_count', 0),
            'evolution_count': dtntm_stats.get('evolution_history_length', 0)
        })
        
        return stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="DT-NTM 训练脚本 - 动态拓扑神经图灵机")
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs_dtntm",
        help="输出目录"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="最大训练步数"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="从检查点恢复训练"
    )
    parser.add_argument(
        "--use_quantum_annealing",
        action="store_true",
        default=True,
        help="使用QA-SGD优化器"
    )
    parser.add_argument(
        "--quantum_temperature",
        type=float,
        default=1.0,
        help="量子初始温度"
    )
    parser.add_argument(
        "--tunneling_strength",
        type=float,
        default=0.1,
        help="隧穿强度"
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("  动态拓扑神经图灵机 (Dynamic Topology Neural Turing Machine)")
    print("=" * 70)
    print("\n核心特性:")
    print("  ✓ 剥离固定的ResnetBlock与硬编码时间步")
    print("  ✓ 基于GNN的可微分架构搜索 (DARTS)")
    print("  ✓ 动态生成卷积核参数")
    print("  ✓ 量子退火启发式SGD优化器 (QA-SGD)")
    print("  ✓ 概念蒸馏反馈环")
    print("  ✓ 强化学习驱动的拓扑演化")
    print("\n" + "=" * 70)
    
    dtntm_config = DTNTMConfig(
        use_quantum_annealing=args.use_quantum_annealing,
        quantum_temperature=args.quantum_temperature,
        tunneling_strength=args.tunneling_strength
    )
    
    base_config = EchoDistillConfig()
    base_config.output_dir = args.output_dir
    
    trainer = DTNTMTrainer(
        dtntm_config=dtntm_config,
        base_config=base_config
    )
    
    if args.resume_from_checkpoint:
        trainer.load_checkpoint(args.resume_from_checkpoint)
    
    trainer.train(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
