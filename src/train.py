"""
EchoDistill 训练脚本
基于双向概念蒸馏架构的极速个性化图像生成引擎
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, str(Path(__file__).parent))

from config.config import EchoDistillConfig
from models.text_encoder import SharedTextEncoder
from models.student_model import SingleStepDiffusionModel
from models.teacher_model import TeacherDiffusionModel
from training.bidirectional_feedback import BidirectionalFeedbackMechanism, ConceptFeedbackLoop
from training.adversarial_alignment import AdversarialAligner


class EMAModel:
    """
    指数移动平均模型
    """
    
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def step(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用shadow参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


def get_scheduler(
    optimizer,
    warmup_steps: int,
    max_train_steps: int,
    min_lr: float = 1e-6
):
    """
    获取学习率调度器
    带warmup的余弦退火
    """
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        
        progress = float(current_step - warmup_steps) / float(max(1, max_train_steps - warmup_steps))
        
        cosine_decay = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535)))
        min_factor = min_lr / optimizer.defaults['lr']
        
        return max(min_factor, cosine_decay + min_factor * (1 - cosine_decay))
    
    return LambdaLR(optimizer, lr_lambda)


class EchoDistillTrainer:
    """
    EchoDistill 训练器
    整合所有模块进行端到端训练
    """
    
    def __init__(self, config: EchoDistillConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._setup_models()
        self._setup_optimizers()
        self._setup_schedulers()
        
        self.global_step = 0
        
        self.ema = None
        if config.training.use_ema:
            self.ema = EMAModel(
                self.student_model,
                decay=config.training.ema_decay
            )
    
    def _setup_models(self):
        """设置所有模型"""
        print("正在初始化共享文本编码器...")
        self.text_encoder = SharedTextEncoder(
            model_name=self.config.text_encoder.model_name,
            hidden_size=self.config.text_encoder.hidden_size,
            max_length=self.config.text_encoder.max_length,
            use_lora=self.config.text_encoder.use_lora,
            lora_rank=self.config.text_encoder.lora_rank,
            lora_alpha=self.config.text_encoder.lora_alpha,
            use_concept_embedding=self.config.bidirectional_feedback.use_concept_embedding,
            concept_embedding_dim=self.config.bidirectional_feedback.concept_embedding_dim,
            num_concept_tokens=self.config.bidirectional_feedback.num_concept_tokens,
            freeze_encoder=self.config.text_encoder.freeze_encoder
        ).to(self.device)
        
        print("正在初始化学生模型...")
        self.student_model = SingleStepDiffusionModel(
            image_size=self.config.student_model.image_size,
            latent_channels=self.config.student_model.latent_channels,
            time_embed_dim=self.config.student_model.time_embed_dim,
            num_res_blocks=self.config.student_model.num_res_blocks,
            attention_resolutions=self.config.student_model.attention_resolutions,
            channel_mult=self.config.student_model.channel_mult,
            num_heads=self.config.student_model.num_heads,
            use_spatial_transformer=self.config.student_model.use_spatial_transformer,
            transformer_depth=self.config.student_model.transformer_depth,
            context_dim=self.config.student_model.context_dim,
            use_checkpoint=self.config.student_model.use_checkpoint
        ).to(self.device)
        
        print("正在初始化教师模型...")
        self.teacher_model = TeacherDiffusionModel(
            model_name=self.config.teacher_model.model_name,
            num_inference_steps=self.config.teacher_model.num_inference_steps,
            guidance_scale=self.config.teacher_model.guidance_scale,
            image_size=self.config.teacher_model.image_size,
            freeze_unet=self.config.teacher_model.freeze_unet,
            use_lora=self.config.teacher_model.use_lora,
            device=str(self.device)
        ).to(self.device)
        
        print("正在初始化双向反馈机制...")
        self.bidirectional_feedback = BidirectionalFeedbackMechanism(
            student_embedding_dim=self.config.text_encoder.hidden_size,
            teacher_embedding_dim=self.config.text_encoder.hidden_size,
            concept_distillation_weight=self.config.bidirectional_feedback.concept_distillation_weight,
            student_to_teacher_weight=self.config.bidirectional_feedback.student_to_teacher_weight,
            teacher_to_student_weight=self.config.bidirectional_feedback.teacher_to_student_weight,
            use_concept_embedding=self.config.bidirectional_feedback.use_concept_embedding,
            concept_embedding_dim=self.config.bidirectional_feedback.concept_embedding_dim,
            num_concept_tokens=self.config.bidirectional_feedback.num_concept_tokens,
            use_memory_bank=self.config.bidirectional_feedback.use_memory_bank,
            memory_bank_size=self.config.bidirectional_feedback.memory_bank_size,
            device=str(self.device)
        ).to(self.device)
        
        print("正在初始化概念互馈闭环...")
        self.concept_feedback_loop = ConceptFeedbackLoop(
            concept_embedding_dim=self.config.bidirectional_feedback.concept_embedding_dim,
            num_concept_tokens=self.config.bidirectional_feedback.num_concept_tokens,
            feedback_frequency=self.config.bidirectional_feedback.feedback_frequency,
            device=str(self.device)
        ).to(self.device)
        
        print("正在初始化对抗性对齐模块...")
        self.adversarial_aligner = AdversarialAligner(
            use_gan=self.config.adversarial.use_gan,
            gan_type=self.config.adversarial.gan_type,
            disc_model=self.config.adversarial.disc_model,
            disc_in_channels=self.config.adversarial.disc_in_channels,
            disc_num_layers=self.config.adversarial.disc_num_layers,
            disc_base_channels=self.config.adversarial.disc_base_channels,
            adv_weight=self.config.adversarial.adv_weight,
            use_feature_matching=self.config.adversarial.use_feature_matching,
            fm_weight=self.config.adversarial.fm_weight,
            device=str(self.device)
        ).to(self.device)
        
        if self.config.training.mixed_precision == "fp16":
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None
    
    def _setup_optimizers(self):
        """设置优化器"""
        student_params = list(self.student_model.parameters())
        feedback_params = list(self.bidirectional_feedback.parameters())
        concept_params = list(self.concept_feedback_loop.parameters())
        
        self.optimizer_g = AdamW(
            student_params + feedback_params + concept_params,
            lr=self.config.training.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            eps=1e-8
        )
        
        if self.adversarial_aligner.use_gan:
            disc_params = self.adversarial_aligner.get_discriminator_parameters()
            if disc_params:
                self.optimizer_d = AdamW(
                    disc_params,
                    lr=self.config.training.learning_rate * 2,
                    betas=(0.5, 0.999),
                    weight_decay=0.01
                )
            else:
                self.optimizer_d = None
        else:
            self.optimizer_d = None
    
    def _setup_schedulers(self):
        """设置学习率调度器"""
        self.scheduler_g = get_scheduler(
            self.optimizer_g,
            warmup_steps=self.config.training.warmup_steps,
            max_train_steps=self.config.training.max_train_steps,
            min_lr=self.config.training.min_learning_rate
        )
        
        if self.optimizer_d is not None:
            self.scheduler_d = get_scheduler(
                self.optimizer_d,
                warmup_steps=self.config.training.warmup_steps,
                max_train_steps=self.config.training.max_train_steps,
                min_lr=self.config.training.min_learning_rate
            )
        else:
            self.scheduler_d = None
    
    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        step_idx: int
    ) -> Dict[str, float]:
        """
        单个训练步骤
        """
        images = batch.get('images', None)
        texts = batch.get('texts', None)
        concept_names = batch.get('concept_names', None)
        
        if images is None and texts is None:
            raise ValueError("Batch must contain either 'images' or 'texts'")
        
        batch_size = images.shape[0] if images is not None else 1
        
        self.optimizer_g.zero_grad()
        if self.optimizer_d is not None:
            self.optimizer_d.zero_grad()
        
        with torch.cuda.amp.autocast(enabled=self.scaler is not None):
            if texts is not None:
                text_output = self.text_encoder(
                    texts=texts,
                    concept_names=concept_names
                )
                student_text_emb = text_output.last_hidden_state
                teacher_text_emb = student_text_emb.clone()
            else:
                student_text_emb = torch.randn(
                    batch_size, 77, self.config.text_encoder.hidden_size,
                    device=self.device
                )
                teacher_text_emb = student_text_emb.clone()
            
            if images is not None:
                if hasattr(self.teacher_model, 'encode_image'):
                    teacher_latents = self.teacher_model.encode_image(images)
                else:
                    teacher_latents = F.interpolate(
                        images, scale_factor=1/8, mode='bilinear'
                    )[:, :4, :, :]
            else:
                teacher_output = self.teacher_model.sample(
                    prompt=texts if texts else ["a photo"] * batch_size,
                    output_type="latent"
                )
                teacher_latents = teacher_output.sample
            
            student_output = self.student_model.sample(
                context=student_text_emb,
                batch_size=batch_size,
                guidance_scale=self.config.inference.guidance_scale
            )
            student_latents = student_output.sample
            
            try:
                student_images = self.teacher_model.decode_latent(student_latents)
                teacher_images = self.teacher_model.decode_latent(teacher_latents)
            except:
                student_images = F.interpolate(student_latents, scale_factor=8, mode='bilinear')
                teacher_images = F.interpolate(teacher_latents, scale_factor=8, mode='bilinear')
                student_images = torch.clamp((student_images + 1) / 2, 0, 1)
                teacher_images = torch.clamp((teacher_images + 1) / 2, 0, 1)
            
            feedback_output = self.bidirectional_feedback(
                student_embeddings=student_text_emb.mean(dim=1),
                teacher_embeddings=teacher_text_emb.mean(dim=1),
                student_sample=student_latents,
                teacher_sample=teacher_latents,
                update_memory=True
            )
            
            recon_loss = F.mse_loss(student_latents, teacher_latents)
            
            concept_distillation_loss = feedback_output.concept_distillation_loss
            alignment_loss = feedback_output.alignment_loss
            
            adv_output = None
            if self.adversarial_aligner.use_gan:
                student_images_resized = F.interpolate(
                    student_images,
                    size=teacher_images.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
                
                if self.optimizer_d is not None:
                    adv_output = self.adversarial_aligner(
                        real_images=teacher_images,
                        fake_images=student_images_resized,
                        mode="discriminator"
                    )
                    
                    disc_loss = adv_output.discriminator_loss
                    if disc_loss is not None and self.scaler is not None:
                        self.scaler.scale(disc_loss).backward(retain_graph=True)
                    elif disc_loss is not None:
                        disc_loss.backward(retain_graph=True)
                
                adv_output = self.adversarial_aligner(
                    real_images=teacher_images,
                    fake_images=student_images_resized,
                    mode="generator"
                )
            
            total_loss = recon_loss
            loss_components = {
                'recon_loss': float(recon_loss.item())
            }
            
            if concept_distillation_loss is not None:
                total_loss = total_loss + concept_distillation_loss
                loss_components['concept_distillation_loss'] = float(concept_distillation_loss.item())
            
            if alignment_loss is not None:
                total_loss = total_loss + alignment_loss
                loss_components['alignment_loss'] = float(alignment_loss.item())
            
            if adv_output is not None and adv_output.generator_loss is not None:
                total_loss = total_loss + adv_output.generator_loss
                loss_components['adv_loss'] = float(adv_output.generator_loss.item())
            
            if adv_output is not None and adv_output.feature_matching_loss is not None:
                total_loss = total_loss + adv_output.feature_matching_loss
                loss_components['fm_loss'] = float(adv_output.feature_matching_loss.item())
            
            loss_components['total_loss'] = float(total_loss.item())
        
        if self.scaler is not None:
            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer_g)
            if self.optimizer_d is not None:
                self.scaler.step(self.optimizer_d)
            self.scaler.update()
        else:
            total_loss.backward()
            self.optimizer_g.step()
            if self.optimizer_d is not None:
                self.optimizer_d.step()
        
        self.scheduler_g.step()
        if self.scheduler_d is not None:
            self.scheduler_d.step()
        
        if self.ema is not None:
            self.ema.step()
        
        self.global_step += 1
        
        return loss_components
    
    def save_checkpoint(self, path: Optional[str] = None):
        """保存检查点"""
        if path is None:
            path = str(self.output_dir / f"checkpoint-{self.global_step}")
        
        os.makedirs(path, exist_ok=True)
        
        torch.save({
            'student_model': self.student_model.state_dict(),
            'text_encoder': self.text_encoder.state_dict(),
            'bidirectional_feedback': self.bidirectional_feedback.state_dict(),
            'concept_feedback_loop': self.concept_feedback_loop.state_dict(),
            'adversarial_aligner': self.adversarial_aligner.state_dict(),
            'optimizer_g': self.optimizer_g.state_dict(),
            'optimizer_d': self.optimizer_d.state_dict() if self.optimizer_d else None,
            'scheduler_g': self.scheduler_g.state_dict(),
            'scheduler_d': self.scheduler_d.state_dict() if self.scheduler_d else None,
            'global_step': self.global_step,
            'config': self.config.to_dict()
        }, os.path.join(path, 'model.pt'))
        
        print(f"检查点已保存到: {path}")
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.student_model.load_state_dict(checkpoint['student_model'])
        self.text_encoder.load_state_dict(checkpoint['text_encoder'])
        self.bidirectional_feedback.load_state_dict(checkpoint['bidirectional_feedback'])
        self.concept_feedback_loop.load_state_dict(checkpoint['concept_feedback_loop'])
        self.adversarial_aligner.load_state_dict(checkpoint['adversarial_aligner'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g'])
        if checkpoint['optimizer_d'] is not None and self.optimizer_d is not None:
            self.optimizer_d.load_state_dict(checkpoint['optimizer_d'])
        self.scheduler_g.load_state_dict(checkpoint['scheduler_g'])
        if checkpoint['scheduler_d'] is not None and self.scheduler_d is not None:
            self.scheduler_d.load_state_dict(checkpoint['scheduler_d'])
        
        self.global_step = checkpoint['global_step']
        
        print(f"检查点已从 {path} 加载, 从步骤 {self.global_step} 继续")
    
    def train(
        self,
        train_dataloader: Optional[DataLoader] = None,
        max_steps: Optional[int] = None
    ):
        """
        训练循环
        """
        print("=" * 50)
        print("开始训练 EchoDistill")
        print(f"设备: {self.device}")
        print(f"总步数: {max_steps or self.config.training.max_train_steps}")
        print("=" * 50)
        
        if max_steps is None:
            max_steps = self.config.training.max_train_steps
        
        start_time = time.time()
        
        for step in range(self.global_step, max_steps):
            if train_dataloader is not None:
                try:
                    batch = next(iter(train_dataloader))
                except StopIteration:
                    batch = {'texts': ["a beautiful photo"] * self.config.training.batch_size}
            else:
                batch = {
                    'images': torch.randn(
                        self.config.training.batch_size, 3, 512, 512,
                        device=self.device
                    ),
                    'texts': ["a beautiful photo"] * self.config.training.batch_size
                }
            
            if 'images' in batch and isinstance(batch['images'], torch.Tensor):
                batch['images'] = batch['images'].to(self.device)
            
            loss_components = self.training_step(batch, step)
            
            if step % self.config.training.logging_steps == 0:
                elapsed = time.time() - start_time
                steps_per_sec = (step - self.global_step + 1) / elapsed
                
                print(f"[步骤 {step}/{max_steps}]")
                for loss_name, loss_value in loss_components.items():
                    print(f"  {loss_name}: {loss_value:.4f}")
                print(f"  速度: {steps_per_sec:.2f} steps/s")
                print(f"  学习率: {self.scheduler_g.get_last_lr()[0]:.2e}")
                print()
            
            if step % self.config.training.save_steps == 0 and step > 0:
                self.save_checkpoint()
            
            if step % self.config.training.eval_steps == 0 and step > 0:
                print("执行评估...")
                eval_stats = self.evaluate()
                for k, v in eval_stats.items():
                    print(f"  {k}: {v}")
                print()
        
        self.save_checkpoint(str(self.output_dir / "final_checkpoint"))
        
        total_time = time.time() - start_time
        print(f"训练完成! 总耗时: {total_time/3600:.2f} 小时")
    
    def evaluate(self, num_samples: int = 4) -> Dict[str, float]:
        """
        快速评估
        """
        self.student_model.eval()
        
        with torch.no_grad():
            prompts = [
                "a beautiful sunset over the ocean",
                "a portrait of a cat wearing sunglasses",
                "a futuristic cityscape at night",
                "a mountain landscape with flowers"
            ]
            
            text_output = self.text_encoder(texts=prompts[:num_samples])
            text_emb = text_output.last_hidden_state
            
            student_output = self.student_model.sample(
                context=text_emb,
                batch_size=num_samples
            )
            
            teacher_output = self.teacher_model.sample(
                prompt=prompts[:num_samples],
                output_type="latent"
            )
            
            student_latents = student_output.sample
            teacher_latents = teacher_output.sample
            
            mse = F.mse_loss(student_latents, teacher_latents).item()
            
            student_flat = student_latents.flatten(1)
            teacher_flat = teacher_latents.flatten(1)
            cosine_sim = F.cosine_similarity(student_flat, teacher_flat, dim=1).mean().item()
        
        self.student_model.train()
        
        return {
            'eval_mse': mse,
            'eval_cosine_similarity': cosine_sim
        }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="EchoDistill 训练脚本")
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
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
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="混合精度训练"
    )
    
    args = parser.parse_args()
    
    if args.config:
        config = EchoDistillConfig.load(args.config)
    else:
        config = EchoDistillConfig()
        config.output_dir = args.output_dir
        config.training.mixed_precision = args.mixed_precision
    
    print("=" * 50)
    print("EchoDistill - 基于双向概念蒸馏的极速个性化图像生成引擎")
    print("=" * 50)
    
    trainer = EchoDistillTrainer(config)
    
    if args.resume_from_checkpoint:
        trainer.load_checkpoint(args.resume_from_checkpoint)
    
    config_file = os.path.join(config.output_dir, "config.json")
    config.save(config_file)
    print(f"配置文件已保存到: {config_file}")
    
    trainer.train(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
