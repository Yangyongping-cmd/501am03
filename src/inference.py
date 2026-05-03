"""
EchoDistill 推理脚本
极速个性化图像生成引擎的单步推理入口
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Union, Any

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config.config import EchoDistillConfig, InferenceConfig
from models.text_encoder import SharedTextEncoder
from models.student_model import SingleStepDiffusionModel
from models.teacher_model import TeacherDiffusionModel
from training.bidirectional_feedback import BidirectionalFeedbackMechanism


class EchoDistillInference:
    """
    EchoDistill 推理引擎
    支持毫秒级单步图像生成
    """
    
    def __init__(
        self,
        config: Optional[EchoDistillConfig] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        self.config = config or EchoDistillConfig()
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        
        print(f"正在初始化 EchoDistill 推理引擎...")
        print(f"设备: {self.device}")
        
        self._setup_models()
        
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        self._warmup()
        
        print("EchoDistill 推理引擎初始化完成!")
    
    def _setup_models(self):
        """设置模型"""
        print("  加载共享文本编码器...")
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
            freeze_encoder=True
        ).to(self.device)
        self.text_encoder.eval()
        
        print("  加载学生模型 (单步扩散)...")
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
            use_checkpoint=False
        ).to(self.device)
        self.student_model.eval()
        
        print("  加载教师模型 (用于解码)...")
        self.teacher_model = TeacherDiffusionModel(
            model_name=self.config.teacher_model.model_name,
            num_inference_steps=self.config.teacher_model.num_inference_steps,
            guidance_scale=self.config.teacher_model.guidance_scale,
            image_size=self.config.teacher_model.image_size,
            freeze_unet=True,
            use_lora=False,
            device=str(self.device)
        ).to(self.device)
        self.teacher_model.eval()
        
        print("  加载双向反馈机制...")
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
        self.bidirectional_feedback.eval()
        
        self.vae = None
        if hasattr(self.teacher_model, 'vae') and self.teacher_model.vae is not None:
            self.vae = self.teacher_model.vae
        
        self.generator = None
        if self.config.inference.seed > 0:
            self.generator = torch.Generator(device=self.device).manual_seed(self.config.inference.seed)
        
        if self.config.inference.use_fp16 and self.device.type == 'cuda':
            self.student_model.half()
            if self.vae is not None:
                self.vae.half()
            if hasattr(self.text_encoder, 'half'):
                self.text_encoder.half()
        
        self.use_fp16 = self.config.inference.use_fp16 and self.device.type == 'cuda'
    
    def _warmup(self):
        """预热模型"""
        print("  执行模型预热...")
        
        with torch.no_grad():
            dummy_prompt = "a photo"
            text_output = self.text_encoder(texts=dummy_prompt)
            text_emb = text_output.last_hidden_state
            
            for _ in range(3):
                _ = self.student_model.sample(
                    context=text_emb,
                    batch_size=1,
                    guidance_scale=self.config.inference.guidance_scale
                )
        
        print("  预热完成!")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        print(f"正在从 {checkpoint_path} 加载检查点...")
        
        if os.path.isdir(checkpoint_path):
            checkpoint_path = os.path.join(checkpoint_path, 'model.pt')
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.student_model.load_state_dict(checkpoint['student_model'])
        
        if 'text_encoder' in checkpoint:
            try:
                self.text_encoder.load_state_dict(checkpoint['text_encoder'])
            except:
                print("警告: 文本编码器权重加载失败，使用默认权重")
        
        if 'bidirectional_feedback' in checkpoint:
            try:
                self.bidirectional_feedback.load_state_dict(checkpoint['bidirectional_feedback'])
            except:
                print("警告: 双向反馈机制权重加载失败")
        
        print("检查点加载完成!")
    
    def add_personalized_concept(
        self,
        concept_name: str,
        reference_images: Optional[List[Image.Image]] = None,
        initial_embedding: Optional[torch.Tensor] = None
    ):
        """
        添加个性化概念
        支持从参考图像或初始嵌入创建新概念
        """
        if self.text_encoder.concept_embedding is None:
            raise RuntimeError("概念嵌入模块未启用")
        
        if initial_embedding is None and reference_images is not None:
            initial_embedding = self._extract_concept_from_images(reference_images)
        
        self.text_encoder.add_concept(concept_name, initial_embedding)
        print(f"个性化概念 '{concept_name}' 已添加")
    
    def _extract_concept_from_images(
        self,
        images: List[Image.Image]
    ) -> torch.Tensor:
        """
        从参考图像提取概念嵌入
        """
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        
        image_tensors = []
        for img in images:
            img_tensor = transform(img.convert('RGB')).unsqueeze(0).to(self.device)
            image_tensors.append(img_tensor)
        
        image_batch = torch.cat(image_tensors, dim=0)
        
        with torch.no_grad():
            if self.vae is not None:
                latents = self.vae.encode(image_batch).latent_dist.sample()
                latents = latents * self.vae.config.scaling_factor
            else:
                latents = F.interpolate(image_batch, scale_factor=1/8, mode='bilinear')[:, :4, :, :]
            
            avg_latent = latents.mean(dim=0, keepdim=True)
            
            concept_dim = self.config.bidirectional_feedback.concept_embedding_dim
            num_tokens = self.config.bidirectional_feedback.num_concept_tokens
            
            concept_embedding = torch.randn(
                num_tokens, concept_dim,
                device=self.device
            ) * 0.02
            
            latent_flat = avg_latent.flatten()
            for i in range(num_tokens):
                start_idx = (i * concept_dim) % len(latent_flat)
                end_idx = min(start_idx + concept_dim, len(latent_flat))
                concept_embedding[i, :end_idx-start_idx] = latent_flat[start_idx:end_idx]
        
        return concept_embedding
    
    def generate(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        concept_names: Optional[List[str]] = None,
        num_images: int = 1,
        guidance_scale: Optional[float] = None,
        image_size: Optional[int] = None,
        seed: Optional[int] = None,
        return_latents: bool = False,
        use_student_feedback: bool = False
    ) -> Union[List[Image.Image], Dict[str, Any]]:
        """
        极速单步图像生成
        
        Args:
            prompt: 文本提示词
            negative_prompt: 负面提示词
            concept_names: 要应用的个性化概念名称列表
            num_images: 生成图像数量
            guidance_scale: 引导强度
            image_size: 图像尺寸
            seed: 随机种子
            return_latents: 是否返回潜空间表示
            use_student_feedback: 是否使用学生模型反馈优化
        
        Returns:
            生成的图像列表或包含更多信息的字典
        """
        guidance_scale = guidance_scale or self.config.inference.guidance_scale
        image_size = image_size or self.config.inference.image_size
        
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = self.generator
        
        if isinstance(prompt, str):
            prompts = [prompt] * num_images
        else:
            prompts = prompt
            if len(prompts) < num_images:
                prompts = prompts * (num_images // len(prompts) + 1)
            prompts = prompts[:num_images]
        
        batch_size = len(prompts)
        
        start_time = time.time()
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                print(f"  编码文本提示词...")
                text_output = self.text_encoder(
                    texts=prompts,
                    concept_names=concept_names
                )
                text_embeddings = text_output.last_hidden_state
                
                if negative_prompt is not None:
                    if isinstance(negative_prompt, str):
                        negative_prompts = [negative_prompt] * batch_size
                    else:
                        negative_prompts = negative_prompt
                    
                    neg_text_output = self.text_encoder(texts=negative_prompts)
                    neg_text_embeddings = neg_text_output.last_hidden_state
                else:
                    neg_text_embeddings = None
                
                print(f"  执行单步扩散生成...")
                inference_start = time.time()
                
                student_output = self.student_model.sample(
                    context=text_embeddings,
                    batch_size=batch_size,
                    guidance_scale=guidance_scale if neg_text_embeddings is None else 1.0,
                    generator=generator
                )
                latents = student_output.sample
                
                if neg_text_embeddings is not None and guidance_scale > 1.0:
                    uncond_output = self.student_model.sample(
                        context=neg_text_embeddings,
                        batch_size=batch_size,
                        guidance_scale=1.0,
                        generator=generator
                    )
                    uncond_latents = uncond_output.sample
                    
                    latents = uncond_latents + guidance_scale * (latents - uncond_latents)
                
                inference_time = time.time() - inference_start
                print(f"  单步推理耗时: {inference_time*1000:.2f} ms")
                
                print(f"  解码图像...")
                decode_start = time.time()
                
                if self.vae is not None:
                    latents = 1 / self.vae.config.scaling_factor * latents
                    images = self.vae.decode(latents).sample
                else:
                    images = F.interpolate(latents, scale_factor=8, mode='bilinear')
                
                decode_time = time.time() - decode_start
                print(f"  解码耗时: {decode_time*1000:.2f} ms")
                
                images = (images / 2 + 0.5).clamp(0, 1)
                images = images.cpu().permute(0, 2, 3, 1).numpy()
                images = (images * 255).round().astype('uint8')
                
                pil_images = [Image.fromarray(img) for img in images]
        
        total_time = time.time() - start_time
        
        print(f"\n生成完成!")
        print(f"总耗时: {total_time*1000:.2f} ms")
        print(f"平均每图: {total_time*1000/num_images:.2f} ms")
        
        if return_latents:
            return {
                'images': pil_images,
                'latents': latents,
                'text_embeddings': text_embeddings,
                'timing': {
                    'total': total_time,
                    'inference': inference_time,
                    'decode': decode_time
                }
            }
        
        return pil_images
    
    def generate_with_teacher_refinement(
        self,
        prompt: Union[str, List[str]],
        concept_names: Optional[List[str]] = None,
        num_images: int = 1,
        guidance_scale: float = 7.5,
        num_refinement_steps: int = 10
    ) -> List[Image.Image]:
        """
        带教师模型优化的生成
        使用学生模型的快速生成结果作为初始值，用教师模型进行少量步骤优化
        """
        print("执行学生模型快速生成...")
        student_result = self.generate(
            prompt=prompt,
            concept_names=concept_names,
            num_images=num_images,
            return_latents=True
        )
        
        student_latents = student_result['latents']
        text_embeddings = student_result['text_embeddings']
        
        print(f"使用教师模型进行 {num_refinement_steps} 步优化...")
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                teacher_output = self.teacher_model.sample(
                    prompt=prompt if isinstance(prompt, list) else [prompt] * num_images,
                    num_inference_steps=num_refinement_steps,
                    guidance_scale=guidance_scale,
                    student_feedback=text_embeddings.mean(dim=1),
                    output_type="latent"
                )
                
                refined_latents = teacher_output.sample
                
                if self.vae is not None:
                    refined_latents = 1 / self.vae.config.scaling_factor * refined_latents
                    images = self.vae.decode(refined_latents).sample
                else:
                    images = F.interpolate(refined_latents, scale_factor=8, mode='bilinear')
                
                images = (images / 2 + 0.5).clamp(0, 1)
                images = images.cpu().permute(0, 2, 3, 1).numpy()
                images = (images * 255).round().astype('uint8')
                
                pil_images = [Image.fromarray(img) for img in images]
        
        print("教师模型优化完成!")
        return pil_images
    
    def interactive_generate(
        self,
        prompt: str,
        concept_names: Optional[List[str]] = None,
        num_variations: int = 4
    ) -> List[Image.Image]:
        """
        交互式生成
        生成多个变体供选择
        """
        print(f"提示词: {prompt}")
        if concept_names:
            print(f"应用概念: {', '.join(concept_names)}")
        
        images = []
        for i in range(num_variations):
            print(f"\n生成变体 {i+1}/{num_variations}...")
            seed = int(time.time()) % 1000000
            img = self.generate(
                prompt=prompt,
                concept_names=concept_names,
                num_images=1,
                seed=seed
            )[0]
            images.append(img)
        
        return images


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="EchoDistill 极速图像生成")
    
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="文本提示词"
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=None,
        help="负面提示词"
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=1,
        help="生成图像数量"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=3.0,
        help="引导强度 (建议: 1.0-5.0)"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="图像尺寸"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="随机种子 (-1 表示随机)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="检查点路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./output",
        help="输出目录"
    )
    parser.add_argument(
        "--use_teacher_refinement",
        action="store_true",
        help="使用教师模型优化"
    )
    parser.add_argument(
        "--concept",
        type=str,
        action="append",
        help="个性化概念名称 (可多次使用)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("EchoDistill - 极速个性化图像生成引擎")
    print("基于双向概念蒸馏架构")
    print("=" * 60)
    
    config = EchoDistillConfig()
    config.inference.guidance_scale = args.guidance_scale
    config.inference.image_size = args.image_size
    if args.seed > 0:
        config.inference.seed = args.seed
    
    inference_engine = EchoDistillInference(
        config=config,
        checkpoint_path=args.checkpoint
    )
    
    concept_names = args.concept if args.concept else None
    
    if args.use_teacher_refinement:
        images = inference_engine.generate_with_teacher_refinement(
            prompt=args.prompt,
            concept_names=concept_names,
            num_images=args.num_images,
            guidance_scale=7.5
        )
    else:
        images = inference_engine.generate(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            concept_names=concept_names,
            num_images=args.num_images,
            guidance_scale=args.guidance_scale,
            image_size=args.image_size,
            seed=args.seed if args.seed > 0 else None
        )
    
    os.makedirs(args.output, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    for i, img in enumerate(images):
        output_path = os.path.join(args.output, f"generated_{timestamp}_{i+1}.png")
        img.save(output_path)
        print(f"图像已保存: {output_path}")
    
    print("\n" + "=" * 60)
    print("生成完成!")
    print(f"输出目录: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
