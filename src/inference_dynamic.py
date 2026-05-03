"""
动态拓扑神经图灵机 (DT-NTM) 推理脚本
支持动态架构演化的极速个性化图像生成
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

from config.config import EchoDistillConfig
from models.text_encoder import SharedTextEncoder
from models.teacher_model import TeacherDiffusionModel
from dynamic_topology.neural_turing_machine import (
    DynamicTopologyNeuralTuringMachine,
    DTNTMConfig
)


class DTNTMInference:
    """
    动态拓扑神经图灵机推理引擎
    
    核心特点:
    1. 动态架构选择 - 根据输入语义选择最优拓扑
    2. 概念蒸馏反馈 - 实时质量评估
    3. 架构演化 - 根据反馈动态调整网络结构
    """
    
    def __init__(
        self,
        dtntm_config: Optional[DTNTMConfig] = None,
        base_config: Optional[EchoDistillConfig] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        self.dtntm_config = dtntm_config or DTNTMConfig()
        self.base_config = base_config or EchoDistillConfig()
        
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        
        print("=" * 60)
        print("初始化动态拓扑神经图灵机 (DT-NTM) 推理引擎")
        print("=" * 60)
        
        self._setup_models()
        
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        self._warmup()
        
        print("\n" + "=" * 60)
        print("DT-NTM 推理引擎初始化完成!")
        print("=" * 60)
    
    def _setup_models(self):
        """设置所有模型"""
        print("\n[1/4] 加载共享文本编码器...")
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
        
        print("\n[2/4] 加载动态拓扑神经图灵机核心...")
        self.dtntm = DynamicTopologyNeuralTuringMachine(
            config=self.dtntm_config,
            use_concept_feedback=True
        ).to(self.device)
        self.dtntm.eval()
        
        print("\n[3/4] 加载教师模型 (用于解码和参考)...")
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
        
        print("\n[4/4] 配置模型精度...")
        if self.base_config.inference.use_fp16 and self.device.type == 'cuda':
            print("  启用 FP16 精度...")
            self.dtntm.half()
            if hasattr(self.teacher_model, 'half'):
                self.teacher_model.half()
        
        self.use_fp16 = self.base_config.inference.use_fp16 and self.device.type == 'cuda'
        
        self.generator = None
        if self.base_config.inference.seed > 0:
            self.generator = torch.Generator(device=self.device).manual_seed(
                self.base_config.inference.seed
            )
    
    def _warmup(self):
        """预热模型"""
        print("\n执行模型预热...")
        
        with torch.no_grad():
            dummy_prompt = "a photo"
            text_output = self.text_encoder(texts=dummy_prompt)
            context_embedding = text_output.last_hidden_state
            
            latent_shape = (
                1,
                self.dtntm_config.latent_channels,
                self.dtntm_config.image_size // 8,
                self.dtntm_config.image_size // 8
            )
            dummy_input = torch.randn(latent_shape, device=self.device)
            
            if self.use_fp16:
                dummy_input = dummy_input.half()
                context_embedding = context_embedding.half()
            
            for _ in range(3):
                _ = self.dtntm(
                    x=dummy_input,
                    context_embedding=context_embedding,
                    return_all=False
                )
        
        print("  预热完成!")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        print(f"\n正在从 {checkpoint_path} 加载检查点...")
        
        if os.path.isdir(checkpoint_path):
            checkpoint_path = os.path.join(checkpoint_path, 'dtntm_model.pt')
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.dtntm.load_state_dict(checkpoint['dtntm'])
        
        print(f"  检查点加载完成! (步骤: {checkpoint.get('global_step', 'unknown')})")
    
    def _encode_prompt(
        self,
        prompt: Union[str, List[str]],
        concept_names: Optional[List[str]] = None
    ) -> torch.Tensor:
        """编码提示词"""
        if isinstance(prompt, str):
            prompt = [prompt]
        
        with torch.no_grad():
            text_output = self.text_encoder(
                texts=prompt,
                concept_names=concept_names
            )
            context_embedding = text_output.last_hidden_state
            
            if self.use_fp16:
                context_embedding = context_embedding.half()
        
        return context_embedding
    
    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """解码潜空间到图像"""
        with torch.no_grad():
            if hasattr(self.teacher_model, 'decode_latent'):
                images = self.teacher_model.decode_latent(latents)
            else:
                images = F.interpolate(latents, scale_factor=8, mode='bilinear')
                images = (images / 2 + 0.5).clamp(0, 1)
        
        return images
    
    def generate(
        self,
        prompt: Union[str, List[str]],
        concept_names: Optional[List[str]] = None,
        num_images: int = 1,
        guidance_scale: float = 1.0,
        temperature: float = 1.0,
        seed: Optional[int] = None,
        return_latents: bool = False,
        return_architecture_info: bool = False
    ) -> Union[List[Image.Image], Dict[str, Any]]:
        """
        生成图像
        
        Args:
            prompt: 文本提示词
            concept_names: 个性化概念名称列表
            num_images: 生成图像数量
            guidance_scale: 引导强度 (DT-NTM通常不需要高引导)
            temperature: 架构搜索温度
            seed: 随机种子
            return_latents: 是否返回潜空间
            return_architecture_info: 是否返回架构信息
        
        Returns:
            图像列表或包含额外信息的字典
        """
        if isinstance(prompt, str):
            prompts = [prompt] * num_images
        else:
            prompts = prompt
            if len(prompts) < num_images:
                prompts = prompts * (num_images // len(prompts) + 1)
            prompts = prompts[:num_images]
        
        batch_size = len(prompts)
        
        print(f"\n[DT-NTM] 开始生成 {batch_size} 张图像...")
        print(f"  提示词: {prompts[0] if len(prompts) == 1 else f'{len(prompts)}个提示词'}")
        if concept_names:
            print(f"  应用概念: {', '.join(concept_names)}")
        
        start_time = time.time()
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                print("\n  [1/3] 编码文本提示词...")
                encode_start = time.time()
                context_embedding = self._encode_prompt(prompts, concept_names)
                encode_time = time.time() - encode_start
                print(f"    耗时: {encode_time*1000:.2f} ms")
                
                print("\n  [2/3] 执行动态拓扑推理...")
                inference_start = time.time()
                
                if seed is not None:
                    generator = torch.Generator(device=self.device).manual_seed(seed)
                else:
                    generator = self.generator
                
                latent_shape = (
                    batch_size,
                    self.dtntm_config.latent_channels,
                    self.dtntm_config.image_size // 8,
                    self.dtntm_config.image_size // 8
                )
                
                student_input = torch.randn(
                    latent_shape,
                    device=self.device,
                    generator=generator
                )
                
                if self.use_fp16:
                    student_input = student_input.half()
                
                dtntm_output = self.dtntm(
                    x=student_input,
                    context_embedding=context_embedding,
                    temperature=temperature,
                    return_all=True
                )
                
                student_latent = dtntm_output['output']
                topology_info = dtntm_output.get('topology_info', {})
                feedback_info = dtntm_output.get('feedback_info', {})
                
                inference_time = time.time() - inference_start
                print(f"    耗时: {inference_time*1000:.2f} ms")
                
                print("\n  [3/3] 解码图像...")
                decode_start = time.time()
                
                images = self._decode_latents(student_latent)
                
                decode_time = time.time() - decode_start
                print(f"    耗时: {decode_time*1000:.2f} ms")
                
                images = images.clamp(0, 1)
                images = images.cpu().permute(0, 2, 3, 1).numpy()
                images = (images * 255).round().astype('uint8')
                
                pil_images = [Image.fromarray(img) for img in images]
        
        total_time = time.time() - start_time
        
        print(f"\n[DT-NTM] 生成完成!")
        print(f"  总耗时: {total_time*1000:.2f} ms")
        print(f"  平均每图: {total_time*1000/batch_size:.2f} ms")
        
        if topology_info.get('topology_updated', False):
            print(f"  [架构演化] 检测到新的最优拓扑!")
        
        result = pil_images
        
        if return_latents or return_architecture_info:
            result = {'images': pil_images}
            
            if return_latents:
                result['latents'] = student_latent
                result['context_embedding'] = context_embedding
            
            if return_architecture_info:
                result['topology_info'] = topology_info
                result['feedback_info'] = feedback_info
                result['dtntm_statistics'] = self.dtntm.get_statistics()
                
                result['timing'] = {
                    'total': total_time,
                    'encode': encode_time,
                    'inference': inference_time,
                    'decode': decode_time
                }
        
        return result
    
    def generate_with_quality_feedback(
        self,
        prompt: str,
        concept_names: Optional[List[str]] = None,
        num_iterations: int = 3,
        quality_threshold: float = 0.7
    ) -> Tuple[List[Image.Image], Dict[str, Any]]:
        """
        带质量反馈的生成
        通过多次迭代和反馈优化生成质量
        
        Args:
            prompt: 提示词
            concept_names: 概念名称
            num_iterations: 迭代次数
            quality_threshold: 质量阈值
        
        Returns:
            最终图像和优化信息
        """
        print(f"\n[DT-NTM] 带质量反馈的生成 (迭代: {num_iterations})")
        print(f"  提示词: {prompt}")
        
        all_images = []
        all_qualities = []
        best_image = None
        best_quality = 0
        best_iteration = 0
        
        for iteration in range(num_iterations):
            print(f"\n  --- 迭代 {iteration + 1}/{num_iterations} ---")
            
            temperature = max(0.5, 1.0 - iteration * 0.1)
            
            result = self.generate(
                prompt=prompt,
                concept_names=concept_names,
                num_images=1,
                temperature=temperature,
                return_latents=True,
                return_architecture_info=True
            )
            
            image = result['images'][0]
            all_images.append(image)
            
            feedback_info = result.get('feedback_info', {})
            quality_estimate = 0.5
            
            if 'reward' in feedback_info:
                reward = feedback_info['reward']
                if isinstance(reward, torch.Tensor):
                    quality_estimate = torch.sigmoid(reward.mean()).item()
                else:
                    quality_estimate = 1.0 / (1.0 + np.exp(-np.mean(reward)))
            
            all_qualities.append(quality_estimate)
            
            print(f"    质量估计: {quality_estimate:.3f}")
            
            if quality_estimate > best_quality:
                best_quality = quality_estimate
                best_image = image
                best_iteration = iteration
            
            if quality_estimate >= quality_threshold:
                print(f"    达到质量阈值 {quality_threshold}, 提前结束!")
                break
        
        print(f"\n  --- 优化结果 ---")
        print(f"  最佳迭代: {best_iteration + 1}")
        print(f"  最佳质量: {best_quality:.3f}")
        
        optimization_info = {
            'all_images': all_images,
            'all_qualities': all_qualities,
            'best_iteration': best_iteration,
            'best_quality': best_quality,
            'num_iterations': len(all_images),
            'quality_threshold': quality_threshold
        }
        
        return [best_image] if best_image else all_images[-1:], optimization_info
    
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
        print(f"\n[DT-NTM] 交互式生成")
        print(f"  提示词: {prompt}")
        if concept_names:
            print(f"  概念: {', '.join(concept_names)}")
        print(f"  变体数量: {num_variations}")
        
        images = []
        variations_info = []
        
        for i in range(num_variations):
            print(f"\n  生成变体 {i+1}/{num_variations}...")
            
            seed = int(time.time()) % 1000000
            temperature = 0.8 + (i / num_variations) * 0.4
            
            result = self.generate(
                prompt=prompt,
                concept_names=concept_names,
                num_images=1,
                temperature=temperature,
                seed=seed,
                return_architecture_info=True
            )
            
            if isinstance(result, dict):
                image = result['images'][0]
                info = {
                    'seed': seed,
                    'temperature': temperature,
                    'topology_updated': result.get('topology_info', {}).get('topology_updated', False)
                }
            else:
                image = result[0] if isinstance(result, list) else result
                info = {'seed': seed, 'temperature': temperature}
            
            images.append(image)
            variations_info.append(info)
            
            print(f"    种子: {seed}, 温度: {temperature:.2f}")
        
        print(f"\n[DT-NTM] 交互式生成完成!")
        print(f"  生成了 {len(images)} 个变体")
        
        return images
    
    def get_architecture_statistics(self) -> Dict[str, Any]:
        """获取架构统计信息"""
        return self.dtntm.get_statistics()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="DT-NTM 推理脚本 - 动态拓扑神经图灵机")
    
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="文本提示词"
    )
    parser.add_argument(
        "--concept",
        type=str,
        action="append",
        help="个性化概念名称 (可多次使用)"
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=1,
        help="生成图像数量"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="架构搜索温度 (0.5-2.0, 越高越探索)"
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
        default="./output_dtntm",
        help="输出目录"
    )
    parser.add_argument(
        "--use_quality_feedback",
        action="store_true",
        help="使用质量反馈优化"
    )
    parser.add_argument(
        "--quality_iterations",
        type=int,
        default=3,
        help="质量反馈迭代次数"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互式生成模式"
    )
    parser.add_argument(
        "--num_variations",
        type=int,
        default=4,
        help="交互式生成变体数量"
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("  动态拓扑神经图灵机 (DT-NTM)")
    print("  极速个性化图像生成引擎")
    print("=" * 70)
    
    dtntm_config = DTNTMConfig()
    base_config = EchoDistillConfig()
    
    engine = DTNTMInference(
        dtntm_config=dtntm_config,
        base_config=base_config,
        checkpoint_path=args.checkpoint
    )
    
    concept_names = args.concept if args.concept else None
    
    if args.interactive:
        images = engine.interactive_generate(
            prompt=args.prompt,
            concept_names=concept_names,
            num_variations=args.num_variations
        )
    elif args.use_quality_feedback:
        images, optimization_info = engine.generate_with_quality_feedback(
            prompt=args.prompt,
            concept_names=concept_names,
            num_iterations=args.quality_iterations
        )
    else:
        result = engine.generate(
            prompt=args.prompt,
            concept_names=concept_names,
            num_images=args.num_images,
            temperature=args.temperature,
            seed=args.seed if args.seed > 0 else None,
            return_architecture_info=True
        )
        
        if isinstance(result, dict):
            images = result['images']
            
            print(f"\n  --- 架构信息 ---")
            topology_info = result.get('topology_info', {})
            if topology_info.get('topology_updated', False):
                print(f"    拓扑已更新 (步骤: {topology_info.get('topology_step', 'unknown')})")
            
            dtntm_stats = result.get('dtntm_statistics', {})
            if dtntm_stats:
                print(f"    DT-NTM 步骤: {dtntm_stats.get('step_count', 0)}")
                print(f"    架构演化次数: {dtntm_stats.get('evolution_history_length', 0)}")
        else:
            images = result
    
    os.makedirs(args.output, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    for i, img in enumerate(images):
        output_path = os.path.join(args.output, f"dtntm_{timestamp}_{i+1}.png")
        img.save(output_path)
        print(f"\n图像已保存: {output_path}")
    
    print("\n" + "=" * 70)
    print("生成完成!")
    print(f"输出目录: {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
