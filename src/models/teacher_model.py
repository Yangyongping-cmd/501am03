"""
教师模型模块
提供高质量监督信号，支持双向反馈
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Any
from dataclasses import dataclass
from contextlib import contextmanager


@dataclass
class TeacherModelOutput:
    """教师模型输出"""
    sample: torch.Tensor
    latent: Optional[torch.Tensor] = None
    hidden_states: Optional[List[torch.Tensor]] = None
    attention_weights: Optional[List[torch.Tensor]] = None
    text_embeddings: Optional[torch.Tensor] = None


try:
    from diffusers import UNet2DConditionModel, AutoencoderKL, StableDiffusionXLPipeline
    from transformers import CLIPTextModel, CLIPTokenizer
    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False


class TeacherUNetWrapper(nn.Module):
    """
    教师UNet包装器
    支持冻结、LoRA微调、以及接收学生模型反馈
    """
    
    def __init__(
        self,
        unet: Optional[nn.Module] = None,
        model_name: str = "stabilityai/stable-diffusion-xl-base-1.0",
        freeze_unet: bool = True,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0
    ):
        super().__init__()
        
        self.freeze_unet = freeze_unet
        self.use_lora = use_lora
        
        if unet is not None:
            self.unet = unet
        elif HAS_DIFFUSERS:
            self.unet = UNet2DConditionModel.from_pretrained(
                model_name,
                subfolder="unet",
                use_safetensors=True
            )
        else:
            self.unet = self._create_dummy_unet()
        
        if freeze_unet:
            self._freeze_unet()
        
        if use_lora and HAS_DIFFUSERS:
            self._apply_lora(lora_rank, lora_alpha)
        
        self.feedback_adapter = None
        self._setup_feedback_adapter()
    
    def _create_dummy_unet(self) -> nn.Module:
        """创建虚拟UNet用于测试"""
        class DummyUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_in = nn.Conv2d(4, 320, kernel_size=3, padding=1)
                self.conv_out = nn.Conv2d(320, 4, kernel_size=3, padding=1)
                self.time_embed = nn.Sequential(
                    nn.Linear(320, 1280),
                    nn.SiLU(),
                    nn.Linear(1280, 1280)
                )
            
            def forward(
                self,
                sample: torch.Tensor,
                timestep: Union[torch.Tensor, float, int],
                encoder_hidden_states: torch.Tensor,
                **kwargs
            ):
                class Output:
                    def __init__(self, sample):
                        self.sample = sample
                
                x = self.conv_in(sample)
                x = F.silu(x)
                x = self.conv_out(x)
                return Output(x)
        
        return DummyUNet()
    
    def _freeze_unet(self):
        """冻结UNet参数"""
        for param in self.unet.parameters():
            param.requires_grad = False
        
        if hasattr(self, 'feedback_adapter') and self.feedback_adapter is not None:
            for param in self.feedback_adapter.parameters():
                param.requires_grad = True
    
    def _apply_lora(self, rank: int, alpha: float):
        """应用LoRA"""
        try:
            from peft import LoraConfig, get_peft_model
            
            lora_config = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                target_modules=["to_q", "to_v"],
                lora_dropout=0.0,
                bias="none",
            )
            
            self.unet = get_peft_model(self.unet, lora_config)
        except ImportError:
            pass
    
    def _setup_feedback_adapter(self):
        """设置反馈适配器
        用于接收学生模型的反馈并优化教师模型
        """
        if hasattr(self.unet, 'config'):
            hidden_size = getattr(self.unet.config, 'cross_attention_dim', 768)
        else:
            hidden_size = 768
        
        self.feedback_adapter = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, hidden_size),
            nn.LayerNorm(hidden_size)
        )
        
        self.feedback_gate = nn.Parameter(torch.zeros(1))
    
    def apply_student_feedback(
        self,
        student_embeddings: torch.Tensor,
        teacher_embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        应用学生模型的反馈
        用于优化教师模型的输出
        """
        if teacher_embeddings is None:
            teacher_embeddings = student_embeddings
        
        feedback = self.feedback_adapter(student_embeddings)
        
        gate = torch.sigmoid(self.feedback_gate)
        
        return teacher_embeddings + gate * feedback
    
    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        student_feedback: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Any:
        """
        前向传播
        支持应用学生模型反馈
        """
        if student_feedback is not None:
            encoder_hidden_states = self.apply_student_feedback(
                student_feedback,
                encoder_hidden_states
            )
        
        return self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            **kwargs
        )


class TeacherDiffusionModel(nn.Module):
    """
    教师扩散模型
    提供高质量的监督信号
    支持接收学生模型的反馈进行优化
    """
    
    def __init__(
        self,
        model_name: str = "stabilityai/stable-diffusion-xl-base-1.0",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        image_size: int = 1024,
        freeze_unet: bool = True,
        use_lora: bool = False,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.image_size = image_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        if HAS_DIFFUSERS:
            self._load_from_diffusers()
        else:
            self._load_dummy()
        
        self.unet_wrapper = TeacherUNetWrapper(
            unet=self.unet,
            freeze_unet=freeze_unet,
            use_lora=use_lora
        )
        
        self._scheduler = None
        self._setup_scheduler()
    
    def _load_from_diffusers(self):
        """从diffusers加载模型"""
        try:
            pipeline = StableDiffusionXLPipeline.from_pretrained(
                self.model_name,
                use_safetensors=True,
                torch_dtype=torch.float16
            )
            
            self.unet = pipeline.unet
            self.vae = pipeline.vae
            self.text_encoder = pipeline.text_encoder
            self.text_encoder_2 = pipeline.text_encoder_2
            self.tokenizer = pipeline.tokenizer
            self.tokenizer_2 = pipeline.tokenizer_2
            self.scheduler = pipeline.scheduler
            
            self._has_dual_text_encoder = True
            
        except Exception as e:
            print(f"无法加载SDXL: {e}, 尝试加载标准SD...")
            from diffusers import StableDiffusionPipeline
            
            pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                use_safetensors=True,
                torch_dtype=torch.float16
            )
            
            self.unet = pipeline.unet
            self.vae = pipeline.vae
            self.text_encoder = pipeline.text_encoder
            self.tokenizer = pipeline.tokenizer
            self.scheduler = pipeline.scheduler
            self.text_encoder_2 = None
            self.tokenizer_2 = None
            
            self._has_dual_text_encoder = False
    
    def _load_dummy(self):
        """加载虚拟模型"""
        self.unet = TeacherUNetWrapper._create_dummy_unet(self)
        self.vae = self._create_dummy_vae()
        self.text_encoder = nn.Identity()
        self.text_encoder_2 = None
        self.tokenizer = None
        self.tokenizer_2 = None
        self.scheduler = None
        self._has_dual_text_encoder = False
    
    def _create_dummy_vae(self) -> nn.Module:
        """创建虚拟VAE"""
        class DummyVAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Conv2d(3, 4, kernel_size=8, stride=8)
                self.decoder = nn.ConvTranspose2d(4, 3, kernel_size=8, stride=8)
            
            def encode(self, x: torch.Tensor):
                class Output:
                    def __init__(self, latent):
                        self.latent_dist = type('LatentDist', (), {'sample': lambda s: latent})()
                return Output(self.encoder(x))
            
            def decode(self, z: torch.Tensor):
                class Output:
                    def __init__(self, sample):
                        self.sample = sample
                return Output(self.decoder(z))
        
        return DummyVAE()
    
    def _setup_scheduler(self):
        """设置调度器"""
        if HAS_DIFFUSERS:
            from diffusers import DDIMScheduler
            self._scheduler = DDIMScheduler.from_config(
                self.model_name,
                subfolder="scheduler"
            ) if self.scheduler is None else self.scheduler
    
    def encode_text(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        return_dict: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        编码文本
        支持双文本编码器（SDXL）
        """
        if isinstance(prompt, str):
            prompt = [prompt]
        
        if self.tokenizer is None:
            batch_size = len(prompt)
            dummy_embed = torch.randn(batch_size, 77, 768, device=self.device)
            return dummy_embed, None
        
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        text_embeddings = self.text_encoder(
            text_inputs.input_ids.to(self.device),
            attention_mask=text_inputs.attention_mask.to(self.device)
        )
        text_embeddings = text_embeddings[0]
        
        pooled_embeddings = None
        if self._has_dual_text_encoder and self.text_encoder_2 is not None:
            text_inputs_2 = self.tokenizer_2(
                prompt,
                padding="max_length",
                max_length=self.tokenizer_2.model_max_length,
                truncation=True,
                return_tensors="pt"
            )
            
            text_embeddings_2 = self.text_encoder_2(
                text_inputs_2.input_ids.to(self.device),
                attention_mask=text_inputs_2.attention_mask.to(self.device)
            )
            pooled_embeddings = text_embeddings_2[1]
            text_embeddings_2 = text_embeddings_2[0]
            
            text_embeddings = torch.cat([text_embeddings, text_embeddings_2], dim=-1)
        
        if negative_prompt is not None:
            if isinstance(negative_prompt, str):
                negative_prompt = [negative_prompt]
            
            neg_text_inputs = self.tokenizer(
                negative_prompt,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt"
            )
            
            neg_text_embeddings = self.text_encoder(
                neg_text_inputs.input_ids.to(self.device),
                attention_mask=neg_text_inputs.attention_mask.to(self.device)
            )
            neg_text_embeddings = neg_text_embeddings[0]
            
            if self._has_dual_text_encoder and self.text_encoder_2 is not None:
                neg_text_inputs_2 = self.tokenizer_2(
                    negative_prompt,
                    padding="max_length",
                    max_length=self.tokenizer_2.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                )
                
                neg_text_embeddings_2 = self.text_encoder_2(
                    neg_text_inputs_2.input_ids.to(self.device),
                    attention_mask=neg_text_inputs_2.attention_mask.to(self.device)
                )
                neg_pooled_embeddings = neg_text_embeddings_2[1]
                neg_text_embeddings_2 = neg_text_embeddings_2[0]
                
                neg_text_embeddings = torch.cat([neg_text_embeddings, neg_text_embeddings_2], dim=-1)
                pooled_embeddings = torch.cat([pooled_embeddings, neg_pooled_embeddings], dim=0)
            
            text_embeddings = torch.cat([neg_text_embeddings, text_embeddings], dim=0)
        
        return text_embeddings, pooled_embeddings
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """编码图像到潜空间"""
        images = 2 * images - 1
        
        if self.vae is not None:
            latent_dist = self.vae.encode(images).latent_dist
            latents = latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        else:
            latents = F.interpolate(images, scale_factor=1/8, mode='bilinear')
            latents = latents[:, :4, :, :]
        
        return latents
    
    def decode_latent(self, latents: torch.Tensor) -> torch.Tensor:
        """从潜空间解码图像"""
        if self.vae is not None:
            latents = 1 / self.vae.config.scaling_factor * latents
            images = self.vae.decode(latents).sample
        else:
            images = F.interpolate(latents, scale_factor=8, mode='bilinear')
        
        images = (images / 2 + 0.5).clamp(0, 1)
        
        return images
    
    def sample(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
        student_feedback: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        output_type: str = "latent"
    ) -> Union[TeacherModelOutput, torch.Tensor]:
        """
        采样生成
        支持应用学生模型反馈
        """
        num_inference_steps = num_inference_steps or self.num_inference_steps
        guidance_scale = guidance_scale or self.guidance_scale
        
        text_embeddings, pooled_embeddings = self.encode_text(
            prompt,
            negative_prompt
        )
        
        batch_size = len(prompt) if isinstance(prompt, list) else 1
        if guidance_scale > 1.0 and negative_prompt is None:
            uncond_embeddings = torch.zeros_like(text_embeddings[:1])
            uncond_embeddings = uncond_embeddings.expand(batch_size, -1, -1)
            text_embeddings = torch.cat([uncond_embeddings, text_embeddings], dim=0)
        
        latent_shape = (
            batch_size,
            self.unet.config.in_channels if hasattr(self.unet, 'config') else 4,
            self.image_size // 8,
            self.image_size // 8
        )
        
        latents = torch.randn(
            latent_shape,
            generator=generator,
            device=self.device,
            dtype=text_embeddings.dtype
        )
        
        if self._scheduler is not None:
            self._scheduler.set_timesteps(num_inference_steps)
            
            for t in self._scheduler.timesteps:
                latent_model_input = torch.cat([latents] * 2) if guidance_scale > 1.0 else latents
                latent_model_input = self._scheduler.scale_model_input(latent_model_input, t)
                
                noise_pred = self.unet_wrapper(
                    latent_model_input,
                    t,
                    encoder_hidden_states=text_embeddings,
                    student_feedback=student_feedback
                ).sample
                
                if guidance_scale > 1.0:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                
                latents = self._scheduler.step(noise_pred, t, latents).prev_sample
        
        if output_type == "latent":
            output = latents
        else:
            output = self.decode_latent(latents)
        
        if return_dict:
            return TeacherModelOutput(
                sample=output,
                latent=latents if output_type != "latent" else None,
                text_embeddings=text_embeddings
            )
        
        return output
    
    def get_intermediate_features(
        self,
        latents: torch.Tensor,
        text_embeddings: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """
        获取中间特征
        用于与学生模型对齐
        """
        features = []
        
        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor):
                features.append(output)
            elif hasattr(output, 'sample'):
                features.append(output.sample)
        
        hooks = []
        for name, module in self.unet.named_modules():
            if 'down_blocks' in name or 'mid_block' in name or 'up_blocks' in name:
                if isinstance(module, (nn.Conv2d, nn.GroupNorm)):
                    hooks.append(module.register_forward_hook(hook_fn))
        
        with torch.no_grad():
            if timesteps is None:
                timesteps = torch.tensor([500] * latents.shape[0], device=latents.device)
            
            self.unet_wrapper(
                latents,
                timesteps,
                encoder_hidden_states=text_embeddings
            )
        
        for hook in hooks:
            hook.remove()
        
        return features
    
    def forward(
        self,
        latents: torch.Tensor,
        text_embeddings: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        student_feedback: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        前向传播
        """
        if timesteps is None:
            timesteps = torch.tensor([500] * latents.shape[0], device=latents.device)
        
        return self.unet_wrapper(
            latents,
            timesteps,
            encoder_hidden_states=text_embeddings,
            student_feedback=student_feedback
        ).sample
